"""Causal gantry forecasts. See FORECAST.md for the estimand and checks."""

import math
from copy import deepcopy

import numpy as np

from experiments.gantry.physics import (
    BENCHMARK_REGIMES,
    PARAMETER_RW_COV,
    PRIOR_THETA_MEAN,
    PROCESS_COVARIANCE,
    GantryEnvironment,
    batch_nonlinear_dynamics,
)

from .solver import make

METHODS = ("structured_unc", "structured_raw", "mean_field", "mean_field_lr", "static_vmp", "joint_ekf")
ORIGINS = (25, 45, 95, 130)
HORIZONS = (1, 5, 10, 25)
NUMERIC = (ArithmeticError, ValueError, np.linalg.LinAlgError, RuntimeError)


def command(t, state, goal):
    frac = min(1.0, (t + 1) / 90.0)
    ref = goal * (3 * frac**2 - 2 * frac**3)
    excite = np.array([1.8 * math.sin(0.19 * t), 1.5 * math.cos(0.15 * t)]) * math.exp(-t / 130)
    return np.clip(6 * (ref - state[:2]) - 2.2 * state[4:6] + excite, -8.5, 8.5)


def plan(origin, obs, goal):
    state = obs.copy()
    actions = []
    for t in range(origin, origin + max(HORIZONS)):
        action = command(t, state, goal)
        actions.append(action)
        state = batch_nonlinear_dynamics(state, action, PRIOR_THETA_MEAN)[0][0]
    return np.asarray(actions)


def checked(mean, cov):
    cov = (cov + cov.T) / 2
    if not (np.isfinite(mean).all() and np.isfinite(cov).all()):
        raise FloatingPointError("nonfinite joint moments")
    np.linalg.cholesky(cov)
    return mean, cov


def joint(est, belief, method):
    s, p = belief.state_belief, belief.param_belief
    if method == "joint_ekf":
        cov = est.cov
    else:
        cross = est.cross if est.cross is not None else np.zeros((8, 3))
        cov = np.block([[s.covariance, cross], [cross.T, p.covariance]])
    return checked(np.r_[s.mean, p.mean], cov)


def advance(mean, cov, action, static):
    theta = mean[8:]
    delta = 1e-5 * (1 + np.abs(theta))
    offsets = np.diag(delta)
    points = np.vstack((theta, theta + offsets, theta - offsets))
    states, jac, _ = batch_nonlinear_dynamics(mean[:8], action, points)
    F = np.eye(11)
    F[:8, :8] = jac[0]
    F[:8, 8:] = ((states[1:4] - states[4:]) / (2 * delta[:, None])).T
    prior = cov.copy()
    prior[8:, 8:] += np.eye(3) * 1e-10 if static else PARAMETER_RW_COV
    pred = F @ prior @ F.T
    pred[:8, :8] += PROCESS_COVARIANCE
    return checked(np.r_[states[0], theta], pred)


def score(error, covariance):
    L = np.linalg.cholesky(covariance)
    z = np.linalg.solve(L, error)
    nll = (4 * math.log(2 * math.pi) + 2 * np.log(L.diagonal()).sum() + z @ z) / 8
    covered = np.abs(error) <= 1.96 * np.sqrt(covariance.diagonal())
    losses = [nll, covered.mean(), np.mean(error[:2] ** 2), np.mean(error[2:] ** 2)]
    if not np.isfinite(losses).all():
        raise FloatingPointError("nonfinite score")
    return dict(
        zip(("nll", "coverage", "position_mse", "angle_mse"), map(float, losses)),
        error=error.tolist(),
        covariance=covariance.tolist(),
    )


def rollout(base, est, belief, failure, actions, targets):
    method = base["method"]
    if failure is None:
        try:
            mean, cov = joint(est, belief, method)
        except NUMERIC as exc:
            failure = f"origin: {exc}"
    for h in range(1, max(HORIZONS) + 1):
        if failure is None:
            try:
                mean, cov = advance(mean, cov, actions[h - 1], method == "static_vmp")
            except NUMERIC as exc:
                failure = f"prediction {h}: {exc}"
        if h in HORIZONS:
            row = dict(
                base,
                horizon=h,
                status="failed",
                reason=failure,
                nll=None,
                coverage=None,
                position_mse=None,
                angle_mse=None,
                error=None,
                covariance=None,
            )
            if failure is None:
                try:
                    if isinstance(targets[h], str):
                        raise ValueError(targets[h])
                    row.update(score(mean[:4] - targets[h], cov[:4, :4]))
                    row["status"] = "ok"
                except NUMERIC as exc:
                    row["reason"] = f"score {h}: {exc}"
            yield row


def job(args, plant=GantryEnvironment):
    name, seed = args
    regime = BENCHMARK_REGIMES[name]
    env = plant(regime, seed=int(seed))
    goal = np.asarray(regime.goal_xy)
    obs = env.observe()
    estimators, beliefs, failures = {}, {}, {}
    rows, diagnostics = [], []
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for method in METHODS:
            try:
                estimators[method] = make(method, obs.copy(), regime)
                beliefs[method] = estimators[method].current()
            except NUMERIC as exc:
                failures[method] = f"initialization: {exc}"
        for t in range(max(ORIGINS)):
            action = command(t, obs, goal)
            obs = env.step(action)
            origin = t + 1
            for method, est in estimators.items():
                if method in failures:
                    continue
                try:
                    beliefs[method] = est.update(action.copy(), obs.copy())
                except NUMERIC as exc:
                    failures[method] = f"filter {origin}: {exc}"
                    beliefs.pop(method, None)
            if origin not in ORIGINS:
                continue
            actions, targets, plan_failure = None, {}, None
            try:
                actions = plan(origin, obs, goal)
                fork = deepcopy(env)
            except NUMERIC as exc:
                plan_failure = f"plan or fork: {exc}"
            if plan_failure is None:
                for h, u in enumerate(actions, 1):
                    try:
                        fork.step(u)
                        if h in HORIZONS:
                            targets[h] = fork.true_state()[:4]
                    except NUMERIC as exc:
                        for k in HORIZONS:
                            if k >= h:
                                targets[k] = f"simulation {h}: {exc}"
                        break
            for method in METHODS:
                base = dict(regime=name, seed=int(seed), method=method, origin=origin)
                rows.extend(
                    rollout(
                        base,
                        estimators.get(method),
                        beliefs.get(method),
                        failures.get(method) or plan_failure,
                        actions,
                        targets,
                    )
                )
    for method, est in estimators.items():
        diagnostics.extend(dict(d, regime=name, seed=int(seed), method=method) for d in est.diagnostics)
    return dict(rows=rows, diagnostics=diagnostics)
