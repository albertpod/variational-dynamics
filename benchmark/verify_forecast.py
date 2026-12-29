"""Separate score, covariance, causal plan and failure-isolation checks."""

import collections
import csv

import numpy as np

from experiments.gantry.physics import PARAMETER_RW_COV, PROCESS_COVARIANCE, single_step_predict

from .run import BENCHMARK_REGIMES, OUT, GantryEnvironment, forecast, make


def check():
    method = "joint_ekf"
    name = "severe_noise_shift"
    seed = 3000
    base = forecast.job((name, seed))
    advance = forecast.advance
    calls = 0

    def fail_once(*args):
        nonlocal calls
        calls += 1
        if calls == 6:
            raise ValueError("controlled fault")
        return advance(*args)

    from unittest.mock import patch

    with patch.object(forecast, "advance", fail_once):
        bad = forecast.job((name, seed))
    changed = [(r["method"], r["origin"], r["horizon"]) for r, b in zip(base["rows"], bad["rows"]) if r != b]
    assert changed == [("structured_unc", 25, 10), ("structured_unc", 25, 25)], changed
    print("isolated prediction failure", changed)
    env = GantryEnvironment(BENCHMARK_REGIMES[name], seed)
    obs = env.observe()
    goal = np.array(env.regime.goal_xy)
    ekf = make(method, obs, env.regime)
    for t in range(25):
        u = forecast.command(t, obs, goal)
        obs = env.step(u)
        state = ekf.update(u, obs)
    actions = forecast.plan(25, obs, goal)
    x, V = forecast.joint(ekf, state, method)

    def trans(x):
        return np.r_[single_step_predict(x[:8], actions[0], x[8:]), x[8:]]

    F = np.column_stack([(trans(x + v) - trans(x - v)) / 2e-6 for v in 1e-6 * np.eye(11)])
    for static in (True, False):
        pred, C = advance(x, V, actions[0], static)
        Q = V.copy()
        Q[8:, 8:] += 1e-10 * np.eye(3) if static else PARAMETER_RW_COV
        expected = F @ Q @ F.T
        expected[:8, :8] += PROCESS_COVARIANCE
        np.testing.assert_allclose(C, expected, atol=2e-9, rtol=1e-7)
    print("11D advance matches independent finite differences")

    # Change only sensor values on the prefix after the first origin.
    class Perturbed(GantryEnvironment):
        def observe(self):
            val = super().observe()
            if self.step_index > 25:
                val[0] += 0.02
            return val

    altered = forecast.job((name, seed), Perturbed)
    assert all(r == a for r, a in zip(base["rows"], altered["rows"]) if r["origin"] == 25)
    assert any(r != a for r, a in zip(base["rows"], altered["rows"]) if r["origin"] > 25)
    print("all 24 first-origin rows invariant to subsequent sensor perturbation")
    assert forecast.score(np.ones(4) * 100, np.eye(4))["nll"] > 50
    vals = collections.defaultdict(list)
    from .records import records

    for job in records(forecasts_only=True):
        for r in job["rows"]:
            e = np.array(r["error"])
            C = np.array(r["covariance"])
            vals[r["method"], r["horizon"]].append(float(e @ np.linalg.solve(C, e)))
    with open(OUT.parent / "joint-calibration.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["method", "horizon", "n", "mean_squared_mahalanobis", "joint_95_coverage"])
        for (m, h), a in sorted(vals.items()):
            assert len(a) == 160
            w.writerow([m, h, len(a), np.mean(a), np.mean(np.array(a) <= 9.48772903678)])


if __name__ == "__main__":
    check()
