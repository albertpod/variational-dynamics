#!/usr/bin/env python3
"""Comprehensive mathematical verification suite for the `ctransition` library.

Tests every analytical identity in the manuscript and derivations:
1. Input/output parameter-uncertainty contractions against Monte Carlo integration.
2. Rectangular and partial-observation Schur-complement forward/backward messages.
3. Proposition 2: identical fixed-parameter means and exact structured-vs-mean-field gap.
4. Canonical Wishart updates (including singular single-step D) and normalized average energy.
5. Companion-noise-free rectangular VAR(p) inference.
6. Linear-response covariance recovery against exact numerical quadrature.
7. Two-level hierarchical node composition and uncertainty-aware backward control messages.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ctransition import (
    AffineMap,
    GaussianInformation,
    GaussianMoments,
    WishartBelief,
    average_energy,
    backward_control_messages,
    converge_point_map,
    expected_controlled_transition,
    expected_residual_matrix,
    factorization_gap,
    hierarchical_online_step,
    input_uncertainty_precision,
    inverse_spd,
    linear_response_covariance,
    mean_field_pair_belief,
    output_uncertainty_covariance,
    parameter_message,
    precision_message,
    predictive_moments,
    reshape_parameter_message,
    structured_backward_message,
    structured_forward_message,
    structured_pair_belief,
    symmetrize,
    var_companion_covariance,
)


def random_spd(rng: np.random.Generator, dim: int, ridge: float = 0.5) -> np.ndarray:
    mat = rng.normal(size=(dim, dim))
    return symmetrize(mat @ mat.T + ridge * np.eye(dim))


def test_contractions_and_predictive_moments() -> None:
    rng = np.random.default_rng(20261225)
    dy, dx, dtheta = 3, 4, 5  # Rectangular map (dy != dx)
    affine = AffineMap(
        offset=rng.normal(scale=0.3, size=(dy, dx)),
        jacobians=rng.normal(scale=0.35, size=(dy, dx, dtheta)),
    )
    param = GaussianMoments(rng.normal(size=dtheta), random_spd(rng, dtheta, 0.3) / dtheta)
    x_bel = GaussianMoments(rng.normal(size=dx), random_spd(rng, dx, 0.4) / dx)
    w_bar = random_spd(rng, dy, 0.6)
    proc_cov = inverse_spd(w_bar)

    samples = 120_000
    th_draws = rng.multivariate_normal(param.mean, param.covariance, size=samples)
    k_draws = affine.offset[None, :, :] + np.einsum("ikl,nl->nik", affine.jacobians, th_draws)

    a_bar = affine.matrix(param.mean)
    exact_atwa = a_bar.T @ w_bar @ a_bar + input_uncertainty_precision(w_bar, param.covariance, affine)
    mc_atwa = np.einsum("nik,ij,njr->nkr", k_draws, w_bar, k_draws).mean(axis=0)
    np.testing.assert_allclose(exact_atwa, mc_atwa, rtol=1.5e-2, atol=1.5e-2)

    s_xx = x_bel.second_moment
    exact_ksxt = a_bar @ s_xx @ a_bar.T + output_uncertainty_covariance(s_xx, param.covariance, affine)
    mc_ksxt = np.einsum("nik,kr,njr->nij", k_draws, s_xx, k_draws).mean(axis=0)
    np.testing.assert_allclose(exact_ksxt, mc_ksxt, rtol=1.5e-2, atol=1.5e-2)

    # Predictive moments check against joint (x, theta, eps) sampling
    x_draws = rng.multivariate_normal(x_bel.mean, x_bel.covariance, size=samples)
    eps_draws = rng.multivariate_normal(np.zeros(dy), proc_cov, size=samples)
    y_draws = np.einsum("nik,nk->ni", k_draws, x_draws) + eps_draws
    pred = predictive_moments(x_bel, param, proc_cov, affine)
    assert np.linalg.norm(pred.mean - y_draws.mean(axis=0)) / np.linalg.norm(pred.mean) < 1.5e-2
    sample_cov = np.cov(y_draws, rowvar=False)
    assert np.linalg.norm(pred.covariance - sample_cov) / np.linalg.norm(pred.covariance) < 1.5e-2

    # Also verify exact observed_tail conditioning consistency
    tail_val = np.array([1.25, -0.75])
    affine_ext = AffineMap(
        offset=rng.normal(scale=0.2, size=(dy, dx + 2)),
        jacobians=rng.normal(scale=0.25, size=(dy, dx + 2, dtheta)),
    )
    inc_x = x_bel.to_information()
    inc_y = GaussianMoments(rng.normal(size=dy), random_spd(rng, dy, 0.4)).to_information()
    fwd_tail = structured_forward_message(inc_x, param, w_bar, affine_ext, observed_tail=tail_val)
    bwd_tail = structured_backward_message(inc_y, param, w_bar, affine_ext, observed_tail=tail_val)
    pair_tail = structured_pair_belief(inc_x, inc_y, param, w_bar, affine_ext, observed_tail=tail_val)
    post_y = (fwd_tail.to_information() + inc_y).to_moments()
    post_x = (inc_x + bwd_tail).to_moments()
    np.testing.assert_allclose(post_y.mean, pair_tail.mean_y, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(post_y.covariance, pair_tail.cov_yy, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(post_x.mean, pair_tail.mean_x[:dx], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(post_x.covariance, pair_tail.cov_xx[:dx, :dx], rtol=1e-11, atol=1e-11)


def test_rectangular_messages_and_proposition_two() -> None:
    rng = np.random.default_rng(101)
    # Rectangular rank-deficient transition with partial observation on y
    dy, dx, dtheta = 4, 3, 6
    affine = AffineMap(
        offset=rng.normal(scale=0.25, size=(dy, dx)),
        jacobians=rng.normal(scale=0.3, size=(dy, dx, dtheta)),
    )
    param = GaussianMoments(rng.normal(size=dtheta), random_spd(rng, dtheta, 0.25) / dtheta)
    w_bar = random_spd(rng, dy, 0.5)

    inc_x = GaussianMoments(rng.normal(size=dx), random_spd(rng, dx, 0.4)).to_information()
    # Partial observation on y: last 2 coordinates unobserved (singular R_y >= 0)
    obs_prec = np.diag([4.0, 2.5, 0.0, 0.0])
    inc_y = GaussianInformation(natural=np.array([1.2, -0.8, 0.0, 0.0]), precision=obs_prec)

    pair_s = structured_pair_belief(inc_x, inc_y, param, w_bar, affine)
    pair_mf = mean_field_pair_belief(inc_x, inc_y, param, w_bar, affine)

    # 1. Fixed-parameter means must agree to machine precision (Proposition 2)
    np.testing.assert_allclose(pair_s.mean_x, pair_mf.mean_x, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pair_s.mean_y, pair_mf.mean_y, rtol=1e-12, atol=1e-12)

    # 2. Forward + incoming_y must equal marginal q(y); backward + incoming_x must equal marginal q(x)
    fwd_y = structured_forward_message(inc_x, param, w_bar, affine)
    post_y = (fwd_y.to_information() + inc_y).to_moments()
    np.testing.assert_allclose(post_y.mean, pair_s.mean_y, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(post_y.covariance, pair_s.cov_yy, rtol=1e-11, atol=1e-11)

    bwd_x = structured_backward_message(inc_y, param, w_bar, affine)
    post_x = (inc_x + bwd_x).to_moments()
    np.testing.assert_allclose(post_x.mean, pair_s.mean_x, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(post_x.covariance, pair_s.cov_xx, rtol=1e-11, atol=1e-11)

    # 3. Exact general affine factorization gap (Proposition 2)
    msg_s = parameter_message(pair_s, w_bar, affine)
    msg_mf = parameter_message(pair_mf, w_bar, affine)
    gap = factorization_gap(pair_s, pair_mf, w_bar, affine)
    np.testing.assert_allclose(msg_s.natural - msg_mf.natural, gap.delta_natural, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(msg_s.precision - msg_mf.precision, gap.delta_precision, rtol=1e-12, atol=1e-12)

    # 4. Reshape specialization Kronecker identity
    reshape_map = AffineMap.reshape(dy, dx)
    param_r = GaussianMoments(rng.normal(size=dy * dx), random_spd(rng, dy * dx, 0.2) / (dy * dx))
    ps_r = structured_pair_belief(inc_x, inc_y, param_r, w_bar, reshape_map)
    pmf_r = mean_field_pair_belief(inc_x, inc_y, param_r, w_bar, reshape_map)
    gen_msg = parameter_message(ps_r, w_bar, reshape_map)
    kron_msg = reshape_parameter_message(ps_r, w_bar)
    np.testing.assert_allclose(gen_msg.natural, kron_msg.natural, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gen_msg.precision, kron_msg.precision, rtol=1e-12, atol=1e-12)

    gap_r = factorization_gap(ps_r, pmf_r, w_bar, reshape_map)
    np.testing.assert_allclose(
        gap_r.delta_precision, np.kron(ps_r.cov_xx - pmf_r.cov_xx, w_bar), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        gap_r.delta_natural, np.reshape(w_bar @ ps_r.cov_yx, (-1,), order="F"), rtol=1e-12, atol=1e-12
    )


def test_wishart_and_average_energy_against_monte_carlo() -> None:
    rng = np.random.default_rng(303)
    dy, dx, dtheta = 2, 3, 4
    affine = AffineMap(
        offset=rng.normal(scale=0.2, size=(dy, dx)),
        jacobians=rng.normal(scale=0.25, size=(dy, dx, dtheta)),
    )
    param = GaussianMoments(rng.normal(size=dtheta), random_spd(rng, dtheta, 0.3) / dtheta)
    w_belief = WishartBelief(dof=9.0, inverse_scale=random_spd(rng, dy, 1.0))

    inc_x = GaussianMoments(rng.normal(size=dx), random_spd(rng, dx, 0.5)).to_information()
    inc_y = GaussianMoments(rng.normal(size=dy), random_spd(rng, dy, 0.5)).to_information()
    pair = structured_pair_belief(inc_x, inc_y, param, w_belief.mean, affine)

    # Verify precision message handles even rank-1 / singular residual D cleanly
    w_msg = precision_message(pair, param, affine)
    updated_w = w_belief.update(w_msg)
    assert math.isclose(updated_w.dof, w_belief.dof + 1.0)
    np.testing.assert_allclose(
        updated_w.inverse_scale,
        w_belief.inverse_scale + expected_residual_matrix(pair, param, affine),
        rtol=1e-12,
    )

    # Monte Carlo check of normalized factor average energy U_f = -E_q[log N(y | K(theta)x, W^{-1})]
    # Sample (y, x) from joint q(y, x), theta from q(theta), and W from Wishart(dof, V)
    n_mc = 100_000
    joint_mean = np.concatenate([pair.mean_y, pair.mean_x])
    joint_cov = np.block([[pair.cov_yy, pair.cov_yx], [pair.cov_yx.T, pair.cov_xx]])
    yx_draws = rng.multivariate_normal(joint_mean, joint_cov, size=n_mc)
    y_draws, x_draws = yx_draws[:, :dy], yx_draws[:, dy:]
    th_draws = rng.multivariate_normal(param.mean, param.covariance, size=n_mc)
    k_draws = affine.offset[None, :, :] + np.einsum("ikl,nl->nik", affine.jacobians, th_draws)
    res = y_draws - np.einsum("nik,nk->ni", k_draws, x_draws)

    # Wishart Bartlett decomposition draws for W ~ W(dof=9, V)
    chol_v = np.linalg.cholesky(w_belief.scale)
    # Integer dof = 9: sum of 9 iid N(0, V) outer products
    z_wish = rng.normal(size=(n_mc, 9, dy)) @ chol_v.T
    w_draws = np.einsum("nki,nkj->nij", z_wish, z_wish)
    _, logdets = np.linalg.slogdet(w_draws)
    quad = np.einsum("ni,nij,nj->n", res, w_draws, res)
    mc_energy = float(np.mean(0.5 * dy * math.log(2.0 * math.pi) - 0.5 * logdets + 0.5 * quad))

    exact_energy = average_energy(pair, param, w_belief, affine)
    np.testing.assert_allclose(exact_energy, mc_energy, rtol=1.5e-2, atol=1.5e-2)


def test_var_companion_without_noise_padding() -> None:
    rng = np.random.default_rng(404)
    d, p = 3, 4
    sigma = random_spd(rng, d, 0.4)
    q_comp = var_companion_covariance(sigma, order=p)
    eigvals = np.linalg.eigvalsh(q_comp)
    assert np.sum(eigvals > 1e-10) == d
    assert np.allclose(eigvals[: d * (p - 1)], 0.0, atol=1e-14)
    var_map = AffineMap.var_stochastic(series_dim=d, order=p)
    assert var_map.output_dim == d and var_map.input_dim == d * p and var_map.param_dim == d * d * p


def test_linear_response_matches_exact_posterior() -> None:
    rng = np.random.default_rng(505)
    n = 350
    true_a = 1.25
    proc_prec = 20.0
    ox_prec, oy_prec = 2.0, 4.0
    prior_prec = 1e-3

    x_true = rng.normal(size=n)
    y_true = true_a * x_true + rng.normal(scale=proc_prec**-0.5, size=n)
    ox = x_true + rng.normal(scale=ox_prec**-0.5, size=n)
    oy = y_true + rng.normal(scale=oy_prec**-0.5, size=n)

    scalar_map = AffineMap.reshape(1, 1)
    w_mat = np.array([[proc_prec]])

    def point_sweep(theta_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_point = GaussianMoments(theta_vec, np.zeros((1, 1)))
        total_info = GaussianInformation(np.zeros(1), np.array([[prior_prec]]))
        # Vectorized over all n pairs using exact 2x2 joint precision
        a = float(theta_vec[0])
        lyy = oy_prec + proc_prec
        lyx = -proc_prec * a
        lxx = ox_prec + 1.0 + proc_prec * a * a
        det = lyy * lxx - lyx * lyx
        vyy, vxx, vyx = lxx / det, lyy / det, -lyx / det
        my = vyy * oy_prec * oy + vyx * ox_prec * ox
        mx = vyx * oy_prec * oy + vxx * ox_prec * ox
        s_xx = float(np.sum(mx * mx + vxx))
        s_yx = float(np.sum(mx * my + vyx))
        r_post = prior_prec + proc_prec * s_xx
        v_c = np.array([[1.0 / r_post]])
        m_post = np.array([proc_prec * s_yx / r_post])
        _ = (p_point, total_info, scalar_map, w_mat)
        return m_post, v_c

    m_star, v_c, _ = converge_point_map(point_sweep, np.array([0.3]))
    lr = linear_response_covariance(point_sweep, m_star)

    # Exact 1D quadrature posterior
    grid = np.linspace(0.4, 2.1, 20_001)
    vx = 1.0 + 1.0 / ox_prec
    vy = grid**2 + 1.0 / proc_prec + 1.0 / oy_prec
    det = vx * vy - grid**2
    quad = (vx * float(oy @ oy) - 2.0 * grid * float(ox @ oy) + vy * float(ox @ ox)) / det
    logp = -0.5 * n * np.log(det) - 0.5 * quad - 0.5 * prior_prec * grid**2
    weights = np.exp(logp - logp.max())
    weights /= weights.sum()
    exact_mean = float(np.sum(weights * grid))
    exact_var = float(np.sum(weights * (grid - exact_mean) ** 2))

    # Raw V_c severely underestimates exact_var, while V_LR matches exact_var closely
    assert float(v_c[0, 0]) < 0.6 * exact_var
    np.testing.assert_allclose(float(lr.mean[0]), exact_mean, rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(float(lr.response_covariance[0, 0]), exact_var, rtol=2.5e-2, atol=1e-4)
    assert lr.spectral_radius < 1.0 and lr.min_eigenvalue > 0.0


def test_hierarchy_and_uncertainty_aware_control() -> None:
    rng = np.random.default_rng(606)
    # 1. Verify backward_control_messages against dense trajectory solve and verify epistemic caution
    ds, du, dth, horizon = 3, 2, 4, 6
    k_map = AffineMap(
        offset=rng.normal(scale=0.3, size=(ds, ds + du + 1)),
        jacobians=rng.normal(scale=0.25, size=(ds, ds + du + 1, dth)),
    )
    th_mean = rng.normal(scale=0.2, size=dth)
    th_cov = random_spd(rng, dth, 0.4)
    sigma = random_spd(rng, ds, 0.3)

    step_unc = expected_controlled_transition(
        k_map, th_mean, th_cov, sigma, state_dim=ds, action_dim=du, has_constant_feature=True, include_parameter_uncertainty=True
    )
    step_ce = expected_controlled_transition(
        k_map, th_mean, th_cov, sigma, state_dim=ds, action_dim=du, has_constant_feature=True, include_parameter_uncertainty=False
    )

    s_targets = rng.normal(size=(horizon, ds))
    s_precs = np.array([random_spd(rng, ds, 1.0) for _ in range(horizon)])
    a_targets = np.zeros((horizon, du))
    a_precs = np.array([0.2 * np.eye(du) for _ in range(horizon)])
    term_t = rng.normal(size=ds)
    term_p = random_spd(rng, ds, 2.0)

    pol_unc = backward_control_messages([step_unc] * horizon, s_targets, s_precs, a_targets, a_precs, term_t, term_p)
    pol_ce = backward_control_messages([step_ce] * horizon, s_targets, s_precs, a_targets, a_precs, term_t, term_p)

    # Action covariance under parameter uncertainty must be strictly tighter (V_u^{unc} < V_u^{CE})
    diff_cov = pol_ce[0].covariance - pol_unc[0].covariance
    assert np.linalg.eigvalsh(symmetrize(diff_cov)).min() > 1e-6

    # Match first action mean & covariance against dense block-Gaussian trajectory solve
    # Variables stacked: [u_0, s_1, u_1, s_2, ..., u_{H-1}, s_H] conditioned on fixed s_0
    s0 = rng.normal(size=ds)
    n_vars = horizon * (du + ds)
    J_dense = np.zeros((n_vars, n_vars), dtype=np.float64)
    h_dense = np.zeros(n_vars, dtype=np.float64)
    w_proc = inverse_spd(sigma)

    def idx_u(t: int) -> slice:
        base = t * (du + ds)
        return slice(base, base + du)

    def idx_s(t: int) -> slice:
        # t from 1..H
        base = (t - 1) * (du + ds) + du
        return slice(base, base + ds)

    for t in range(horizon):
        A, B, c = step_unc.state_matrix, step_unc.action_matrix, step_unc.offset
        U = step_unc.input_precision
        hz = step_unc.input_natural
        iu = idx_u(t)
        is_next = idx_s(t + 1)

        # Action effort + U_{uu}
        J_dense[iu, iu] += a_precs[t] + B.T @ w_proc @ B + U[ds:, ds:]
        h_dense[iu] += a_precs[t] @ a_targets[t] + hz[ds:] - B.T @ w_proc @ c
        # Cross (u_t, s_{t+1})
        J_dense[iu, is_next] += -B.T @ w_proc
        J_dense[is_next, iu] += -w_proc @ B
        J_dense[is_next, is_next] += w_proc
        h_dense[is_next] += w_proc @ c

        if t == 0:
            # s_0 is fixed
            h_dense[iu] -= (B.T @ w_proc @ A + U[ds:, :ds]) @ s0
            h_dense[is_next] += w_proc @ (A @ s0)
        else:
            is_curr = idx_s(t)
            J_dense[is_curr, is_curr] += s_precs[t] + A.T @ w_proc @ A + U[:ds, :ds]
            h_dense[is_curr] += s_precs[t] @ s_targets[t] + hz[:ds] - A.T @ w_proc @ c
            J_dense[is_curr, iu] += A.T @ w_proc @ B + U[:ds, ds:]
            J_dense[iu, is_curr] += B.T @ w_proc @ A + U[ds:, :ds]
            J_dense[is_curr, is_next] += -A.T @ w_proc
            J_dense[is_next, is_curr] += -w_proc @ A

    J_dense[idx_s(horizon), idx_s(horizon)] += term_p
    h_dense[idx_s(horizon)] += term_p @ term_t

    V_dense = inverse_spd(J_dense)
    m_dense = V_dense @ h_dense
    np.testing.assert_allclose(pol_unc[0].mean_action(s0), m_dense[idx_u(0)], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(pol_unc[0].covariance, V_dense[idx_u(0), idx_u(0)], rtol=1e-10, atol=1e-10)

    # 2. Verify value-convolved epistemic caution stays finite and cautious as process noise -> 0
    tiny_sigma = 1e-12 * np.eye(ds)
    val_unc = expected_controlled_transition(
        k_map, th_mean, th_cov, tiny_sigma, state_dim=ds, action_dim=du, has_constant_feature=True,
        include_parameter_uncertainty=True, value_convolved=True,
    )
    val_ce = expected_controlled_transition(
        k_map, th_mean, th_cov, tiny_sigma, state_dim=ds, action_dim=du, has_constant_feature=True,
        include_parameter_uncertainty=False, value_convolved=True,
    )
    pol_v_unc = backward_control_messages([val_unc] * horizon, s_targets, s_precs, a_targets, a_precs, term_t, term_p)
    pol_v_ce = backward_control_messages([val_ce] * horizon, s_targets, s_precs, a_targets, a_precs, term_t, term_p)
    assert np.isfinite(pol_v_unc[0].mean_action(s0)).all()
    assert np.linalg.eigvalsh(symmetrize(pol_v_ce[0].covariance - pol_v_unc[0].covariance)).min() > 1e-6

    # 3. Verify hierarchical_online_step (both raw VMP and online linear-response calibration)
    upper_map = AffineMap.reshape(2, 2)
    fixed_lower = AffineMap(np.zeros((2, 2)), rng.normal(scale=0.35, size=(2, 2, 2)))
    res_raw = hierarchical_online_step(
        prev_param_belief=GaussianMoments(np.zeros(2), np.eye(2)),
        upper_drift_belief=GaussianMoments(np.reshape(np.eye(2), (-1,), order="F"), np.zeros((4, 4))),
        upper_precision=100.0 * np.eye(2),
        upper_map=upper_map,
        incoming_x=GaussianMoments(np.array([1.0, -0.5]), 0.2 * np.eye(2)).to_information(),
        incoming_y=GaussianMoments(np.array([0.8, -0.2]), 0.2 * np.eye(2)).to_information(),
        lower_precision=500.0 * np.eye(2),
        lower_map_fn=lambda _: fixed_lower,
        structured=True,
        linear_response=False,
    )
    res_lr = hierarchical_online_step(
        prev_param_belief=GaussianMoments(np.zeros(2), np.eye(2)),
        upper_drift_belief=GaussianMoments(np.reshape(np.eye(2), (-1,), order="F"), np.zeros((4, 4))),
        upper_precision=100.0 * np.eye(2),
        upper_map=upper_map,
        incoming_x=GaussianMoments(np.array([1.0, -0.5]), 0.2 * np.eye(2)).to_information(),
        incoming_y=GaussianMoments(np.array([0.8, -0.2]), 0.2 * np.eye(2)).to_information(),
        lower_precision=500.0 * np.eye(2),
        lower_map_fn=lambda _: fixed_lower,
        structured=True,
        linear_response=True,
    )
    assert np.trace(res_raw.parameter_belief.covariance) < np.trace(res_lr.parameter_belief.covariance)
    assert np.trace(res_lr.parameter_belief.covariance) < 2.02


class CoreCalculusTests(unittest.TestCase):
    def test_contractions_and_predictive_moments(self) -> None:
        test_contractions_and_predictive_moments()

    def test_rectangular_messages_and_proposition_two(self) -> None:
        test_rectangular_messages_and_proposition_two()

    def test_wishart_and_average_energy_against_monte_carlo(self) -> None:
        test_wishart_and_average_energy_against_monte_carlo()

    def test_var_companion_without_noise_padding(self) -> None:
        test_var_companion_without_noise_padding()

    def test_linear_response_matches_exact_posterior(self) -> None:
        test_linear_response_matches_exact_posterior()

    def test_hierarchy_and_uncertainty_aware_control(self) -> None:
        test_hierarchy_and_uncertainty_aware_control()


def main() -> None:
    test_contractions_and_predictive_moments()
    test_rectangular_messages_and_proposition_two()
    test_wishart_and_average_energy_against_monte_carlo()
    test_var_companion_without_noise_padding()
    test_linear_response_matches_exact_posterior()
    test_hierarchy_and_uncertainty_aware_control()
    print("All ctransition core mathematical verification tests passed.")


if __name__ == "__main__":
    main()
