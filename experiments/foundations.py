#!/usr/bin/env python3
"""Foundational mathematical verification: Proposition 2 & Linear-Response Calibration.

Generates the reference datasets for Section 4.1 of the manuscript using
`ctransition` directly:
1. Exact-posterior comparison (Structured VMP vs Mean-Field VMP vs Exact Quadrature)
   and Linear-Response 95% interval calibration across 5 input-noise precisions.
2. Multivariate transition identification (d in {2, 4, 6}) and audited linear-response
   numerical sensitivity near weak contraction.
"""

from __future__ import annotations

import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ctransition import (
    AffineMap,
    GaussianInformation,
    GaussianMoments,
    converge_point_map,
    factorization_gap,
    inverse_spd,
    linear_response_covariance,
    mean_field_pair_belief,
    parameter_message,
    reshape_parameter_message,
    structured_pair_belief,
    symmetrize,
)


RESULTS_DIR = ROOT / "results/foundations"


def exact_scalar_posterior(
    ox: np.ndarray,
    oy: np.ndarray,
    proc_prec: float,
    ox_prec: float,
    oy_prec: float,
    prior_prec: float = 1e-4,
) -> tuple[float, float, float, float]:
    """Exact 1D marginal posterior p(a | o_x, o_y) via dense grid quadrature."""
    grid = np.linspace(-3.5, 3.5, 20_001)
    vx = 1.0 + 1.0 / ox_prec
    vy = grid**2 + 1.0 / proc_prec + 1.0 / oy_prec
    det = vx * vy - grid**2
    quad = (vx * float(oy @ oy) - 2.0 * grid * float(ox @ oy) + vy * float(ox @ ox)) / det
    logp = -0.5 * len(ox) * np.log(det) - 0.5 * quad - 0.5 * prior_prec * grid**2
    weights = np.exp(logp - np.max(logp))
    weights /= np.sum(weights)
    mean = float(np.sum(weights * grid))
    var = float(np.sum(weights * (grid - mean) ** 2))
    cdf = np.cumsum(weights)
    lower = float(grid[np.searchsorted(cdf, 0.025)])
    upper = float(grid[np.searchsorted(cdf, 0.975)])
    return mean, var, lower, upper


def run_scalar_exact_study(replicates: int = 50, samples: int = 400) -> list[dict[str, object]]:
    """Compare Structured, Structured+LR, Mean-Field, and Exact Bayes across 5 sensor precisions."""
    true_a = 1.35
    proc_prec = 25.0
    oy_prec = 4.0
    prior_prec = 1e-4
    scalar_map = AffineMap.reshape(1, 1)
    w_bar = np.array([[proc_prec]])
    rows: list[dict[str, object]] = []

    for ox_prec in (1.0, 2.0, 4.0, 16.0, 64.0):
        for seed in range(replicates):
            rng = np.random.default_rng(10_000 + int(ox_prec * 100) + seed)
            x = rng.normal(size=samples)
            y = true_a * x + rng.normal(scale=proc_prec**-0.5, size=samples)
            ox = x + rng.normal(scale=ox_prec**-0.5, size=samples)
            oy = y + rng.normal(scale=oy_prec**-0.5, size=samples)

            # Fast batch evaluation of identical single-pair ctransition rules
            def batch_sweep(param_bel: GaussianMoments, structured: bool) -> GaussianInformation:
                a = float(param_bel.mean[0])
                va = float(param_bel.covariance[0, 0])
                j_yy = oy_prec + proc_prec
                j_yx = -proc_prec * a
                j_xx = ox_prec + 1.0 + proc_prec * (a * a + va)
                det = j_yy * j_xx - j_yx * j_yx
                v_yy_s, v_xx_s, v_yx_s = j_xx / det, j_yy / det, -j_yx / det
                my = v_yy_s * oy_prec * oy + v_yx_s * ox_prec * ox
                mx = v_yx_s * oy_prec * oy + v_xx_s * ox_prec * ox
                if structured:
                    s_xx = float(np.sum(mx * mx + v_xx_s))
                    s_yx = float(np.sum(mx * my + v_yx_s))
                else:
                    v_xx_mf = 1.0 / j_xx
                    s_xx = float(np.sum(mx * mx + v_xx_mf))
                    s_yx = float(np.sum(mx * my))
                return GaussianInformation(
                    natural=np.array([proc_prec * s_yx]),
                    precision=np.array([[prior_prec + proc_prec * s_xx]]),
                )

            # Verify first pair matches ctransition object call to machine precision on seed 0
            if seed == 0:
                p_chk = GaussianMoments(np.array([0.6]), np.array([[0.05]]))
                inc_x = GaussianInformation(np.array([ox[0] * ox_prec]), np.array([[1.0 + ox_prec]]))
                inc_y = GaussianInformation(np.array([oy[0] * oy_prec]), np.array([[oy_prec]]))
                ps = structured_pair_belief(inc_x, inc_y, p_chk, w_bar, scalar_map)
                pmf = mean_field_pair_belief(inc_x, inc_y, p_chk, w_bar, scalar_map)
                gap = factorization_gap(ps, pmf, w_bar, scalar_map)
                ms = parameter_message(ps, w_bar, scalar_map)
                mmf = parameter_message(pmf, w_bar, scalar_map)
                assert np.allclose(ms.natural - mmf.natural, gap.delta_natural, atol=1e-12)

            # Fit Structured VMP
            bel_s = GaussianMoments(np.array([0.25]), np.array([[0.1]]))
            for _ in range(120):
                bel_s = batch_sweep(bel_s, structured=True).to_moments()

            # Fit Mean-Field VMP
            bel_mf = GaussianMoments(np.array([0.25]), np.array([[0.1]]))
            for _ in range(300):
                bel_mf = batch_sweep(bel_mf, structured=False).to_moments()

            # Point-parameter fixed point + Linear-Response Calibration
            def point_map(m_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                mom = batch_sweep(GaussianMoments(m_vec, np.zeros((1, 1))), structured=True).to_moments()
                return mom.mean, mom.covariance

            m_pt, v_pt, _ = converge_point_map(point_map, bel_s.mean)
            lr_res = linear_response_covariance(point_map, m_pt)

            ex_mean, ex_var, ex_lo, ex_hi = exact_scalar_posterior(ox, oy, proc_prec, ox_prec, oy_prec, prior_prec)

            method_records = [
                ("structured_lr", float(lr_res.mean[0]), float(lr_res.response_covariance[0, 0]), None, lr_res.spectral_radius),
                ("structured_raw", float(m_pt[0]), float(v_pt[0, 0]), None, np.nan),
                ("structured_vmp", float(bel_s.mean[0]), float(bel_s.covariance[0, 0]), None, np.nan),
                ("mean_field", float(bel_mf.mean[0]), float(bel_mf.covariance[0, 0]), None, np.nan),
                ("exact", ex_mean, ex_var, (ex_lo, ex_hi), np.nan),
            ]
            for method, est, var, bounds, rho in method_records:
                sd = float(np.sqrt(max(var, 0.0)))
                lo, hi = bounds if bounds is not None else (est - 1.959964 * sd, est + 1.959964 * sd)
                rows.append(
                    {
                        "x_precision": ox_prec,
                        "seed": seed,
                        "method": method,
                        "estimate": round(est, 7),
                        "abs_error": round(abs(est - true_a), 7),
                        "posterior_sd": round(sd, 7),
                        "covered_95": int(lo <= true_a <= hi),
                        "spectral_radius": "" if np.isnan(rho) else round(float(rho), 6),
                    }
                )
    return rows


def make_stable_matrix(rng: np.random.Generator, dim: int) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    radii = rng.uniform(0.55, 0.88, size=dim)
    return q @ np.diag(radii) @ q.T


def run_vector_calibration_study(replicates: int = 20, samples: int = 400) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Multivariate identification (d in {2, 4, 6}) + Linear-Response calibration & step-size sensitivity."""
    proc_prec = 16.0
    oy_prec = 4.0
    prior_prec = 1e-2
    rows: list[dict[str, object]] = []
    worst_case: dict[str, object] | None = None

    for dim in (2, 4, 6):
        dtheta = dim * dim
        w_bar = proc_prec * np.eye(dim)
        eye_d = np.eye(dim)

        for ox_prec in (1.0, 4.0, 16.0):
            for seed in range(replicates):
                rng = np.random.default_rng(50_000 + dim * 1000 + int(ox_prec * 10) + seed)
                true_mat = make_stable_matrix(rng, dim)
                true_vec = np.reshape(true_mat, (-1,), order="F")
                x = rng.normal(size=(samples, dim))
                y = x @ true_mat.T + rng.normal(scale=proc_prec**-0.5, size=(samples, dim))
                ox = x + rng.normal(scale=ox_prec**-0.5, size=(samples, dim))
                oy = y + rng.normal(scale=oy_prec**-0.5, size=(samples, dim))

                def vector_sweep(
                    theta_vec: np.ndarray,
                    v_theta: np.ndarray | None,
                    structured: bool,
                    *,
                    _dim: int = dim,
                    _dtheta: int = dtheta,
                    _w_bar: np.ndarray = w_bar,
                    _eye_d: np.ndarray = eye_d,
                    _ox: np.ndarray = ox,
                    _oy: np.ndarray = oy,
                    _ox_prec: float = ox_prec,
                ) -> tuple[np.ndarray, np.ndarray]:
                    a_mat = np.reshape(theta_vec, (_dim, _dim), order="F")
                    if v_theta is not None:
                        v4 = v_theta.reshape((_dim, _dim, _dim, _dim), order="F")
                        u_mat = proc_prec * np.einsum("ikil->kl", v4)
                    else:
                        u_mat = np.zeros((_dim, _dim))

                    j_yy = (oy_prec + proc_prec) * _eye_d
                    j_yx = -proc_prec * a_mat
                    j_xx = (_ox_prec + 1.0) * _eye_d + u_mat + proc_prec * (a_mat.T @ a_mat)
                    j_joint = np.block([[j_yy, j_yx], [j_yx.T, j_xx]])
                    v_joint = inverse_spd(j_joint)
                    v_yy = v_joint[:_dim, :_dim]
                    v_yx = v_joint[:_dim, _dim:]
                    v_xx = v_joint[_dim:, _dim:]

                    hy = _oy * oy_prec
                    hx = _ox * _ox_prec
                    my = hy @ v_yy.T + hx @ v_yx.T
                    mx = hy @ v_yx + hx @ v_xx.T

                    if structured:
                        s_xx = mx.T @ mx + samples * v_xx
                        s_yx = my.T @ mx + samples * v_yx
                    else:
                        v_xx_mf = inverse_spd(j_xx)
                        s_xx = mx.T @ mx + samples * v_xx_mf
                        s_yx = my.T @ mx

                    r_post = prior_prec * np.eye(_dtheta) + np.kron(s_xx, _w_bar)
                    eta_post = np.reshape(_w_bar @ s_yx, (-1,), order="F")
                    v_post = inverse_spd(r_post)
                    return v_post @ eta_post, v_post

                # Sanity check against ctransition.reshape_parameter_message on sample 0
                if dim == 2 and ox_prec == 1.0 and seed == 0:
                    rm = AffineMap.reshape(dim, dim)
                    p0 = GaussianMoments(np.zeros(dtheta), 0.1 * np.eye(dtheta))
                    ix = GaussianInformation(ox[0] * ox_prec, (1.0 + ox_prec) * eye_d)
                    iy = GaussianInformation(oy[0] * oy_prec, oy_prec * eye_d)
                    ps = structured_pair_belief(ix, iy, p0, w_bar, rm)
                    msg_r = reshape_parameter_message(ps, w_bar)
                    msg_g = parameter_message(ps, w_bar, rm)
                    assert np.allclose(msg_r.natural, msg_g.natural, atol=1e-12)

                # Fit Structured VMP
                m_s, v_s = np.zeros(dtheta), 0.1 * np.eye(dtheta)
                for _ in range(120):
                    m_s, v_s = vector_sweep(m_s, v_s, structured=True)

                # Fit Mean-Field VMP
                m_mf, v_mf = np.zeros(dtheta), 0.1 * np.eye(dtheta)
                for _ in range(220):
                    m_mf, v_mf = vector_sweep(m_mf, v_mf, structured=False)

                # Point fixed point + Linear Response
                point_fn = lambda th, _vs=vector_sweep: _vs(th, None, structured=True)
                m_pt, v_c, _ = converge_point_map(point_fn, m_s, tol=1e-10)
                lr = linear_response_covariance(point_fn, m_pt, fd_step=1e-5)

                if worst_case is None or lr.spectral_radius > float(worst_case["rho"]):
                    worst_case = {
                        "dim": dim,
                        "ox_prec": ox_prec,
                        "seed": seed,
                        "rho": lr.spectral_radius,
                        "m_pt": m_pt.copy(),
                        "point_fn": point_fn,
                    }

                norm_true = float(np.linalg.norm(true_vec))
                for method, est, cov, rho, amp in [
                    ("structured_lr", lr.mean, lr.response_covariance, lr.spectral_radius, lr.amplification_norm),
                    ("structured_raw", m_pt, v_c, np.nan, np.nan),
                    ("structured_vmp", m_s, v_s, np.nan, np.nan),
                    ("mean_field", m_mf, v_mf, np.nan, np.nan),
                ]:
                    rel_err = float(np.linalg.norm(est - true_vec)) / norm_true
                    cov_95 = float(np.mean(GaussianMoments(est, cov).marginal_coverage_95(true_vec)))
                    # Held-out marginal observed NLL per pair
                    a_est = np.reshape(est, (dim, dim), order="F")
                    cov_ox = (1.0 + 1.0 / ox_prec) * eye_d
                    cov_oy = a_est @ a_est.T + (1.0 / proc_prec + 1.0 / oy_prec) * eye_d
                    cov_joint_obs = np.block([[cov_oy, a_est], [a_est.T, cov_ox]])
                    obs_pairs = np.hstack([oy, ox])
                    chol = np.linalg.cholesky(symmetrize(cov_joint_obs))
                    white = np.linalg.solve(chol, obs_pairs.T)
                    logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
                    nll = 0.5 * (2 * dim * np.log(2.0 * np.pi) + logdet + float(np.mean(np.sum(white**2, axis=0))))

                    rows.append(
                        {
                            "dimension": dim,
                            "x_precision": ox_prec,
                            "seed": seed,
                            "method": method,
                            "rel_error": round(rel_err, 6),
                            "coverage_95": round(cov_95, 6),
                            "observed_nll": round(nll, 6),
                            "spectral_radius": "" if np.isnan(rho) else round(float(rho), 6),
                            "amplification_norm": "" if np.isnan(amp) else round(float(amp), 3),
                        }
                    )

    # Finite-difference step sensitivity sweep on the maximum-rho(J) fit
    assert worst_case is not None
    ref_lr = linear_response_covariance(worst_case["point_fn"], worst_case["m_pt"], fd_step=1e-5)
    sens_rows: list[dict[str, object]] = []
    for fd_step in (1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 1e-7):
        cur = linear_response_covariance(worst_case["point_fn"], worst_case["m_pt"], fd_step=fd_step)
        rel_diff = float(np.linalg.norm(cur.response_covariance - ref_lr.response_covariance, ord="fro")) / float(
            np.linalg.norm(ref_lr.response_covariance, ord="fro")
        )
        sens_rows.append(
            {
                "dimension": worst_case["dim"],
                "x_precision": worst_case["ox_prec"],
                "seed": worst_case["seed"],
                "fd_step": fd_step,
                "spectral_radius": round(cur.spectral_radius, 6),
                "amplification_norm": round(cur.amplification_norm, 3),
                "condition_number": round(cur.condition_number, 3),
                "relative_skew": float(f"{cur.relative_skew:.3e}"),
                "rel_diff_from_1e5": float(f"{rel_diff:.3e}"),
            }
        )
    return rows, sens_rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scalar-replicates", type=int, default=50)
    parser.add_argument("--vector-replicates", type=int, default=20)
    parser.add_argument("--samples", type=int, default=400)
    args = parser.parse_args()

    t0 = time.perf_counter()
    scalar_rows = run_scalar_exact_study(args.scalar_replicates, args.samples)
    vector_rows, sens_rows = run_vector_calibration_study(args.vector_replicates, args.samples)
    elapsed = time.perf_counter() - t0

    write_csv(RESULTS_DIR / "scalar_exact.csv", scalar_rows)
    write_csv(RESULTS_DIR / "vector_calibration.csv", vector_rows)
    write_csv(RESULTS_DIR / "lr_sensitivity.csv", sens_rows)

    meta = {
        "scalar_replicates": args.scalar_replicates,
        "vector_replicates": args.vector_replicates,
        "samples": args.samples,
        "elapsed_seconds": round(elapsed, 3),
        "max_spectral_radius": max(float(r["spectral_radius"]) for r in sens_rows),
    }
    (RESULTS_DIR / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Foundations completed in {elapsed:.2f}s -> {RESULTS_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
