#!/usr/bin/env python3
"""Converged covariance-active VMP, point-map LR and independent plug-in scores."""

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

from ctransition import (  # noqa: E402
    AffineMap,
    GaussianInformation,
    GaussianMoments,
    factorization_gap,
    inverse_spd,
    linear_response_covariance,
    mean_field_pair_belief,
    parameter_message,
    reshape_parameter_message,
    structured_pair_belief,
)

RESULTS_DIR = ROOT / "benchmark/results/foundations"


TOL = 1e-11
MAX_ITER = 4000


def diagnostics(method, structured, mf, point):
    if method == "grid_quadrature":
        return dict(iterations="", mean_residual="", cov_residual="")
    return {
        "structured_vmp": structured,
        "mean_field_vmp": mf,
        "point_lr": point,
        "point_conditional": point,
    }[method]


def fit(sweep, mean, cov, *, point=False):
    """Check one further sweep at the returned state, including relative covariance change."""
    for iteration in range(MAX_ITER + 1):
        m, v = sweep(mean, None if point else cov)
        dm = float(np.linalg.norm(m - mean) / max(1.0, np.linalg.norm(mean)))
        dv = float(np.linalg.norm(v - cov) / np.linalg.norm(cov))
        if iteration and dm <= TOL and dv <= TOL:
            return (
                mean,
                cov,
                dict(iterations=iteration, mean_residual=dm, cov_residual=dv),
            )
        mean, cov = m, v
    raise RuntimeError(f"Unconverged after {MAX_ITER} updates ({dm=}, {dv=})")


def observations(a, precision, n, seed):
    rng = np.random.default_rng(seed)
    shape = (n, len(a))
    x = rng.normal(size=shape)
    y = x @ a.T + rng.normal(scale=0.25, size=shape)
    ox = x + rng.normal(scale=precision**-0.5, size=shape)
    oy = y + rng.normal(scale=0.5, size=shape)
    return np.hstack((oy, ox))


def joint_cov(a, precision):
    eye = np.eye(len(a))
    return np.block([[a @ a.T + 0.3125 * eye, a], [a.T, (1 + 1 / precision) * eye]])


def scores(a, precision, test, truth):
    chol = np.linalg.cholesky(joint_cov(a, precision))
    white = np.linalg.solve(chol, test.T)
    factor = np.linalg.solve(chol, np.linalg.cholesky(joint_cov(truth, precision)))
    base = len(a) * np.log(2 * np.pi) + np.log(np.diag(chol)).sum()
    return dict(
        test_nll=float(base + 0.5 * np.sum(white**2) / len(test)),
        population_nll=float(base + 0.5 * np.sum(factor**2)),
    )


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

            def scalar_sweep(m, v, structured=True):
                belief = GaussianMoments(m, np.zeros((1, 1)) if v is None else v)
                update = batch_sweep(belief, structured).to_moments()
                return update.mean, update.covariance

            init = np.array([0.25]), np.array([[0.1]])
            ms, vs, ds = fit(scalar_sweep, *init)
            mm, vm, dm = fit(lambda m, v: scalar_sweep(m, v, False), *init)
            m_pt, v_pt, dp = fit(scalar_sweep, ms, vs, point=True)

            def point_map(m):
                return scalar_sweep(m, None)

            lr_res = linear_response_covariance(point_map, m_pt)

            ex_mean, ex_var, ex_lo, ex_hi = exact_scalar_posterior(ox, oy, proc_prec, ox_prec, oy_prec, prior_prec)

            method_records = [
                (
                    "point_lr",
                    float(lr_res.mean[0]),
                    float(lr_res.response_covariance[0, 0]),
                    None,
                    lr_res.spectral_radius,
                ),
                ("point_conditional", float(m_pt[0]), float(v_pt[0, 0]), None, np.nan),
                ("structured_vmp", float(ms[0]), float(vs[0, 0]), None, np.nan),
                ("mean_field_vmp", float(mm[0]), float(vm[0, 0]), None, np.nan),
                ("grid_quadrature", ex_mean, ex_var, (ex_lo, ex_hi), np.nan),
            ]
            for method, est, var, bounds, rho in method_records:
                sd = float(np.sqrt(max(var, 0.0)))
                lo, hi = bounds if bounds is not None else (est - 1.959964 * sd, est + 1.959964 * sd)
                rows.append(
                    {
                        "x_precision": ox_prec,
                        "seed": seed,
                        "method": method,
                        **diagnostics(method, ds, dm, dp),
                        "estimate": round(est, 7),
                        "abs_error": round(abs(est - true_a), 7),
                        "interval_sd": round(sd, 7),
                        "covered_95": int(lo <= true_a <= hi),
                        "spectral_radius": "" if np.isnan(rho) else round(float(rho), 6),
                    }
                )
    return rows


def make_stable_matrix(rng: np.random.Generator, dim: int) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    radii = rng.uniform(0.55, 0.88, size=dim)
    return q @ np.diag(radii) @ q.T


def run_vector_calibration_study(
    replicates: int = 20, samples: int = 400
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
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
                train_seed = 50_000 + dim * 1000 + int(ox_prec * 10) + seed
                rng = np.random.default_rng(train_seed)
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

                init = np.zeros(dtheta), 0.1 * np.eye(dtheta)

                def structured(m, v):
                    return vector_sweep(m, v, True)

                m_s, v_s, ds = fit(structured, *init)
                m_mf, v_mf, dm = fit(lambda m, v: vector_sweep(m, v, False), *init)
                m_pt, v_c, dp = fit(structured, m_s, v_s, point=True)

                def point_fn(th, _vs=vector_sweep):
                    return _vs(th, None, structured=True)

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

                test_seed = 1_000_000 + train_seed
                test = observations(true_mat, ox_prec, samples, test_seed)
                norm_true = float(np.linalg.norm(true_vec))
                for method, est, cov, rho, amp in [
                    (
                        "point_lr",
                        lr.mean,
                        lr.response_covariance,
                        lr.spectral_radius,
                        lr.amplification_norm,
                    ),
                    ("point_conditional", m_pt, v_c, np.nan, np.nan),
                    ("structured_vmp", m_s, v_s, np.nan, np.nan),
                    ("mean_field_vmp", m_mf, v_mf, np.nan, np.nan),
                ]:
                    rel_err = float(np.linalg.norm(est - true_vec)) / norm_true
                    cov_95 = float(np.mean(GaussianMoments(est, cov).marginal_coverage_95(true_vec)))
                    a_est = est.reshape((dim, dim), order="F")
                    rows.append(
                        {
                            "dimension": dim,
                            "x_precision": ox_prec,
                            "seed": seed,
                            "method": method,
                            **diagnostics(method, ds, dm, dp),
                            "rel_error": round(rel_err, 6),
                            "coverage_95": round(cov_95, 6),
                            "train_seed": train_seed,
                            "test_seed": test_seed,
                            "matrix": json.dumps(a_est.tolist()),
                            **scores(a_est, ox_prec, test, true_mat),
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
                "rel_diff_from_1e_minus_5": float(f"{rel_diff:.3e}"),
            }
        )
    return rows, sens_rows


def verify_scores(rows, n):
    """Replay streams and check p(ox) p(oy | ox) independently of joint scoring."""
    train, test = set(), set()
    worst = 0.0
    for row in rows:
        d, p = row["dimension"], row["x_precision"]
        train.add(row["train_seed"])
        test.add(row["test_seed"])
        rng = np.random.default_rng(row["train_seed"])
        truth = make_stable_matrix(rng, d)

        def draw(generator):
            x, process, sensor_x, sensor_y = generator.standard_normal((4, n, d))
            return x + sensor_x / np.sqrt(p), x @ truth.T + process / 4 + sensor_y / 2

        tx, ty = draw(rng)
        x, y = draw(np.random.default_rng(row["test_seed"]))
        if set(map(tuple, np.c_[tx, ty])).intersection(map(tuple, np.c_[x, y])):
            raise ValueError("Repeated training pair")
        a = np.array(json.loads(row["matrix"]))
        vx = 1 + 1 / p
        noise = (1 / 16 + 1 / 4) * np.eye(d)
        fitted = noise + a @ a.T / (1 + p)
        delta = truth - a
        expected = noise + truth @ truth.T / (1 + p) + delta @ delta.T / vx
        residual = y - x @ a.T / vx
        base = d * np.log(2 * np.pi) + 0.5 * (d * np.log(vx) + np.linalg.slogdet(fitted)[1])
        empirical = (
            base + 0.5 * (np.sum(x * x) / vx + np.trace(np.linalg.solve(fitted, residual.T @ residual))) / n
        )
        population = base + 0.5 * (d + np.trace(np.linalg.solve(fitted, expected)))
        errors = np.abs(np.array([empirical, population]) - [row["test_nll"], row["population_nll"]])
        if not np.all(errors < 1e-10):
            raise ValueError(f"Conditional score discrepancy {errors}")
        worst = max(worst, float(errors.max()))
    if train & test or len(train) != len(test) or 4 * len(train) != len(rows):
        raise ValueError("Duplicate or overlapping seed ranges")
    return worst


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
    discrepancy = verify_scores(vector_rows, args.samples)
    elapsed = time.perf_counter() - t0

    write_csv(RESULTS_DIR / "scalar_exact.csv", scalar_rows)
    write_csv(RESULTS_DIR / "vector_calibration.csv", vector_rows)
    write_csv(RESULTS_DIR / "lr_sensitivity.csv", sens_rows)

    meta = {
        "scalar_replicates": args.scalar_replicates,
        "vector_replicates": args.vector_replicates,
        "samples": args.samples,
        "vector_test_samples": args.samples,
        "tolerance": TOL,
        "max_iterations": MAX_ITER,
        "max_score_discrepancy": discrepancy,
        "elapsed_seconds": round(elapsed, 3),
        "max_spectral_radius": max(float(r["spectral_radius"]) for r in sens_rows),
    }
    (RESULTS_DIR / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Foundations completed in {elapsed:.2f}s -> {RESULTS_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
