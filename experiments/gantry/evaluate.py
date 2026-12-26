#!/usr/bin/env python3
"""Closed-loop 3D MuJoCo slung-payload gantry evaluation, multi-step forecasts, and studio 3D media.

Evaluates 7 matched online Bayesian estimators and control laws across 4 physical regimes
and 20 disjoint paired test seeds (2000..2019; 560 closed-loop episodes total), scores
1-, 5-, 10-, and 25-step open-loop rollout predictions on 40 disjoint held-out trajectories
(seeds 3000..3009; 800 forecast evaluations), and renders seamless white-cyclorama 3D PBR
videos from a disclosed development seed (1502).
"""

from __future__ import annotations

import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ctransition import GaussianMoments, predictive_moments
from experiments.gantry.controller import UncertaintyAwareMPC
from experiments.gantry.estimators import HierarchicalVMPEstimator, JointEKFEstimator
from experiments.gantry.physics import (
    BENCHMARK_REGIMES,
    DT,
    PROCESS_COVARIANCE,
    RegimeSpec,
    SAFETY_SWING_DEG,
    GantryEnvironment,
    local_affine_map,
)
from experiments.gantry.render3d import (
    render_single_clip,
    render_three_way_triptych,
)


RESULTS_DIR = ROOT / "results/gantry"
MEDIA_DIR = RESULTS_DIR / "media"

EPISODE_STEPS: int = 225  # 9.0 seconds at DT = 0.04 s
SUCCESS_POS_CM: float = 2.0
SUCCESS_SPD_CMS: float = 4.0

METHODS: tuple[str, ...] = (
    "oracle",
    "structured_unc",
    "structured_ce",
    "structured_raw",
    "static_vmp",
    "mean_field",
    "joint_ekf",
)


def _make_estimator(
    method: str,
    initial_obs: np.ndarray,
    regime: RegimeSpec,
) -> tuple[HierarchicalVMPEstimator | JointEKFEstimator, bool]:
    if method == "oracle":
        return HierarchicalVMPEstimator(initial_obs, regime.obs_sd, mode="oracle"), False
    if method == "structured_unc":
        return HierarchicalVMPEstimator(initial_obs, regime.obs_sd, mode="structured_lr"), True
    if method == "structured_ce":
        return HierarchicalVMPEstimator(initial_obs, regime.obs_sd, mode="structured_lr"), False
    if method == "structured_raw":
        return HierarchicalVMPEstimator(initial_obs, regime.obs_sd, mode="structured_raw"), True
    if method == "static_vmp":
        return HierarchicalVMPEstimator(initial_obs, regime.obs_sd, mode="static"), True
    if method == "mean_field":
        return HierarchicalVMPEstimator(initial_obs, regime.obs_sd, mode="mean_field"), True
    if method == "joint_ekf":
        return JointEKFEstimator(initial_obs, regime.obs_sd), True
    raise ValueError(f"Unknown method: {method}")


def simulate_episode(
    regime_name: str,
    method: str,
    seed: int,
    *,
    record_trace: bool = False,
) -> tuple[dict[str, object], list[dict[str, float]]]:
    """Run one closed-loop 3D MuJoCo slung-payload transport episode."""
    t0 = time.perf_counter()
    regime = BENCHMARK_REGIMES[regime_name]
    env = GantryEnvironment(regime, seed=seed)
    obs0 = env.observe()
    estimator, use_unc = _make_estimator(method, obs0, regime)
    mpc = UncertaintyAwareMPC(regime.goal_xy, horizon=30, relinearizations=2)

    goal = np.asarray(regime.goal_xy, dtype=np.float64)
    tip_errors: list[float] = []
    tip_speeds: list[float] = []
    param_errors: list[float] = []
    trace: list[dict[str, float]] = []
    max_swing = 0.0
    violated_safety = False

    for step in range(EPISODE_STEPS):
        true_th = regime.true_theta(step)
        try:
            cur = estimator.current(oracle_theta=true_th) if method == "oracle" else estimator.current()
            u = mpc.action(cur.state_belief.mean, cur.param_belief, include_parameter_uncertainty=use_unc)
            obs = env.step(u)
            if method == "oracle":
                cur = estimator.update(u, obs, oracle_theta=true_th)
            else:
                cur = estimator.update(u, obs)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            violated_safety = True
            max_swing = max(max_swing, 90.0)
            remaining = EPISODE_STEPS - len(tip_errors)
            last_err = tip_errors[-1] if tip_errors else 1.0
            tip_errors.extend([max(last_err, 1.0)] * remaining)
            tip_speeds.extend([1.0] * remaining)
            if not param_errors:
                param_errors.append(2.0)
            break

        pay_xyz = env.payload_xyz()
        cart_xyz = env.carriage_xyz()
        tip_err = float(np.linalg.norm(pay_xyz[:2] - goal))
        tip_spd = env.payload_xy_speed()
        sw_deg = env.swing_degrees()
        max_swing = max(max_swing, sw_deg)
        if sw_deg > SAFETY_SWING_DEG:
            violated_safety = True

        tip_errors.append(tip_err)
        tip_speeds.append(tip_spd)
        param_errors.append(float(np.linalg.norm(cur.param_belief.mean - true_th)))

        if record_trace:
            mp_mean = float(np.exp(cur.param_belief.mean[0]))
            mp_sd_log = float(math.sqrt(max(cur.param_belief.covariance[0, 0], 0.0)))
            trace.append(
                {
                    "step": float(step),
                    "cart_x": float(cart_xyz[0]),
                    "cart_y": float(cart_xyz[1]),
                    "cart_z": float(cart_xyz[2]),
                    "pay_x": float(pay_xyz[0]),
                    "pay_y": float(pay_xyz[1]),
                    "pay_z": float(pay_xyz[2]),
                    "tip_err": tip_err,
                    "tip_spd": tip_spd,
                    "swing_deg": sw_deg,
                    "true_mp": float(np.exp(true_th[0])),
                    "est_mp": mp_mean,
                    "est_mp_lo": float(np.exp(cur.param_belief.mean[0] - 1.96 * mp_sd_log)),
                    "est_mp_hi": float(np.exp(cur.param_belief.mean[0] + 1.96 * mp_sd_log)),
                    "param_unc": float(math.sqrt(max(np.trace(cur.param_belief.covariance), 0.0))),
                }
            )

    tail_pos_cm = float(np.mean(tip_errors[-15:])) * 100.0
    tail_spd_cms = float(np.mean(tip_speeds[-15:])) * 100.0
    integrated_err_m = float(np.mean(tip_errors))
    final_param_err = param_errors[-1]
    success = int(tail_pos_cm < SUCCESS_POS_CM and tail_spd_cms < SUCCESS_SPD_CMS and not violated_safety)

    row = {
        "regime": regime_name,
        "method": method,
        "seed": seed,
        "success": success,
        "tail_error_cm": round(tail_pos_cm, 4),
        "tail_speed_cms": round(tail_spd_cms, 4),
        "max_swing_deg": round(max_swing, 3),
        "safety_violated": int(violated_safety),
        "integrated_error_cm": round(integrated_err_m * 100.0, 4),
        "final_log_param_error": round(final_param_err, 5),
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
    }
    return row, trace


def _control_worker(job: tuple[str, str, int]) -> dict[str, object]:
    row, _ = simulate_episode(job[0], job[1], job[2], record_trace=False)
    return row


def _forecast_worker(job: tuple[str, int]) -> list[dict[str, object]]:
    """Score 1-, 5-, 10-, and 25-step open-loop rollouts across consistent physical segments."""
    regime_name, seed = job
    regime = BENCHMARK_REGIMES[regime_name]
    env = GantryEnvironment(regime, seed=seed)

    total_steps = 165
    obs_list = [env.observe()]
    true_list = [env.true_state()]
    act_list = []
    goal = np.asarray(regime.goal_xy, dtype=np.float64)

    for t in range(total_steps):
        frac = min(1.0, (t + 1) / 90.0)
        ref_xy = goal * (3 * frac**2 - 2 * frac**3)
        s_obs = obs_list[-1]
        excite = np.array([1.8 * math.sin(0.19 * t), 1.5 * math.cos(0.15 * t)]) * math.exp(-t / 130.0)
        u = np.clip(6.0 * (ref_xy - s_obs[:2]) - 2.2 * s_obs[4:6] + excite, -8.5, 8.5)
        act_list.append(u)
        obs_list.append(env.step(u))
        true_list.append(env.true_state())

    forecast_methods = ("structured_unc", "structured_raw", "mean_field", "static_vmp", "joint_ekf")
    horizons = (1, 5, 10, 25)
    # Origins strictly within pre-shift (25..50, 45..70) and post-shift (95..120, 130..155) regimes
    origins = (25, 45, 95, 130)
    out_rows: list[dict[str, object]] = []

    for m_name in forecast_methods:
        est, _ = _make_estimator(m_name, obs_list[0], regime)
        beliefs_at_t = [est.current()]
        diverged = False
        for t in range(total_steps):
            try:
                beliefs_at_t.append(est.update(act_list[t], obs_list[t + 1]))
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                diverged = True
                beliefs_at_t.append(beliefs_at_t[-1])

        by_h: dict[int, list[tuple[float, float, float]]] = {h: [] for h in horizons}
        for t0 in origins:
            cur = beliefs_at_t[t0]
            s_bel = cur.state_belief
            p_bel = cur.param_belief
            for step_ahead in range(1, max(horizons) + 1):
                u_k = act_list[t0 + step_ahead - 1]
                if not diverged:
                    try:
                        if (
                            not np.isfinite(s_bel.mean).all()
                            or not np.isfinite(s_bel.covariance).all()
                            or float(np.max(np.abs(s_bel.mean))) > 1e3
                            or float(np.max(np.abs(s_bel.covariance))) > 1e6
                        ):
                            diverged = True
                        else:
                            k_map = local_affine_map(s_bel.mean, u_k, p_bel.mean)
                            s_bel = predictive_moments(
                                s_bel,
                                p_bel,
                                PROCESS_COVARIANCE,
                                k_map,
                                observed_tail=np.r_[u_k, 1.0],
                            )
                            if (
                                not np.isfinite(s_bel.mean).all()
                                or not np.isfinite(s_bel.covariance).all()
                                or float(np.max(np.abs(s_bel.mean))) > 1e3
                                or float(np.max(np.abs(s_bel.covariance))) > 1e6
                            ):
                                diverged = True
                    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                        diverged = True
                if step_ahead in by_h:
                    truth = true_list[t0 + step_ahead]
                    pos_bel = GaussianMoments(
                        np.clip(s_bel.mean[:4], -10.0, 10.0),
                        s_bel.covariance[:4, :4] + 1e-6 * np.eye(4),
                    )
                    rmse = float(np.sqrt(np.mean((pos_bel.mean - truth[:4]) ** 2)))
                    nll = min(50.0, -pos_bel.log_prob(truth[:4]) / 4.0)
                    cov95 = float(np.mean(pos_bel.marginal_coverage_95(truth[:4])))
                    by_h[step_ahead].append((rmse, nll, cov95))

        for h in horizons:
            vals = by_h[h]
            out_rows.append(
                {
                    "regime": regime_name,
                    "seed": seed,
                    "method": "structured" if m_name == "structured_unc" else m_name,
                    "horizon": h,
                    "config_rmse": round(float(np.mean([v[0] for v in vals])), 6),
                    "gaussian_nll": round(float(np.mean([v[1] for v in vals])), 6),
                    "coverage_95": round(float(np.mean([v[2] for v in vals])), 6),
                }
            )
    return out_rows


def paired_bootstrap_ci(diffs: np.ndarray, resamples: int = 10_000, seed: int = 2026) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(resamples, n))
    means = np.mean(diffs[idx], axis=1)
    return float(np.mean(diffs)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize_results(episodes: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    summary_rows: list[dict[str, object]] = []
    for m in METHODS:
        for reg in (*BENCHMARK_REGIMES.keys(), "ALL"):
            sub = [r for r in episodes if r["method"] == m and (reg == "ALL" or r["regime"] == reg)]
            n = len(sub)
            succ = sum(int(r["success"]) for r in sub)
            summary_rows.append(
                {
                    "method": m,
                    "regime": reg,
                    "episodes": n,
                    "successes": succ,
                    "success_rate_pct": round(100.0 * succ / n, 2),
                    "mean_tail_error_cm": round(float(np.mean([float(r["tail_error_cm"]) for r in sub])), 3),
                    "median_tail_error_cm": round(float(np.median([float(r["tail_error_cm"]) for r in sub])), 3),
                    "mean_max_swing_deg": round(float(np.mean([float(r["max_swing_deg"]) for r in sub])), 2),
                    "safety_violations": sum(int(r["safety_violated"]) for r in sub),
                    "mean_param_error": round(float(np.mean([float(r["final_log_param_error"]) for r in sub])), 4),
                }
            )

    contrasts: list[dict[str, object]] = []
    seeds = sorted({int(r["seed"]) for r in episodes})
    lookup = {(str(r["regime"]), int(r["seed"]), str(r["method"])): r for r in episodes}
    for comp in [m for m in METHODS if m not in ("oracle", "structured_unc")]:
        succ_diffs = []
        err_diffs = []
        for s in seeds:
            s_gain = np.mean(
                [100.0 * (int(lookup[(rg, s, "structured_unc")]["success"]) - int(lookup[(rg, s, comp)]["success"])) for rg in BENCHMARK_REGIMES]
            )
            e_gain = np.mean(
                [float(lookup[(rg, s, comp)]["tail_error_cm"]) - float(lookup[(rg, s, "structured_unc")]["tail_error_cm"]) for rg in BENCHMARK_REGIMES]
            )
            succ_diffs.append(s_gain)
            err_diffs.append(e_gain)
        sm, slo, shi = paired_bootstrap_ci(np.array(succ_diffs), seed=3001)
        em, elo, ehi = paired_bootstrap_ci(np.array(err_diffs), seed=3002)
        contrasts.append(
            {
                "comparator": comp,
                "success_gain_pp": round(sm, 2),
                "success_ci_low": round(slo, 2),
                "success_ci_high": round(shi, 2),
                "error_reduction_cm": round(em, 3),
                "error_ci_low": round(elo, 3),
                "error_ci_high": round(ehi, 3),
            }
        )
    return summary_rows, contrasts


def _compact_telemetry(trace: list[dict[str, float]], stride: int = 2) -> dict[str, list[float]]:
    sub = trace[::stride]
    return {
        "t": [round((int(r["step"]) + 1) * DT, 2) for r in sub],
        "err_cm": [round(float(r["tip_err"]) * 100.0, 2) for r in sub],
        "swing_deg": [round(float(r["swing_deg"]), 2) for r in sub],
        "true_mp": [round(float(r["true_mp"]), 3) for r in sub],
        "est_mp": [round(float(r["est_mp"]), 3) for r in sub],
        "est_mp_lo": [round(float(r["est_mp_lo"]), 3) for r in sub],
        "est_mp_hi": [round(float(r["est_mp_hi"]), 3) for r in sub],
    }


def render_showcase_media() -> dict[str, object]:
    """Replay disclosed development seed 1502 (disjoint from test seeds 2000..2019) on seamless #FFFFFF studio cyclorama."""
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    dev_seed = 1502

    # 1. Hero 1280x720 seamless #FFFFFF-background studio PBR clip + poster
    hero_reg = BENCHMARK_REGIMES["midflight_release"]
    _, hero_trace = simulate_episode("midflight_release", "structured_unc", dev_seed, record_trace=True)
    render_single_clip(
        hero_trace,
        hero_reg.goal_xy,
        MEDIA_DIR / "hero_gantry.mp4",
        width=1280,
        height=720,
        ss=2,
        stride=1,
        fps=25,
        crf=16,
        shift_step=hero_reg.shift_step,
        poster_png=MEDIA_DIR / "hero_poster.png",
    )

    # 2. All-4-regimes seamless #FFFFFF 960x540 studio PBR clips
    _, heavy_trace = simulate_episode("heavy_precision", "structured_unc", dev_seed, record_trace=True)
    _, fast_unc = simulate_episode("fast_high_gain", "structured_unc", dev_seed, record_trace=True)
    _, noise_trace = simulate_episode("severe_noise_shift", "structured_unc", dev_seed, record_trace=True)

    for rg_name, tr, fname in [
        ("heavy_precision", heavy_trace, "regime_heavy.mp4"),
        ("fast_high_gain", fast_unc, "regime_highgain.mp4"),
        ("midflight_release", hero_trace, "regime_drop.mp4"),
        ("severe_noise_shift", noise_trace, "regime_noise.mp4"),
    ]:
        rg = BENCHMARK_REGIMES[rg_name]
        render_single_clip(
            tr,
            rg.goal_xy,
            MEDIA_DIR / fname,
            width=960,
            height=540,
            ss=2,
            stride=2,
            fps=25,
            crf=17,
            shift_step=rg.shift_step,
        )

    # 3. Synchronized comparison clips (HUD-free #FFFFFF studio renders)
    _, static_trace = simulate_episode("midflight_release", "static_vmp", dev_seed, record_trace=True)
    _, mf_trace = simulate_episode("midflight_release", "mean_field", dev_seed, record_trace=True)

    arena_a = [
        (hero_trace, "cmp_drop_ours.mp4", (0.08, 0.38, 0.82)),
        (static_trace, "cmp_drop_static.mp4", (0.38, 0.44, 0.52)),
        (mf_trace, "cmp_drop_mf.mp4", (0.78, 0.22, 0.18)),
    ]
    for tr, fname, acc in arena_a:
        render_single_clip(
            tr,
            hero_reg.goal_xy,
            MEDIA_DIR / fname,
            width=840,
            height=472,
            ss=2,
            stride=2,
            fps=25,
            crf=17,
            shift_step=hero_reg.shift_step,
            accent_rgb=acc,
        )
    render_three_way_triptych(
        [(MEDIA_DIR / f, f, (0, 0, 0)) for _, f, _ in arena_a],
        MEDIA_DIR / "comparison_adaptation.mp4",
    )

    # Epistemic Caution vs Certainty-Equivalent on severe_noise_shift & fast_high_gain
    noise_reg = BENCHMARK_REGIMES["severe_noise_shift"]
    _, noise_ce = simulate_episode("severe_noise_shift", "structured_ce", dev_seed, record_trace=True)
    _, noise_raw = simulate_episode("severe_noise_shift", "structured_raw", dev_seed, record_trace=True)

    arena_b = [
        (noise_trace, "cmp_fast_ours.mp4", (0.08, 0.38, 0.82)),
        (noise_ce, "cmp_fast_ce.mp4", (0.85, 0.42, 0.06)),
        (noise_raw, "cmp_fast_raw.mp4", (0.48, 0.24, 0.78)),
    ]
    for tr, fname, acc in arena_b:
        render_single_clip(
            tr,
            noise_reg.goal_xy,
            MEDIA_DIR / fname,
            width=840,
            height=472,
            ss=2,
            stride=2,
            fps=25,
            crf=17,
            shift_step=noise_reg.shift_step,
            accent_rgb=acc,
        )
    render_three_way_triptych(
        [(MEDIA_DIR / f, f, (0, 0, 0)) for _, f, _ in arena_b],
        MEDIA_DIR / "comparison_caution.mp4",
    )

    telemetry = {
        "regimes": {
            "drop": _compact_telemetry(hero_trace, stride=2),
            "highgain": _compact_telemetry(fast_unc, stride=2),
            "heavy": _compact_telemetry(heavy_trace, stride=2),
            "noise": _compact_telemetry(noise_trace, stride=2),
        },
        "adaptation": {
            "duration_s": round(len(hero_trace[::2]) / 25.0, 2),
            "shift_time_s": 3.0,
            "ours": _compact_telemetry(hero_trace, stride=2),
            "static": _compact_telemetry(static_trace, stride=2),
            "mf": _compact_telemetry(mf_trace, stride=2),
        },
        "caution": {
            "duration_s": round(len(noise_trace[::2]) / 25.0, 2),
            "shift_time_s": 3.0,
            "ours": _compact_telemetry(noise_trace, stride=2),
            "ce": _compact_telemetry(noise_ce, stride=2),
            "raw": _compact_telemetry(noise_raw, stride=2),
        },
    }
    (MEDIA_DIR / "telemetry_traces.json").write_text(json.dumps(telemetry, separators=(",", ":")) + "\n")
    from tools.make_figures import configure_matplotlib, make_gantry_hero_figure
    configure_matplotlib()
    make_gantry_hero_figure()

    all_vids = [
        "hero_gantry.mp4",
        "regime_heavy.mp4",
        "regime_highgain.mp4",
        "regime_drop.mp4",
        "regime_noise.mp4",
        "cmp_drop_ours.mp4",
        "cmp_drop_static.mp4",
        "cmp_drop_mf.mp4",
        "cmp_fast_ours.mp4",
        "cmp_fast_ce.mp4",
        "cmp_fast_raw.mp4",
        "comparison_adaptation.mp4",
        "comparison_caution.mp4",
    ]
    provenance = {
        "development_seed": dev_seed,
        "excluded_from_test_statistics": True,
        "test_seed_range": [2000, 2019],
        "mujoco_version": mujoco.__version__,
        "renderer": "C++17 multi-threaded studio PBR raytracer (#FFFFFF cyclorama)",
        "videos": all_vids,
    }
    (MEDIA_DIR / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def _run_shard_cli(shard_id: int, num_shards: int, seeds: int, forecast_seeds: int, out_path: Path) -> None:
    all_ctrl = [
        (r_name, m_name, 2000 + s)
        for r_name in BENCHMARK_REGIMES
        for m_name in METHODS
        for s in range(seeds)
    ]
    my_ctrl = all_ctrl[shard_id::num_shards]
    ep_rows = []
    t0 = time.perf_counter()
    for idx, job in enumerate(my_ctrl, 1):
        ep_rows.append(_control_worker(job))
        if idx % 25 == 0 or idx == len(my_ctrl):
            print(f"  [shard {shard_id}] control {idx}/{len(my_ctrl)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    all_fc = [(r_name, 3000 + s) for r_name in BENCHMARK_REGIMES for s in range(forecast_seeds)]
    my_fc = all_fc[shard_id::num_shards]
    fc_rows = []
    for job in my_fc:
        fc_rows.extend(_forecast_worker(job))
    print(f"  [shard {shard_id}] forecasts done ({len(fc_rows)} rows, total {time.perf_counter()-t0:.1f}s)", flush=True)
    out_path.write_text(json.dumps({"episodes": ep_rows, "forecasts": fc_rows}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--forecast-seeds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--media-only", action="store_true")
    parser.add_argument("--shard-id", type=int, default=-1)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-out", type=Path, default=None)
    args = parser.parse_args()

    if args.shard_id >= 0:
        assert args.shard_out is not None
        _run_shard_cli(args.shard_id, args.num_shards, args.seeds, args.forecast_seeds, args.shard_out)
        return

    t_start = time.perf_counter()
    if args.media_only:
        render_showcase_media()
        return

    total_ctrl = len(BENCHMARK_REGIMES) * len(METHODS) * args.seeds
    print(f"MuJoCo {mujoco.__version__}: launching {args.workers} worker shards for {total_ctrl} episodes + forecasts...", flush=True)
    t_eval = time.perf_counter()
    episodes: list[dict[str, object]] = []
    forecasts: list[dict[str, object]] = []

    env = os.environ.copy()
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        procs = []
        shard_files = []
        for sid in range(args.workers):
            sf = tmp / f"shard_{sid}.json"
            shard_files.append(sf)
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--seeds",
                str(args.seeds),
                "--forecast-seeds",
                str(args.forecast_seeds),
                "--shard-id",
                str(sid),
                "--num-shards",
                str(args.workers),
                "--shard-out",
                str(sf),
            ]
            procs.append(subprocess.Popen(cmd, env=env))
        for p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"Worker shard failed with exit code {rc}")
        for sf in shard_files:
            payload = json.loads(sf.read_text())
            episodes.extend(payload["episodes"])
            forecasts.extend(payload["forecasts"])

    episodes.sort(key=lambda r: (str(r["regime"]), METHODS.index(str(r["method"])), int(r["seed"])))
    forecasts.sort(key=lambda r: (str(r["regime"]), int(r["seed"]), str(r["method"]), int(r["horizon"])))
    ctrl_elapsed = time.perf_counter() - t_eval
    print(f"Completed {len(episodes)} episodes + {len(forecasts)} forecast rows in {ctrl_elapsed:.2f}s", flush=True)

    summary_rows, contrasts = summarize_results(episodes)
    write_csv(RESULTS_DIR / "episodes.csv", episodes)
    write_csv(RESULTS_DIR / "summary.csv", summary_rows)
    write_csv(RESULTS_DIR / "contrasts.csv", contrasts)
    write_csv(RESULTS_DIR / "forecasts.csv", forecasts)

    print("\n=== AGGREGATE CLOSED-LOOP RESULTS (ALL 4 REGIMES, MUJOCO " + mujoco.__version__ + ") ===")
    for row in summary_rows:
        if row["regime"] == "ALL":
            print(
                f"  {str(row['method']):15s} | success {row['successes']:2d}/{row['episodes']} ({row['success_rate_pct']:5.1f}%) | "
                f"mean_err {row['mean_tail_error_cm']:6.2f} cm | safety_viol {row['safety_violations']:2d} | param_err {row['mean_param_error']:.3f}"
            )

    print("\nRendering seamless #FFFFFF studio PBR 3D videos and paper keyframe strip...")
    media_meta = render_showcase_media()

    metadata = {
        "mujoco_version": mujoco.__version__,
        "episodes_per_method": args.seeds * len(BENCHMARK_REGIMES),
        "total_control_episodes": len(episodes),
        "regimes": list(BENCHMARK_REGIMES.keys()),
        "methods": list(METHODS),
        "control_and_forecast_elapsed_seconds": round(ctrl_elapsed, 2),
        "total_elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "media": media_meta,
    }
    (RESULTS_DIR / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"All gantry artifacts written to {RESULTS_DIR.relative_to(ROOT)}/ in {metadata['total_elapsed_seconds']}s.")


if __name__ == "__main__":
    main()
