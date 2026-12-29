"""Run the corrected benchmark or explicitly render development media."""
from __future__ import annotations

import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.gantry.controller import UncertaintyAwareMPC
from experiments.gantry.physics import (
    BENCHMARK_REGIMES,
    DT,
    SAFETY_SWING_DEG,
    GantryEnvironment,
)
from experiments.gantry.render3d import (
    render_single_clip,
    render_three_way_triptych,
)


RESULTS_DIR = ROOT / "benchmark/results"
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
    "mean_field_lr",
    "joint_ekf",
)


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
    from benchmark.solver import make
    estimator = make(method, obs0, regime)
    use_unc = method not in ("oracle", "structured_ce")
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



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--media", action="store_true")
    args = parser.parse_args()
    if args.media:
        from tools.make_figures import configure_matplotlib, make_gantry_hero_figure
        render_showcase_media()
        configure_matplotlib()
        make_gantry_hero_figure()
    else:
        os.environ["WORKERS"] = str(args.workers)
        os.environ["PYTHON"] = sys.executable
        for module in ("benchmark.run", "benchmark.independent"):
            subprocess.run([sys.executable, "-m", module], cwd=ROOT, check=True)
        subprocess.run(["sh", "benchmark/checks.sh"], cwd=ROOT, check=True)
