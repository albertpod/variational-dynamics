"""Execute the complete revised experiment in isolated workers."""

import os

for name in ["VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[name] = "1"
import concurrent.futures
import json
import math
import time

import numpy as np

from experiments.gantry.controller import UncertaintyAwareMPC
from experiments.gantry.physics import BENCHMARK_REGIMES, SAFETY_SWING_DEG, GantryEnvironment

from . import forecast
from .records import OUT
from .solver import make

METHODS = [
    "structured_unc",
    "structured_raw",
    "mean_field",
    "mean_field_lr",
    "static_vmp",
    "structured_ce",
    "joint_ekf",
    "oracle",
]


def control(name, method, seed, plant=GantryEnvironment):
    reg = BENCHMARK_REGIMES[name]
    env = plant(reg, seed)
    est = make(method, env.observe(), reg)
    mpc = UncertaintyAwareMPC(reg.goal_xy, horizon=30, relinearizations=2)
    goal = np.array(reg.goal_xy)
    trace = []
    peaks = []
    failure = None

    def observe(d):
        peaks.append(math.degrees(math.acos(max(-1.0, min(1.0, math.cos(d.qpos[2]) * math.cos(d.qpos[3]))))))

    try:
        for t in range(225):
            theta = reg.true_theta(t)
            kw = {"oracle_theta": theta} if method == "oracle" else {}
            cur = est.current(**kw)
            a = time.perf_counter()
            u = mpc.action(
                cur.state_belief.mean,
                cur.param_belief,
                include_parameter_uncertainty=method not in ("structured_ce", "oracle"),
            )
            b = time.perf_counter()
            if not np.isfinite(u).all():
                raise ValueError("nonfinite action")
            obs = env.step(u, on_substep=observe)
            c = time.perf_counter()
            cur = est.update(u, obs, **kw)
            d = time.perf_counter()
            values = [
                100 * np.linalg.norm(env.payload_xyz()[:2] - goal),
                100 * env.payload_xy_speed(),
                env.swing_degrees(),
                np.linalg.norm(cur.param_belief.mean - theta),
            ]
            if not np.isfinite(values).all():
                raise ValueError("nonfinite measurement")
            trace.append([*values, 1000 * (b - a), 1000 * (d - c), *u, max(peaks[-10:])])
    except (ValueError, ArithmeticError, np.linalg.LinAlgError, RuntimeError) as exc:
        failure = f"{type(exc).__name__} at {t}: {exc}"
    row = dict(regime=name, method=method, seed=seed, ticks=len(trace), failure=failure, success=0)
    if failure is None:
        ar = np.array(trace)
        pos, spd = ar[-15:, :2].mean(0)
        peak = ar[:, 2].max()
        assert np.max(abs(ar[:, 2] - np.array(peaks)[9::10])) < 1e-5
        row.update(
            success=int(pos < 2 and spd < 4 and peak <= SAFETY_SWING_DEG),
            tail_error_cm=pos,
            tail_speed_cms=spd,
            max_swing_deg=peak,
            safety_violated=int(peak > 40),
            integrated_error_cm=ar[:, 0].mean(),
            final_log_param_error=ar[-1, 3],
            substep_peak=max(peaks),
            end_cm=ar[-1, 0],
            end_speed=ar[-1, 1],
            sustained=int(max(ar[-15:, 0]) < 2 and max(ar[-15:, 1]) < 4 and max(peaks) <= 40),
        )
    return dict(rows=[row], trace=trace, diagnostics=est.diagnostics)


def worker(args):
    name, method, seed = args
    file = OUT / f"{name}-{method}-{seed}.json"
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        res = forecast.job((name, seed)) if method == "forecast" else control(name, method, seed)
    file.write_text(json.dumps(res, allow_nan=False))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [
        (r, m, s)
        for m in ["forecast"] + METHODS
        for s in (range(3000, 3010) if m == "forecast" else range(2000, 2020))
        for r in BENCHMARK_REGIMES
    ]
    with concurrent.futures.ProcessPoolExecutor(int(os.environ.get("WORKERS", "6"))) as pool:
        for i, _ in enumerate(pool.map(worker, tasks), 1):
            if i % 40 == 0:
                print(i, len(tasks), flush=True)
