"""Independent plant implementation and replay. Compares every scientific output."""

import concurrent.futures
import csv
import json
import math
import os

import mujoco
import numpy as np

from experiments.gantry.physics import MAX_COMMAND, SUBSTEPS, build_gantry_xml

from zipfile import ZipFile
from .run import BENCHMARK_REGIMES, METHODS, OUT, control, forecast


class Plant:
    def __init__(self, regime, seed):
        self.regime = regime
        self.rng = np.random.default_rng(seed)
        self.index = 0
        self.build(regime.payload_mass, regime.actuator_gain)
        self.data.qpos[:2] = self.rng.normal(scale=0.008, size=2)
        self.data.qpos[2:] = self.rng.normal(scale=0.015, size=2)
        self.data.qvel[:] = self.rng.normal(scale=0.015, size=4)
        mujoco.mj_forward(self.model, self.data)

    def build(self, m, k):
        self.model = mujoco.MjModel.from_xml_string(build_gantry_xml(m, self.regime.cable_length, k))
        self.data = mujoco.MjData(self.model)
        self.body = self.model.body("payload").id

    def true_state(self):
        return np.r_[self.data.qpos, self.data.qvel]

    def observe(self):
        return self.true_state() + self.rng.normal(scale=self.regime.obs_sd)

    def payload_xyz(self):
        return self.data.xpos[self.body].copy()

    def payload_xy_speed(self):
        J = np.empty((3, 4))
        mujoco.mj_jacBodyCom(self.model, self.data, J, None, self.body)
        return np.linalg.norm((J @ self.data.qvel)[:2])

    def swing_degrees(self):
        return math.degrees(
            math.acos(max(-1.0, min(1.0, math.cos(self.data.qpos[2]) * math.cos(self.data.qpos[3]))))
        )

    def step(self, u, *, on_substep=None):
        if self.index == self.regime.shift_step:
            old = self.data
            self.build(self.regime.post_payload_mass, self.regime.post_actuator_gain or self.regime.actuator_gain)
            self.data.time = old.time
            self.data.qpos[:] = old.qpos
            self.data.qvel[:] = old.qvel
            mujoco.mj_forward(self.model, self.data)
        self.data.ctrl[:] = np.clip(u, -MAX_COMMAND, MAX_COMMAND)
        for _ in range(SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
            if on_substep is not None:
                on_substep(self.data)
        mujoco.mj_forward(self.model, self.data)
        self.index += 1
        return self.observe()


def check(args):
    name, method, seed = args
    path = OUT / f"{name}-{method}-{seed}.json"
    if OUT.exists():
        ref = json.loads(path.read_text())
    else:
        with ZipFile(OUT.with_suffix(".zip")) as archive:
            ref = json.loads(archive.read(path.name))
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        new = forecast.job((name, seed), Plant) if method == "forecast" else control(name, method, seed, Plant)
    assert len(new["rows"]) == len(ref["rows"])
    if method == "forecast":
        assert ref["rows"] == new["rows"], args
        return [name, method, seed, 0, 0, 0, 0]
    t = np.array(ref["trace"])
    u = np.array(new["trace"])
    assert len(t) == len(u) == 225, args
    assert new["rows"][0]["success"] == ref["rows"][0]["success"]
    err = np.max(abs(t[:, [0, 1, 2, 3, 6, 7, 8]] - u[:, [0, 1, 2, 3, 6, 7, 8]]), axis=0)
    assert max(err) < 1e-7, (args, err)
    return [name, method, seed, *err[:3], max(err[3:])]


if __name__ == "__main__":
    tasks = [
        (r, m, s)
        for m in ["forecast"] + METHODS
        for s in (range(3000, 3010) if m == "forecast" else range(2000, 2020))
        for r in BENCHMARK_REGIMES
    ]
    with (
        concurrent.futures.ProcessPoolExecutor(int(os.environ.get("WORKERS", "6"))) as pool,
        open(OUT.parent / "independent.csv", "w") as f,
    ):
        w = csv.writer(f)
        w.writerow(
            [
                "regime",
                "method",
                "seed",
                "max_tip_diff_cm",
                "max_speed_diff_cms",
                "max_tilt_diff_deg",
                "other_max_diff",
            ]
        )
        for i, row in enumerate(pool.map(check, tasks), 1):
            w.writerow(row)
            if i % 40 == 0:
                f.flush()
                print(i, flush=True)
