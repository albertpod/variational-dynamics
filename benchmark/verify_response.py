"""Reconstruct tilted solutions through the generic sum-product primitives."""

import numpy as np

import ctransition as c
from experiments.gantry.physics import NOMINAL_OBS_SD, PROCESS_PRECISION, local_affine_map, single_step_predict

from .solver import Local, pack, unpack

rng = np.random.default_rng(726)
for structured in (True, False):
    errors = []
    for case in range(6):
        x = c.GaussianMoments(rng.normal(0, 0.05, 8), np.diag(NOMINAL_OBS_SD**2))
        prior = c.GaussianMoments(rng.normal(0, 0.25, 3), 0.002 * np.eye(3))
        a = rng.normal(size=2)
        noise = NOMINAL_OBS_SD**2
        obs = single_step_predict(x.mean, a, prior.mean) + rng.normal(size=8) * NOMINAL_OBS_SD
        M = Local(x, obs, noise, prior, a, structured)
        s, cross, d, z = M.solve(True)
        assert d["status"] == "accepted", d
        mat = np.block([[s.param_belief.covariance, cross.T], [cross, s.state_belief.covariance]])
        K = local_affine_map(x.mean, a, prior.mean)
        fn = c.structured_pair_belief if structured else c.mean_field_pair_belief

        def direct(h):
            b = z.copy()
            inc = c.GaussianInformation(obs / noise + h[3:], np.diag(1 / noise))
            pp = prior.to_information()
            for _ in range(500):
                pair = fn(
                    x.to_information(),
                    inc,
                    c.GaussianMoments(*unpack(b)),
                    PROCESS_PRECISION,
                    K,
                    observed_tail=np.r_[a, 1],
                )
                info = pp + c.parameter_message(pair, PROCESS_PRECISION, K)
                g = c.GaussianInformation(info.natural + h[:3], info.precision).to_moments()
                new = pack(g.mean, g.covariance)
                if np.linalg.norm(new - b) < 2e-13:
                    return np.r_[g.mean, pair.mean_y]
                b = new
            raise RuntimeError("independent solver did not settle")

        for scale in (1e-4, 3e-5):
            delta = scale / np.sqrt(mat.diagonal())
            R = np.column_stack([(direct(v) - direct(-v)) / (2 * h) for v, h in zip(np.diag(delta), delta)])
            errors.append(np.linalg.norm(R - mat) / np.linalg.norm(R))
    print(
        "structured", structured, "cases 6 x 2 steps x 11 directions, worst relative Frobenius error", max(errors)
    )
    assert max(errors) < 2e-5
