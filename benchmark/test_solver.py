"""Direct generic block-Gaussian checks and independent canonical perturbations."""

import numpy as np

import ctransition as c
from experiments.gantry.physics import NOMINAL_OBS_SD, PROCESS_PRECISION, local_affine_map, single_step_predict

from .solver import Local, pack, unpack

rng = np.random.default_rng(4310)


def g(d, s):
    A = rng.normal(size=(d, d))
    return c.GaussianMoments(rng.normal(scale=0.1, size=d), s * (A @ A.T / d + np.eye(d)))


errs = []
tilts = []
state_tilts = []
for structured in (True, False):
    for i in range(50):
        x = g(8, 0.0003)
        prior = g(3, 0.003)
        u = rng.normal(size=2)
        noise = NOMINAL_OBS_SD**2
        obs = single_step_predict(x.mean, u, prior.mean) + NOMINAL_OBS_SD * rng.normal(size=8)
        M = Local(x, obs, noise, prior, u, structured)
        K = local_affine_map(x.mean, u, prior.mean)
        inc = c.GaussianMoments(obs, np.diag(noise)).to_information()

        def direct(z, tilt=np.zeros(3)):
            param = c.GaussianMoments(*unpack(z))
            fn = c.structured_pair_belief if structured else c.mean_field_pair_belief
            pair = fn(x.to_information(), inc, param, PROCESS_PRECISION, K, observed_tail=np.r_[u, 1.0])
            p = prior.to_information() + c.parameter_message(pair, PROCESS_PRECISION, K)
            a = c.GaussianInformation(p.natural + tilt, p.precision).to_moments()
            return pack(a.mean.clip(-2, 2), a.covariance), pair.mean_y, pair.cov_yy

        z = pack(prior.mean + 0.03, prior.covariance)
        for a, b in zip(M.sweep(z), direct(z)):
            errs.append(float(np.max(abs(a[0] - b))))
        state, cross, d, z = M.solve(True)
        if d["status"] == "accepted" and len(tilts) < 10 and structured:

            def response(h):
                zz = z.copy()
                for _ in range(500):
                    nxt, y, _ = direct(zz, h)
                    if np.linalg.norm(nxt - zz) < 1e-12:
                        return np.r_[nxt[:3], y]
                    zz = nxt
                raise AssertionError("tilt iteration failed")

            R = np.column_stack([(response(v) - response(-v)) / 2e-4 for v in np.eye(3) * 1e-4])
            tilts.append(np.linalg.norm(R[:3] - state.param_belief.covariance) / np.linalg.norm(R[:3]))
            state_tilts.append(np.linalg.norm(R[3:] - cross) / np.linalg.norm(R[3:]))
print(
    "100 direct endpoint/posterior cases max abs",
    max(errs),
    "tilts",
    len(tilts),
    "max relative covariance",
    max(tilts),
    "cross",
    max(state_tilts),
)
assert max(errs) < 1e-8 and len(tilts) == 10 and max(tilts) < 1e-4 and max(state_tilts) < 1e-4
