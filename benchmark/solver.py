"""Online VMP on an affine model chosen before the observation update."""

import numpy as np

from ctransition import GaussianMoments
from experiments.gantry.estimators import EstimatorState, HierarchicalVMPEstimator, JointEKFEstimator
from experiments.gantry.physics import PARAMETER_RW_COV, PROCESS_COVARIANCE, local_affine_map

L = np.tril_indices(3)
E = np.eye(9)


def sym(x):
    return 0.5 * (x + x.swapaxes(-1, -2))


def pack(m, V):
    return np.concatenate([m, V[..., L[0], L[1]]], axis=-1)


def unpack(z):
    V = np.empty(z.shape[:-1] + (3, 3))
    V[..., L[0], L[1]] = V[..., L[1], L[0]] = z[..., 3:]
    return z[..., :3], V


class Local:
    """Exact endpoint elimination for diagonal observation/process noise.

    Collapse the known action and intercept into one constant column. z contains
    three parameter means and six distinct conditional covariance entries.
    """

    def __init__(self, x, obs, noise, prior, u, structured):
        self.x = x
        self.prior = prior
        self.structured = structured
        self.P = np.linalg.inv(x.covariance)
        self.R = np.linalg.inv(prior.covariance)
        self.obs = obs
        self.noise = noise
        a = local_affine_map(x.mean, u, prior.mean)
        T = np.zeros((11, 9))
        T[:8, :8] = np.eye(8)
        T[8:, 8] = np.r_[u, 1.0]
        self.C = a.offset @ T
        self.F = np.einsum("ijk,jl->ilk", a.jacobians, T)
        q = PROCESS_COVARIANCE.diagonal()
        self.w = 1 / q
        self.d = 1 / (noise + q)
        self.b = noise * self.d
        self.B = np.diag(noise * q * self.d)
        self.WF = self.w[:, None, None] * self.F
        self.H = np.einsum("ijk,ilp->jlpk", self.WF, self.F).reshape(81, 9)

    def sweep(self, z, tilt=None, obs=None):
        if obs is None:
            obs = self.obs
        z = np.atleast_2d(z)
        m, V = unpack(z)
        K = self.C + (m @ self.F.reshape(-1, 3).T).reshape(-1, 8, 9)
        A = K[:, :, :8]
        At = A.transpose(0, 2, 1)
        U = (V.reshape(-1, 9) @ self.H.T).reshape(-1, 9, 9)
        base = self.P + U[:, :8, :8]
        H = base + (At * self.d) @ A
        rhs = self.P @ self.x.mean - U[:, :8, 8] + np.einsum("bji,bi->bj", At * self.d, obs - K[:, :, 8])
        X = sym(np.linalg.inv(H))
        mx = np.einsum("bij,bj->bi", X, rhs)
        x = np.column_stack((mx, np.ones(len(z))))
        my = obs + self.b * (np.einsum("bij,bj->bi", K, x) - obs)
        if self.structured:
            D = self.b[:, None] * A
            YX = D @ X
            Y = self.B + YX @ D.transpose(0, 2, 1)
        else:
            X = sym(np.linalg.inv(base + (At * self.w) @ A))
            YX = np.zeros_like(X)
            Y = np.broadcast_to(self.B, X.shape)
        S = x[:, :, None] * x[:, None, :]
        S[:, :8, :8] += X
        # Build the affine conditional residual cross moment.
        cross = my[:, :, None] * x[:, None, :]
        cross[:, :, :8] += YX
        res = cross - self.C @ S
        eta = self.R @ self.prior.mean + res.reshape(-1, 72) @ self.WF.reshape(-1, 3)
        if tilt is not None:
            eta += tilt
        precision = self.R + (S.reshape(-1, 81) @ self.H).reshape(-1, 3, 3)
        v = sym(np.linalg.inv(precision))
        raw = np.einsum("bij,bj->bi", v, eta)
        return pack(raw.clip(-2, 2), v), my, sym(Y), raw

    def jac(self, z):
        eps = 1e-5 * (1 + abs(z))
        pts = np.vstack([z + eps * E, z - eps * E])
        f, y, _, _ = self.sweep(pts)
        return ((f[:9] - f[9:]) / (2 * eps[:, None])).T, ((y[:9] - y[9:]) / (2 * eps[:, None])).T

    def solve(self, lr, tilt=None, start=None, attempt=0):
        z = pack(self.prior.mean, self.prior.covariance) if start is None else start.copy()
        # Safeguarded Newton solves the undamped fixed-point equations.
        for iteration in range(1, 4001 if attempt == 0 else 151):
            f, y, Y, raw = self.sweep(z, tilt)
            delta = f[0] - z
            error = float(np.linalg.norm(delta) / max(1.0, np.linalg.norm(z)))
            if error < 1e-9:
                break
            if 41 <= iteration <= 70 or (iteration > 100 and iteration % 25 > 3):
                z += 0.65 * delta
                continue
            if iteration == 1:
                z = f[0]
                continue
            J, _ = self.jac(z)
            try:
                step = np.linalg.solve(E - J, delta)
            except np.linalg.LinAlgError:
                step = delta
            candidates = z + np.array([1.0, 0.5, 0.25, 0.125])[:, None] * step
            candidates[:, :3] = np.clip(candidates[:, :3], -2, 2)
            candidates = candidates[np.linalg.eigvalsh(unpack(candidates)[1])[:, 0] > 0]
            if len(candidates):
                err = np.linalg.norm(self.sweep(candidates, tilt)[0] - candidates, axis=1)
                j = err.argmin()
                if err[j] < 0.99 * np.linalg.norm(delta):
                    z = candidates[j]
                    continue
            z += 0.65 * delta
        f, y, Y, raw = self.sweep(z, tilt)
        error = float(np.linalg.norm(f[0] - z) / max(1.0, np.linalg.norm(z)))
        m, V = unpack(z)
        status = "conditional"
        diag = dict(restarts=attempt, iterations=iteration, residual=error, active=bool(np.any(abs(raw[0]) >= 2)))
        cross = None
        if not np.isfinite(z).all() or not np.isfinite(error):
            raise FloatingPointError("nonfinite VMP solution")
        if error >= 1e-9:
            # Deterministic alternative initial guesses for the same equations.
            # Select solely by residual, never by control or prediction outcomes.
            if attempt < 12:
                starts = np.vstack(
                    [
                        np.zeros(3),
                        self.prior.mean,
                        self.prior.mean * 0.5,
                        -self.prior.mean,
                        1.95 * (2 * ((np.arange(8)[:, None] >> np.arange(3)) & 1) - 1),
                    ]
                )
                guess = pack(starts[attempt], np.diag(np.diag(self.prior.covariance)) * 0.1)
                return self.solve(lr, tilt, guess, attempt + 1)
            raise RuntimeError(f"Unconverged projected VMP residual {error:.3g}")
        if diag["active"]:
            if lr:
                status = "bound"
        else:
            J, G = self.jac(z)
            rho = float(max(abs(np.linalg.eigvals(J))))
            diag["rho"] = rho
            if rho >= 1:
                status = "unstable"
            elif lr:
                # A canonical perturbation of y shifts its noisy observation by noise*h.
                # Holding z fixed, differentiate both the moment sweep and the endpoint.
                dy = 1e-5 / np.sqrt(self.noise)
                dh = np.vstack((np.diag(dy), -np.diag(dy)))
                fm, ym, _, _ = self.sweep(np.tile(z, (16, 1)), tilt, self.obs + self.noise * dh)
                H = ((fm[:8] - fm[8:]) / (2 * dy[:, None])).T
                Q = ((ym[:8] - ym[8:]) / (2 * dy[:, None])).T
                rhs = np.column_stack([np.vstack([V, np.zeros((6, 3))]), H])
                dz = np.linalg.solve(E - J, rhs)
                # Joint derivative of [m_theta, m_y] w.r.t. both natural vectors.
                R = np.vstack([dz[:3], G @ dz + np.column_stack([np.zeros((8, 3)), Q])])
                skew = float(np.linalg.norm(R - R.T) / max(np.linalg.norm(R), 1e-30))
                diag["skew"] = skew
                if not np.isfinite(R).all():
                    status = "nonfinite"
                elif skew > 1e-4:
                    status = "skew"
                elif np.linalg.eigvalsh(sym(R))[0] <= 0:
                    status = "indefinite"
                else:
                    R = sym(R)
                    cross = R[3:, :3]
                    V = R[:3, :3]
                    Y = R[None, 3:, 3:]
                    status = "accepted"
        diag["status"] = status
        state = EstimatorState(GaussianMoments(y[0], Y[0]), GaussianMoments(m, V))
        return state, cross, diag, z


class Filter(HierarchicalVMPEstimator):
    def __init__(self, method, obs, regime):
        super().__init__(obs, regime.obs_sd, mode="structured_raw")
        self.method = method
        self.diagnostics = []
        self.cross = None

    def update(self, action, obs):
        rw = 1e-10 * np.eye(3) if self.method == "static_vmp" else PARAMETER_RW_COV
        prior = GaussianMoments(self.param_belief.mean, self.param_belief.covariance + rw)
        step = Local(
            self.state_belief, obs, self.obs_sd**2, prior, action, not self.method.startswith("mean_field")
        )
        lr = self.method not in ("structured_raw", "mean_field")
        cur, self.cross, diag, _ = step.solve(lr)
        self.diagnostics.append(diag)
        self.state_belief = cur.state_belief
        self.param_belief = cur.param_belief
        return cur


def make(method, obs, regime):
    if method == "joint_ekf":
        est = JointEKFEstimator(obs, regime.obs_sd)
    elif method == "oracle":
        est = HierarchicalVMPEstimator(obs, regime.obs_sd, mode="oracle")
    elif method in {
        "structured_unc",
        "structured_ce",
        "static_vmp",
        "structured_raw",
        "mean_field",
        "mean_field_lr",
    }:
        return Filter(method, obs, regime)
    else:
        raise ValueError(f"Unknown method: {method}")
    est.diagnostics = []
    est.cross = None
    return est
