"""Matched online Bayesian estimators for the 3D MuJoCo slung-payload gantry benchmark.

All estimators operate strictly online from noisy sensors (zero offline trajectory
pre-training and zero learned policy priors) and share:
  - the physical parameterization theta = [log(m_p), log(L), log(kappa_u)] in R^3,
  - the broad initial prior N(PRIOR_THETA_MEAN, PRIOR_THETA_COV),
  - the declared observation noise Sigma_obs and process covariance,
  - and feed the identical UncertaintyAwareMPC backward message-passing controller.

Estimators:
  1. HierarchicalVMPEstimator ("structured_lr", "structured_raw", "static", "mean_field", "oracle"):
     Two-level composed `ctransition` nodes (upper parameter-evolution node wired into
     the lower plant's parameter port), testing structured vs. endpoint mean-field
     factorization, linear-response vs. raw V_c covariance propagation, and recursive
     composition vs. static parameters.
  2. JointEKFEstimator:
     Conventional monolithic 11-dimensional extended Kalman filter over [s_t; theta_t].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from ctransition import (
    AffineMap,
    GaussianInformation,
    GaussianMoments,
    hierarchical_online_step,
    structured_pair_belief,
    symmetrize,
)
from experiments.gantry.physics import (
    PARAMETER_RW_COV,
    PRIOR_THETA_COV,
    PRIOR_THETA_MEAN,
    PROCESS_COVARIANCE,
    PROCESS_PRECISION,
    batch_nonlinear_dynamics,
    local_affine_map,
)


@dataclass(frozen=True)
class EstimatorState:
    """Unified state and parameter marginal beliefs at step t."""

    state_belief: GaussianMoments
    param_belief: GaussianMoments


class HierarchicalVMPEstimator:
    """Online composed two-level `ctransition` estimator."""

    def __init__(
        self,
        initial_obs: np.ndarray,
        obs_sd: np.ndarray,
        *,
        mode: Literal["structured_lr", "structured_raw", "mean_field", "static", "oracle"] = "structured_lr",
    ) -> None:
        self.mode = mode
        self.obs_sd = np.asarray(obs_sd, dtype=np.float64)
        self.obs_prec = 1.0 / (self.obs_sd**2)

        self.state_belief = GaussianMoments(
            mean=np.asarray(initial_obs, dtype=np.float64).copy(),
            covariance=np.diag(self.obs_sd**2),
        )
        self.param_belief = GaussianMoments(PRIOR_THETA_MEAN.copy(), PRIOR_THETA_COV.copy())

        self.upper_map = AffineMap.reshape(3, 3)
        self.upper_drift = GaussianMoments(
            mean=np.reshape(np.eye(3, dtype=np.float64), (-1,), order="F"),
            covariance=np.zeros((9, 9), dtype=np.float64),
        )
        if mode in ("static", "oracle"):
            self.upper_precision = np.diag(np.full(3, 1e10, dtype=np.float64))
        else:
            self.upper_precision = np.diag(1.0 / np.diag(PARAMETER_RW_COV))

    def current(self, oracle_theta: np.ndarray | None = None) -> EstimatorState:
        if self.mode == "oracle":
            assert oracle_theta is not None
            return EstimatorState(
                state_belief=self.state_belief,
                param_belief=GaussianMoments(oracle_theta.copy(), np.zeros((3, 3), dtype=np.float64)),
            )
        return EstimatorState(state_belief=self.state_belief, param_belief=self.param_belief)

    def update(self, action: np.ndarray, obs: np.ndarray, *, oracle_theta: np.ndarray | None = None) -> EstimatorState:
        u = np.asarray(action, dtype=np.float64)
        o = np.asarray(obs, dtype=np.float64)
        obs_info = GaussianInformation(o * self.obs_prec, np.diag(self.obs_prec))
        anchor = self.state_belief.mean.copy()

        if self.mode == "oracle":
            assert oracle_theta is not None
            true_bel = GaussianMoments(oracle_theta.copy(), np.zeros((3, 3), dtype=np.float64))
            pair = structured_pair_belief(
                self.state_belief.to_information(),
                obs_info,
                true_bel,
                PROCESS_PRECISION,
                local_affine_map(anchor, u, oracle_theta),
                observed_tail=np.r_[u, 1.0],
            )
            self.state_belief = pair.marginal_y
            return EstimatorState(self.state_belief, true_bel)

        use_lr = self.mode in ("structured_lr", "static")
        res = hierarchical_online_step(
            prev_param_belief=self.param_belief,
            upper_drift_belief=self.upper_drift,
            upper_precision=self.upper_precision,
            upper_map=self.upper_map,
            incoming_x=self.state_belief.to_information(),
            incoming_y=obs_info,
            lower_precision=PROCESS_PRECISION,
            lower_map_fn=lambda th: local_affine_map(anchor, u, th),
            observed_tail=np.r_[u, 1.0],
            structured=(self.mode != "mean_field"),
            sweeps=5,
            damping=0.65,
            clip_bounds=(-2.0, 2.0),
            linear_response=use_lr,
        )
        self.state_belief = res.state_pair.marginal_y
        self.param_belief = res.parameter_belief
        return EstimatorState(self.state_belief, self.param_belief)


class JointEKFEstimator:
    """Conventional 11D Joint State-Parameter Extended Kalman Filter over [s_t; theta_t]."""

    def __init__(self, initial_obs: np.ndarray, obs_sd: np.ndarray) -> None:
        self.obs_sd = np.asarray(obs_sd, dtype=np.float64)
        self.obs_cov = np.diag(self.obs_sd**2)
        self.mean = np.concatenate([np.asarray(initial_obs, dtype=np.float64), PRIOR_THETA_MEAN.copy()])
        self.cov = np.zeros((11, 11), dtype=np.float64)
        self.cov[:8, :8] = self.obs_cov.copy()
        self.cov[8:, 8:] = PRIOR_THETA_COV.copy()
        self.q_joint = np.zeros((11, 11), dtype=np.float64)
        self.q_joint[:8, :8] = PROCESS_COVARIANCE
        self.q_joint[8:, 8:] = PARAMETER_RW_COV

    def current(self) -> EstimatorState:
        return EstimatorState(
            state_belief=GaussianMoments(self.mean[:8].copy(), symmetrize(self.cov[:8, :8])),
            param_belief=GaussianMoments(self.mean[8:].copy(), symmetrize(self.cov[8:, 8:])),
        )

    def update(self, action: np.ndarray, obs: np.ndarray) -> EstimatorState:
        u = np.asarray(action, dtype=np.float64)
        s_hat = self.mean[:8]
        th_hat = self.mean[8:]

        fd = 1e-5 * (1.0 + np.abs(th_hat))
        eye3 = np.diag(fd)
        th_pts = np.vstack([th_hat[None, :], th_hat + eye3, th_hat - eye3])
        f_pts, a_pts, _ = batch_nonlinear_dynamics(s_hat[None, :], u[None, :], th_pts)
        f0 = f_pts[0]
        a_s = a_pts[0]
        g_th = ((f_pts[1:4] - f_pts[4:7]) / (2.0 * fd[:, None])).T

        f_joint = np.eye(11, dtype=np.float64)
        f_joint[:8, :8] = a_s
        f_joint[:8, 8:] = g_th

        pred_mean = np.concatenate([f0, th_hat])
        pred_cov = symmetrize(f_joint @ self.cov @ f_joint.T + self.q_joint)

        s_innov = pred_cov[:8, :8] + self.obs_cov
        gain = np.linalg.solve(symmetrize(s_innov), pred_cov[:8, :]).T
        innov = np.asarray(obs, dtype=np.float64) - pred_mean[:8]
        self.mean = pred_mean + gain @ innov
        self.mean[8:] = np.clip(self.mean[8:], -2.0, 2.0)

        imkh = np.eye(11, dtype=np.float64)
        imkh[:, :8] -= gain
        self.cov = symmetrize(imkh @ pred_cov @ imkh.T + gain @ self.obs_cov @ gain.T)
        eig_min = float(np.linalg.eigvalsh(self.cov).min())
        if eig_min < 1e-9:
            self.cov = symmetrize(self.cov + (1e-8 - eig_min) * np.eye(11, dtype=np.float64))
        if not np.isfinite(self.mean).all():
            self.mean = np.nan_to_num(self.mean, nan=0.0, posinf=2.0, neginf=-2.0)
        return self.current()
