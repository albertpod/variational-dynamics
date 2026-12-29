"""Finite-horizon control as inference with explicit action wires and parameter uncertainty.

For a controlled local transition z_t = [s_t^T, u_t^T]^T in R^{d_s + d_u} -> s_{t+1} in R^{d_s},

    s_{t+1} | s_t, u_t, theta ~ N(K(theta) [s_t; u_t; 1], Sigma_t),

taking the variational expectation E_{q(theta)}[-log p(s_{t+1} | s_t, u_t, theta)]
yields the mean-parameter transition N(s_{t+1} | A_t s_t + B_t u_t + c_t, Sigma_t)
together with an analytical input-uncertainty quadratic factor on z_t = [s_t; u_t]:

    0.5 * z_t^T U_{zz,t} z_t - h_{z,t}^T z_t,

where U_{zz,t} = sum_{i,j} W_{ij} F_{z,i} V_theta F_{z,j}^T >= 0.
When dynamics or actuator parameters affecting u_t are uncertain (V_theta > 0),
U_{uu,t} > 0 and U_{su,t} automatically regularize aggressive actions (epistemic
caution) and vanish smoothly as online learning collapses V_theta -> 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ctransition.types import AffineMap, _checked_psd, check_psd, inverse_spd, solve_spd, symmetrize


@dataclass(frozen=True)
class ControlledTransitionStep:
    """One step of a locally affine controlled Gaussian transition with optional parameter uncertainty."""

    state_matrix: np.ndarray       # A_t in R^{d_s x d_s}
    action_matrix: np.ndarray      # B_t in R^{d_s x d_u}
    offset: np.ndarray             # c_t in R^{d_s}
    process_covariance: np.ndarray # Sigma_t in R^{d_s x d_s}
    input_precision: np.ndarray    # U_{zz,t} in R^{(d_s+d_u) x (d_s+d_u)} from V_theta
    input_natural: np.ndarray      # h_{z,t} in R^{d_s+d_u} from V_theta and intercept
    jacobians_z: np.ndarray | None = None      # F_z in R^{d_s x (d_s+d_u) x d_theta} for value-convolved caution
    jacobians_c: np.ndarray | None = None      # F_c in R^{d_s x d_theta}
    param_covariance: np.ndarray | None = None # V_theta in R^{d_theta x d_theta}


@dataclass(frozen=True)
class ConditionalActionPolicy:
    """Gaussian conditional action law q(u_t | s_t) = N(feedforward + feedback @ s_t, covariance)."""

    feedback: np.ndarray
    feedforward: np.ndarray
    covariance: np.ndarray

    def mean_action(self, state: np.ndarray) -> np.ndarray:
        return self.feedforward + self.feedback @ np.asarray(state, dtype=np.float64)


def _contract_control_uncertainty(
    weight_precision: np.ndarray,
    f_z: np.ndarray,
    f_c: np.ndarray | None,
    v_theta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute U_{zz}(Omega, V_theta) and h_z(Omega, V_theta) via fast BLAS contraction."""
    state_dim, dz, dth = f_z.shape
    wf_3 = (weight_precision @ f_z.reshape(state_dim, dz * dth)).reshape(state_dim, dz, dth)
    fv = (f_z.reshape(state_dim * dz, dth) @ v_theta).reshape(state_dim, dz, dth)
    u_zz = symmetrize(
        np.transpose(wf_3, (1, 0, 2)).reshape(dz, state_dim * dth)
        @ np.transpose(fv, (1, 0, 2)).reshape(dz, state_dim * dth).T
    )
    if f_c is not None:
        w_fc_v = (weight_precision @ f_c) @ v_theta
        h_z = -np.sum(f_z * w_fc_v[:, None, :], axis=(0, 2))
    else:
        h_z = np.zeros(dz, dtype=np.float64)
    return u_zz, h_z


def expected_controlled_transition(
    affine_map: AffineMap,
    param_mean: np.ndarray,
    param_covariance: np.ndarray,
    process_covariance: np.ndarray,
    state_dim: int,
    action_dim: int,
    *,
    process_precision: np.ndarray | None = None,
    has_constant_feature: bool = False,
    include_parameter_uncertainty: bool = True,
    value_convolved: bool = False,
) -> ControlledTransitionStep:
    """Build a ControlledTransitionStep from an AffineMap on [s_t; u_t] or [s_t; u_t; 1]."""
    expected_in = state_dim + action_dim + (1 if has_constant_feature else 0)
    if affine_map.input_dim != expected_in or affine_map.output_dim != state_dim:
        raise ValueError(
            f"AffineMap shape {(affine_map.output_dim, affine_map.input_dim)} "
            f"mismatches state_dim={state_dim}, action_dim={action_dim}, bias={has_constant_feature}"
        )
    sigma = _checked_psd(process_covariance, state_dim, name="process_covariance")
    v_theta = _checked_psd(param_covariance, affine_map.param_dim, name="param_covariance")
    if process_precision is not None:
        process_precision = _checked_psd(process_precision, state_dim, "process_precision")
    k_mean = affine_map.matrix(param_mean)

    a = k_mean[:, :state_dim]
    b = k_mean[:, state_dim : state_dim + action_dim]
    c = k_mean[:, -1] if has_constant_feature else np.zeros(state_dim, dtype=np.float64)

    dz = state_dim + action_dim
    has_unc = include_parameter_uncertainty and float(np.max(np.abs(v_theta))) > 0.0
    f_z = affine_map.jacobians[:, :dz, :]
    f_c = affine_map.jacobians[:, -1, :] if has_constant_feature else None

    if has_unc and not value_convolved:
        w_bar = inverse_spd(sigma, name="process_covariance") if process_precision is None else process_precision
        u_zz, h_z = _contract_control_uncertainty(w_bar, f_z, f_c, v_theta)
        jac_z, jac_c, p_cov = None, None, None
    elif has_unc and value_convolved:
        u_zz = np.zeros((dz, dz), dtype=np.float64)
        h_z = np.zeros(dz, dtype=np.float64)
        jac_z, jac_c, p_cov = f_z, f_c, v_theta
    else:
        u_zz = np.zeros((dz, dz), dtype=np.float64)
        h_z = np.zeros(dz, dtype=np.float64)
        jac_z, jac_c, p_cov = None, None, None

    return ControlledTransitionStep(
        state_matrix=a,
        action_matrix=b,
        offset=c,
        process_covariance=sigma,
        input_precision=u_zz,
        input_natural=h_z,
        jacobians_z=jac_z,
        jacobians_c=jac_c,
        param_covariance=p_cov,
    )


def backward_control_messages(
    transitions: Sequence[ControlledTransitionStep],
    state_targets: np.ndarray,
    state_precisions: np.ndarray,
    action_targets: np.ndarray,
    action_precisions: np.ndarray,
    terminal_target: np.ndarray,
    terminal_precision: np.ndarray,
) -> list[ConditionalActionPolicy]:
    """Exact backward Gaussian message-passing recursion for finite-horizon control (Eqs. 18-19).

    Eliminates future states by Gaussian convolution (Sigma_t + V_{t+1}) and
    eliminates actions via Schur complement on the joint (s_t, u_t) precision.
    """
    horizon = len(transitions)
    if horizon == 0:
        raise ValueError("Control horizon must be >= 1")
    ds = transitions[0].state_matrix.shape[0]
    du = transitions[0].action_matrix.shape[1]

    s_targets = np.asarray(state_targets, dtype=np.float64)
    s_precs = np.asarray(state_precisions, dtype=np.float64)
    a_targets = np.asarray(action_targets, dtype=np.float64)
    a_precs = np.asarray(action_precisions, dtype=np.float64)
    term_t = np.asarray(terminal_target, dtype=np.float64)
    term_p = _checked_psd(terminal_precision, ds, name="terminal_precision")

    if (
        s_targets.shape != (horizon, ds)
        or s_precs.shape != (horizon, ds, ds)
        or a_targets.shape != (horizon, du)
        or a_precs.shape != (horizon, du, du)
        or term_t.shape != (ds,)
    ):
        raise ValueError("Optimality factor array dimensions do not match (horizon, state_dim, action_dim)")

    future_prec = term_p.copy()
    future_nat = term_p @ term_t
    policies: list[ConditionalActionPolicy | None] = [None] * horizon

    for t in range(horizon - 1, -1, -1):
        step = transitions[t]
        ab = np.concatenate([step.state_matrix, step.action_matrix], axis=1)
        if step.process_covariance.shape != (ds, ds):
            raise ValueError("Process covariance must match state dimension")
        try:
            future_cov = inverse_spd(future_prec, name="future backward precision")
            # A rounded positive final pivot can hide exact rank deficiency.
            scale_product = np.max(np.abs(future_prec)) * np.max(np.abs(future_cov))
            if not np.isfinite(scale_product) or scale_product * ds * np.finfo(float).eps >= 1:
                raise np.linalg.LinAlgError("Numerically singular future precision")
        except np.linalg.LinAlgError:
            # Convolve an improper state potential directly in information form.
            p = check_psd(future_prec, name="future backward precision")
            system = np.eye(ds) + p @ step.process_covariance
            omega = symmetrize(np.linalg.solve(system, p))
            eta = np.linalg.solve(system, future_nat)
            u_val, h_val = step.input_precision, step.input_natural
            if step.param_covariance is not None and step.jacobians_z is not None:
                u_val, h_val = _contract_control_uncertainty(
                    omega, step.jacobians_z, step.jacobians_c, step.param_covariance
                )
            j_mat = symmetrize(ab.T @ omega @ ab + u_val)
            j_vec = ab.T @ (eta - omega @ step.offset) + h_val
        else:
            future_mean = future_cov @ future_nat

            pred_cov = symmetrize(step.process_covariance + future_cov)
            if step.param_covariance is not None and step.jacobians_z is not None:
                omega = inverse_spd(pred_cov, name="Sigma_t + V_{t+1}")
                u_val, h_val = _contract_control_uncertainty(omega, step.jacobians_z, step.jacobians_c, step.param_covariance)
                j_mat = symmetrize(ab.T @ omega @ ab + u_val)
                j_vec = ab.T @ (omega @ (future_mean - step.offset)) + h_val
            else:
                inv_pred_ab = solve_spd(pred_cov, ab, name="Sigma_t + V_{t+1}")
                inv_pred_res = solve_spd(pred_cov, future_mean - step.offset, name="Sigma_t + V_{t+1}")
                j_mat = symmetrize(ab.T @ inv_pred_ab + step.input_precision)
                j_vec = ab.T @ inv_pred_res + step.input_natural

        j_mat[:ds, :ds] += s_precs[t]
        j_vec[:ds] += s_precs[t] @ s_targets[t]
        j_mat[ds:, ds:] += a_precs[t]
        j_vec[ds:] += a_precs[t] @ a_targets[t]
        j_mat = symmetrize(j_mat)

        j_ss = j_mat[:ds, :ds]
        j_su = j_mat[:ds, ds:]
        j_us = j_mat[ds:, :ds]
        j_uu = symmetrize(j_mat[ds:, ds:])
        eta_s = j_vec[:ds]
        eta_u = j_vec[ds:]

        cov_u = inverse_spd(j_uu, name="action block precision J_uu")
        policies[t] = ConditionalActionPolicy(
            feedback=-cov_u @ j_us,
            feedforward=cov_u @ eta_u,
            covariance=cov_u,
        )
        future_prec = symmetrize(j_ss - j_su @ cov_u @ j_us)
        future_nat = eta_s - j_su @ cov_u @ eta_u

    return [p for p in policies if p is not None]
