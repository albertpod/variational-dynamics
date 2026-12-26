"""Recursive hierarchical composition of continuous transition nodes.

Because every port of the continuous transition node exchanges Gaussian (or
Wishart) messages, an upper parameter-evolution transition

    g(theta_t, theta_{t-1}, b, W_theta) = N(theta_t | K_theta(b) theta_{t-1}, W_theta^{-1})

connects directly through an equality port to the dynamics-parameter port of a
lower plant transition

    f(s_{t+1}, x_t, theta_t, W_s) = N(s_{t+1} | K_s(theta_t) x_t, W_s^{-1}),

with no new factor rule or non-conjugate approximation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ctransition.messages import (
    EndpointBeliefs,
    mean_field_pair_belief,
    parameter_message,
    structured_forward_message,
    structured_pair_belief,
)
from ctransition.types import AffineMap, GaussianInformation, GaussianMoments, symmetrize


@dataclass(frozen=True)
class HierarchicalStepResult:
    """Updated beliefs after one online step of a two-level composed transition."""

    state_pair: EndpointBeliefs
    parameter_belief: GaussianMoments
    upper_forward_message: GaussianMoments
    lower_parameter_message: GaussianInformation


def compose_parameter_port(
    upper_forward: GaussianMoments,
    lower_param_msg: GaussianInformation,
    extra_prior: GaussianInformation | None = None,
) -> GaussianMoments:
    """Multiply Gaussian messages arriving at the shared equality port theta_t (Eq. 17)."""
    info = upper_forward.to_information() + lower_param_msg
    if extra_prior is not None:
        info = info + extra_prior
    return info.to_moments()


def hierarchical_online_step(
    *,
    prev_param_belief: GaussianMoments,
    upper_drift_belief: GaussianMoments,
    upper_precision: np.ndarray,
    upper_map: AffineMap,
    incoming_x: GaussianInformation,
    incoming_y: GaussianInformation,
    lower_precision: np.ndarray,
    lower_map_fn: Callable[[np.ndarray], AffineMap],
    observed_tail: np.ndarray | None = None,
    structured: bool = True,
    sweeps: int = 6,
    damping: float = 0.6,
    clip_bounds: tuple[float, float] | None = None,
    linear_response: bool = False,
    fd_step: float = 1e-5,
) -> HierarchicalStepResult:
    """Execute one online variational message-passing step of a two-level hierarchy.

    When `linear_response=True`, converges the local variational fixed point
    with parameter uncertainty active in `U(W, V_theta)` and then applies the
    linear-response missing-information correction `V_{LR,t} = (I - J_t)^{-1} V_{c,t}`
    at the converged local affine factor (Proposition 3), together with total-covariance
    state marginal propagation `V_{y,t}^{LR} = V_{y|theta} + (dm_y/dm_theta) V_{LR,t} (dm_y/dm_theta)^T`.
    """
    if not (0.0 < damping <= 1.0):
        raise ValueError("damping must lie in (0, 1]")

    upper_fwd = structured_forward_message(
        incoming_x=prev_param_belief.to_information(),
        param_belief=upper_drift_belief,
        expected_precision=upper_precision,
        affine_map=upper_map,
    )
    upper_info = upper_fwd.to_information()
    pair_fn = structured_pair_belief if structured else mean_field_pair_belief

    current_param = GaussianMoments(upper_fwd.mean.copy(), upper_fwd.covariance.copy())
    last_msg = GaussianInformation.uninformative(current_param.dimension)
    last_pair: EndpointBeliefs | None = None

    for _ in range(sweeps):
        lower_map: AffineMap = lower_map_fn(current_param.mean)
        last_pair = pair_fn(
            incoming_x=incoming_x,
            incoming_y=incoming_y,
            param_belief=current_param,
            expected_precision=lower_precision,
            affine_map=lower_map,
            observed_tail=observed_tail,
        )
        last_msg = parameter_message(last_pair, lower_precision, lower_map)
        target_info = upper_info + last_msg
        curr_info = current_param.to_information()
        damped_info = GaussianInformation(
            natural=(1.0 - damping) * curr_info.natural + damping * target_info.natural,
            precision=symmetrize((1.0 - damping) * curr_info.precision + damping * target_info.precision),
        )
        updated = damped_info.to_moments()
        if clip_bounds is not None:
            low, high = clip_bounds
            clipped_mean = np.clip(updated.mean, low, high)
            current_param = GaussianMoments(clipped_mean, updated.covariance)
        else:
            current_param = updated

    fixed_map: AffineMap = lower_map_fn(current_param.mean)
    last_pair = pair_fn(
        incoming_x=incoming_x,
        incoming_y=incoming_y,
        param_belief=current_param,
        expected_precision=lower_precision,
        affine_map=fixed_map,
        observed_tail=observed_tail,
    )
    assert last_pair is not None
    last_msg = parameter_message(last_pair, lower_precision, fixed_map)

    if not linear_response:
        return HierarchicalStepResult(
            state_pair=last_pair,
            parameter_belief=current_param,
            upper_forward_message=upper_fwd,
            lower_parameter_message=last_msg,
        )

    # Proposition 3: evaluate the VMP coordinate-ascent Jacobian J_t at the fixed affine surrogate
    dth = current_param.dimension
    dy = incoming_y.dimension
    m_star = current_param.mean
    v_state_unc = current_param.covariance
    v_c = (upper_info + last_msg).to_moments().covariance
    j_mat = np.zeros((dth, dth), dtype=np.float64)
    dmy = np.zeros((dy, dth), dtype=np.float64)

    def fixed_factor_sweep(m_th: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_bel = GaussianMoments(m_th, v_state_unc)
        pr = pair_fn(
            incoming_x=incoming_x,
            incoming_y=incoming_y,
            param_belief=p_bel,
            expected_precision=lower_precision,
            affine_map=fixed_map,
            observed_tail=observed_tail,
        )
        msg = parameter_message(pr, lower_precision, fixed_map)
        post = (upper_info + msg).to_moments()
        return post.mean, pr.mean_y

    eps = fd_step * (1.0 + np.abs(m_star))
    for k in range(dth):
        ek = np.zeros(dth, dtype=np.float64)
        ek[k] = eps[k]
        mp, yp = fixed_factor_sweep(m_star + ek)
        mm, ym = fixed_factor_sweep(m_star - ek)
        j_mat[:, k] = (mp - mm) / (2.0 * eps[k])
        dmy[:, k] = (yp - ym) / (2.0 * eps[k])

    v_lr = symmetrize(np.linalg.solve(np.eye(dth, dtype=np.float64) - j_mat, v_c))
    eigs, vecs = np.linalg.eigh(v_lr)
    v_lr = symmetrize((vecs * np.maximum(eigs, 1e-8)) @ vecs.T)
    v_y_lr = symmetrize(last_pair.cov_yy + dmy @ v_lr @ dmy.T)
    cal_pair = EndpointBeliefs(
        mean_y=last_pair.mean_y,
        mean_x=last_pair.mean_x,
        cov_yy=v_y_lr,
        cov_xx=last_pair.cov_xx,
        cov_yx=last_pair.cov_yx,
    )
    return HierarchicalStepResult(
        state_pair=cal_pair,
        parameter_belief=GaussianMoments(m_star.copy(), v_lr),
        upper_forward_message=upper_fwd,
        lower_parameter_message=last_msg,
    )
