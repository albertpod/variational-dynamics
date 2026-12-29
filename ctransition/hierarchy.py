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

    Raw mode uses the requested sweep count. LR mode treats it as a
    minimum and solves to stationarity before differentiating the full
    mean/covariance map, including relinearization. This dense reference
    implementation is intended for small problems. Invalid responses raise.
    """
    if sweeps < 1 or not np.isfinite(fd_step) or fd_step <= 0:
        raise ValueError("positive sweeps and finite fd_step required")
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

    for iteration in range(max(sweeps, 10000) if linear_response else sweeps):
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
        if linear_response and iteration >= sweeps:
            target = target_info.to_moments()
            if np.linalg.norm(target.mean - current_param.mean) < 1e-10 * max(
                1.0, np.linalg.norm(target.mean)
            ) and np.linalg.norm(target.covariance - current_param.covariance) < 1e-10 * np.linalg.norm(
                target.covariance
            ):
                break
            if (
                clip_bounds is not None
                and np.any(np.abs(target.mean - np.clip(target.mean, *clip_bounds)) > 0)
                and np.allclose(np.clip(target.mean, *clip_bounds), current_param.mean, rtol=0, atol=1e-10)
            ):
                raise ValueError("Active bound precludes unconstrained response")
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

    target = (upper_info + last_msg).to_moments()
    if np.linalg.norm(target.mean - current_param.mean) >= 1e-9 * max(
        1.0, np.linalg.norm(target.mean)
    ) or np.linalg.norm(target.covariance - current_param.covariance) >= 1e-9 * np.linalg.norm(target.covariance):
        raise ValueError("Full mean/covariance map failed to converge")
    if clip_bounds is not None and np.any(
        (current_param.mean <= clip_bounds[0]) | (current_param.mean >= clip_bounds[1])
    ):
        raise ValueError("Active bound precludes unconstrained response")
    d, dy, dx = current_param.dimension, incoming_y.dimension, incoming_x.dimension
    tri = np.tril_indices(d)
    z = np.r_[current_param.mean, current_param.covariance[tri]]
    n = z.size

    def sweep(point: np.ndarray, h: np.ndarray) -> np.ndarray:
        V = np.empty((d, d))
        V[tri] = V.T[tri] = point[d:]
        p = GaussianMoments(point[:d], V)
        aff = lower_map_fn(p.mean)
        y = GaussianInformation(incoming_y.natural + h[:dy], incoming_y.precision)
        x = GaussianInformation(incoming_x.natural + h[dy:], incoming_x.precision)
        pair = pair_fn(x, y, p, lower_precision, aff, observed_tail=observed_tail)
        post = (upper_info + parameter_message(pair, lower_precision, aff)).to_moments()
        return np.r_[post.mean, post.covariance[tri], pair.mean_y, pair.mean_x[:dx]]

    # Central differences with covariance steps kept inside the positive cone.
    h0 = np.zeros(dx + dy)
    steps = fd_step * (1 + abs(z))
    for j, (a, b) in enumerate(zip(*tri)):
        steps[d + j] = min(steps[d + j], 0.1 * np.linalg.eigvalsh(current_param.covariance)[0])
    directions = np.diag(steps)
    F = np.column_stack([(sweep(z + v, h0) - sweep(z - v, h0)) / (2 * h) for v, h in zip(directions, steps)])
    J = F[:n]
    if not np.isfinite(F).all() or max(abs(np.linalg.eigvals(J))) >= 1:
        raise ValueError("Unstable joint fixed point")
    H = np.column_stack([(sweep(z, h) - sweep(z, -h)) / (2 * fd_step) for h in np.eye(dx + dy) * fd_step])
    rhs = np.zeros((n, d + dy + dx))
    rhs[:d, :d] = target.covariance
    rhs[:, d:] = H[:n]
    dz = np.linalg.solve(np.eye(n) - J, rhs)
    response = np.vstack([dz[:d], F[n:] @ dz])
    response[d:, d:] += H[n:]
    if not np.isfinite(response).all() or np.linalg.norm(response - response.T) > 1e-4 * np.linalg.norm(response):
        raise ValueError("Invalid or asymmetric joint response")
    response = symmetrize(response)
    if np.linalg.eigvalsh(response).min() <= 0:
        raise ValueError("Nonpositive joint response")
    pair = EndpointBeliefs(
        last_pair.mean_y,
        last_pair.mean_x[:dx],
        response[d : d + dy, d : d + dy],
        response[d + dy :, d + dy :],
        response[d : d + dy, d + dy :],
    )
    if observed_tail is not None:
        pair = pair.with_deterministic_tail(observed_tail)
    return HierarchicalStepResult(pair, GaussianMoments(current_param.mean, response[:d, :d]), upper_fwd, last_msg)
