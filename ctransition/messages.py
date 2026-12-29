"""Analytical variational message-passing rules for the continuous transition node.

The four-port continuous transition factor is the normalized conditional density

    f(y, x, theta, W) = N(y | K(theta) x, W^{-1}),

with y in R^{d_y}, x in R^{d_x}, theta in R^{d_theta}, and W in S_{++}^{d_y}.
When x = [s; z_obs] concatenates a latent state s in R^{d_s} with deterministic
observed features z_obs in R^{d_z} (such as an observed action u_t and/or unit
intercept 1), passing `observed_tail=z_obs` evaluates the exact conditioned
Gaussian updates on s without artificial large-precision padding.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ctransition.types import (
    AffineMap,
    CanonicalWishartMessage,
    GaussianInformation,
    GaussianMoments,
    WishartBelief,
    _checked_psd,
    check_psd,
    inverse_spd,
    solve_spd,
    symmetrize,
)


@dataclass(frozen=True)
class EndpointBeliefs:
    """Joint or factorized endpoint posterior moments for (y, x)."""

    mean_y: np.ndarray
    mean_x: np.ndarray
    cov_yy: np.ndarray
    cov_xx: np.ndarray
    cov_yx: np.ndarray

    @property
    def s_xx(self) -> np.ndarray:
        return self.cov_xx + np.outer(self.mean_x, self.mean_x)

    @property
    def s_yy(self) -> np.ndarray:
        return self.cov_yy + np.outer(self.mean_y, self.mean_y)

    @property
    def s_yx(self) -> np.ndarray:
        return self.cov_yx + np.outer(self.mean_y, self.mean_x)

    @property
    def s_xy(self) -> np.ndarray:
        return self.s_yx.T

    @property
    def marginal_y(self) -> GaussianMoments:
        return GaussianMoments(self.mean_y, self.cov_yy)

    @property
    def marginal_x(self) -> GaussianMoments:
        return GaussianMoments(self.mean_x, self.cov_xx)

    def with_deterministic_tail(self, tail: np.ndarray) -> EndpointBeliefs:
        """Append deterministic coordinates z_obs (zero covariance) to input x = [s; z_obs]."""
        z = np.asarray(tail, dtype=np.float64)
        if z.ndim != 1 or len(z) == 0:
            return self
        ds, dz, dy = len(self.mean_x), len(z), len(self.mean_y)
        full_mx = np.concatenate([self.mean_x, z])
        full_cxx = np.zeros((ds + dz, ds + dz), dtype=np.float64)
        full_cxx[:ds, :ds] = self.cov_xx
        full_cyx = np.zeros((dy, ds + dz), dtype=np.float64)
        full_cyx[:, :ds] = self.cov_yx
        return EndpointBeliefs(
            mean_y=self.mean_y,
            mean_x=full_mx,
            cov_yy=self.cov_yy,
            cov_xx=full_cxx,
            cov_yx=full_cyx,
        )


@dataclass(frozen=True)
class FactorizationGap:
    """Exact difference (Structured - MeanField) in parameter canonical messages."""

    delta_natural: np.ndarray
    delta_precision: np.ndarray


def input_uncertainty_precision(
    expected_precision: np.ndarray,
    param_covariance: np.ndarray,
    affine_map: AffineMap,
) -> np.ndarray:
    """Compute U = sum_{i,j} W_bar_{ij} F_i V_theta F_j^T in R^{d_x x d_x} (Eq. 3a)."""
    w_bar = _checked_psd(expected_precision, affine_map.output_dim, name="expected_precision")
    v_theta = _checked_psd(param_covariance, affine_map.param_dim, name="param_covariance")
    u = np.einsum("ij,ikl,lm,jrm->kr", w_bar, affine_map.jacobians, v_theta, affine_map.jacobians)
    return symmetrize(u)


def output_uncertainty_covariance(
    input_second_moment: np.ndarray,
    param_covariance: np.ndarray,
    affine_map: AffineMap,
) -> np.ndarray:
    """Compute Q(S_xx)_{ij} = tr(F_i^T S_xx F_j V_theta) in R^{d_y x d_y} (Eq. 3b)."""
    s_xx = _checked_psd(input_second_moment, affine_map.input_dim, name="input_second_moment")
    v_theta = _checked_psd(param_covariance, affine_map.param_dim, name="param_covariance")
    q = np.einsum("ikl,kr,jrs,ls->ij", affine_map.jacobians, s_xx, affine_map.jacobians, v_theta)
    return symmetrize(q)


def _split_latent_and_tail(
    param_belief: GaussianMoments,
    w_bar: np.ndarray,
    affine_map: AffineMap,
    latent_dim: int,
    observed_tail: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decompose K(theta)[s; z_obs] into A_bar s + b_bar and input uncertainty (U_ss, h_s)."""
    k_bar = affine_map.matrix(param_belief.mean)
    if observed_tail is None:
        if latent_dim != affine_map.input_dim:
            raise ValueError(f"Incoming latent dim {latent_dim} != map input_dim {affine_map.input_dim}")
        u_ss = input_uncertainty_precision(w_bar, param_belief.covariance, affine_map)
        return k_bar, np.zeros(affine_map.output_dim, dtype=np.float64), u_ss, np.zeros(latent_dim, dtype=np.float64)

    tail = np.asarray(observed_tail, dtype=np.float64)
    if tail.ndim != 1 or latent_dim + len(tail) != affine_map.input_dim:
        raise ValueError(
            f"latent_dim ({latent_dim}) + len(observed_tail) ({len(tail)}) != map input_dim ({affine_map.input_dim})"
        )
    a_bar = k_bar[:, :latent_dim]
    b_bar = k_bar[:, latent_dim:] @ tail
    f_s = affine_map.jacobians[:, :latent_dim, :]
    f_b = np.einsum("izk,z->ik", affine_map.jacobians[:, latent_dim:, :], tail)
    v_th = check_psd(param_belief.covariance, name="param_covariance")
    u_ss = symmetrize(np.einsum("ij,isk,kl,jtl->st", w_bar, f_s, v_th, f_s))
    h_s = -np.einsum("ij,isk,kl,jl->s", w_bar, f_s, v_th, f_b)
    return a_bar, b_bar, u_ss, h_s


def predictive_moments(
    input_belief: GaussianMoments,
    param_belief: GaussianMoments,
    process_covariance: np.ndarray,
    affine_map: AffineMap,
    *,
    observed_tail: np.ndarray | None = None,
) -> GaussianMoments:
    """Exact predictive first two moments of y = K(theta) [s; z_obs] + epsilon (Eq. 5)."""
    sigma_eps = _checked_psd(process_covariance, affine_map.output_dim, name="process_covariance")
    if observed_tail is not None:
        tail = np.asarray(observed_tail, dtype=np.float64)
        ds, dz = input_belief.dimension, len(tail)
        full_m = np.concatenate([input_belief.mean, tail])
        full_v = np.zeros((ds + dz, ds + dz), dtype=np.float64)
        full_v[:ds, :ds] = input_belief.covariance
        x_full = GaussianMoments(full_m, full_v)
    else:
        x_full = input_belief
    a_bar = affine_map.matrix(param_belief.mean)
    mean_y = a_bar @ x_full.mean
    q_sxx = output_uncertainty_covariance(x_full.second_moment, param_belief.covariance, affine_map)
    cov_y = sigma_eps + a_bar @ x_full.covariance @ a_bar.T + q_sxx
    return GaussianMoments(mean=mean_y, covariance=symmetrize(cov_y))


def structured_forward_message(
    incoming_x: GaussianInformation,
    param_belief: GaussianMoments,
    expected_precision: np.ndarray,
    affine_map: AffineMap,
    *,
    observed_tail: np.ndarray | None = None,
) -> GaussianMoments:
    """Outgoing structured forward message nu_y(y) in moment form (Eq. 7)."""
    w_bar = _checked_psd(expected_precision, affine_map.output_dim, name="expected_precision")
    a_bar, b_bar, u_ss, h_s = _split_latent_and_tail(
        param_belief, w_bar, affine_map, incoming_x.dimension, observed_tail
    )
    p = symmetrize(incoming_x.precision + u_ss)
    p_inv = inverse_spd(p, name="R_x + U")
    w_inv = inverse_spd(w_bar, name="expected_precision")
    mean_y = a_bar @ (p_inv @ (incoming_x.natural + h_s)) + b_bar
    cov_y = symmetrize(w_inv + a_bar @ p_inv @ a_bar.T)
    return GaussianMoments(mean=mean_y, covariance=cov_y)


def structured_backward_message(
    incoming_y: GaussianInformation,
    param_belief: GaussianMoments,
    expected_precision: np.ndarray,
    affine_map: AffineMap,
    *,
    observed_tail: np.ndarray | None = None,
) -> GaussianInformation:
    """Outgoing structured backward message nu_s(s) in canonical form."""
    w_bar = _checked_psd(expected_precision, affine_map.output_dim, name="expected_precision")
    r_y = _checked_psd(incoming_y.precision, affine_map.output_dim, name="incoming_y.precision")
    latent_dim = affine_map.input_dim if observed_tail is None else affine_map.input_dim - len(observed_tail)
    a_bar, b_bar, u_ss, h_s = _split_latent_and_tail(
        param_belief, w_bar, affine_map, latent_dim, observed_tail
    )
    b_mat = symmetrize(r_y + w_bar)
    b_inv_w = solve_spd(b_mat, w_bar, name="R_y + W_bar")
    t_y = symmetrize(r_y @ b_inv_w)
    natural_s = h_s + a_bar.T @ (b_inv_w.T @ incoming_y.natural - t_y @ b_bar)
    precision_s = symmetrize(u_ss + a_bar.T @ t_y @ a_bar)
    return GaussianInformation(natural=natural_s, precision=precision_s)


def structured_pair_belief(
    incoming_x: GaussianInformation,
    incoming_y: GaussianInformation,
    param_belief: GaussianMoments,
    expected_precision: np.ndarray,
    affine_map: AffineMap,
    *,
    observed_tail: np.ndarray | None = None,
) -> EndpointBeliefs:
    """Compute exact joint structured belief q(y, s) (lifted to full x=[s; z_obs] if observed_tail given)."""
    dy = affine_map.output_dim
    ds = incoming_x.dimension
    w_bar = _checked_psd(expected_precision, affine_map.output_dim, name="expected_precision")
    a_bar, b_bar, u_ss, h_s = _split_latent_and_tail(
        param_belief, w_bar, affine_map, ds, observed_tail
    )

    r_joint = np.block(
        [
            [incoming_y.precision + w_bar, -w_bar @ a_bar],
            [-a_bar.T @ w_bar, incoming_x.precision + u_ss + a_bar.T @ w_bar @ a_bar],
        ]
    )
    eta_joint = np.concatenate([incoming_y.natural + w_bar @ b_bar, incoming_x.natural + h_s - a_bar.T @ (w_bar @ b_bar)])
    cov_joint = inverse_spd(r_joint, name="joint endpoint precision R_q")
    mean_joint = cov_joint @ eta_joint
    pair = EndpointBeliefs(
        mean_y=mean_joint[:dy],
        mean_x=mean_joint[dy : dy + ds],
        cov_yy=symmetrize(cov_joint[:dy, :dy]),
        cov_xx=symmetrize(cov_joint[dy:, dy:]),
        cov_yx=cov_joint[:dy, dy:],
    )
    return pair.with_deterministic_tail(observed_tail) if observed_tail is not None else pair


def mean_field_pair_belief(
    incoming_x: GaussianInformation,
    incoming_y: GaussianInformation,
    param_belief: GaussianMoments,
    expected_precision: np.ndarray,
    affine_map: AffineMap,
    *,
    observed_tail: np.ndarray | None = None,
) -> EndpointBeliefs:
    """Converged endpoint mean-field fixed point q(y) q(s) at fixed q(theta), q(W)."""
    dy = affine_map.output_dim
    ds = incoming_x.dimension
    w_bar = _checked_psd(expected_precision, affine_map.output_dim, name="expected_precision")
    a_bar, b_bar, u_ss, h_s = _split_latent_and_tail(
        param_belief, w_bar, affine_map, ds, observed_tail
    )

    j_yy = symmetrize(incoming_y.precision + w_bar)
    j_xx = symmetrize(incoming_x.precision + u_ss + a_bar.T @ w_bar @ a_bar)
    j_joint = np.block([[j_yy, -w_bar @ a_bar], [-a_bar.T @ w_bar, j_xx]])
    eta_joint = np.concatenate([incoming_y.natural + w_bar @ b_bar, incoming_x.natural + h_s - a_bar.T @ (w_bar @ b_bar)])
    mean_joint = solve_spd(j_joint, eta_joint, name="joint mean system")

    pair = EndpointBeliefs(
        mean_y=mean_joint[:dy],
        mean_x=mean_joint[dy:],
        cov_yy=inverse_spd(j_yy, name="J_yy"),
        cov_xx=inverse_spd(j_xx, name="J_xx"),
        cov_yx=np.zeros((dy, ds), dtype=np.float64),
    )
    return pair.with_deterministic_tail(observed_tail) if observed_tail is not None else pair


def mean_field_messages(
    belief_x: GaussianMoments,
    belief_y: GaussianMoments,
    param_belief: GaussianMoments,
    expected_precision: np.ndarray,
    affine_map: AffineMap,
) -> tuple[GaussianInformation, GaussianInformation]:
    """Local VMP outgoing messages (nu_y, nu_x) under q(y) q(x) q(theta) q(W)."""
    w_bar = _checked_psd(expected_precision, affine_map.output_dim, name="expected_precision")
    a_bar = affine_map.matrix(param_belief.mean)
    u = input_uncertainty_precision(w_bar, param_belief.covariance, affine_map)
    nu_y = GaussianInformation(natural=w_bar @ (a_bar @ belief_x.mean), precision=w_bar)
    nu_x = GaussianInformation(
        natural=a_bar.T @ (w_bar @ belief_y.mean),
        precision=symmetrize(a_bar.T @ w_bar @ a_bar + u),
    )
    return nu_y, nu_x


def parameter_message(
    endpoints: EndpointBeliefs,
    expected_precision: np.ndarray,
    affine_map: AffineMap,
) -> GaussianInformation:
    """Outgoing Gaussian parameter message nu_theta(theta) = N_xi(theta | eta_theta, R_theta) (Eq. 9)."""
    w_bar = _checked_psd(expected_precision, affine_map.output_dim, name="expected_precision")
    s_xx = endpoints.s_xx
    s_xy = endpoints.s_xy
    f = affine_map.jacobians
    precision = np.einsum("ij,ipk,pq,jql->kl", w_bar, f, s_xx, f)
    residual_cross = s_xy - s_xx @ affine_map.offset.T
    natural = np.einsum("ij,ipk,pj->k", w_bar, f, residual_cross)
    return GaussianInformation(natural=natural, precision=symmetrize(precision))


def reshape_parameter_message(
    endpoints: EndpointBeliefs,
    expected_precision: np.ndarray,
) -> GaussianInformation:
    """Closed-form Kronecker parameter message for K(theta) = mat(theta) (Eq. 14)."""
    w_bar = _checked_psd(expected_precision, len(endpoints.mean_y), name="expected_precision")
    natural = np.reshape(w_bar @ endpoints.s_yx, (-1,), order="F")
    precision = np.kron(endpoints.s_xx, w_bar)
    return GaussianInformation(natural=natural, precision=symmetrize(precision))


def factorization_gap(
    structured: EndpointBeliefs,
    mean_field: EndpointBeliefs,
    expected_precision: np.ndarray,
    affine_map: AffineMap,
) -> FactorizationGap:
    """Exact Proposition 2 structured-minus-mean-field gap in parameter messages."""
    if not (
        np.allclose(structured.mean_x, mean_field.mean_x, rtol=1e-9, atol=1e-10)
        and np.allclose(structured.mean_y, mean_field.mean_y, rtol=1e-9, atol=1e-10)
    ):
        raise ValueError("Proposition 2 requires converged mean-field and structured means to match")
    w_bar = _checked_psd(expected_precision, affine_map.output_dim, name="expected_precision")
    delta_vx = structured.cov_xx - mean_field.cov_xx
    f = affine_map.jacobians
    delta_r = np.einsum("ij,ipk,pq,jql->kl", w_bar, f, delta_vx, f)
    delta_cross = structured.cov_yx.T - delta_vx @ affine_map.offset.T
    delta_eta = np.einsum("ij,ipk,pj->k", w_bar, f, delta_cross)
    return FactorizationGap(delta_natural=delta_eta, delta_precision=symmetrize(delta_r))


def expected_residual_matrix(
    endpoints: EndpointBeliefs,
    param_belief: GaussianMoments,
    affine_map: AffineMap,
) -> np.ndarray:
    """Expected residual outer product D = E[(y - K(theta)x)(y - K(theta)x)^T] (Eq. 10)."""
    a_bar = affine_map.matrix(param_belief.mean)
    s_xx = endpoints.s_xx
    residual = endpoints.mean_y - a_bar @ endpoints.mean_x
    cross = endpoints.cov_yx @ a_bar.T
    q_sxx = output_uncertainty_covariance(s_xx, param_belief.covariance, affine_map)
    d = (endpoints.cov_yy - cross - cross.T + a_bar @ endpoints.cov_xx @ a_bar.T
         + np.outer(residual, residual) + q_sxx)
    return check_psd(symmetrize(d), name="expected residual matrix D", rtol=1e-8)


def precision_message(
    endpoints: EndpointBeliefs,
    param_belief: GaussianMoments,
    affine_map: AffineMap,
) -> CanonicalWishartMessage:
    """Canonical Wishart message nu_W(W) propto |W|^{1/2} exp(-0.5 tr(D W))."""
    d = expected_residual_matrix(endpoints, param_belief, affine_map)
    return CanonicalWishartMessage(dof_increment=1.0, rate=d)


def average_energy(
    endpoints: EndpointBeliefs,
    param_belief: GaussianMoments,
    precision_belief: WishartBelief | tuple[np.ndarray, float],
    affine_map: AffineMap,
) -> float:
    """Exact normalized factor average energy U_f = -E_q[log f(y, x, theta, W)]."""
    d = expected_residual_matrix(endpoints, param_belief, affine_map)
    if isinstance(precision_belief, WishartBelief):
        w_bar = precision_belief.mean
        e_logdet = precision_belief.expected_logdet
    else:
        w_bar, e_logdet = precision_belief
        w_bar = check_psd(w_bar, name="expected_precision")
    dy = affine_map.output_dim
    return 0.5 * (dy * math.log(2.0 * math.pi) - float(e_logdet) + float(np.trace(w_bar @ d)))


def var_companion_covariance(innovation_covariance: np.ndarray, order: int) -> np.ndarray:
    """Companion-form VAR(p) innovation covariance blkdiag(Sigma, 0, ..., 0) of exact rank d (Eq. 11)."""
    sigma = check_psd(innovation_covariance, name="innovation_covariance")
    d = sigma.shape[0]
    if order < 1:
        raise ValueError("VAR order must be >= 1")
    out = np.zeros((d * order, d * order), dtype=np.float64)
    out[:d, :d] = sigma
    return out
