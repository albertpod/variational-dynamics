"""Core distribution, map, and linear-algebra primitives for continuous transitions.

All formulas follow the conventions fixed in the manuscript and derivations:
- Information-form Gaussians:  N_xi(z | eta, R) propto exp(eta^T z - 0.5 z^T R z)
- Scale-form Wisharts:         W(W | nu, V) propto |W|^{(nu - d - 1)/2} exp(-0.5 tr(V^{-1} W))
  stored internally via V^{-1} (inverse_scale) so singular single-step residuals D
  accumulate conjugately without matrix inversion.
- Column-major vectorization:  vec(A)[i + k * d_y] = A[i, k].
- Local affine matrix surrogate: K(theta)[i, :]^T = c_i + F_i theta.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import math

import numpy as np


def symmetrize(matrix: np.ndarray) -> np.ndarray:
    """Return the symmetric part 0.5 * (M + M^T) to remove floating-point skew."""
    array = np.asarray(matrix, dtype=np.float64)
    return 0.5 * (array + array.T)


def check_psd(matrix: np.ndarray, name: str = "matrix", rtol: float = 1e-9) -> np.ndarray:
    """Validate symmetry and positive semidefiniteness without clipping eigenvalues."""
    array = np.asarray(matrix, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError(f"{name} must be square 2D, got shape {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite entries")
    scale = max(1.0, float(np.max(np.abs(array))))
    if not np.allclose(array, array.T, rtol=1e-8, atol=1e-10 * scale):
        raise ValueError(f"{name} is not symmetric within tolerance")
    sym = symmetrize(array)
    # Fast Cholesky path for strictly SPD matrices (avoids O(d^3) eigvalsh in hot loops)
    try:
        np.linalg.cholesky(sym + (1e-15 * scale) * np.eye(sym.shape[0]))
        return sym
    except np.linalg.LinAlgError:
        min_eig = float(np.linalg.eigvalsh(sym).min())
        if min_eig < -rtol * scale:
            raise ValueError(f"{name} is indefinite (min eigenvalue {min_eig:.3e})")
        return sym


def _checked_psd(matrix: np.ndarray, dimension: int, name: str) -> np.ndarray:
    """Check dimensions before NumPy can broadcast singleton axes."""
    if np.shape(matrix) != (dimension, dimension):
        raise ValueError(f"{name} must have shape {(dimension, dimension)}, got {np.shape(matrix)}")
    return check_psd(matrix, name=name)


def solve_spd(matrix: np.ndarray, rhs: np.ndarray, name: str = "SPD matrix") -> np.ndarray:
    """Solve M X = B for symmetric positive-definite M via Cholesky factorization."""
    if np.ndim(matrix) != 2 or np.shape(matrix)[0] != np.shape(matrix)[1]:
        raise ValueError(f"{name} must be square 2D")
    sym = symmetrize(matrix)
    if not np.isfinite(sym).all():
        raise ValueError(f"{name} contains non-finite entries")
    factor = np.linalg.cholesky(sym)
    target = np.asarray(rhs, dtype=np.float64)
    return np.linalg.solve(factor.T, np.linalg.solve(factor, target))


def inverse_spd(matrix: np.ndarray, name: str = "SPD matrix") -> np.ndarray:
    """Compute the symmetric inverse of an SPD matrix via Cholesky solve."""
    dimension = matrix.shape[0]
    return symmetrize(solve_spd(matrix, np.eye(dimension, dtype=np.float64), name=name))


def digamma(x: float | np.ndarray) -> np.ndarray:
    """Pure-NumPy digamma psi(x) accurate to < 1e-15 on x > 0."""
    val = np.asarray(x, dtype=np.float64).copy()
    if np.any(val <= 0.0):
        raise ValueError("digamma requires strictly positive arguments")
    result = np.zeros_like(val)
    # Shift argument up to >= 8 using psi(z) = psi(z + 1) - 1/z
    while np.any(val < 8.0):
        mask = val < 8.0
        result = np.where(mask, result - 1.0 / np.where(mask, val, 1.0), result)
        val = np.where(mask, val + 1.0, val)
    inv = 1.0 / val
    inv2 = inv * inv
    # Asymptotic Bernoulli expansion
    poly = (
        -1.0 / 12.0
        + inv2 * (
            1.0 / 120.0
            + inv2 * (
                -1.0 / 252.0
                + inv2 * (1.0 / 240.0 + inv2 * (-1.0 / 132.0 + inv2 * (691.0 / 32760.0 - inv2 / 12.0)))
            )
        )
    )
    return result + np.log(val) - 0.5 * inv + inv2 * poly


@dataclass(frozen=True)
class GaussianMoments:
    """Multivariate Gaussian belief N(z | mean, covariance) in moment form."""

    mean: np.ndarray
    covariance: np.ndarray

    def __post_init__(self) -> None:
        m = np.asarray(self.mean, dtype=np.float64)
        v = np.asarray(self.covariance, dtype=np.float64)
        if m.ndim != 1:
            raise ValueError(f"Gaussian mean must be 1D, got shape {m.shape}")
        if v.shape != (len(m), len(m)):
            raise ValueError(f"Gaussian covariance shape {v.shape} mismatches mean {m.shape}")
        object.__setattr__(self, "mean", m)
        object.__setattr__(self, "covariance", symmetrize(v))

    @property
    def dimension(self) -> int:
        return len(self.mean)

    @property
    def second_moment(self) -> np.ndarray:
        """Return E[z z^T] = V + m m^T."""
        return self.covariance + np.outer(self.mean, self.mean)

    def to_information(self) -> GaussianInformation:
        precision = inverse_spd(self.covariance, name="Gaussian covariance")
        return GaussianInformation(natural=precision @ self.mean, precision=precision)

    def log_prob(self, value: np.ndarray) -> float:
        """Exact Gaussian log density log N(value | mean, covariance)."""
        diff = np.asarray(value, dtype=np.float64) - self.mean
        factor = np.linalg.cholesky(self.covariance)
        white = np.linalg.solve(factor, diff)
        logdet = 2.0 * float(np.sum(np.log(np.diag(factor))))
        return -0.5 * (self.dimension * math.log(2.0 * math.pi) + logdet + float(white @ white))

    def marginal_coverage_95(self, truth: np.ndarray) -> np.ndarray:
        """Boolean vector indicating whether truth lies inside each coordinate's 95% interval."""
        sd = np.sqrt(np.maximum(np.diag(self.covariance), 0.0))
        return np.abs(np.asarray(truth, dtype=np.float64) - self.mean) <= 1.959963984540054 * sd


@dataclass(frozen=True)
class GaussianInformation:
    """Gaussian message or potential N_xi(z | natural, precision) in canonical form."""

    natural: np.ndarray
    precision: np.ndarray

    def __post_init__(self) -> None:
        eta = np.asarray(self.natural, dtype=np.float64)
        prec = np.asarray(self.precision, dtype=np.float64)
        if eta.ndim != 1:
            raise ValueError(f"Information natural vector must be 1D, got shape {eta.shape}")
        if prec.shape != (len(eta), len(eta)):
            raise ValueError(f"Information precision shape {prec.shape} mismatches natural {eta.shape}")
        object.__setattr__(self, "natural", eta)
        object.__setattr__(self, "precision", symmetrize(prec))

    @property
    def dimension(self) -> int:
        return len(self.natural)

    @classmethod
    def uninformative(cls, dimension: int) -> GaussianInformation:
        return cls(np.zeros(dimension, dtype=np.float64), np.zeros((dimension, dimension), dtype=np.float64))

    def __add__(self, other: GaussianInformation) -> GaussianInformation:
        """Multiply two Gaussian potentials by adding canonical parameters."""
        if self.dimension != other.dimension:
            raise ValueError("Cannot multiply Gaussian potentials of different dimensions")
        return GaussianInformation(self.natural + other.natural, self.precision + other.precision)

    def __sub__(self, other: GaussianInformation) -> GaussianInformation:
        """Compute cavity message by subtracting canonical parameters."""
        if self.dimension != other.dimension:
            raise ValueError("Cannot divide Gaussian potentials of different dimensions")
        return GaussianInformation(self.natural - other.natural, self.precision - other.precision)

    def to_moments(self) -> GaussianMoments:
        cov = inverse_spd(self.precision, name="Information precision")
        return GaussianMoments(mean=cov @ self.natural, covariance=cov)


@dataclass(frozen=True)
class CanonicalWishartMessage:
    """Unnormalized Wishart message |W|^{dof_increment / 2} exp(-0.5 tr(rate * W)).

    One continuous-transition factor contributes dof_increment = 1.0 (i.e. |W|^{1/2})
    and rate = D (expected residual outer product), without requiring D to be invertible.
    """

    dof_increment: float
    rate: np.ndarray

    def __post_init__(self) -> None:
        r = check_psd(self.rate, name="Wishart rate D")
        object.__setattr__(self, "rate", r)


@dataclass(frozen=True)
class WishartBelief:
    """Proper Wishart belief W ~ W(dof, V) parameterized by inverse_scale = V^{-1}."""

    dof: float
    inverse_scale: np.ndarray

    def __post_init__(self) -> None:
        inv_v = np.asarray(self.inverse_scale, dtype=np.float64)
        if inv_v.ndim != 2 or inv_v.shape[0] != inv_v.shape[1]:
            raise ValueError("Wishart inverse_scale must be square 2D")
        d = inv_v.shape[0]
        if self.dof <= d - 1:
            raise ValueError(f"Wishart dof={self.dof} must exceed d - 1 = {d - 1}")
        factor = np.linalg.cholesky(symmetrize(inv_v))
        _ = factor
        object.__setattr__(self, "inverse_scale", symmetrize(inv_v))

    @property
    def dimension(self) -> int:
        return self.inverse_scale.shape[0]

    @property
    def scale(self) -> np.ndarray:
        return inverse_spd(self.inverse_scale, name="Wishart inverse_scale")

    @property
    def mean(self) -> np.ndarray:
        """Return E[W] = nu * V."""
        return self.dof * self.scale

    @property
    def expected_logdet(self) -> float:
        """Return E[log |W|] = sum_{k=1}^d psi((nu + 1 - k)/2) + d log 2 - log |V^{-1}|."""
        d = self.dimension
        factor = np.linalg.cholesky(self.inverse_scale)
        logdet_inv_v = 2.0 * float(np.sum(np.log(np.diag(factor))))
        indices = np.arange(1, d + 1, dtype=np.float64)
        psi_sum = float(np.sum(digamma(0.5 * (self.dof + 1.0 - indices))))
        return psi_sum + d * math.log(2.0) - logdet_inv_v

    def update(self, message: CanonicalWishartMessage) -> WishartBelief:
        """Conjugate Wishart multiplication: nu_post = nu + dof_increment, V_post^{-1} = V^{-1} + D."""
        if message.rate.shape != self.inverse_scale.shape:
            raise ValueError("Wishart message rate must match inverse_scale dimensions")
        return WishartBelief(
            dof=self.dof + message.dof_increment,
            inverse_scale=self.inverse_scale + message.rate,
        )


@dataclass(frozen=True)
class AffineMap:
    """Affine or locally linearized matrix parameterization K(theta)[i, :]^T = c_i + F_i theta.

    Attributes:
        offset:    C in R^{d_y x d_x}, whose i-th row is c_i^T.
        jacobians: F in R^{d_y x d_x x d_theta}, where F[i] = F_i in R^{d_x x d_theta}.
    """

    offset: np.ndarray
    jacobians: np.ndarray

    def __post_init__(self) -> None:
        c = np.asarray(self.offset, dtype=np.float64)
        f = np.asarray(self.jacobians, dtype=np.float64)
        if c.ndim != 2:
            raise ValueError(f"AffineMap offset must be 2D (d_y, d_x), got {c.shape}")
        if f.ndim != 3 or f.shape[:2] != c.shape:
            raise ValueError(
                f"AffineMap jacobians shape {f.shape} must match (d_y, d_x, d_theta) for offset {c.shape}"
            )
        object.__setattr__(self, "offset", c)
        object.__setattr__(self, "jacobians", f)

    @property
    def output_dim(self) -> int:
        return self.offset.shape[0]

    @property
    def input_dim(self) -> int:
        return self.offset.shape[1]

    @property
    def param_dim(self) -> int:
        return self.jacobians.shape[2]

    def matrix(self, theta: np.ndarray) -> np.ndarray:
        """Evaluate K(theta) = C + sum_l F[:, :, l] theta_l in R^{d_y x d_x}."""
        param = np.asarray(theta, dtype=np.float64)
        if param.shape != (self.param_dim,):
            raise ValueError(f"Expected parameter shape {(self.param_dim,)}, got {param.shape}")
        return self.offset + np.einsum("ikl,l->ik", self.jacobians, param)

    @classmethod
    def reshape(cls, output_dim: int, input_dim: int) -> AffineMap:
        """Column-major matrix reshape K(theta) = mat_{d_y x d_x}(theta) with theta = vec(A)."""
        param_dim = output_dim * input_dim
        f = np.zeros((output_dim, input_dim, param_dim), dtype=np.float64)
        for i in range(output_dim):
            for k in range(input_dim):
                f[i, k, i + output_dim * k] = 1.0
        return cls(offset=np.zeros((output_dim, input_dim), dtype=np.float64), jacobians=f)

    @classmethod
    def var_stochastic(cls, series_dim: int, order: int) -> AffineMap:
        """Rectangular VAR(p) stochastic row map K(theta) = [A_1 ... A_p] in R^{d x dp}.

        Uses column-major vectorization theta = vec([A_1 ... A_p]) without companion noise padding.
        """
        if series_dim < 1 or order < 1:
            raise ValueError("VAR series_dim and order must be positive")
        return cls.reshape(output_dim=series_dim, input_dim=series_dim * order)

    @classmethod
    def linearize(
        cls,
        map_fn: Callable[[np.ndarray], np.ndarray],
        expansion_point: np.ndarray,
        jacobian_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        fd_step: float = 1e-6,
    ) -> AffineMap:
        """Construct the first-order affine surrogate K(theta)[i,:]^T ~= c_i + F_i theta at theta_hat."""
        theta_hat = np.asarray(expansion_point, dtype=np.float64)
        k_hat = np.asarray(map_fn(theta_hat), dtype=np.float64)
        dy, dx = k_hat.shape
        dtheta = len(theta_hat)
        if jacobian_fn is not None:
            f = np.asarray(jacobian_fn(theta_hat), dtype=np.float64)
            if f.shape != (dy, dx, dtheta):
                raise ValueError(f"Analytical Jacobian returned {f.shape}, expected {(dy, dx, dtheta)}")
        else:
            f = np.zeros((dy, dx, dtheta), dtype=np.float64)
            for idx in range(dtheta):
                h = fd_step * (1.0 + abs(float(theta_hat[idx])))
                delta = np.zeros(dtheta, dtype=np.float64)
                delta[idx] = h
                f[:, :, idx] = (np.asarray(map_fn(theta_hat + delta)) - np.asarray(map_fn(theta_hat - delta))) / (
                    2.0 * h
                )
        offset = k_hat - np.einsum("ikl,l->ik", f, theta_hat)
        return cls(offset=offset, jacobians=f)
