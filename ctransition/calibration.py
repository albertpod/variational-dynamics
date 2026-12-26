"""Linear-response variational Bayes (LRVB) covariance calibration.

Under the factorized variational family q(endpoints) q(theta) q(W), the raw
Gaussian parameter covariance V_c = R_{theta,post}^{-1} conditions on fixed
endpoint moments and omits the missing-information coupling between latent
states and dynamics parameters.

Differentiating the converged point-parameter fixed point m* = M(m*) under a
canonical perturbation h^T theta yields

    V_LR = (I - J)^{-1} V_c,    J = dM(m) / dm^T |_{m = m*}.

Every response covariance returned by this module passes explicit stationarity,
spectral-stability (rho(J) < 1), symmetry, and positive-definiteness audits,
and reports first-order Jacobian sensitivity amplification ||(I - J)^{-1}||_2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from ctransition.types import check_psd, symmetrize


@dataclass(frozen=True)
class LinearResponseResult:
    """Audited linear-response parameter covariance and numerical diagnostics."""

    mean: np.ndarray
    conditional_covariance: np.ndarray
    response_covariance: np.ndarray
    jacobian: np.ndarray
    fixed_point_residual: float
    spectral_radius: float
    relative_skew: float
    min_eigenvalue: float
    amplification_norm: float
    condition_number: float


def converge_point_map(
    sweep_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    initial_mean: np.ndarray,
    *,
    tol: float = 1e-11,
    max_iter: int = 4000,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Iterate m_{k+1}, V_c = sweep_fn(m_k) until relative change < tol."""
    mean = np.asarray(initial_mean, dtype=np.float64).copy()
    cov_c = np.eye(len(mean), dtype=np.float64)
    for iteration in range(1, max_iter + 1):
        updated_mean, cov_c = sweep_fn(mean)
        updated_mean = np.asarray(updated_mean, dtype=np.float64)
        denom = max(1.0, float(np.linalg.norm(updated_mean)))
        residual = float(np.linalg.norm(updated_mean - mean)) / denom
        mean = updated_mean
        if residual < tol:
            return mean, symmetrize(cov_c), iteration
    raise RuntimeError(f"Point-parameter VMP sweep did not converge within {max_iter} iterations")


def linear_response_covariance(
    sweep_fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    fixed_point_mean: np.ndarray,
    *,
    fd_step: float = 1e-5,
    stationarity_tol: float = 1e-7,
    max_relative_skew: float = 1e-4,
) -> LinearResponseResult:
    """Compute and audit V_LR = (I - J)^{-1} V_c at a converged fixed point m*."""
    m_star = np.asarray(fixed_point_mean, dtype=np.float64)
    if m_star.ndim != 1:
        raise ValueError("fixed_point_mean must be a 1D vector")
    d = len(m_star)

    mapped_mean, v_c = sweep_fn(m_star)
    mapped_mean = np.asarray(mapped_mean, dtype=np.float64)
    v_c = check_psd(v_c, name="conditional covariance V_c")

    denom = max(1.0, float(np.linalg.norm(m_star)))
    fp_residual = float(np.linalg.norm(mapped_mean - m_star)) / denom
    if fp_residual >= stationarity_tol:
        raise ValueError(
            f"Linear-response requires a stationary fixed point: residual {fp_residual:.3e} >= {stationarity_tol:.1e}"
        )

    jacobian = np.zeros((d, d), dtype=np.float64)
    for k in range(d):
        h = fd_step * (1.0 + abs(float(m_star[k])))
        delta = np.zeros(d, dtype=np.float64)
        delta[k] = h
        m_plus, _ = sweep_fn(m_star + delta)
        m_minus, _ = sweep_fn(m_star - delta)
        jacobian[:, k] = (np.asarray(m_plus, dtype=np.float64) - np.asarray(m_minus, dtype=np.float64)) / (2.0 * h)

    if not np.isfinite(jacobian).all():
        raise ValueError("Non-finite fixed-point Jacobian in linear-response calculation")

    eigvals = np.linalg.eigvals(jacobian)
    rho = float(np.max(np.abs(eigvals))) if len(eigvals) else 0.0
    if rho >= 1.0:
        raise ValueError(f"Unstable fixed point in linear-response: spectral radius rho(J) = {rho:.6f} >= 1")

    system = np.eye(d, dtype=np.float64) - jacobian
    raw_lr = np.linalg.solve(system, v_c)
    norm_lr = max(1e-15, float(np.linalg.norm(raw_lr, ord="fro")))
    rel_skew = float(np.linalg.norm(raw_lr - raw_lr.T, ord="fro")) / norm_lr
    if rel_skew > max_relative_skew:
        raise ValueError(f"Response covariance exhibits excessive asymmetry: relative skew {rel_skew:.3e}")

    v_lr = symmetrize(raw_lr)
    min_eig = float(np.linalg.eigvalsh(v_lr).min())
    if min_eig <= 0.0:
        raise ValueError(f"Response covariance is not positive definite (min eigenvalue {min_eig:.3e})")

    inv_system = np.linalg.solve(system, np.eye(d, dtype=np.float64))
    amp_norm = float(np.linalg.norm(inv_system, ord=2))
    cond_num = float(np.linalg.cond(system))

    return LinearResponseResult(
        mean=m_star.copy(),
        conditional_covariance=v_c,
        response_covariance=v_lr,
        jacobian=jacobian,
        fixed_point_residual=fp_residual,
        spectral_radius=rho,
        relative_skew=rel_skew,
        min_eigenvalue=min_eig,
        amplification_norm=amp_norm,
        condition_number=cond_num,
    )
