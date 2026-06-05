"""Core computations for finite absorbing DTMC self-loop deformation."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from numpy.typing import ArrayLike


def _as_square_matrix(Q: ArrayLike) -> np.ndarray:
    Q_array = np.asarray(Q, dtype=float)
    if Q_array.ndim != 2:
        raise ValueError("Q must be a two-dimensional array.")
    rows, columns = Q_array.shape
    if rows != columns:
        raise ValueError("Q must be square.")
    return Q_array.copy()


def _as_alpha_vector(alpha: float | ArrayLike, n: int) -> np.ndarray:
    alpha_array = np.asarray(alpha, dtype=float)
    if alpha_array.ndim == 0:
        alpha_vector = np.full(n, float(alpha_array))
    else:
        alpha_vector = alpha_array.reshape(-1)
        if alpha_vector.size != n:
            raise ValueError("alpha must be a scalar or a length-n vector.")
    if np.any(alpha_vector < 0.0) or np.any(alpha_vector > 1.0):
        raise ValueError("alpha values must lie in [0, 1].")
    return alpha_vector


def validate_blocks(Q: ArrayLike, R: ArrayLike, tol: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Validate and return floating-point canonical absorbing DTMC blocks.

    The transient block ``Q`` must be square, ``R`` must have the same number
    of rows, entries must be nonnegative up to ``tol``, each row of ``[Q R]``
    must sum to one up to ``tol``, and each transient self-loop must be less
    than one.
    """
    Q_array = _as_square_matrix(Q)
    R_array = np.asarray(R, dtype=float)
    if R_array.ndim != 2:
        raise ValueError("R must be a two-dimensional array.")
    if R_array.shape[0] != Q_array.shape[0]:
        raise ValueError("R must have the same number of rows as Q.")

    if np.any(Q_array < -tol) or np.any(R_array < -tol):
        raise ValueError("Q and R entries must be nonnegative.")
    Q_array = np.where(Q_array < 0.0, 0.0, Q_array)
    R_array = np.where(R_array < 0.0, 0.0, R_array)

    row_sums = Q_array.sum(axis=1) + R_array.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=tol, rtol=0.0):
        raise ValueError("Each row of [Q R] must sum to 1.")

    if np.any(np.diag(Q_array) >= 1.0):
        raise ValueError("Each transient self-loop q_ii must be strictly less than 1.")

    return Q_array, R_array.copy()


def deloop(Q: ArrayLike, R: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove transient self-loops by conditioning on exit from each state."""
    Q_array, R_array = validate_blocks(Q, R)
    p = np.diag(Q_array).copy()
    m = 1.0 - p

    Q0 = Q_array / m[:, None]
    np.fill_diagonal(Q0, 0.0)
    R0 = R_array / m[:, None]
    Q0, R0 = validate_blocks(Q0, R0)
    return Q0, R0, p


def alpha_deform(Q: ArrayLike, R: ArrayLike, alpha: float | ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Apply scalar or statewise transient self-loop deformation.

    ``alpha`` may be a scalar or a length-n vector. Each value must lie in
    ``[0, 1]``. The deformation scales the original self-loop probability in
    each transient state and renormalizes exit probabilities through the
    de-looped chain.
    """
    Q0, R0, p = deloop(Q, R)
    alpha_vector = _as_alpha_vector(alpha, Q0.shape[0])
    m_alpha = 1.0 - alpha_vector * p

    Q_alpha = m_alpha[:, None] * Q0
    np.fill_diagonal(Q_alpha, alpha_vector * p)
    R_alpha = m_alpha[:, None] * R0
    return validate_blocks(Q_alpha, R_alpha)


def fundamental_matrix(Q: ArrayLike) -> np.ndarray:
    """Return the fundamental matrix ``N = (I - Q)^(-1)``."""
    Q_array = _as_square_matrix(Q)
    identity = np.eye(Q_array.shape[0])
    return np.linalg.solve(identity - Q_array, identity)


def absorption_probabilities(Q: ArrayLike, R: ArrayLike) -> np.ndarray:
    """Return absorption probabilities ``B = (I - Q)^(-1) R``."""
    Q_array, R_array = validate_blocks(Q, R)
    identity = np.eye(Q_array.shape[0])
    return np.linalg.solve(identity - Q_array, R_array)


def mean_steps(Q: ArrayLike) -> np.ndarray:
    """Return the mean number of steps to absorption from each transient state."""
    Q_array = _as_square_matrix(Q)
    identity = np.eye(Q_array.shape[0])
    ones = np.ones(Q_array.shape[0])
    return np.linalg.solve(identity - Q_array, ones)


def variance_steps(Q: ArrayLike) -> np.ndarray:
    """Return the variance of steps to absorption from each transient state."""
    Q_array = _as_square_matrix(Q)
    n = Q_array.shape[0]
    identity = np.eye(n)
    N = np.linalg.solve(identity - Q_array, identity)
    t = N @ np.ones(n)
    return (2.0 * N - identity) @ t - t * t


def condition_number(Q: ArrayLike) -> float:
    """Return the condition number of ``I - Q``."""
    Q_array = _as_square_matrix(Q)
    identity = np.eye(Q_array.shape[0])
    return float(np.linalg.cond(identity - Q_array))


def corridor_chain(
    theta: float = 0.5,
    self_loops: tuple[float, float, float] = (0.2, 0.2, 0.2),
) -> tuple[np.ndarray, np.ndarray]:
    """Build the three-transient-state, two-absorber corridor example.

    Absorbers are ordered as ``[L, R]``.
    """
    if not 0.0 <= theta <= 1.0:
        raise ValueError("theta must lie in [0, 1].")
    if len(self_loops) != 3:
        raise ValueError("self_loops must contain exactly three probabilities.")

    p1, p2, p3 = np.asarray(self_loops, dtype=float)
    m1, m2, m3 = 1.0 - p1, 1.0 - p2, 1.0 - p3

    Q = np.zeros((3, 3), dtype=float)
    R = np.zeros((3, 2), dtype=float)

    Q[0, 0] = p1
    Q[0, 1] = m1 / 2.0
    R[0, 0] = m1 / 2.0

    Q[1, 0] = theta * m2
    Q[1, 1] = p2
    Q[1, 2] = (1.0 - theta) * m2

    Q[2, 1] = m3 / 2.0
    Q[2, 2] = p3
    R[2, 1] = m3 / 2.0

    return validate_blocks(Q, R)


def verify_invariance(
    Q: ArrayLike,
    R: ArrayLike,
    alphas: Iterable[float | ArrayLike],
    tol: float = 1e-10,
) -> tuple[bool, float]:
    """Verify absorption-probability invariance for the supplied deformations."""
    Q0, R0, _ = deloop(Q, R)
    B0 = absorption_probabilities(Q0, R0)

    max_error = 0.0
    for alpha in alphas:
        Q_alpha, R_alpha = alpha_deform(Q, R, alpha)
        B_alpha = absorption_probabilities(Q_alpha, R_alpha)
        error = float(np.max(np.abs(B_alpha - B0)))
        max_error = max(max_error, error)

    return max_error <= tol, max_error


def verify_statewise_invariance(Q: ArrayLike, R: ArrayLike, tol: float = 1e-10) -> tuple[bool, float]:
    """Verify invariance for representative nonuniform statewise alpha vectors."""
    Q_array, R_array = validate_blocks(Q, R)
    n = Q_array.shape[0]
    alpha_vectors: list[np.ndarray] = [
        np.zeros(n),
        np.full(n, 0.5),
        np.ones(n),
        np.linspace(0.0, 1.0, n),
        np.linspace(1.0, 0.0, n),
    ]
    if n == 3:
        alpha_vectors.append(np.array([0.2, 0.8, 0.4]))

    return verify_invariance(Q_array, R_array, alpha_vectors, tol=tol)
