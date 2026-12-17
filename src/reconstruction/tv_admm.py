from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import LinearOperator, aslinearoperator, cg


@lru_cache(maxsize=8)
def _finite_difference(shape: tuple[int, int]) -> csr_matrix:
    """Build a cached forward finite-difference matrix.

    Args:
        shape: Image dimensions in ``(height, width)`` order.

    Returns:
        A sparse matrix of horizontal and vertical forward differences.

    Raises: 
        ValueError: If either image dimension is not positive.
    """
    h, w = shape
    if h <= 0 or w <= 0:
        raise ValueError("Image dimensions must be positive")
    pixel_count = h * w
    rows = []
    columns = []
    values = []
    row_index = 0
    for y in range(h): 
        for x in range(w):
            # Fortran-flat indexing is used consistently with image.reshape(..., order="F").
            index = y + x * h
            if x + 1 < w:
                rows.extend([row_index, row_index])
                columns.extend([index, index + h])
                values.extend([-1.0, 1.0])
                row_index += 1
            if y + 1 < h:
                rows.extend([row_index, row_index])
                columns.extend([index, index + 1])
                values.extend([-1.0, 1.0])
                row_index += 1

    return coo_matrix(
        (values, (rows, columns)),
        shape=(row_index, pixel_count),
    ).tocsr()


def tv_admm_reconstruction(
    sensing_matrix: np.ndarray | csr_matrix | LinearOperator,
    measurements: np.ndarray,
    shape: tuple[int, int],
    rho: float = 1.0,
    max_iterations: int = 200,
) -> np.ndarray:
    """Reconstruct an image using total-variation ADMM.

    The normal system is applied as a ``LinearOperator``, avoiding formation
    of a dense Gram matrix for dense, sparse, or operator-based sensing inputs.

    Args:
        sensing_matrix: Measurement operator with shape ``(measurements,
            pixels)``.
        measurements: Measured values, flattened to match operator rows.
        shape: Reconstructed image dimensions in ``(height, width)`` order.
        rho: Positive ADMM penalty parameter.
        max_iterations: Maximum number of ADMM iterations.

    Returns:
        The reconstructed image in Fortran pixel order.

    Raises:
        ValueError: If image dimensions, penalty, iteration count, operator
            width, or measurement count is invalid.
        RuntimeError: If an initial or ADMM conjugate-gradient solve fails.
    """
    h, w = shape
    pixel_count = h * w
    if h <= 0 or w <= 0:
        raise ValueError("Image dimensions must be positive")
    if not np.isfinite(rho) or rho <= 0:
        raise ValueError("ADMM penalty rho must be finite and positive")
    if max_iterations < 1:
        raise ValueError("ADMM iteration count must be positive")
    operator = aslinearoperator(sensing_matrix)
    if operator.shape[1] != pixel_count:
        raise ValueError("Sensing operator width must match the image size")
    measurements = np.asarray(measurements, dtype=np.float64).reshape(-1)
    if operator.shape[0] != measurements.size:
        raise ValueError("Measurement count must match the sensing operator")

    d = _finite_difference(shape)
    dt = d.T
    # The adjoint of A applied to measurements supplies the data term used by every CG system.
    rhs_base = operator.rmatvec(measurements)

    def apply_normal_system(vector: np.ndarray) -> np.ndarray:
        """Apply A.T @ A + rho * D.T @ D without forming the products."""
        return operator.rmatvec(operator.matvec(vector)) + rho * (
            dt @ (d @ vector)
        )

    system = LinearOperator(
        (pixel_count, pixel_count),
        matvec=apply_normal_system,
        dtype=np.float64,
    )

    x, info = cg(
        system,
        rhs_base,
        x0=np.zeros(pixel_count, dtype=np.float64),
        rtol=1e-7,
    )
    if info != 0:
        raise RuntimeError(
            f"initial conjugate-gradient solve failed with info={info}"
        )

    z = d @ x
    u = np.zeros_like(z)

    for _ in range(max_iterations):
        # z and u are the scaled dual variables for the split x and Dx variables.
        rhs = rhs_base + rho * dt @ (z - u)
        x_new, info = cg(system, rhs, x0=x, rtol=1e-7)
        if info != 0:
            raise RuntimeError(
                f"conjugate-gradient solve failed with info={info}"
            )
        residual = d @ x_new + u
        threshold = 1.0 / rho
        # Soft-thresholding is the closed-form TV shrinkage step in this ADMM split.
        z = np.sign(residual) * np.maximum(np.abs(residual) - threshold, 0.0)
        u = u + d @ x_new - z
        if np.linalg.norm(x_new - x) / max(np.linalg.norm(x_new), 1e-12) < 1e-5:
            x = x_new
            break
        x = x_new

    return x.reshape((h, w), order="F")
