from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import LinearOperator


def _fwht(vector: np.ndarray) -> np.ndarray:
    """Apply the unnormalized fast Walsh-Hadamard transform.

    Args:
        vector: Non-empty one-dimensional vector whose length is a power of
            two.

    Returns:
        The transformed vector as float64 values.

    Raises:
        ValueError: If the input is empty, not one-dimensional, or its length
            is not a power of two.
    """
    transformed = np.asarray(vector, dtype=np.float64).copy()
    if transformed.ndim != 1 or transformed.size == 0:
        raise ValueError("FWHT input must be a non-empty one-dimensional vector")
    if transformed.size & (transformed.size - 1):
        raise ValueError("FWHT input length must be a power of two")

    width = 1
    while width < transformed.size:
        # Combine disjoint halves: the first block receives sums and the second receives differences.
        blocks = transformed.reshape(-1, 2 * width)
        left = blocks[:, :width].copy()
        right = blocks[:, width:].copy()
        blocks[:, :width] = left + right
        blocks[:, width:] = left - right
        width *= 2
    return transformed


def hadamard_sensing_operator(
    row_indices: np.ndarray,
    pixel_count: int,
) -> LinearOperator:
    """Create a matrix-free operator for selected Hadamard rows.

    Args:
        row_indices: Unique row indices to measure.
        pixel_count: Hadamard matrix dimension and input vector length.

    Returns:
        A SciPy ``LinearOperator`` with forward and adjoint FWHT operations.

    Raises:
        TypeError: If row indices are not integers.
        ValueError: If the dimension is not a positive power of two or row
            indices are empty, repeated, or outside the matrix.
    """
    indices = np.asarray(row_indices)
    if indices.ndim != 1 or indices.size == 0:
        raise ValueError("At least one one-dimensional row index is required")
    if not np.issubdtype(indices.dtype, np.integer):
        raise TypeError("Hadamard row indices must be integers")
    indices = indices.astype(np.int64, copy=False)
    if pixel_count <= 0 or pixel_count & (pixel_count - 1):
        raise ValueError("Hadamard dimension must be a positive power of two")
    if np.any(indices < 0) or np.any(indices >= pixel_count):
        raise ValueError("Hadamard row indices must be within the matrix")
    if np.unique(indices).size != indices.size:
        raise ValueError("Hadamard row indices must be unique")

    def matvec(image: np.ndarray) -> np.ndarray:
        """Select requested row coefficients from the image transform."""
        return _fwht(image)[indices]

    def rmatvec(measurements: np.ndarray) -> np.ndarray:
        """Scatter measurements and apply the self-adjoint Hadamard transform."""
        coefficients = np.zeros(pixel_count, dtype=np.float64)
        coefficients[indices] = measurements
        return _fwht(coefficients)

    return LinearOperator(
        shape=(indices.size, pixel_count),
        matvec=matvec,
        rmatvec=rmatvec,
        dtype=np.float64,
    )
