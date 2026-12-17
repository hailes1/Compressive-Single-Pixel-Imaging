import numpy as np
import pytest

from spi.operators import hadamard_sensing_operator


def hadamard(n: int) -> np.ndarray:
    """Build a Sylvester-Hadamard matrix.

    Args:
        n: Matrix dimension, which must be a power of two.

    Returns:
        A float64 Hadamard matrix.
    """
    matrix = np.array([[1.0]])
    while matrix.shape[0] < n:
        matrix = np.block(
            [[matrix, matrix], [matrix, -matrix]]
        )
    return matrix


def test_selected_hadamard_operator_matches_dense_forward_and_adjoint() -> None:
    matrix = hadamard(16)
    rows = np.array([3, 0, 9, 15, 5])
    operator = hadamard_sensing_operator(rows, matrix.shape[1])
    image = np.arange(16, dtype=np.float64)
    measurements = np.linspace(-1.0, 1.0, rows.size)

    np.testing.assert_allclose(operator @ image, matrix[rows] @ image)
    np.testing.assert_allclose(
        operator.rmatvec(measurements),
        matrix[rows].T @ measurements,
    )


def test_hadamard_operator_rejects_noninteger_row_indices() -> None:
    with pytest.raises(TypeError, match="row indices must be integers"):
        hadamard_sensing_operator(np.array([0.5, 1.5]), 16)
