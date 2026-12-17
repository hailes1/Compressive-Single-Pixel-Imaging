import numpy as np
from skimage.feature import graycomatrix, graycoprops

from orders.orders import (
    ascending_inertia,
    ascending_scale,
    cake_cutting,
    orderings_for_size,
    total_gradient,
)


def hadamard(n: int) -> np.ndarray:
    """Build a Sylvester-Hadamard matrix.

    Args:
        n: Matrix dimension, which must be a power of two.

    Returns:
        A float64 Hadamard matrix.
    """
    h = np.array([[1]], dtype=float)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def test_hadamard_rows_are_orthogonal() -> None:
    h = hadamard(16)
    assert np.allclose(h @ h.T, 16 * np.eye(16))


def test_orders_are_complete_permutations() -> None:
    h = hadamard(16)
    for order in (cake_cutting, total_gradient, ascending_inertia, ascending_scale):
        result = order(h)
        assert sorted(result.tolist()) == list(range(16))


def test_cc_and_tg_have_distinct_proxy_permutations() -> None:
    h = hadamard(16)
    cc = cake_cutting(h)
    tg = total_gradient(h)

    assert not np.array_equal(cc, tg)


def test_matrix_free_orderings_match_dense_reference() -> None:
    for size in (2, 4, 8):
        h = hadamard(size * size)
        expected = {
            "cc": cake_cutting(h),
            "tg": total_gradient(h),
            "ai": ascending_inertia(h),
            "as": ascending_scale(h),
        }

        actual = orderings_for_size(size)
        assert set(actual) == set(expected)
        for name, permutation in expected.items():
            np.testing.assert_array_equal(actual[name], permutation)


def test_ascending_inertia_is_sorted_by_glcm_contrast() -> None:
    size = 8
    h = hadamard(size * size)
    patterns = (h.reshape(h.shape[0], size, size, order="F") > 0).astype(
        np.uint8
    )
    contrast = np.empty(h.shape[0])
    for index, pattern in enumerate(patterns):
        glcm = graycomatrix(
            pattern,
            distances=[1],
            angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
            levels=2,
            symmetric=False,
            normed=True,
        )
        contrast[index] = graycoprops(glcm, "contrast").mean()

    ordered_contrast = contrast[ascending_inertia(h)]
    assert np.all(np.diff(ordered_contrast) >= -1e-12)
