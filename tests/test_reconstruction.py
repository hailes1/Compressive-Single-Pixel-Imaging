import numpy as np
import pytest

import reconstruction.tv_admm as tv_admm_module
from reconstruction import tv_admm_reconstruction


def hadamard(n: int) -> np.ndarray:
    """Build a Sylvester-Hadamard matrix.

    Args:
        n: Matrix dimension, which must be a power of two.

    Returns:
        A float64 Hadamard matrix.
    """
    h = np.array([[1]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def test_initial_cg_failure_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    h = hadamard(16)

    monkeypatch.setattr(
        tv_admm_module,
        "cg",
        lambda *args, **kwargs: (np.zeros(16), 1),
    )

    with pytest.raises(RuntimeError, match="initial conjugate-gradient"):
        tv_admm_reconstruction(h[:8], np.ones(8), (4, 4), max_iterations=1)


def test_admm_cg_failure_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    h = hadamard(16)
    calls = 0

    def cg_with_initial_then_failure(
        *args: object,
        **kwargs: object,
    ) -> tuple[np.ndarray, int]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return np.zeros(16), 0
        return np.zeros(16), 1

    monkeypatch.setattr(tv_admm_module, "cg", cg_with_initial_then_failure)

    with pytest.raises(RuntimeError, match="conjugate-gradient solve failed"):
        tv_admm_reconstruction(h[:8], np.ones(8), (4, 4), max_iterations=1)


@pytest.mark.parametrize("rho", [0.0, -1.0, np.nan, np.inf])
def test_nonpositive_or_nonfinite_rho_is_rejected(rho: float) -> None:
    h = hadamard(16)

    with pytest.raises(ValueError, match="rho must be finite and positive"):
        tv_admm_reconstruction(
            h[:8],
            np.ones(8),
            (4, 4),
            rho=rho,
        )


def test_zero_admm_iterations_are_rejected() -> None:
    h = hadamard(16)

    with pytest.raises(ValueError, match="iteration count must be positive"):
        tv_admm_reconstruction(
            h[:8],
            np.ones(8),
            (4, 4),
            max_iterations=0,
        )
