import numpy as np
import pytest

from spi.simulate import add_measurement_noise


def test_zero_noise_preserves_rng_state_and_returns_copy() -> None:
    measurements = np.array([1.0, -2.0, 3.0])
    rng = np.random.default_rng(42)
    expected_rng = np.random.default_rng(42)

    result = add_measurement_noise(measurements, 0.0, rng)

    np.testing.assert_array_equal(result, measurements)
    assert not np.shares_memory(result, measurements)
    assert rng.standard_normal() == expected_rng.standard_normal()


def test_measurement_noise_is_seed_deterministic() -> None:
    measurements = np.array([1.0, -2.0, 3.0])

    first = add_measurement_noise(
        measurements,
        0.1,
        np.random.default_rng(2026),
    )
    second = add_measurement_noise(
        measurements,
        0.1,
        np.random.default_rng(2026),
    )

    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("noise_level", [-0.1, np.nan, np.inf])
def test_invalid_measurement_noise_is_rejected(noise_level: float) -> None:
    with pytest.raises(ValueError, match="Noise level must be finite"):
        add_measurement_noise(
            np.array([1.0, 2.0]),
            noise_level,
            np.random.default_rng(42),
        )
