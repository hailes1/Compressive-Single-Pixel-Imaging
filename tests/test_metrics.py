import numpy as np
import pytest

from metrics import compute_image_metrics, pearson_correlation


def test_pearson_correlation_for_linear_and_inverse_images() -> None:
    reference = np.array([[0.0, 0.5], [0.25, 1.0]])

    assert pearson_correlation(reference, 2.0 * reference + 1.0) == pytest.approx(1.0)
    assert pearson_correlation(reference, -reference) == pytest.approx(-1.0)


def test_pearson_correlation_rejects_undefined_inputs() -> None:
    image = np.array([[0.0, 1.0], [0.5, 0.25]])

    with pytest.raises(ValueError, match="same shape"):
        pearson_correlation(image, np.zeros((4,)))

    with pytest.raises(ValueError, match="undefined for constant"):
        pearson_correlation(image, np.ones_like(image))


def test_compute_image_metrics_returns_all_metrics() -> None:
    reference = np.linspace(0.0, 0.8, 64).reshape(8, 8)
    reconstruction = reference * 0.9 + 0.05

    metrics = compute_image_metrics(reference, reconstruction)

    assert set(metrics) == {"ssim", "psnr", "pearson"}
    assert metrics["ssim"] < 1.0
    assert metrics["psnr"] > 0.0
    assert metrics["pearson"] == pytest.approx(1.0)
