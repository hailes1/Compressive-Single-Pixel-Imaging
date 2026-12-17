from __future__ import annotations

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def pearson_correlation(
    reference: np.ndarray,
    reconstruction: np.ndarray,
) -> float:
    """Calculate Pearson correlation between corresponding image pixels.

    Args:
        reference: Reference image.
        reconstruction: Reconstructed image with the same shape.

    Returns:
        The Pearson correlation coefficient of the flattened images.

    Raises:
        ValueError: If image shapes differ or either image is constant.
    """
    if reference.shape != reconstruction.shape:
        raise ValueError("Reference and reconstruction must have the same shape")

    centered_reference = reference.ravel() - np.mean(reference)
    centered_reconstruction = reconstruction.ravel() - np.mean(reconstruction)
    denominator = (
        np.linalg.norm(centered_reference)
        * np.linalg.norm(centered_reconstruction)
    )
    if denominator == 0.0:
        raise ValueError("Pearson correlation is undefined for constant images")

    return float(np.dot(centered_reference, centered_reconstruction) / denominator)


def compute_image_metrics(
    reference: np.ndarray,
    reconstruction: np.ndarray,
) -> dict[str, float]:
    """Calculate image-quality metrics for a reconstruction.

    Args:
        reference: Reference grayscale image.
        reconstruction: Reconstructed grayscale image.

    Returns:
        A mapping containing SSIM, PSNR, and Pearson correlation.
    """
    return {
        "ssim": float(
            structural_similarity(reference, reconstruction, data_range=1.0)
        ),
        "psnr": float(
            peak_signal_noise_ratio(reference, reconstruction, data_range=1.0)
        ),
        "pearson": pearson_correlation(reference, reconstruction),
    }
