from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse.linalg import LinearOperator
from skimage.color import rgb2gray
from skimage.data import camera
from skimage.io import imread
from skimage.transform import resize

from metrics import compute_image_metrics
from orders import orderings_for_size
from reconstruction import tv_admm_reconstruction
from spi.operators import hadamard_sensing_operator


ORDER_LABELS = {
    "cc": "CC (proxy)",
    "as": "Ascending scale (AS)",
    "tg": "Total gradient (TG)",
    "ai": "Ascending inertia (AI)",
}
MetricRecord = dict[str, int | float | str]


def load_image(name: str, size: int) -> np.ndarray:
    """Load and resize a benchmark image to grayscale.

    Args:
        name: ``camera`` for the built-in image or ``boat`` for the local
            ``data/raw/boat.png`` image.
        size: Positive side length of the square output image.

    Returns:
        A float64 grayscale image with shape ``(size, size)``.

    Raises:
        FileNotFoundError: If the requested Boat image is unavailable.
        ValueError: If the image name is unknown or the output size is not
            positive.
    """
    if size <= 0:
        raise ValueError("Image size must be positive")
    if name == "camera":
        image = camera()
    elif name == "boat":
        # Boat is an externally supplied replacement rather than a built-in skimage image.
        boat_path = Path("data/raw/boat.png")
        if not boat_path.exists():
            raise FileNotFoundError(
                "Place a 512x512-or-larger Boat ground-truth image at "
                "data/raw/boat.png"
            )
        image = imread(boat_path)
    else:
        raise ValueError(f"Unknown built-in image: {name}")
    if image.ndim == 3:
        image = rgb2gray(image)
    image = resize(image, (size, size), anti_aliasing=True)
    return np.asarray(image, dtype=np.float64)


def add_measurement_noise(
    measurements: np.ndarray,
    noise_level: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add relative Gaussian noise to a measurement vector.

    The noise standard deviation is ``noise_level`` times the mean absolute
    measurement value. A zero level returns a copy without consuming RNG
    state.

    Args:
        measurements: Noiseless measurement values.
        noise_level: Finite, non-negative relative noise level.
        rng: NumPy random generator controlling the noise realization.

    Returns:
        A noisy measurement vector, or a copy when the level is zero.

    Raises:
        ValueError: If the noise level is negative or non-finite.
    """
    if not np.isfinite(noise_level) or noise_level < 0:
        raise ValueError("Noise level must be finite and non-negative")
    if noise_level == 0:
        return measurements.copy()
    # Relative noise keeps the perturbation scale tied to the acquired pattern values.
    scale = noise_level * np.mean(np.abs(measurements))
    return measurements + scale * rng.standard_normal(measurements.shape)


def run_one(
    image: np.ndarray,
    sensing_operator: LinearOperator,
    measurements: np.ndarray,
    order_name: str,
    sampling_ratio: float,
    noise_level: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, MetricRecord]:
    """Reconstruct one image condition and calculate its quality metrics.

    Args:
        image: Reference grayscale image.
        sensing_operator: Matrix-free operator for the selected Hadamard rows.
        measurements: Noiseless measurements for this operator.
        order_name: Ordering code used to label this condition.
        sampling_ratio: Fraction of measurements retained.
        noise_level: Relative Gaussian noise level.
        rng: Random generator used for measurement noise.

    Returns:
        A clipped reconstruction and its order, sampling, and quality metrics.

    Raises:
        RuntimeError: If an iterative reconstruction solve fails to converge.
    """
    noisy = add_measurement_noise(measurements, noise_level, rng)

    reconstruction = tv_admm_reconstruction(
        sensing_operator,
        noisy,
        image.shape,
    )
    reconstruction = np.clip(reconstruction, 0.0, 1.0)

    metrics = {
        "order": order_name,
        "order_label": ORDER_LABELS[order_name],
        "sampling_ratio": sampling_ratio,
        "noise_level": noise_level,
        "measurement_count": measurements.size,
        **compute_image_metrics(image, reconstruction),
    }
    return reconstruction, metrics


def main() -> None:
    """Run configured image/order conditions and save results.

    The quick mode uses a smaller image, four sampling ratios, and two repeats.
    The standard mode uses the configured default size and sampling schedule.
    The random seed is shared across conditions for reproducible noise draws.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("results/simulation"))
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=202203)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.quick:
        # Quick mode is a 32-by-32 smoke benchmark for fast development checks.
        effective_size = 32
        sampling_ratios = [0.01, 0.05, 0.10, 0.20]
        repeats = 2
    else:
        # Full mode follows the paper-scale image size and sampling schedule.
        effective_size = args.size
        sampling_ratios = [
            0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07,
            0.08, 0.09, 0.10, 0.11, 0.20,
        ]
        repeats = 5
    # Calculate each row permutation once: it depends on image size, not on
    # sampling ratio, measurement noise, or repeat.
    orderings = orderings_for_size(effective_size)
    # A single seeded generator makes the noise realization and order comparisons reproducible.
    rng = np.random.default_rng(args.seed)
    noise_levels = [0.0, 0.1, 0.5]

    records = []
    image_names = ["camera"]
    if Path("data/raw/boat.png").exists():
        image_names.append("boat")
    for image_name in image_names:
        image = load_image(image_name, effective_size)
        # Fortran order makes a flattened vector correspond to row-major reshaping in the TV model.
        image_vector = image.reshape(-1, order="F")
        for order_name, permutation in orderings.items():
            for sampling_ratio in sampling_ratios:
                # Only the shortest prefix needed for this budget is passed to the sensing operator.
                measurement_count = max(1, round(sampling_ratio * image.size))
                sensing_operator = hadamard_sensing_operator(
                    permutation[:measurement_count],
                    image.size,
                )
                # Shared noiseless measurements allow all noise levels and repeats to use the same signal.
                measurements = sensing_operator @ image_vector
                for noise_level in noise_levels:
                    # Zero noise is deterministic, so it needs one reconstruction rather than repeated solves.
                    condition_repeats = 1 if noise_level == 0.0 else repeats
                    for repeat in range(condition_repeats):
                        reconstruction, metrics = run_one(
                            image,
                            sensing_operator,
                            measurements,
                            order_name,
                            sampling_ratio,
                            noise_level,
                            rng,
                        )
                        records.append(
                            {
                                **metrics,
                                "image": image_name,
                                "repeat": repeat,
                            }
                        )
                        if repeat == 0:
                            filename = (
                                f"{image_name}_{order_name}_SR_{round(sampling_ratio * 100)}"
                                f"_c_{noise_level}.png"
                            )
                            plt.imsave(args.output_dir / filename, reconstruction, cmap="gray")
                    if noise_level == 0.0:
                        # Preserve the CSV repeat schema while avoiding duplicate
                        # reconstructions, so noiseless standard deviations remain zero.
                        records.extend(
                            {
                                **metrics,
                                "image": image_name,
                                "repeat": repeat,
                            }
                            for repeat in range(1, repeats)
                        )

    frame = pd.DataFrame(records)
    frame.to_csv(args.output_dir / "metrics.csv", index=False)
    summary = (
        frame.groupby(
            ["image", "order", "order_label", "sampling_ratio", "noise_level"]
        )
        .agg(
            {
                "ssim": ["mean", "std"],
                "psnr": ["mean", "std"],
                "pearson": ["mean", "std"],
            }
        )
        .reset_index()
    )
    summary.columns = [
        "_".join(filter(None, column)).rstrip("_")
        for column in summary.columns.to_flat_index()
    ]
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    print(f"Wrote {len(frame)} reconstruction records to {args.output_dir}")


if __name__ == "__main__":
    main()
