import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from skimage.data import camera
from skimage.transform import resize


ROOT = Path(__file__).resolve().parents[1]
ORDER_LABELS = {
    "cc": "CC (proxy)",
    "as": "Ascending scale (AS)",
    "tg": "Total gradient (TG)",
    "ai": "Ascending inertia (AI)",
}
COLORS = {
    "cc": "#9467bd",
    "as": "#d62728",
    "tg": "#1f77b4",
    "ai": "#2ca02c",
}


def plot_metric_curves(summary: pd.DataFrame, figures_dir: Path) -> None:
    """Plot SSIM, PSNR, and Pearson correlation for each noise level.

    Args:
        summary: Per-condition means and standard deviations from the
            simulation summary CSV.
    """
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 3, figsize=(12, 10), sharex=True)
    metric_specs = [
        ("ssim", "SSIM", (0.0, 1.0)),
        ("psnr", "PSNR (dB)", None),
        ("pearson", "Pearson r", (-1.0, 1.0)),
    ]

    # Columns represent noise regimes and rows represent quality metrics.
    for row, (metric, ylabel, ylim) in enumerate(metric_specs):
        for column, noise in enumerate(sorted(summary["noise_level"].unique())):
            axis = axes[row, column]
            subset = summary[summary["noise_level"] == noise]
            for order in ORDER_LABELS:
                group = subset[subset["order"] == order].sort_values("sampling_ratio")
                x = group["sampling_ratio"].to_numpy() * 100
                mean = group[f"{metric}_mean"].to_numpy()
                std = group[f"{metric}_std"].fillna(0).to_numpy()
                axis.errorbar(
                    x,
                    mean,
                    yerr=std,
                    label=ORDER_LABELS[order],
                    color=COLORS[order],
                    marker="o",
                    linewidth=1.7,
                    markersize=4,
                    capsize=2,
                )
            axis.set_title(f"Noise level c = {noise:g}")
            axis.set_ylabel(ylabel)
            axis.set_xticks([1, 5, 10, 20])
            axis.grid(True, alpha=0.25)
            if ylim is not None:
                axis.set_ylim(*ylim)

    for axis in axes[-1, :]:
        axis.set_xlabel("Sampling ratio (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Reconstruction quality by sampling ratio and ordering", y=0.99)
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    fig.savefig(figures_dir / "metrics_by_condition.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_reconstruction_examples(results_dir: Path, figures_dir: Path) -> None:
    """Plot the reference image and noiseless 20% reconstructions.

    Raises:
        FileNotFoundError: If any required order reconstruction is missing.
    """
    figures_dir.mkdir(parents=True, exist_ok=True)
    orders = ["cc", "as", "tg", "ai"]
    reconstructions = []
    for order in orders:
        path = results_dir / f"camera_{order}_SR_20_c_0.0.png"
        if not path.exists():
            raise FileNotFoundError(f"Missing reconstruction image: {path}")
        reconstructions.append(plt.imread(path))

    original = resize(
        camera(),
        reconstructions[0].shape[:2],
        anti_aliasing=True,
    )
    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    images = [original, *reconstructions]
    titles = ["Reference", *(ORDER_LABELS[order] for order in orders)]
    for axis, image, title in zip(axes.flat, images, titles):
        axis.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axis.set_title(title)
        axis.set_axis_off()
    axes.flat[-1].set_axis_off()

    fig.suptitle("Noiseless reconstructions (20% sampling)")
    fig.tight_layout()
    fig.savefig(
        figures_dir / "reconstruction_examples.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    """Load simulation results and regenerate report figures.

    Raises:
        FileNotFoundError: If the summary CSV or a required reconstruction is
            missing.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "results" / "simulation",
        help="Directory containing metrics, summary, and reconstruction PNGs",
    )
    args = parser.parse_args()
    figures_dir = args.results_dir / "figures"
    summary_path = args.results_dir / "summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing simulation summary: {summary_path}")
    summary = pd.read_csv(summary_path)
    plot_metric_curves(summary, figures_dir)
    plot_reconstruction_examples(args.results_dir, figures_dir)
    print(f"Wrote report figures to {figures_dir}")


if __name__ == "__main__":
    main()
