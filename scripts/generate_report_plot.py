from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = ROOT / "results/simulation/summary.csv"
OUTPUT_PATH = ROOT / "results/simulation/ssim_summary.png"
ORDER_LABELS = {
    "cc": "CC (proxy)",
    "as": "AS",
    "tg": "TG",
    "ai": "AI",
}


def main() -> None:
    """Plot noiseless mean SSIM against sampling ratio for each order."""
    frame = pd.read_csv(SUMMARY_PATH)
    # This is the quick-validation view; noisy conditions are covered by the detailed report.
    frame = frame[frame["noise_level"] == 0.0]
    frame = frame[frame["order"].isin(ORDER_LABELS)]

    plt.figure(figsize=(8, 5))
    for order, group in frame.groupby("order"):
        group = group.sort_values("sampling_ratio")
        plt.plot(
            group["sampling_ratio"] * 100,
            group["ssim_mean"],
            marker="o",
            label=ORDER_LABELS[order],
        )
    plt.xlabel("Sampling ratio (%)")
    plt.ylabel("Mean SSIM")
    plt.title("Quick Validation: No-Noise SSIM")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=180)
    plt.close()


if __name__ == "__main__":
    main()
