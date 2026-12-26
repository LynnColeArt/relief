"""Plot B5/B6 contrasts from the paired bootstrap summary."""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt


def plot(folder):
    with (folder / "summary.csv").open() as f:
        rows = {row["metric"]: row for row in csv.DictReader(f)}
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2))
    fig.subplots_adjust(left=0.19, right=0.98, bottom=0.24, top=0.69, wspace=0.22)
    ink = "#19334a"
    fig.text(
        0.045,
        0.88,
        "What does structural feedback improve?",
        weight="bold",
        size=19,
        color=ink,
    )
    fig.text(
        0.045,
        0.79,
        "Paired change from B4   /   Positive values favor the new method   /   95% bootstrap intervals",
        size=11,
        color=ink,
    )
    contrasts = [
        ("b5_vs_base", "B5   Shapes"),
        ("repeat_vs_base", "Repeat   No shapes"),
        ("b6_vs_base", "B6   Joint"),
    ]
    for ax, (metric, title, factor) in zip(
        axes,
        [
            ("global_r", "Head depth correlation", 1000),
            ("curvature", "Facial Laplacian correlation", 1000),
            ("resize", "Reduction in resize error", -1000),
        ],
    ):
        ax.axvline(0, color="#8297a5", ls="--", lw=1)
        row = rows[metric]
        for j, (contrast, _) in enumerate(contrasts):
            delta, lo, hi = [
                factor * float(row[contrast + "_" + suffix])
                for suffix in ("delta", "low", "high")
            ]
            color = ["#4968a4", "#77658d", "#007768"][j]
            ax.plot([lo, hi], [j, j], lw=2.5, color=color)
            ax.scatter(delta, j, s=55, zorder=3, color=color)
            ax.annotate(
                f"{delta:+.2f}",
                (delta, j),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                color=color,
                weight="bold",
            )
        ax.spines[:].set_visible(False)
        ax.set_ylim(2.5, -0.8)
        ax.set_yticks(
            range(3), [label for _, label in contrasts] if ax is axes[0] else [""] * 3
        )
        ax.tick_params(length=0, colors=ink)
        ax.set_title(title, size=11, color=ink, weight="bold")
    fig.text(
        0.045,
        0.065,
        "All differences × 1,000.   Depth and Laplacian use 312 views grouped by 92 identities.   Resize error uses 284 reference images.",
        color=ink,
        size=10,
    )
    fig.savefig(folder / "comparison.png", dpi=165)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
