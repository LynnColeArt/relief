"""Visualize sensitivity and edge interventions without exporting private images."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from transport_stats import HEADS, SIDES, col, paired, read


def plot(root):
    avg = np.load(root / "sensitivity.npy").mean(0)
    sens = paired(read(root, "sensitivity"), "head", HEADS)
    data = paired(read(root, "edges"), "edge", ["facing", "opposite"])
    a, b = ([r for r in rows if r["case"].startswith("ref_")] for rows in data.values())
    ink = "#172936"
    teal = "#008775"
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.titlecolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
        }
    )
    fig = plt.figure(figsize=(11.5, 6.4))
    fig.text(
        0.05,
        0.927,
        "The six heads are most sensitive to the facing edge",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.05,
        0.866,
        "Each 14 × 14 square is the source patch. Brackets mark the three pixels nearest the query. Brighter means more sensitive.",
    )
    for i, (mat, key, side, direction) in enumerate(
        zip(
            avg,
            HEADS,
            SIDES,
            ["right", "left", "down", "up", "left", "right"],
            strict=True,
        )
    ):
        ax = fig.add_axes([0.054 + i * 0.155, 0.53, 0.13, 0.235])
        ax.imshow(mat, cmap="magma", vmin=0, vmax=mat.max(), interpolation="nearest")
        xs = [-1.2, -1.2, 1.5, 1.5]
        ys = [-1, 14, 14, -1]
        x = np.array(xs if side in ["left", "right"] else ys)
        y = np.array(ys if side in ["left", "right"] else xs)
        if side == "right":
            x = 13 - x
        if side == "bottom":
            y = 13 - y
        ax.plot(
            [x[3], x[0], x[1], x[2]], [y[3], y[0], y[1], y[2]], color="#27c4af", lw=2
        )
        ax.set(xlim=(-2, 15), ylim=(15, -2))
        ax.axis("off")
        ax.set_title(f"{key}   ·   reads {direction}", weight="bold", fontsize=10)
        ax.text(
            0.5,
            -0.09,
            f"{col(sens[key], side).mean():.1%}",
            ha="center",
            transform=ax.transAxes,
            weight="bold",
            size=12,
            color=teal,
        )
    fig.text(
        0.05,
        0.44,
        "Percentages give the facing strip’s share of total squared sensitivity across the image, averaged over 32 crops.",
        fontsize=10,
    )
    ax = fig.add_axes([0.082, 0.115, 0.385, 0.23])
    for i, key in enumerate(HEADS):
        ratio = col(a, key) / col(b, key)
        q, m, p = np.percentile(ratio, [25, 50, 75])
        ax.plot([i, i], [q, p], color=teal, lw=4)
        ax.scatter(i, m, color=ink, zorder=5, s=25)
    ax.axhline(1, color="#aaa", ls="--")
    ax.set(
        xticks=range(6),
        xticklabels=HEADS,
        xlim=(-0.5, 5.5),
        ylabel="RMS ratio",
        xlabel="Block.head",
    )
    ax.set_title("Change in each projected value", loc="left", weight="bold")
    ax = fig.add_axes([0.565, 0.115, 0.385, 0.23])
    r = col(a, "rmse") / col(b, "rmse")
    ax.hist(np.log2(r), bins=np.arange(-5, 6.5, 0.25), color=teal)
    ax.axvline(0, color=ink, ls="--")
    ax.set(
        xlim=(-4, 5),
        xticks=[-4, -2, 0, 2, 4],
        xticklabels=["1/16", "1/4", "1", "4", "16"],
        ylabel="Crops",
        xlabel="Facing / opposite depth RMSE",
    )
    ax.set_title(
        f"Depth changed more on {sum(r > 1)} of {len(r)} crops",
        loc="left",
        weight="bold",
    )
    fig.text(
        0.05,
        0.015,
        "Left    Median and middle 50% of facing / opposite ratios.     Right    All six heads perturbed together. A ratio of 1 means equal impact.",
        size=9,
    )
    fig.savefig(root / "transport.png", dpi=155)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
