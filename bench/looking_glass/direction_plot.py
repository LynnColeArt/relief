"""Plot the fixed-stencil and directional controls from directions.py."""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(sys.argv[1])
with (root / "directions.csv").open() as f:
    results = list(csv.DictReader(f))
with (root / "stencils.csv").open() as f:
    kernels = [r for r in csv.DictReader(f) if r["case"] == "light_4"]
ink = "#162a39"
plt.rcParams.update(
    {
        "font.size": 11,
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
fig = plt.figure(figsize=(11, 8))
fig.text(0.055, 0.945, "What the six attention heads read", size=20, weight="bold")
fig.text(
    0.055,
    0.90,
    "Each square shows attention around a query patch (+), averaged over interior positions on a sphere lit from below.",
)
for i, k in enumerate(kernels):
    ax = fig.add_axes([0.055 + 0.154 * i, 0.688, 0.125, 0.15])
    a = np.array(
        [float(k[f"d{x}_{y}"]) for y in range(-3, 4) for x in range(-3, 4)]
    ).reshape(7, 7)
    ax.imshow(a, cmap="magma", interpolation="nearest", vmin=0, vmax=a.max())
    ax.scatter(3, 3, marker="+", s=75, color="#aaffed", lw=1.5)
    ax.axis("off")
    ax.set_title(f"Block {k['block']} · H{k['head']}", size=10)
    ax.text(
        0.5, -0.16, f"Peak {a.max():.0%}", ha="center", transform=ax.transAxes, size=10
    )
fig.text(
    0.055, 0.587, "Restoring the direction restores the dome", size=16, weight="bold"
)
d = np.load(root / "light_4.npz")
for i, (name, title) in enumerate(
    [
        ("native", "Original"),
        ("gaussian", "Gaussian"),
        ("shift", "One step"),
        ("reverse", "Reversed"),
    ]
):
    a = d[name]
    m = d["mask"]
    ax = fig.add_axes([0.045 + 0.235 * i, 0.282, 0.207, 0.225])
    ax.imshow(np.ma.masked_where(~m, a), cmap="viridis")
    ax.set(xlim=(80, 438), ylim=(438, 80))
    ax.axis("off")
    r = np.corrcoef(d["truth"][m], a[m])[0, 1]
    ax.set_title(f"{title}   {r:+.3f}", size=11)
ax = fig.add_axes([0.09, 0.083, 0.84, 0.132])
for key, color, label in [
    ("native", "#173c76", "Original"),
    ("gaussian", "#d64d20", "Gaussian"),
    ("shift", "#0a9485", "One step"),
    ("reverse", "#8055ae", "Reversed"),
]:
    y = [
        float(row["truth_r"])
        for row in results
        if row["case"].startswith("light_") and row["mode"] == key
    ]
    ax.plot(
        np.arange(16) * 22.5,
        y,
        marker="o",
        lw=1.6,
        ms=4,
        color=color,
        label=label,
        ls="--" if key == "native" else "-",
    )
ax.set(
    xlim=(-3, 341),
    xticks=np.arange(0, 338, 45),
    ylim=(-0.9, 1.15),
    yticks=[-0.5, 0, 0.5, 1],
    ylabel="Depth r",
    xlabel="Light azimuth (degrees)",
)
ax.grid(axis="y", alpha=0.25)
ax.legend(loc="center", bbox_to_anchor=(0.5, 1.25), framealpha=0.95, fontsize=9, ncol=4)
fig.savefig(root / "directions.png", dpi=150)
