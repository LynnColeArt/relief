"""Summarize the group interventions and signed wave probes."""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(sys.argv[1])


def rows(name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


group = rows("group.csv")
sweep = rows("subsets.csv")
read = rows("readout.csv")
ink = "#182631"
blue = "#2360a1"
orange = "#bd4727"
teal = "#00846e"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#b3bcc1",
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.titlecolor": ink,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
    }
)
fig = plt.figure(figsize=(11, 7.1))
fig.text(
    0.055,
    0.93,
    "Six local filters break recovery under light from below",
    size=20,
    weight="bold",
)
fig.text(
    0.055,
    0.884,
    "Depth Anything V2 Small    /    Same spherical surface, different light directions    /    Higher correlation is better",
    size=11,
)
for i, key in enumerate(["sphere", "relit"]):
    data = np.load(root / (key + ".npz"))
    for j, a in enumerate(
        [data["input"], data["network"], np.load(root / (key + "_local.npy"))]
    ):
        ax = fig.add_axes([0.05 + j * 0.15, 0.494 - i * 0.28, 0.15, 0.23])
        if j:
            m = data["mask"]
            r = np.corrcoef(a[m], data["truth"][m])[0, 1]
            ax.imshow(np.ma.masked_where(~m, a), cmap="viridis")
            ax.text(
                0.5,
                -0.04,
                f"r = {r:+.3f}",
                ha="center",
                va="top",
                transform=ax.transAxes,
                color=blue if j == 1 else orange,
                weight="bold",
            )
        else:
            ax.imshow(a)
            ax.text(
                0.5,
                -0.04,
                ["225°", "45°"][i],
                ha="center",
                va="top",
                transform=ax.transAxes,
            )
        if not i:
            ax.set_title(["Input", "Original", "Six filters"][j], loc="center", pad=11)
        ax.set(xlim=(72, 446), ylim=(446, 72))
        ax.axis("off")
ax = fig.add_axes([0.565, 0.238, 0.39, 0.51])
for mode, name, color in [
    ("replay", "Original", blue),
    ("uniform", "Uniform average", teal),
    ("local", "Local Gaussian", orange),
]:
    y = [
        float(r["truth_r"])
        for r in group
        if r["mode"] == mode and r["case"].startswith("light_")
    ]
    ax.plot(
        np.arange(17) * 22.5, y + y[:1], color=color, marker="o", ms=4, lw=2, label=name
    )
ax.axhline(0, color=ink, lw=0.8)
ax.set(
    xlim=(0, 360),
    ylim=(-0.8, 1.05),
    xticks=np.arange(0, 361, 90),
    yticks=[-0.5, 0, 0.5, 1],
    xlabel="Light azimuth in degrees",
)
ax.set_title("Depth correlation with the sphere", pad=15)
ax.grid(axis="y", alpha=0.2)
ax.legend(frameon=False, fontsize=9, loc="lower right")
fig.text(
    0.055,
    0.086,
    "Purple is farther and yellow is nearer. Each map uses its own range. The plot repeats 0° at 360°.",
    fontsize=10,
)
fig.text(
    0.055,
    0.047,
    "Only patch aggregation changes. Learned values and downstream layers remain in place.",
    fontsize=10,
)
fig.savefig(root / "sphere-test.png", dpi=155)
fig, axes = plt.subplots(1, 2, figsize=(11, 5.6))
fig.subplots_adjust(left=0.075, right=0.96, wspace=0.27, bottom=0.24, top=0.77)
fig.text(
    0.06,
    0.908,
    "Looking Glass    /    Interaction and readout tests",
    size=18,
    weight="bold",
)
a, b = axes
for key, off, c, name in [
    ("sphere", -0.11, blue, "225°"),
    ("relit", 0.11, orange, "45°"),
]:
    for n in range(7):
        y = [
            float(r["truth_r"])
            for r in sweep
            if r["case"] == key and int(r["bits"]).bit_count() == n
        ]
        a.scatter(
            n + off + np.linspace(-0.07, 0.07, len(y)),
            y,
            color=c,
            s=18,
            alpha=0.68,
            label=name if not n else None,
        )
a.set(
    xlabel="Number of heads replaced",
    ylabel="Correlation with true depth",
    xticks=range(7),
)
a.set_title("Every subset of six heads")
a.axhline(0, color="#89959b", lw=0.8)
a.legend(frameon=False, loc="lower left")
for freq, color in [(3, blue), (6, teal), (12, orange)]:
    parts = [r for r in read if int(r["cycles"]) == freq]
    points = [
        next(float(r["same_light"]) for r in parts if r["layer"] == name)
        for name in ("pixels", "patch", "block11", "fusion1", "conv", "penultimate")
    ]
    points.append(float(parts[0]["raw_depth"]))
    b.plot(
        range(7), points, color=color, lw=1.8, marker="o", ms=5, label=f"{freq} cycles"
    )
b.set_xticks(
    range(7),
    ["Pixels", "Patch", "Block 11", "Fusion 1", "Conv", "ReLU", "Depth"],
    rotation=30,
    ha="right",
)
b.set_title("Signed wave recovery at fixed lighting")
b.set_ylabel("Mean correlation on new phases")
b.legend(frameon=False, loc="lower left")
for ax in axes:
    ax.grid(axis="y", alpha=0.2)
fig.text(
    0.06,
    0.05,
    "Left    One dot per subset and lighting condition.     Right    Separate linear probes at each stage, then the raw depth output.",
    size=10,
)
fig.savefig(root / "probes.png", dpi=150)
