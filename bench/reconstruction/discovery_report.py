"""Render a paired summary from the archived trial paths."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from dense import OUT, write

ROOT = Path("bench/results")


def paths(file):
    groups = defaultdict(list)
    with file.open() as stream:
        for r in csv.DictReader(stream):
            groups[int(r.get("waves", 4)), float(r["sigma"]), int(r["trial"])].append(r)
    for group in groups.values():
        assert [int(r["count"]) for r in group] == list(range(17))
    return groups


def report():
    old = paths(ROOT / "adaptive/adaptive-control.csv")
    new = paths(ROOT / "discovery.csv")
    assert len(old) == 60 and len(new) == 340 and old.keys() <= new.keys()
    rows = []
    for (waves, sd, i), path in new.items():
        risk = next((r for r in path if float(r["risk"]) <= 0.0025), None)
        stop = next((r for r in path if int(r["stop"])), None)
        assert stop is not None
        row = {
            "waves": waves,
            "sigma": sd,
            "trial": i,
            "found": int(stop["found"]),
            "exact": int(stop["exact"]),
            "image": float(path[0]["r2"]),
            "original_rule": float(risk["r2"]),
            "depths": int(stop["count"]),
            "r2": float(stop["r2"]),
        }
        if (waves, sd, i) in old:
            row["baseline"] = float(
                next(r["r2"] for r in old[waves, sd, i] if float(r["risk"]) <= 0.0025)
            )
        rows.append(row)
    OUT.mkdir(exist_ok=True)
    write("discovery-summary.csv", rows)
    for waves in [4, 3, 5, 6, 0]:
        for sd in [0.005, 0.03]:
            case = [
                r
                for r in rows
                if r["sigma"] == sd
                and (
                    r["waves"] == waves and r["trial"] < 30
                    if waves
                    else r["trial"] >= 2000
                )
            ]
            costs = [r["depths"] for r in case]
            print(
                waves,
                sd,
                len(case),
                sum(r["exact"] for r in case),
                *[
                    sum(r[k] >= 0.99 for r in case)
                    for k in ("image", "original_rule", "r2")
                ],
                np.mean(costs),
                max(costs),
                min(r["r2"] for r in case),
                np.mean([r["r2"] for r in case]),
            )
    return [r for r in rows if "baseline" in r]


def plot(rows):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ink, teal, rust, paper = "#183540", "#00786c", "#bc5126", "#faf9f5"
    fig, axes = plt.subplots(
        2, 1, figsize=(11, 7.8), gridspec_kw={"height_ratios": [1, 1.4]}
    )
    fig.patch.set_facecolor(paper)
    fig.subplots_adjust(left=0.085, right=0.97, top=0.77, bottom=0.13, hspace=0.58)
    fig.text(
        0.055,
        0.935,
        "RELIEF    /    ADAPTIVE DISCOVERY                                      90°   •   32 × 32",
        color=teal,
        weight="bold",
        size=11,
    )
    fig.text(
        0.055,
        0.863,
        "Recovering the missing fourth wave",
        size=26,
        color=ink,
        family="serif",
    )
    fig.legend(
        handles=[
            Line2D([], [], color=color, marker="o", linestyle="none", label=label)
            for color, label in [
                (rust, "Fixed three-wave model"),
                (teal, "Discovered model"),
            ]
        ],
        loc="upper right",
        bbox_to_anchor=(0.975, 0.856),
        ncol=2,
        frameon=False,
    )
    for ax, sd in zip(axes, (0.005, 0.03), strict=True):
        case = sorted((r for r in rows if r["sigma"] == sd), key=lambda r: r["trial"])
        old, new = np.array([[r["baseline"], r["r2"]] for r in case]).T * 100
        x = np.arange(1, 31)
        ax.set_facecolor(paper)
        ax.set_xlim(0.25, 30.75)
        ax.set_ylim(97.6 if sd < 0.01 else 87.5, 100.22)
        ax.axhspan(99, 100.22, color="#daf0e6")
        ax.axhline(99, color=teal, lw=1, ls="--")
        ax.vlines(x, old, new, color="#b0bdb9", lw=1.6)
        for vals, color in [(old, rust), (new, teal)]:
            ax.scatter(x, vals, color=color, s=26, zorder=3)
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
        ax.set_yticks([98, 99, 100] if sd < 0.01 else [88, 92, 96, 99, 100])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=ink, pad=5)
        ax.set_ylabel("Height R² (%)", color=ink)
        ax.set_title(
            f"Image σ = {sd:.3f}", loc="left", color=ink, weight="bold", pad=12
        )
        ax.set_title(
            f"{sum(new >= 99)}/30 passed   ·   {np.mean([r['depths'] for r in case]):.2f} depth readings on average",
            loc="right",
            color=teal,
            pad=12,
        )
    fig.text(
        0.055,
        0.036,
        "Each vertical pair shares a surface and sensor noise. Shading marks the 99% target. Scores use each method’s own stop.",
        color=ink,
        size=10,
    )
    fig.savefig(OUT / "discovery.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot(report())
