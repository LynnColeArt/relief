"""Frequency budget bounds and paired off-grid reconstruction summaries."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from continuous_trials import scene
from dense import OUT, write

CASES = ["0", "0.25", "0.5", "random", "tilted"]


def integer_bound(z):
    """Energy of the optimal integer-bin expansion of the true heights."""
    energy = np.abs(np.fft.fft2(z.reshape(32, 32))) ** 2
    y, x = np.indices(energy.shape)
    mirror = ((-y) % 32) * 32 + (-x) % 32
    index = y * 32 + x
    groups = np.bincount(np.minimum(index, mirror).ravel(), energy.ravel())[1:]
    fraction = np.cumsum(np.sort(groups)[::-1]) / groups.sum()
    return fraction[7], int(np.searchsorted(fraction, 0.99)) + 1


def bounds():
    records = []
    for case in CASES:
        for i in range(30):
            z, *_ = scene(i, case, 0)
            bound, count = integer_bound(z)
            records.append(
                {
                    "case": case,
                    "trial": i,
                    "best_eight": bound,
                    "integer_modes_99": count,
                }
            )
        print(
            case,
            np.round(np.mean([row["best_eight"] for row in records[-30:]]), 5),
            np.median([row["integer_modes_99"] for row in records[-30:]]),
        )
    write("continuous-bounds.csv", records)
    return records


def summary():
    data = defaultdict(lambda: defaultdict(list))
    for filename in ("continuous.csv", "continuous-wide.csv"):
        with (Path("bench/results") / filename).open() as f:
            for r in csv.DictReader(f):
                data[r["method"], r["case"], r["sigma"]][r["trial"]].append(r)
    rows = []
    for (method, case, sigma), group in data.items():
        stops = []
        for p in group.values():
            assert [int(r["n"]) for r in p] == list(range(17))
            assert len({int(r["site"]) for r in p[1:]}) == 16
            stops.append(next((r for r in p if int(r["ready"])), None))
        curves = np.array([[float(r["r2"]) for r in p] for p in group.values()])
        hits = (curves >= 0.99).sum(0)
        complete = np.flatnonzero(hits == len(group))
        chosen = [r for r in stops if r]
        rows.append(
            {
                "method": method,
                "case": case,
                "sigma": float(sigma),
                "trials": len(group),
                "first_all": int(complete[0]) if len(complete) else None,
                "stopped": len(chosen),
                "pass_stop": sum(float(r["r2"]) >= 0.99 for r in chosen),
                "pass_withheld": sum(float(r["withheld"]) >= 0.99 for r in chosen),
                "mean_cost": np.mean([int(r["n"]) if r else 16 for r in stops]),
                "max_cost": max(int(r["n"]) if r else 16 for r in stops),
                "three_modes": sum(int(r["found"]) == 3 for r in chosen),
                "mean_r2": np.mean([float(r["r2"]) for r in chosen])
                if chosen
                else None,
                "worst_r2": min((float(r["r2"]) for r in chosen), default=None),
                **{f"n{n}": count for n, count in enumerate(hits)},
            }
        )
    write("continuous-summary.csv", rows)
    return rows


def plot(rows):
    import matplotlib.pyplot as plt
    from continuous import run
    from matplotlib.colors import LinearSegmentedColormap

    ink, teal, rust, paper = "#183540", "#00786c", "#ac4b24", "#faf9f5"
    fig = plt.figure(figsize=(12, 9), facecolor=paper)
    fig.text(
        0.055,
        0.94,
        "RELIEF    /    CONTINUOUS FREQUENCIES                                        90°    •    32 × 32",
        color=teal,
        weight="bold",
        size=11,
    )
    fig.text(
        0.055,
        0.875,
        "Reconstructing waves between Fourier bins",
        size=26,
        color=ink,
        family="serif",
    )
    # Show one fixed, noisy half-bin example. The grid fit uses true heights.
    z, im, d, _ = scene(0, "0.5", 0.03)
    z = z.reshape(32, 32)
    y, x = np.indices(z.shape)
    group = np.minimum(32 * y + x, 32 * ((-y) % 32) + (-x) % 32)
    spectrum = np.fft.fft2(z - z.mean())
    energy = np.bincount(group.ravel(), abs(spectrum.ravel()) ** 2)
    grid = np.fft.ifft2(spectrum * np.isin(group, np.argsort(-energy)[:8])).real
    path = list(run(im, 0.03, d.__getitem__, budget=16))
    sites = np.array([r[-1] for r in path[1:]], dtype=int)
    fitted = path[-1][0].reshape(z.shape)
    colors = LinearSegmentedColormap.from_list(
        "relief", ["#102743", "#1b7383", "#a4dccc", "#f8e8b3", "#eb8754"]
    )
    for i, (name, data) in enumerate(
        [
            ("Noisy exposure", im),
            ("True height", z),
            ("Best 8 integer waves", grid),
            ("Continuous fit", fitted),
        ]
    ):
        ax = fig.add_axes([0.052 + 0.232 * i, 0.536, 0.208, 0.267])
        if i:
            ax.imshow(
                data - data.mean(),
                vmin=-0.62,
                vmax=0.62,
                cmap=colors,
                interpolation="bilinear",
            )
        else:
            ax.imshow(data, cmap="gray", interpolation="nearest")
        ax.axis("off")
        ax.set_title(name, loc="left", weight="bold", color=ink, fontsize=12)
        if i == 3:
            ax.scatter(
                sites % 32, sites // 32, s=18, facecolors="white", edgecolors=ink
            )
        label = [
            "Half-bin trial 1   ·   σ = 0.030",
            "Three planted waves",
            f"{100 * (1 - (grid - z).var() / z.var()):.2f}%   ·   oracle projection",
            f"{100 * (1 - (fitted - z).var() / z.var()):.2f}%   ·   {len(sites)} readings",
        ][i]
        ax.text(
            0,
            -0.085,
            label,
            transform=ax.transAxes,
            color=rust if i == 2 else ink,
            fontsize=10,
        )
    fig.text(
        0.055,
        0.437,
        "Trials clearing 99% height R²",
        color=ink,
        size=17,
        family="serif",
    )
    fig.text(
        0.055,
        0.405,
        "30 trials per row   /   Each column uses a fixed number of adaptive depth readings.",
        color=ink,
        size=10,
    )
    matrix = [
        r for r in rows if r["method"] == "adaptive" and r["case"] in ("0.5", "random")
    ]
    matrix.sort(key=lambda r: (r["case"], r["sigma"]))
    labels = [
        ("Half bin" if r["case"] == "0.5" else "Random") + f"   σ = {r['sigma']:.3f}"
        for r in matrix
    ]
    for method, case, label in [
        ("holdout", "random", "Fresh random"),
        ("holdout", "0.5", "Fresh half bin"),
        ("wide", "0.5", "Fresh half bin · wide"),
    ]:
        matrix.append(
            next(r for r in rows if r["method"] == method and r["case"] == case)
        )
        labels.append(label + "   σ = 0.030")
    data = np.array([[r[f"n{i}"] for i in range(13)] for r in matrix])
    ax = fig.add_axes([0.265, 0.103, 0.672, 0.25])
    cmap = LinearSegmentedColormap.from_list("pass", ["#f3e4d2", "#acdcd2", teal])
    ax.imshow(data, vmin=0, vmax=30, cmap=cmap, aspect="auto")
    for y, x in np.ndindex(data.shape):
        ax.text(
            x,
            y,
            str(data[y, x]),
            ha="center",
            va="center",
            color="white" if data[y, x] >= 23 else ink,
            weight="bold" if data[y, x] == 30 else "normal",
        )
    ax.set_xticks(range(13))
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(matrix)), labels)
    ax.axhline(7.5, color=paper, lw=3)
    ax.tick_params(length=0, pad=7, colors=ink, labelsize=10)
    ax.spines[:].set_visible(False)
    ax.axhline(3.5, color=paper, lw=3)
    fig.text(
        0.055,
        0.05,
        "White markers show the estimator’s own stopping decision for the example above. R² removes one height offset.",
        color=ink,
        size=10,
    )
    fig.savefig(OUT / "continuous.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    bounds()
    plot(summary())
