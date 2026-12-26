"""Compare fixed budgets with online decisions from archived acquisition traces."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from dense import OUT, write


def summarize():
    groups = defaultdict(list)
    with Path("bench/results/depth-audit.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["method"] == "no_depth":
                assert float(r["r2"]) >= 0.99 and int(r["prior"]) == 0
                continue
            groups[int(r["trial"]), int(r["u"]), int(r["v"]), r["method"]].append(r)
    assert len(groups) == 780
    rows = []
    for (i, u, v, method), p in groups.items():
        assert [int(r["added"]) for r in p] == list(range(6))
        assert len({r["site"] for r in p[1:]}) == 5
        base = float(p[0]["baseline"])
        default = next((r for r in p[:3] if int(r["ready"])), p[2])
        challenge = next(
            (
                r
                for r in p[:4]
                if r["winner"] != "None" and float(r["confidence"]) >= 0.95
            ),
            None,
        )
        row = {
            "trial": i,
            "u": u,
            "v": v,
            "method": method,
            "prior": int(p[0]["prior"]),
            "baseline": base,
            "added": int(default["added"]),
            "met_threshold": int(default["ready"]),
            "score": float(default["r2"]),
            "challenge_added": int(challenge["added"]) if challenge else 3,
            "challenge_score": float(challenge["r2"]) if challenge else base,
            **{f"n{n}": float(r["r2"]) for n, r in enumerate(p)},
        }
        rows.append(row)
    OUT.mkdir(exist_ok=True)
    write("depth-summary.csv", rows)
    for batch in [0, 3, 4, 5]:
        for bad in [True, False]:
            rs = [
                r
                for r in rows
                if r["method"] == "adaptive"
                and r["trial"] // 1000 == batch
                and (r["baseline"] < 0.99) == bad
            ]
            if not rs:
                continue
            print(
                batch,
                bad,
                len(rs),
                *[sum(r[k] >= 0.99 for r in rs) for k in ("score", "challenge_score")],
                *[
                    sum(r[k] for r in rs)
                    for k in ("added", "challenge_added", "met_threshold", "prior")
                ],
                min(r["score"] for r in rs),
                np.mean([r["score"] for r in rs]),
            )
    return rows


def plot(rows):
    import matplotlib.pyplot as plt

    ink, teal, rust, paper = "#183540", "#00786c", "#bc5126", "#faf9f5"
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    fig.patch.set_facecolor(paper)
    fig.subplots_adjust(left=0.06, right=0.975, top=0.69, bottom=0.21, wspace=0.21)
    fig.text(
        0.05,
        0.91,
        "RELIEF    /    DEPTH-DRIVEN DISCOVERY                                   90°    •    σ = 0.03",
        color=teal,
        weight="bold",
        size=11,
    )
    fig.text(
        0.05,
        0.79,
        "How many failures can the next reading repair?",
        size=24,
        color=ink,
        family="serif",
    )
    for ax, original in zip(axes, [True, False], strict=True):
        subset = [
            r
            for r in rows
            if r["u"] and (r["trial"] < 4000) == original and r["baseline"] < 0.99
        ]
        total = len(subset) // 2
        ax.set_facecolor(paper)
        for method, color, offset in [
            ("adaptive", teal, -0.19),
            ("random", rust, 0.19),
        ]:
            hits = [
                sum(r[f"n{n}"] >= 0.99 for r in subset if r["method"] == method)
                for n in range(4)
            ]
            bars = ax.bar(
                np.arange(4) + offset,
                hits,
                0.34,
                color=color,
                label=method.capitalize(),
            )
            ax.bar_label(bars, padding=3, color=color, weight="bold")
        ax.set_title(
            ("Original" if original else "Fresh")
            + " trials  /  "
            + str(total)
            + " failures",
            color=ink,
            loc="left",
            weight="bold",
        )
        ax.set_ylim(0, total * 1.2)
        ax.set_yticks([])
        ax.set_xticks(range(4), ["Reuse only", "+1", "+2", "+3"])
        ax.tick_params(length=0, pad=8, colors=ink)
        ax.spines[:].set_visible(False)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.14), frameon=False, ncol=2)
    fig.text(
        0.05,
        0.045,
        "Pass = at least 99% height R². Each bar uses a fixed budget beyond the original four or five readings.",
        color=ink,
    )
    fig.savefig(OUT / "depth-audit.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot(summarize())
