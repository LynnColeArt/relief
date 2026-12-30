"""Paired metrics on the same scenes, prompts, seeds and model."""

import csv
import sys
from pathlib import Path

import numpy as np
from identity_score import write


def summarize(folder):
    combined = {}
    for prefix in ("", "oriented-"):
        for report in ("composition", "appearance"):
            with (folder / f"{prefix}{report}.csv").open() as f:
                for row in csv.DictReader(f):
                    key = (row.pop("arm"), row.pop("scene"), row.pop("seed"))
                    combined.setdefault(key, {}).update(
                        {k: float(v) for k, v in row.items()}
                    )
    scenes = sorted({k[1] for k in combined})
    seeds = sorted({k[2] for k in combined})
    metrics = ["layout", "fine", "texture", "signed", "chroma_mae"]
    rows = []
    for arm in dict.fromkeys(key[0] for key in combined):
        base = "basecolor" if arm.endswith("color") or arm == "gated" else "base"
        for scene in [*scenes, "all"]:
            group = scenes if scene == "all" else [scene]
            pairs = [(s, i) for s in group for i in seeds]
            data = np.array(
                [[combined[arm, s, i][k] for k in metrics] for s, i in pairs]
            )
            reference = np.array(
                [[combined[base, s, i][k] for k in metrics] for s, i in pairs]
            )
            rows.append(
                dict(
                    arm=arm,
                    scene=scene,
                    pairs=len(pairs),
                    **dict(zip(metrics, data.mean(0))),
                    spread=data[:, 0].reshape(len(group), len(seeds)).std(1).mean(),
                    layout_wins=int(sum(data[:, 0] > reference[:, 0])),
                    fine_wins=int(sum(data[:, 1] > reference[:, 1])),
                    max_luma_error=max(
                        combined[arm, s, i]["luma_max"] for s, i in pairs
                    ),
                )
            )
    write(folder / "summary.csv", rows)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
