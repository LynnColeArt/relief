"""Verify paired coverage and summarize each family of substitutions."""

import csv
import sys
from pathlib import Path

import numpy as np


def read(root, name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


def paired(rows, ident, modes, fields):
    keys = sorted({r[ident] for r in rows})
    pairs = {(r[ident], r["mode"]): r for r in rows}
    if len(rows) != len(pairs) or len(pairs) != len(keys) * len(modes):
        raise ValueError("incomplete or duplicated cases")
    values = {}
    for mode in modes:
        z = np.array([[float(pairs[k, mode][col]) for col in fields] for k in keys])
        if not np.isfinite(z).all():
            raise ValueError(mode)
        values[mode] = z
    return keys, values


def main(root):
    r = read(root, "directions.csv")
    for shape in ("light", "ellipse", "bumpy"):
        sub = [
            a
            for a in r
            if a["case"].startswith(shape) and not a["mode"].startswith("rank")
        ]
        keys, data = paired(
            sub, "case", sorted({a["mode"] for a in sub}), ["truth_r", "output_r"]
        )
        assert len(keys) == 16
        print(shape, "mean truth and output r, negative truth count")
        for mode, z in data.items():
            print(mode, z.mean(0).round(4), sum(z[:, 0] < 0))
    for case in ("light_2", "light_4", "light_10"):
        print(
            case,
            [
                (a["mode"], round(float(a["truth_r"]), 3))
                for a in r
                if a["case"] == case and a["mode"].startswith("rank")
            ],
        )
    modes = ["gaussian", "shift", "stencil", "reverse"]
    for corpus in ("render", "refs"):
        if not (root / (corpus + ".csv")).exists():
            continue
        labels = ["output_r", "detail_agreement"]
        if corpus == "render":
            labels += ["truth_r", "face_r"]
        keys, data = paired(
            read(root, corpus + ".csv"),
            "key" if corpus == "render" else "id",
            modes + ["native"] if corpus == "render" else modes,
            labels,
        )
        print(corpus, len(keys), "medians", labels)
        for mode, z in data.items():
            print(
                mode,
                np.median(z, axis=0).round(5),
                "p05",
                np.percentile(z, 5, axis=0).round(4),
            )
        print("shift beats Gaussian", np.sum(data["shift"] > data["gaussian"], axis=0))
        if corpus == "render":
            assert len(keys) == 312
            ids, group = np.unique(
                [k.rsplit("-", 1)[0] for k in keys], return_inverse=True
            )
            draws = np.random.default_rng(42).integers(len(ids), size=(10000, len(ids)))
            count = np.bincount(group)[draws].sum(axis=1)
            for mode in ("shift", "stencil", "gaussian"):
                for j in (2, 3):
                    delta = data[mode][:, j] - data["native"][:, j]
                    means = np.bincount(group, delta)[draws].sum(axis=1) / count
                    print(
                        mode,
                        labels[j],
                        "mean delta",
                        round(delta.mean(), 5),
                        np.percentile(means, [2.5, 97.5]).round(5),
                    )
        else:
            assert len(keys) == 284


if __name__ == "__main__":
    main(Path(sys.argv[1]))
