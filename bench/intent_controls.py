"""Matched histories with and without an editor action, including ambiguous intent."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from change_evidence import Ledger
from identity_score import write


def controls(folder):
    rng = np.random.default_rng(9221)
    rows = []
    y, x = np.indices((64, 64))
    patch = (abs(x - 32) + abs(y - 32) < 17) & (abs(x - 32) + abs(y - 32) > 6)
    for trial in range(50):
        initial = rng.uniform(0.14, 0.75, (64, 64, 3)).astype("f")
        color = np.roll(np.array([0.05, 0.05, 0.9]), trial % 3)
        for kind in ["persistent", "burst", "single", "light", "neutral"]:
            atlas = SimpleNamespace(
                known=np.ones((64, 64), bool),
                edited=np.zeros((64, 64), bool),
                trusted=initial,
            )
            ledger = Ledger(atlas, np.ones((64, 64), "uint8"))
            peak = 0
            color_peak = 0
            for step in range(8):
                a = initial.copy()
                if (
                    kind == "persistent"
                    or (kind == "burst" and step < 3)
                    or (kind == "single" and step == 0)
                ):
                    a[patch] = color
                if kind == "neutral":
                    a[patch] *= 0.60
                # Half the patch intermittently disappears.
                valid = np.ones((64, 64), bool)
                if step in [1, 4]:
                    valid[:, 32:] = False
                a = np.clip(
                    a * rng.uniform(0.68, 1.12) + rng.normal(0, 0.014, a.shape), 0, 1
                )
                candidate = ledger.observe(a, valid)
                color_peak = max(color_peak, (ledger.hits[patch] >= 3).mean())
                peak = max(peak, candidate[patch].mean())
            # Reuse identical observations. Only provenance differs.
            for label in (
                ["recorded", "unrecorded", "shadow" if kind == "neutral" else "drift"]
                if kind in ("persistent", "neutral")
                else ["drift"]
            ):
                rows.append(
                    {
                        "trial": trial,
                        "kind": kind,
                        "label": label,
                        "peak": peak,
                        "color_only": int(color_peak > 0.4),
                        "candidate": int(peak > 0.4),
                    }
                )
    write(folder / "twins.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    controls(p.parse_args().out)
