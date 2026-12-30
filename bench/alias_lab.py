"""G21. Repetitions, uninformative patches and previously unmodeled offsets."""

import argparse
from pathlib import Path

import numpy as np
from active_lab import CENTER, DEPTHS, patches, render
from active_view import (
    align,
    choose,
    decide,
    directions,
    observe,
    register,
    sensitivity,
    templates,
)
from identity_score import write


def patterns():
    y, x = np.indices((128, 128))
    for name, phase in [
        ("blank", x * 0),
        ("bars", x),
        ("rows", y),
        ("slant", x + y),
        ("tiles", x),
    ]:
        s = np.sin(phase * np.pi / 4)
        if name == "tiles":
            s *= np.cos(y * np.pi / 4)
        a = np.repeat(np.rint(128 + 72 * s).astype("uint8")[:, :, None], 3, axis=2)
        # Unique support outside the query, even for a blank target.
        edge = (x - 64) ** 2 + (y - 64) ** 2 > (44 if name == "blank" else 36) ** 2
        a[edge] = np.random.default_rng(43).integers(0, 256, (int(edge.sum()), 3))
        yield name, a


def run(root, out):
    rows = []
    actions = directions()
    for name, ref in [*patterns(), *patches(root)]:
        for bank, depths in [("even", DEPTHS), ("dense", np.arange(1, 9))]:
            model = templates(ref, CENTER, actions, depths)
            energy = sensitivity(model)
            first = choose(energy)
            combined = np.maximum(energy, energy[first])
            combined[first] = -1
            second = choose(combined)
            for d in range(9):
                for seed in range(3):
                    cache = {}
                    for k in {0, first, second}:
                        obs, _ = render(ref, d, actions[k], 6, 5600 + seed)
                        mat = register(ref, obs)
                        cache[k] = (
                            None if mat is None else observe(model[k], align(obs, mat))
                        )
                    for arm, ids in [
                        ("right", [0]),
                        ("active", [first]),
                        ("retry", [first, second]),
                    ]:
                        state, index = decide([cache[ids[0]]])
                        used = 1
                        if state == "unknown" and len(ids) > 1:
                            state, index = decide([cache[k] for k in ids])
                            used = 2
                        rows.append(
                            {
                                "scene": name,
                                "bank": bank,
                                "shift": d,
                                "seed": seed,
                                "arm": arm,
                                "first": 45 * ids[0],
                                "next_angle": 45 * second if used == 2 else "",
                                "used": used,
                                "state": state,
                                "estimate": "" if index is None else depths[index],
                            }
                        )
    write(out / "aliases.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.root, args.out)
