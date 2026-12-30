"""G21 extension. Retry unresolved probes with a choice of camera travel."""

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
    retry,
    sensitivity,
    templates,
)
from alias_lab import patterns
from identity_score import write


def sample(ref, d, seed, models, index):
    obs, _ = render(
        ref,
        d,
        directions()[index % 8],
        6,
        7000 + seed + index * 100,
        1 + index // 8,
    )
    mat = register(ref, obs)
    return observe(models[index], align(obs, mat)) if mat is not None else None


def run(root, out, depths, report):
    rows = []
    actions = directions()
    steps = [1, 2, 3, 4]
    for scene, ref in [*patterns(), *patches(root)]:
        models = [
            row
            for step in steps
            for row in templates(ref, CENTER, actions, step * depths)
        ]
        power = sensitivity(models)
        first = choose(power[:8])
        for d in [0, 0.5, 1, *DEPTHS]:
            for seed in range(5):
                initial = sample(ref, d, seed, models, first)
                state, _ = decide([initial])
                for limit in (1, 4):
                    answer = state
                    index = None
                    ok = None
                    if state == "unknown":
                        index = retry(power[: 8 * limit], first, initial)
                        if index is not None:
                            obs = sample(ref, d, seed, models, index)
                            ok = int(obs is not None)
                            trials = [obs] if initial is None else [initial, obs]
                            answer, _ = decide(trials)
                    rows.append(
                        {
                            "scene": scene,
                            "shift": d,
                            "seed": seed,
                            "limit": limit,
                            "initial": state,
                            "angle": first * 45,
                            "second_angle": "" if index is None else index % 8 * 45,
                            "travel": "" if index is None else steps[index // 8],
                            "registered": "" if ok is None else ok,
                            "state": answer,
                        }
                    )
    write(out / report, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.root, args.out, DEPTHS, "travel.csv")
    run(args.root, args.out, np.arange(0.5, 8.5, 0.5), "fine.csv")
