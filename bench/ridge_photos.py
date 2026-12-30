"""Ownership, guarded fitting and an explicit forced-fit counterfactual."""

import argparse
from pathlib import Path

import numpy as np
from diffusion_score import smooth
from fixed_diffusion import SEEDS, execute
from identity_score import write
from peak_lab import outline
from ridge_lab import deform, solve
from transfer_lab import save
from volume_lab import SCENES, axis, graph, read


def boundary(a, y):
    # Find the first persistent transition from rock to a greener or warmer
    # foreground. Do not extend across large intervals with no evidence.
    h, w = a.shape[:2]
    row = np.arange(h)[:, None]
    _r, g, b = a.transpose(2, 0, 1)
    evidence = smooth(g - b, 5) > 0.035
    valid = evidence & (row > y + 24) & (row > h * 0.34)
    found = valid.any(0)
    if found.mean() < 0.32:
        return None
    x = np.arange(w)
    rough = np.interp(x, x[found], valid.argmax(0)[found])
    top = smooth(rough[None], 7)[0]
    if np.median(top) > 0.88 * h:
        return None
    return np.maximum(y + 8, top)


def compose(z, top):
    # Explicit near-layer hypothesis. Preserve a soft join into a foreground
    # that is independent of the fitted mountain skew.
    h = len(z)
    row = np.arange(h)[:, None]
    weight = smooth((row >= top).astype(float), 2.5)
    apron = 0.43 + 0.43 * np.clip((row - top) / (h - np.minimum(top, h - 1)), 0, 1)
    return (1 - weight) * z + weight * apron


def prepare(src, out):
    run = out / "run"
    run.mkdir(parents=True, exist_ok=True)
    rows = []
    jobs = []
    for scene in SCENES:
        a = read(src / f"{scene}.jpg")
        h, _w = a.shape[:2]
        y = outline(a)
        top = boundary(a, y)
        for mode, limit in (("whole", None), ("owned", top)):
            if mode == "owned" and limit is None:
                continue
            fit = solve(a.mean(2), y, limit)
            rows.append(
                {
                    "scene": scene,
                    "mode": mode,
                    "status": fit.status,
                    "height": h,
                    "top": np.median(limit) if limit is not None else "",
                    **{
                        k: fit.scores.get(k, "")
                        for k in (
                            "tone",
                            "line",
                            "joint",
                            "fit",
                            "gain",
                            "side",
                            "samples",
                        )
                    },
                }
            )
        if not fit.scores:
            continue
        np.savez(
            out / f"{scene}.npz", y=y, paths=fit.lines, top=[] if top is None else top
        )
        baseline = axis(y, h)
        forced = deform(baseline, fit.scores["joint"], top)
        maps = {"guarded": fit.depth, "forced": forced}
        if top is not None:
            maps["owned"] = compose(fit.depth, top)
        keys = []
        for key, z in maps.items():
            save(run / f"{scene}-{key}.png", z)
            if not np.array_equal(np.rint(z * 255), np.rint(baseline * 255)):
                keys.append(key)
        print(scene, fit.status, fit.scores["joint"], keys, flush=True)
        if keys:
            jobs.append((scene, h, keys))
    write(out / "stats" / "photos.csv", rows)
    return jobs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--server")
    a = p.parse_args()
    (a.out / "stats").mkdir(parents=True, exist_ok=True)
    jobs = prepare(a.src, a.out)
    if a.server:
        for seed in SEEDS:
            for scene, h, arms in jobs:
                execute(a.server, graph(scene, h, seed, arms), a.out / "run")
