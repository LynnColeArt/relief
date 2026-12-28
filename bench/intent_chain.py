"""Fifty recursive calls to an external sampler. No weights in the atlas."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from change_evidence import Edit, Ledger, project_observation
from fixed_diffusion import execute
from surface_atlas import ACCIDENTS, EVENTS, INK, MARKS, Atlas, V, remap, scene
from transport_lab import byte
from transport_protect import graph
from transport_score import load


def workflow(t):
    w = graph(1701 + 7919 * t)
    del w["93"], w["94"]
    for idx, key in [("105", "input"), ("201", "noise"), ("100", "depth")]:
        w[idx]["inputs"]["image"] = f"{key}-{t:02}.png"
    w["104"]["inputs"]["filename_prefix"] = f"intent/frame-{t:02}"
    return w


def run(folder, source, server):
    folder.mkdir(parents=True, exist_ok=True)
    if source:
        (folder / "initial.png").write_bytes(source.read_bytes())
    atlas = Atlas(load(folder, "initial"))
    ledger = Ledger(atlas, np.where(V <= 332, 1, 2).astype("uint8"))
    size = atlas.nbytes
    for t in range(1, 51):
        state = scene(t)
        owner, depth, uv, light, _ = state
        if t in EVENTS:
            name, active = EVENTS[t]
            ledger.commit(
                Edit(
                    2 if name == "stone" else 1,
                    ledger.revision,
                    MARKS[name],
                    INK if active else None,
                )
            )
        rgb, mask = atlas.prepare(*state)
        if t in ACCIDENTS:
            ghost = (owner == 1) & (remap(MARKS["ghost"].astype("f"), uv) > 0.5)
            rgb[ghost] = INK * light[ghost, None]
            mask[ghost] = 1
        w = workflow(t)
        ready = (folder / f"frame-{t:02}.png").exists()
        for key, a in [("input", rgb), ("depth", depth), ("noise", 1 - mask)]:
            path = folder / f"{key}-{t:02}.png"
            if ready:
                if not np.array_equal(byte(a), cv.imread(str(path), -1)):
                    raise ValueError(path)
            elif not cv.imwrite(str(path), byte(a)):
                raise OSError(path)
        if not ready:
            if not server:
                raise FileNotFoundError(t)
            (folder / f"job-{t:02}.json").write_text(json.dumps(w, indent=2))
            execute(server, w, folder)
        frame = load(folder, f"frame-{t:02}")
        ledger.observe(*project_observation(frame, state, atlas.known.shape))
        atlas.update(frame, owner, uv, light)
        assert atlas.nbytes == size
        print(t, size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--server")
    p.add_argument("--source", type=Path)
    args = p.parse_args()
    run(args.folder, args.source, args.server)
