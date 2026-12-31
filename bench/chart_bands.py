"""G65 follow-up. Keep the broad contribution below the native detail band."""

import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np
from chart_photos import detail_metrics
from chroma_lab import rgb as load_rgb
from diffusion_score import smooth
from fixed_diffusion import SEEDS, execute
from flank_photos import workflow
from flank_transfer import score
from identity_score import write
from ownership_votes import LUMA
from peak_lab import PROMPTS
from s0 import nodes
from terrain_chart import fine, natural
from transfer_lab import save
from volume_lab import axis, read, spectral


def separate(body, n, fade):
    # Normalize blur by support to avoid bleeding sky or foreground into the slope.
    broad = smooth(body, 6) / np.maximum(0.1, smooth(fade, 6))
    return fade * (broad + 0.022 * np.clip(fine(n), -2, 2))


def evaluate(root):
    node = nodes()
    rows = []
    run = root / "g62/run"
    for scene in PROMPTS:
        rgb = read(
            root / "g/input/field.png"
            if scene == "field"
            else root / "g42/src" / f"{scene}.jpg"
        )
        n = natural(node, rgb)
        meta = np.load(run / f"{scene}.npz")
        y, top = meta["y"], meta["top"]
        h = len(rgb)
        row = np.arange(h)[:, None]
        gap = np.minimum(row - y, top - row)
        fade = np.sin(np.pi / 2 * np.clip((gap - 3) / 12, 0, 1)) ** 2
        base = axis(y, h)
        target = (
            load_rgb(run / f"{scene}-chart.png")[:, :, 0]
            - load_rgb(run / f"{scene}-axis.png")[:, :, 0]
        )
        z = np.clip(base + separate(target, n, fade), 0, 1)
        save(run / f"{scene}-split.png", z)
        spectral(node, z, run / f"{scene}-splitcolor.png")
        for k in ("detail", "chart", "both", "split"):
            for suffix in ("", "color"):
                arm = k + suffix
                field = load_rgb(run / f"{scene}-{arm}.png") @ LUMA
                for name, mask in [("inside", gap > 5), ("core", gap >= 15)]:
                    ref = smooth(target, 8)[mask]
                    low = smooth(field - base, 8)[mask]
                    a, b = fine(n)[mask], fine(field)[mask]
                    rows.append(
                        dict(
                            scene=scene,
                            region=name,
                            arm=arm,
                            broad=np.corrcoef(ref, low)[0, 1],
                            broad_gain=np.dot(low, ref) / np.dot(ref, ref),
                            native=np.corrcoef(a, b)[0, 1],
                            **detail_metrics(0.022 * fine(n), field, mask),
                        )
                    )
    write(run.parent / "stats/bands.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--server")
    a = p.parse_args()
    evaluate(a.root)
    if a.server:
        run = a.root / "g62/run"
        split = run.parent / "split"
        split.mkdir(exist_ok=True)
        arms = ("split", "splitcolor")
        for scene in PROMPTS:
            for suffix in [
                ".npz",
                "-axis.png",
                "-axiscolor.png",
                "-split.png",
                "-splitcolor.png",
            ]:
                copyfile(run / (scene + suffix), split / (scene + suffix))
        for seed in SEEDS:
            for scene in PROMPTS:
                h = len(load_rgb(run / f"{scene}-axis.png"))
                execute(a.server, workflow(scene, h, seed, arms), split)
        write(run.parent / "stats/split.csv", score(split, arms))
