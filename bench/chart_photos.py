"""G65. Isolate native fine detail from the chart contribution at fixed seeds."""

import argparse
from pathlib import Path

import numpy as np
from chroma_lab import rgb as load_rgb
from fixed_diffusion import SEEDS, execute
from flank_photos import workflow
from flank_transfer import score
from identity_score import write
from ownership_votes import LUMA
from peak_lab import PROMPTS
from s0 import nodes
from terrain_chart import fine, natural, recover
from transfer_lab import save
from volume_lab import axis, read, spectral

ARMS = ("detail", "chart", "both", "detailcolor", "chartcolor", "bothcolor")


def detail_metrics(reference, field, mask):
    a, b = [fine(x)[mask] for x in (reference, field)]
    return {
        "corr": np.corrcoef(a, b)[0, 1],
        "gain": np.dot(a, b) / np.dot(a, a),
        "pixels": len(a),
    }


def prepare(root, out):
    node = nodes()
    rows = []
    for scene in PROMPTS:
        rgb = read(
            root / "g/input/field.png"
            if scene == "field"
            else root / "g42/src" / f"{scene}.jpg"
        )
        old = root / "g58/run"
        meta = np.load(old / f"{scene}.npz")
        y, top = meta["y"], meta["top"]
        h = len(rgb)
        row = np.arange(h)[:, None]
        gap = np.minimum(row - y, top - row)
        fade = np.sin(np.pi / 2 * np.clip((gap - 3) / 12, 0, 1)) ** 2
        chart = recover(rgb, gap > 3)[-1]
        n = natural(node, rgb)
        detail = 0.022 * np.tanh(fine(n))
        base = axis(y, h)
        body = 0.038 * np.tanh(chart / 1.5)
        np.savez(out / f"{scene}.npz", y=y, top=top)
        for k, term in [
            ("axis", 0),
            ("detail", detail),
            ("chart", body),
            ("both", body + detail),
        ]:
            z = np.clip(base + fade * term, 0, 1)
            save(out / f"{scene}-{k}.png", z)
            spectral(node, z, out / f"{scene}-{k}color.png")
            for arm in (k, k + "color"):
                control = load_rgb(out / f"{scene}-{arm}.png")
                if k == "axis":
                    np.testing.assert_array_equal(
                        control, load_rgb(old / f"{scene}-{arm}.png")
                    )
                for region, mask in [("inside", gap > 5), ("core", gap >= 15)]:
                    if mask.sum() < 20:
                        continue
                    rows.append(
                        dict(
                            scene=scene,
                            arm=arm,
                            region=region,
                            **detail_metrics(0.022 * fine(n), control @ LUMA, mask),
                        )
                    )
        print(scene, h, flush=True)
    write(out.parent / "stats/detail.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--server")
    p.add_argument("--score", action="store_true")
    args = p.parse_args()
    out = args.root / "g62/run"
    out.mkdir(exist_ok=True, parents=True)
    (out.parent / "stats").mkdir(exist_ok=True)
    if not args.score:
        prepare(args.root, out)
    if args.server:
        for seed in SEEDS:
            for scene in PROMPTS:
                h = len(load_rgb(out / f"{scene}-axis.png"))
                execute(args.server, workflow(scene, h, seed, ARMS), out)
    if args.score or args.server:
        write(out.parent / "stats/transfer.csv", score(out, ARMS))
