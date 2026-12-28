"""G1–G4. Compare scale votes, frequency transfer and RGB-only surface proposals."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from geometry_fit import reconstruct
from identity_score import write
from junction_audit import audit, stage, track
from PIL import Image
from s0 import export, nodes, score
from s0_fixtures import cases
from scipy.fft import dctn

PHOTOS = ("library", "apples", "field", "bust")


def bands(natural):
    h, w = natural.shape
    return np.hypot(np.arange(h)[:, None] / (2 * h), np.arange(w) / (2 * w))


def run(folder, out):
    node = nodes()
    out.mkdir(exist_ok=True, parents=True)
    counts, locations, metrics, transfer, models = [], [], [], [], []
    frozen = []
    fixtures = dict(cases())
    for name in (*PHOTOS, *fixtures):
        f = fixtures.get(name)
        source = (
            f.rgb
            if f
            else np.asarray(Image.open(folder / (name + ".png")).convert("RGB"))
        )
        image = torch.from_numpy(source.astype("f") / 255)[None]
        levels = {}
        for side in [256, 384, 512] if f else [256, 384, 512, 640, 768, 896, 1024]:
            ids, scene, delta, log = stage(node, image[0], side)
            levels[side] = (ids, scene, delta, log)
            r = max(3, min(ids.shape) // 100)
            for radius in sorted({3, r}):
                events = Counter((log if radius == r else audit(ids, radius)).values())
                counts.append(
                    dict(
                        scene=name,
                        side=side,
                        r=radius,
                        regions=ids.max() + 1,
                        vertices=sum(events.values()),
                        **{
                            k: events[k]
                            for k in (
                                "inner_runs",
                                "inner_angles",
                                "outer_runs",
                                "outer_angles",
                                "order",
                                "pass",
                            )
                        },
                    )
                )
        if not f:
            doubled = levels[512][0].repeat(2, 0).repeat(2, 1)
            for radius in (6, max(3, min(levels[1024][0].shape) // 100)):
                for tolerance in (1, 2):
                    events = audit(doubled, radius, tolerance)
                    frozen.append(
                        {
                            "scene": name,
                            "radius": radius,
                            "tolerance": tolerance,
                            "accepted": list(events.values()).count("pass"),
                        }
                    )
            for x, y, i, j, status in track(levels[512][-1], levels[1024][-1]):
                locations.append(
                    {
                        "scene": name,
                        "x": x,
                        "y": y,
                        "high_x": i,
                        "high_y": j,
                        "status": status,
                    }
                )
        rgb, maps, model = reconstruct(node, source, image, levels)
        models.append({"scene": name, **model})
        Image.fromarray(rgb).save(out / f"{name}-source.png")
        natural, scene = maps["natural"], maps["scene"]
        h, w = scene.shape
        fusion = node.ReliefExperimentalFusion().reconstruct(
            image, depth=node._gray(scene[None])
        )
        split, matched = [fusion[i][0, :, :, 0].numpy() for i in (0, 2)]
        # Hold Natural lighting constant to isolate the actual Fusion filter.
        spec = dctn(natural, norm="ortho")
        residual = dctn(natural - node._fusion_low(natural), norm="ortho")
        freq = bands(natural)
        for lo, hi in [(2, 24), (24, 48), (48, 96), (96, 2048)]:
            use = (freq > 1 / hi) & (freq <= 1 / lo)
            energy = np.linalg.norm(spec[use])
            transfer.append(
                {
                    "scene": name,
                    "lo": lo,
                    "hi": hi,
                    "rms": energy / np.sqrt(h * w),
                    "retained": np.linalg.norm(residual[use]) / max(energy, 1e-9),
                }
            )
        maps.update(split=split, matched=matched)
        print(name, model, flush=True)
        for arm, z in maps.items():
            d = np.ascontiguousarray(1 - z.clip(0, 1), dtype="f")
            export(node, out / f"{name}-{arm}", d)
            if f:
                metrics.append(dict(scene=name, arm=arm, **score(f, d)))
    for key, rows in {
        "frozen": frozen,
        "counts": counts,
        "locations": locations,
        "metrics": metrics,
        "transfer": transfer,
        "models": models,
    }.items():
        write(out / (key + ".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.folder, args.out)
