"""G14, G15 and G17. Local ownership, subpixel motion and camera direction."""

import argparse
from pathlib import Path

import numpy as np
from identity_score import write
from local_plane import solve, translate
from PIL import Image
from plane_lab import second
from s0 import export, nodes
from s0_fixtures import basket


def observe(left, mask, d, noise, vertical, seed, layered=False):
    if vertical:
        left = np.ascontiguousarray(left.swapaxes(0, 1))
        mask = mask.T
    pair = []
    for sign in (-1, 1):
        if layered:
            # The support carries the same design under the raised piece.
            alpha = mask.astype("f")[..., None]
            b = translate(left.astype("f") * alpha, sign * d)
            b += left * (1 - translate(alpha[..., 0], sign * d)[..., None])
        else:
            # Reproduce G13 and undo the known four-pixel support motion.
            flip = slice(None, None, -sign)
            raw = second(left[:, flip], 4 + d * mask[:, flip])[:, flip]
            b = translate(raw, -sign * 4)
        rng = np.random.default_rng(seed + (12 if sign > 0 else 0) + 100 * vertical)
        pair.append(
            np.clip(b.astype(float) + rng.normal(0, noise, b.shape), 0, 255).astype(
                "uint8"
            )
        )
    return left, pair, vertical


def measure(h, mask, d):
    detected = h > 0
    hit = int((mask & detected).sum())
    return {
        "area": int(mask.sum()),
        "hit": hit,
        "extra": int((~mask & detected).sum()),
        "iou": hit / max(1, int((mask | detected).sum())),
        "median": float(np.median(h[mask])) if mask.any() else 0,
        "mae": float(np.mean(abs(h[mask] - d))) if mask.any() else 0,
    }


def run(out):
    f = basket()
    y, x = np.indices(f.z.shape)
    rows = []
    node = nodes()
    for label, ((cx, cy), _) in list(f.probes.items()) + [("flat", ((0, 0), None))]:
        for r in (8, 16, 32, 64) if label != "flat" else (0,):
            mask = (
                (x - cx) ** 2 + (y - cy) ** 2 <= r * r if r else np.zeros_like(x, bool)
            )
            for noise in (0, 6):
                a, b = [observe(f.rgb, mask, 8, noise, v, 17) for v in (False, True)]
                for arm, views in [
                    ("horizontal", [a]),
                    ("vertical", [b]),
                    ("cross", [a, b]),
                ]:
                    h = solve(views, np.arange(13))
                    rows.append(
                        dict(
                            piece=label,
                            radius=r,
                            noise=noise,
                            arm=arm,
                            **measure(h, mask, 8),
                        )
                    )
                    if label == "rim" and r == 8:
                        export(node, out / f"{arm}-{noise}", (1 - h / 12).astype("f"))
                        if noise == 0:
                            Image.fromarray(mask.astype("uint8") * 255).save(
                                out / "truth.png"
                            )
                            Image.fromarray(f.rgb).save(out / "source.png")
    write(out / "axes.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    run(args.out)
