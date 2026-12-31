"""Depth-supported luma transfer and upper-band checks on a common 1536 grid."""

import argparse
from pathlib import Path

import numpy as np
from bandwidth_lab import native_input
from chroma_lab import rgb
from diffusion_score import smooth
from identity_score import write
from locking_lab import jobs, shape_at
from locking_score import Reference, anchor_name, free_name, highpass, key
from observable_score import luma
from ownership_votes import LUMA
from resolution_lab import SEED
from resolution_score import resize
from scipy.fft import dctn
from transfer_lab import save


def support(depth, donor):
    # Local squared correlation with depth and either slope. Center each
    # feature inside the window. This is a gate, not a probability.
    def center(x):
        return x - smooth(x, 3)

    def mean(x):
        return smooth(x, 8)

    x = center(depth)
    y = center(donor)
    variance = mean(y * y) - mean(y) ** 2
    quality = np.zeros_like(x)
    for feature in (x, *np.gradient(x)):
        cov = mean(feature * y) - mean(feature) * mean(y)
        power = mean(feature * feature) - mean(feature) ** 2
        ratio = cov**2 / (
            (np.maximum(power, 0) + 1e-6) * (np.maximum(variance, 0) + 1e-5)
        )
        quality = np.maximum(quality, ratio)
    return smooth(np.clip((quality - 0.03) / 0.25, 0, 1), 3)


def guided(root, ref, scene, enc):
    folder = root / "g74/run"
    anchor = rgb(folder / anchor_name(scene, enc, SEED))
    big = resize(anchor, ref.large)
    donor = rgb(root / "g70/run" / free_name(scene, enc))
    depth = luma(folder / f"{scene}-d1024.png")
    mask = support(depth, donor @ LUMA)
    save(folder / f"{scene}-{enc}-support.png", mask)
    residual = highpass((donor - big) @ LUMA, ref.labels)
    for arm, weight in [("guided", mask), ("equal", mask.mean())]:
        path = folder / key(scene, enc, SEED, 1024, arm)
        save(path, (big + (weight * residual)[:, :, None]).clip(0, 1))
        yield dict(
            scene=scene,
            encoding=enc,
            seed=SEED,
            size=1024,
            arm=arm,
            **ref.metrics(anchor, rgb(path)),
        )


def spectrum(x, shape):
    return dctn(resize(x, shape), norm="ortho")


def fine_grid(root, ref, scene, enc, seed, size):
    # Same scene intervals as 2–4 and 4–8 at 512. At 1536 the first now
    # straddles the transition seen in G70. Also isolate its upper half.
    shape = shape_at(ref.shape, 1536)
    h, w = shape
    freq = np.hypot(np.arange(h)[:, None] / (2 * h), np.arange(w)[None, :] / (2 * w))
    src = spectrum(native_input(root, scene, shape) @ LUMA, shape)
    folder = root / "g74/run"
    if size == 512:
        path = folder / anchor_name(scene, enc, seed)
    else:
        path = folder / key(scene, enc, seed, size, "lock")
    z = spectrum(luma(path), shape)
    result = {"scene": scene, "encoding": enc, "seed": seed, "size": size}
    for lo, hi in [(6, 9), (9, 12), (12, 24), (24, 48)]:
        mask = (freq > 1 / hi) & (freq <= 1 / lo)
        x, y = src[mask], z[mask]
        result[f"corr{lo}"] = x @ y / max(np.linalg.norm(x) * np.linalg.norm(y), 1e-12)
        result[f"gain{lo}"] = x @ y / max(x @ x, 1e-12)
    return result


def run(root):
    refs = {}
    guards, grid = [], []
    for s, c, seed, size in jobs():
        if s not in refs:
            refs[s] = Reference(root, s)
        ref = refs[s]
        if size == 1024 and seed == SEED:
            guards.extend(guided(root, ref, s, c))
        if size == 1024:
            grid.append(fine_grid(root, ref, s, c, seed, 512))
        grid.append(fine_grid(root, ref, s, c, seed, size))
    write(root / "g74/guided.csv", guards)
    write(root / "g74/grid.csv", grid)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
