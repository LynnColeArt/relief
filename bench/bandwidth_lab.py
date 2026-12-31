"""G70–73. Matched scene sampling, omissions, local gains and detail envelopes."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from chroma_lab import rgb
from diffusion_score import smooth
from geometry_diffusion import SCENES
from observable import BANDS, inputs, maps, normalize, octaves
from observable_fusion import fuse
from ownership import infer
from ownership_votes import LUMA
from resolution_lab import double, submit
from s0 import nodes
from terrain_chart import natural
from transfer_lab import save
from transfer_maps import coherence

HIGH = ("hiuniform", "hinative")
LOW = (*(f"drop{k}" for k in BANDS), "coarse", "local", "envelope", "shifted")


def native_input(root, scene, shape):
    h, w = shape
    return cv.resize(
        rgb(root / "g/input" / f"{scene}.png"), (w, h), interpolation=cv.INTER_AREA
    )


def full(node, a, base):
    return fuse(a, base, natural(node, a))["uniform"]


def local_gain(a, parts):
    # Reduce the two finest bands only where rapid variation lacks direction.
    power = smooth(parts[2] ** 2 + parts[4] ** 2, 4)
    ratio = power / (
        power + smooth(sum(b * b for k, b in parts.items() if k >= 8), 4) + 1e-10
    )
    return 1 - 0.95 * smooth((1 - coherence(a @ LUMA)) * np.minimum(1, 2 * ratio), 3)


def envelope(fine):
    # Move local texture density into observable wavelengths. No phase recovery.
    density = np.sqrt(np.maximum(0, smooth(fine * fine, 3)))
    b = octaves(density)
    return b[16] + b[32]


def variants(a, base, z):
    parts = octaves(z - base)
    for k, b in parts.items():
        yield f"drop{k}", z - b
    fine = parts[2] + parts[4]
    coarse = z - fine
    gain = local_gain(a, parts)
    yield "coarse", coarse
    yield "local", coarse + gain * fine
    # Mirror the carrier as a spatial placebo with identical DCT power.
    carrier = envelope(fine)
    for key, v in [("envelope", carrier), ("shifted", carrier[::-1, ::-1])]:
        # Keep the carrier orthogonal to the retained octaves so variance matches.
        kept = parts[16] + parts[32]
        v = v - kept * np.sum(v * kept) / max(np.sum(kept * kept), 1e-15)
        yield key, coarse + normalize(v, fine.std())


def pool(gain, labels):
    flat = labels.ravel()
    totals = np.bincount(flat, weights=gain.ravel())
    return (totals / np.maximum(np.bincount(flat), 1))[labels]


def owner_trial(root, server):
    out = root / "g70/run"
    out.mkdir(parents=True, exist_ok=True)
    node = nodes()
    for scene in SCENES:
        a, base = inputs(root, scene)
        linear = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
        labels = infer(np.ascontiguousarray(linear.clip(0, 1), dtype="f"))[0][-1]
        z = full(node, a, base)
        parts = octaves(z - base)
        gain = pool(local_gain(a, parts), labels)
        save(out / f"{scene}-pooled.png", gain)
        maps(node, out, scene, {"owned": z - (1 - gain) * (parts[2] + parts[4])})
        submit(out, server, scene, base.shape, ("owned", "ownedcolor"))


def run(root, server):
    out = root / "g70/run"
    out.mkdir(parents=True, exist_ok=True)
    node = nodes()
    for scene in SCENES:
        a, base = inputs(root, scene)
        z = full(node, a, base)
        prior = double(base)
        photo = native_input(root, scene, prior.shape)
        high = {"hiuniform": double(z), "hinative": full(node, photo, prior)}
        maps(node, out, scene, high)
        submit(
            out,
            server,
            scene,
            prior.shape,
            tuple(k + c for k in HIGH for c in ("", "color")),
        )
        low = dict(variants(a, base, z))
        maps(node, out, scene, low)
        save(out / f"{scene}-gain.png", local_gain(a, octaves(z - base)))
        for c in ("", "color"):
            arms = tuple(k + c for k in LOW)
            # The shared graph reserves node 8 for the checkpoint.
            for start in range(0, len(arms), 5):
                submit(out, server, scene, base.shape, arms[start : start + 5])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--server")
    p.add_argument("--owners", action="store_true")
    args = p.parse_args()
    (owner_trial if args.owners else run)(args.root, args.server)
