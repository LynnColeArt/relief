"""G7. Identical initial seam with alternative physical explanations."""

import argparse
from pathlib import Path

import numpy as np
from identity_score import write

KINDS = ("material", "shadow", "crease", "occlusion")


def captures(kind, seed, texture=0.12, travel=5, noise=0.008):
    """Generate normalized scanlines around a known edge at x=64."""
    rng = np.random.default_rng(seed)
    x = np.arange(128)
    paper = 0.6 + texture * rng.uniform(-1, 1, len(x))
    dark = rng.uniform(0.45, 0.70)
    direction = rng.choice([-1, 1])
    initial = paper * np.where(x < 64, 1, dark)
    view = initial.copy()
    light = initial.copy()
    if kind == "occlusion":
        # Relative parallax after registering on the left patch.
        view[64:] = dark * paper[(x[64:] + direction * travel).clip(0, 127)]
    elif kind == "shadow":
        light = paper * np.where(x < 64 + direction * travel, 1, dark)
    elif kind == "crease":
        # Diffuse facets with mirror-symmetric normals under reversed light.
        light = paper * np.where(x < 64, dark, 1)
    return tuple(a + rng.normal(0, noise, len(a)) for a in (initial, view, light))


def classify(initial, view, light):
    """Abstain if relative motion cannot be tested or a change is ambiguous."""
    region = np.arange(78, 117)

    def norm(values):
        centered = values - values.mean()
        return centered / max(1e-8, np.linalg.norm(centered))

    shifts = np.arange(-8, 9)
    corr = np.array([norm(initial[region + i]) @ norm(view[region]) for i in shifts])
    best = corr.argmax()
    if corr[best] > 0.65 and corr[best] - corr[8] > 0.18:
        return "occlusion"
    ratio = light / initial.clip(0.1)
    a, b = np.median(ratio[12:48]), np.median(ratio[80:116])
    if a < 0.85 and b > 1.15:
        return "crease"
    if abs(a - 1) < 0.1 and abs(b - 1) < 0.1:
        hits = abs(ratio[54:74] - 1) > 0.20
        if (hits[:-1] & hits[1:]).any():
            return "shadow"
        if corr[8] > 0.65 and not hits.any():
            return "material"
    return "unknown"


def run(out):
    rows = []
    for condition, args in [
        ("baseline", {}),
        ("weak", {"travel": 1}),
        ("flat", {"texture": 0}),
        ("noise", {"noise": 0.035}),
        ("locked", {"travel": 0}),
    ]:
        for kind in KINDS:
            guesses = [classify(*captures(kind, i, **args)) for i in range(64)]
            rows.append(
                dict(
                    condition=condition,
                    truth=kind,
                    **{k: guesses.count(k) for k in (*KINDS, "unknown")},
                )
            )
    write(out / "seams.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
