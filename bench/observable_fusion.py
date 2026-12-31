"""G68–69. Equal detail budgets with uniform and frequency-selective gains."""

import argparse
from pathlib import Path

import numpy as np
from diffusion_score import smooth
from fixed_diffusion import SEEDS
from geometry_diffusion import SCENES
from identity_score import write
from observable import generate, inputs, maps, normalize, octaves
from observable_material import pigment_weight
from s0 import nodes
from terrain_chart import natural
from transfer_maps import coherence

# Fixed after inspecting the library pilot. No optimization against later seeds.
WEIGHTS = {2: 0.10, 4: 0.22, 8: 0.55, 16: 1.0, 32: 0.72}
ARMS = ("uniform", "adaptive", "uniformcolor", "adaptivecolor")


def fuse(a, base, n):
    parts = octaves(n)
    # Mild caution on colored marks. Uniform pigment is intrinsically ambiguous.
    chroma = 0.7 + 0.3 * pigment_weight(a)
    y, x = np.gradient(smooth(base, 3))
    bend = np.hypot(np.gradient(y, axis=0), np.gradient(x, axis=1))
    structure = bend / (bend + np.mean(bend) + 1e-9)
    support = 0.5 + 0.25 * structure + 0.25 * coherence(base)
    uniform = sum(parts.values())
    adaptive = chroma * support * sum(WEIGHTS[k] * band for k, band in parts.items())

    def blend(signal):
        # Bound excursions symmetrically, then restore a common RMS before clipping.
        limited = np.tanh(normalize(signal, 0.45))
        return np.clip(base + normalize(limited - limited.mean(), 0.025), 0, 1)

    return {"uniform": blend(uniform), "adaptive": blend(adaptive)}


def run(root, server):
    out = root / "g66/run"
    node = nodes()
    rows = []
    for scene in SCENES:
        a, base = inputs(root, scene)
        n = natural(node, a)
        fields = fuse(a, base, n)
        maps(node, out, scene, fields)
        for key, z in fields.items():
            for k, b in octaves(z - base).items():
                rows.append(
                    {
                        "scene": scene,
                        "arm": key,
                        "band": k,
                        "rms": b.std(),
                        "total": (z - base).std(),
                        "native_corr": np.corrcoef(b.ravel(), octaves(n)[k].ravel())[
                            0, 1
                        ],
                    }
                )
    write(out.parent / "stats/fusion.csv", rows)
    if server:
        # Start with the third seed held out from the octave sweep.
        for seed in reversed(SEEDS):
            for scene in SCENES:
                arms = ARMS + ("base", "basecolor") if seed == SEEDS[-1] else ARMS
                generate(out, server, scene, seed, arms)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--server")
    args = p.parse_args()
    run(args.root, args.server)
