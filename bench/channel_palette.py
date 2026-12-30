"""Isolate palette choice at fixed layer luminance for the field."""

import argparse
from pathlib import Path

from channel_checks import EXTRA
from chroma_lab import rgb
from fixed_diffusion import SEEDS, execute
from geometry_diffusion import build
from ownership_votes import encode
from transfer_lab import save


def palette(out, server):
    z = rgb(out / "field-layers.png")[..., 0]
    color = rgb(out / "field-local-spectral.png")
    save(out / "field-retained.png", encode(z, color)["luma"])
    if server:
        for seed in SEEDS + EXTRA:
            execute(server, build("field", seed, *z.shape[::-1], ("retained",)), out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--server")
    a = p.parse_args()
    palette(a.out, a.server)
