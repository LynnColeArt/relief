"""G67. A true corrugation and an optically matched printed impostor."""

import argparse
from pathlib import Path

import numpy as np
from diffusion_score import smooth
from identity_score import write
from observable import BANDS, octaves
from s0 import nodes
from terrain_chart import natural


def pigment_weight(a):
    # Common multiplicative shading cancels in log channel differences.
    log = np.log(np.maximum(a, 0.03))
    chroma = log - log.mean(2, keepdims=True)
    power = np.sum((chroma - smooth(chroma, 3)) ** 2, axis=2)
    return 0.2 + 0.8 / (1 + smooth(power, 3) / 0.0025)


def render(k, angle, light):
    y, x = np.indices((192, 192), dtype=float)
    period = k * 1.5
    t = (x * np.cos(angle) + y * np.sin(angle)) * 2 * np.pi / period + 0.35 * np.sin(
        y / 20
    )
    height = 0.28 * period / (2 * np.pi) * np.cos(t)
    dy, dx = np.gradient(height)

    def lambert(az):
        return (0.47 - 0.34 * (dx * np.cos(az) + dy * np.sin(az))) / np.sqrt(
            1 + dx * dx + dy * dy
        )

    true = lambert(light)
    ink = lambert(0)
    color = 1 + np.cos(t)[:, :, None] * np.array([0.18, -0.06, -0.12])

    def rgb(a):
        return np.broadcast_to(a[:, :, None], (*a.shape, 3)).copy() ** (1 / 2.2)

    # The ink stores exactly the initial shading. A flat plane sees constant irradiance.
    return height, {
        "relief": rgb(true),
        "print": rgb(ink),
        "colored_print": rgb(ink) * color,
        "colored_relief": rgb(true) * color,
    }


def evaluate():
    node = nodes()
    rows = []
    core = np.s_[16:-16, 16:-16]
    for k in BANDS:
        for angle in (0, 0.45, 0.9, 1.3):
            initial = {}
            for light in (0, np.pi * 0.5, np.pi):
                height, images = render(k, angle, light)
                if light == 0:
                    np.testing.assert_array_equal(images["print"], images["relief"])
                for kind, a in images.items():
                    field = octaves(natural(node, a))[k][core]
                    if light == 0:
                        initial[kind] = field
                    gated = pigment_weight(a)[core] * field
                    rows.append(
                        {
                            "band": k,
                            "angle": angle,
                            "light": light,
                            "kind": kind,
                            "rms": field.std(),
                            "gated": gated.std(),
                            "ratio": gated.std() / max(field.std(), 1e-12),
                            "relight": (field - initial[kind]).std(),
                            "height_corr": np.corrcoef(
                                field.ravel(), height[core].ravel()
                            )[0, 1],
                        }
                    )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    write(p.parse_args().out, evaluate())
