"""Measure spatial transfer separately from output sensitivity."""

import argparse
import json
from pathlib import Path

import numpy as np
from chroma_lab import rgb
from depth_response import check_graph
from fixed_diffusion import SEEDS
from geometry_diffusion import SCENES
from identity_score import write
from observable import BANDS, octaves
from ownership_votes import LUMA
from scipy.fft import irfft2, rfft2


def luma(p):
    return rgb(p) @ LUMA


def projection(x, y):
    """Energy of the response aligned with the probe or its two slopes."""
    x = x - x.mean()
    y = y - y.mean()
    h, w = x.shape
    basis = np.stack([x, *np.gradient(x)])
    basis -= basis.mean((1, 2), keepdims=True)
    flat = basis.reshape(3, -1)
    gram = flat @ flat.T
    energy = max(1e-16, float((y * y).sum()))
    inv = np.linalg.pinv(gram, hermitian=True) / energy
    # Spatial placebo: all toroidal translations by at least 1/4 frame on one axis.
    corr = irfft2(rfft2(basis) * rfft2(y).conj(), s=x.shape)
    fit = np.einsum("ihw,ij,jhw->hw", corr, inv, corr)
    i, j = np.ogrid[:h, :w]
    away = ((i >= h / 4) & (i <= 3 * h / 4)) | ((j >= w / 4) & (j <= 3 * w / 4))
    null = fit[away]
    return {
        "signed": corr[0, 0, 0] / np.sqrt(max(1e-16, gram[0, 0] * energy)),
        "aligned": fit[0, 0],
        "placebo": np.median(null),
        "p95": np.quantile(null, 0.95),
        "above": int(fit[0, 0] > np.quantile(null, 0.95)),
    }


def audit(run, arms):
    expected = {f"{s}-{arm}.png" for s in SCENES for arm in arms}
    echoes = set()
    for p in run.glob("*.json"):
        record = json.loads(p.read_text())
        workflow = record["prompt"][2]
        check_graph(workflow, expected)
        for node in workflow.values():
            if node["class_type"] == "LoadImage":
                echoes.add(node["inputs"]["image"])
    if expected != echoes:
        raise ValueError(expected ^ echoes)
    for name in expected:
        p = run / name
        original = np.rint(255 * rgb(p))
        echo = np.rint(255 * rgb(run / (p.stem + "-map.png")))
        # ComfyUI's grayscale conversion can truncate one code, with black fixed.
        if np.array_equal(original, echo):
            continue
        if name.endswith("color.png") or not np.array_equal(
            echo, np.maximum(original - 1, 0)
        ):
            raise ValueError(name)


def measure(run, partial=False):
    rows = []
    for scene in SCENES:
        for enc in ("", "color"):
            base = luma(run / f"{scene}-base{enc}.png")
            for seed in SEEDS[:2]:
                if partial and not (run / f"{scene}-b32{enc}-{seed}.png").exists():
                    continue
                ref = luma(run / f"{scene}-base{enc}-{seed}.png")
                for k in BANDS:
                    arm = f"{scene}-b{k}{enc}"
                    x = luma(run / (arm + ".png")) - base
                    delta = luma(run / f"{arm}-{seed}.png") - ref
                    probe = octaves(x)[k]
                    response = octaves(delta)[k]
                    stats = projection(probe, response)
                    rows.append(
                        dict(
                            scene=scene,
                            seed=seed,
                            encoding=enc or "mono",
                            band=k,
                            input_rms=probe.std(),
                            change=delta.std(),
                            same_band=response.std(),
                            locked=response.std()
                            * np.sqrt(max(0, stats["aligned"] - stats["placebo"])),
                            **stats,
                        )
                    )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    (a.folder / "stats").mkdir(exist_ok=True)
    rows = measure(a.folder / "run", a.partial)
    if rows:
        write(
            a.folder / "stats" / ("partial.csv" if a.partial else "octaves.csv"), rows
        )
