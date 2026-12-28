"""Experimental surface proposals and screened depth fitting at 512 px."""

import cv2 as cv
import numpy as np
from scipy.fft import dctn, idctn
from surface_proposals import propose


def laplacian(h, w):
    """Eigenvalues of the positive Neumann grid Laplacian in the DCT-II basis."""
    return 4 * (
        np.sin(np.pi * np.arange(h)[:, None] / (2 * h)) ** 2
        + np.sin(np.pi * np.arange(w) / (2 * w)) ** 2
    )


def joint(anchor, natural, strength=0.26):
    """Screened gradient fit with reflecting boundaries."""
    h, w = anchor.shape
    lap = laplacian(h, w)
    weight = lap / (lap + (2 * np.pi / 96) ** 2)
    # Minimize ||z-anchor||² + lambda ||gradient(z-strength*natural)||².
    return idctn(
        (1 - weight) * dctn(anchor, norm="ortho")
        + weight * dctn(strength * natural, norm="ortho"),
        norm="ortho",
    )


def reconstruct(node, source, image, levels):
    _, scene, delta, _ = levels[512]
    h, w = scene.shape
    rgb = cv.resize(source, (w, h), interpolation=cv.INTER_AREA)
    # Subtract the 512 prior once. Combine signed deviations, with missing
    # votes contributing zero weight and opposite signs cancelling.
    votes = np.stack(
        [
            cv.resize(levels[s][2], (w, h), interpolation=cv.INTER_NEAREST)
            for s in (256, 384, 512)
        ]
    )
    pooled = votes.sum(0) / np.maximum(1, (abs(votes) > 1e-6).sum(0))
    prior = scene - delta
    multi = (prior + pooled).clip(0, 1)
    natural = (
        node.ReliefNatural()
        .reconstruct(image, "sRGB", "auto", -135, 0.65, 16, 512)[0][0, :, :, 0]
        .numpy()
    )
    # Compare geometry with and without multi-resolution votes.
    surface, model, params = propose(node, rgb, prior)
    portrait = node.ReliefPortrait().reconstruct(image, "sRGB", 0.09, 0.045, 512)
    mask = portrait[2][0].numpy()
    if (
        model in ("scene", "rounds")
        and portrait[-1].startswith("estimated")
        and mask[-1].mean() < 0.25
        and 0.08 < mask.mean() < 0.85
    ):
        surface = portrait[0][0, :, :, 0].numpy()
        model, params = "portrait", float(mask.mean())
    maps = {
        "natural": natural,
        "scene": scene,
        "prior": prior,
        "multi": multi,
        "surface": surface.clip(0, 1),
        "single": joint(surface + delta, natural),
        "joint": joint(surface + pooled, natural),
        "protected": surface + joint(pooled, natural),
    }
    diagnostics = {
        "proposal": model,
        "parameters": str(params),
        "single_support": (abs(delta) > 1e-6).mean(),
        "multi_support": (abs(pooled) > 1e-6).mean(),
        "opposed": ((votes.max(0) > 1e-6) & (votes.min(0) < -1e-6)).mean(),
    }
    return rgb, maps, diagnostics
