"""Separate observed changes from permission to change trusted appearance."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class Edit:
    owner: int
    revision: int
    mask: np.ndarray
    color: np.ndarray | None


class Ledger:
    """One current candidate per material point. No image history."""

    def __init__(self, atlas, owners):
        self.atlas = atlas
        self.owners = owners
        self.revision = 0
        self.hits = np.zeros_like(atlas.known, "uint8")
        self.delta = np.zeros_like(atlas.trusted)
        self.tone = np.zeros_like(self.hits, dtype="f")
        self.tone_hits = np.zeros_like(self.hits)

    def commit(self, event):
        # This API belongs to the editor. Observations never call it.
        if event.revision != self.revision or event.owner not in (1, 2):
            raise ValueError("Stale revision or unknown surface")
        mask = event.mask
        if (
            mask.dtype != bool
            or mask.shape != self.owners.shape
            or not mask.any()
            or not np.all(self.owners[mask] == event.owner)
        ):
            raise ValueError("Invalid edit scope")
        if event.color is not None and (
            event.color.shape != (3,)
            or not np.isfinite(event.color).all()
            or np.any((event.color < 0) | (event.color > 1))
        ):
            raise ValueError("Expected normalized BGR paint")
        self.atlas.edit(mask, event.color)
        self.hits[mask] = 0
        self.delta[mask] = 0
        self.tone[mask] = 0
        self.tone_hits[mask] = 0
        self.revision += 1

    def observe(self, rgb, valid):
        """Count consistent residuals only where a material sample was visible."""

        def chroma(a):
            return a / (a.sum(axis=2, keepdims=True) + 0.06)

        difference = chroma(rgb) - chroma(self.atlas.trusted)
        accept = valid & (self.atlas.known | self.atlas.edited)
        _accumulate(self.hits, self.delta, difference, accept, 0.20, 0.13)
        # Remove common exposure change independently on each visible owner.
        # A local cast shadow remains ambiguous even after this adjustment.
        tone = np.log((0.03 + rgb.mean(2)) / (0.03 + self.atlas.trusted.mean(2)))
        for label in (1, 2):
            region = accept & (self.owners == label)
            if region.any():
                tone[region] -= np.median(tone[region])
        _accumulate(
            self.tone_hits, self.tone[..., None], tone[..., None], accept, 0.30, 0.15
        )
        return (self.hits >= 3) | (self.tone_hits >= 3)


def _accumulate(hits, estimate, values, valid, magnitude, tolerance):
    changed = np.linalg.norm(values, axis=2) > magnitude
    agrees = np.linalg.norm(values - estimate, axis=2) < tolerance
    fresh = valid & changed & ((hits == 0) | ~agrees)
    repeat = valid & changed & ~fresh
    hits[valid & ~changed] = 0
    hits[fresh] = 1
    estimate[fresh] = values[fresh]
    hits[repeat] = np.minimum(hits[repeat], 254) + 1
    estimate[repeat] += 0.25 * (values[repeat] - estimate[repeat])


def project_observation(frame, state, shape):
    owner, _, uv, light, _ = state
    safe = np.zeros_like(owner, bool)
    for j in (1, 2):
        safe |= cv.erode((owner == j).astype("uint8"), np.ones((3, 3), "uint8")) > 0
    i, j = np.rint(uv[safe]).astype("i").T
    observed = np.zeros((*shape, 3), "f")
    valid = np.zeros(shape, bool)
    valid[j, i] = True
    observed[j, i] = np.clip(frame[safe] / light[safe, None], 0, 1)
    return observed, valid
