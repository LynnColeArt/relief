"""Geometry checks on continuous, reprojected renderer depth at fixed owner count."""

import numpy as np
from portrait.volume import corr
from scipy.ndimage import gaussian_filter, gaussian_laplace, minimum_filter


def validate(maps):
    base = maps["base_"]
    for ids, _, _, stats, *_ in maps.values():
        np.testing.assert_array_equal(stats, base[3])
        sizes = np.bincount(ids.ravel())
        assert len(sizes) == stats[1] and sizes.min() > 0


def pairs(ids, truth, mask, rgb, mm):
    # Adjacent foreground pairs only. Keep steep/ambiguous transitions
    # out of both cohorts. Occlusion is a depth-jump proxy.
    totals = np.zeros((3, 2), dtype=np.int64)
    for axis in (0, 1):

        def ends(v, axis=axis):
            u = v.swapaxes(0, axis)
            return u[:-1], u[1:]

        a, b = ends(mask)
        inside = a & b
        a, b = ends(truth)
        jump = abs(a - b) * mm
        a, b = ends(rgb)
        edge = np.mean((np.sqrt(a) - np.sqrt(b)) ** 2, axis=2) > 0.04**2
        a, b = ends(ids)
        cut = a != b
        smooth = inside & (jump <= mm / (len(mask) - 1))
        for row, cohort in zip(totals, (smooth, smooth & edge, inside & (jump >= 10))):
            row += [np.count_nonzero(cut & cohort), cohort.sum()]
    return {
        name: float(hits / count) if count else ""
        for name, (hits, count) in zip(("split", "paint_split", "jump_cut"), totals)
    }


def geometry(root, key, rgb, maps, *, measure_signal=False):
    from multiscale_heads import project

    truth, mask, face, extent = project(root, key)
    dy, dx = np.gradient(truth * len(mask))
    region = (
        face
        & minimum_filter(mask, size=33)
        & minimum_filter(np.hypot(dx, dy) < 2, size=9)
    )
    mm = 2000 * extent

    def detail(z):
        return (z - gaussian_filter(z, 2))[region]

    def curvature(z):
        return gaussian_laplace(z, 4)[region]

    target = detail(truth)
    lap = curvature(truth)
    result = {}
    if measure_signal:
        result["signal_mm"] = mm * np.sqrt(np.mean(target**2))
    for prefix, (ids, _, fit, *_) in maps.items():
        z = -fit.astype(float)
        scores = pairs(ids, truth, mask, rgb, mm)
        hp = detail(z)
        scores.update(
            fine=corr(hp, target),
            curvature=corr(curvature(z), lap),
            error_mm=mm * np.sqrt(np.mean((hp - target) ** 2)),
            global_r=corr(z[mask], truth[mask]),
        )
        result.update({prefix + k: v for k, v in scores.items()})
    return result
