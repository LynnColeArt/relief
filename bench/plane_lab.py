"""G10, G12 and G13. Check appearance twins, photographic stereo and local failures."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
import torch
from geometry_fit import reconstruct
from identity_score import write
from junction_audit import stage
from ownership_votes import owned
from physical_fusion import read, stereo
from PIL import Image
from plane_evidence import predict
from s0 import export, margins, nodes, score
from s0_fixtures import basket
from scipy.stats import spearmanr


def fit(node, rgb):
    image = torch.from_numpy(rgb.astype("f") / 255)[None]
    levels = {s: stage(node, image[0], s) for s in (256, 384, 512)}
    _, maps, _ = reconstruct(node, rgb, image, levels)
    return 1 - owned(maps, levels).clip(0, 1)


def photos(node, root, out):
    rows = []
    for name in ("Wood1", "Plastic", "Lampshade2", "Monopoly", "Bowling2", "Baby3"):
        with ZipFile(root / (name + ".zip")) as z:
            a, b = (cv.cvtColor(read(z, name, i, 1), cv.COLOR_BGR2RGB) for i in (1, 5))
            raw = z.read(name + "/disp1.png")
        base = fit(node, a)
        result, info = predict(base, a, b, baseline=True)
        disparity = stereo(*(cv.cvtColor(im, cv.COLOR_RGB2GRAY) for im in (a, b)))
        truth = cv.imdecode(np.frombuffer(raw, np.uint8), 0).astype(float) / 3
        valid = (truth > 0) & (np.indices(truth.shape)[1] >= 96)
        both = valid & (disparity > 0)
        for arm, near in [
            ("mono", 1 - base),
            ("checked", 1 - result),
            ("stereo", disparity),
        ]:
            rows.append(
                dict(
                    scene=name,
                    arm=arm,
                    **info,
                    coverage=both.sum() / valid.sum(),
                    rho=spearmanr(near[both], truth[both]).statistic,
                )
            )
        Image.fromarray(a).save(out / f"{name}.png")
        export(node, out / f"{name}-checked", result.astype("f"))
    write(out / "photos.csv", rows)


def second(rgb, disparity):
    """Forward splat quantized disparities, nearest wins. Fill holes along rows."""
    y, x = np.indices(rgb.shape[:2])
    j = x - np.rint(disparity).astype(int)
    valid = j >= 0
    winners = np.full_like(x, -1)
    np.maximum.at(winners, (y[valid], j[valid]), x[valid])
    right = rgb[y, winners]
    for row in np.flatnonzero((winners < 0).any(axis=1)):
        known = np.flatnonzero(winners[row] >= 0)
        missing = np.flatnonzero(winners[row] < 0)
        for c in range(3):
            right[row, missing, c] = np.interp(missing, known, right[row, known, c])
    return right


def opposite(base, rgb, disparity, noise):
    # Mirror the camera axis so the same positive-disparity test applies.
    left = np.ascontiguousarray(rgb[:, ::-1])
    other = second(left, disparity[:, ::-1])
    other = np.clip(
        other.astype(float) + np.random.default_rng(29).normal(0, noise, other.shape),
        0,
        255,
    ).astype("uint8")
    return predict(base[:, ::-1], left, other, baseline=True)[1]["state"]


def probe_disparities(left, right, probes):
    # Reflect a search margin so probes near the left edge
    # aren't automatically invalid. Score disparity directly.
    d = stereo(
        *[
            np.pad(
                cv.cvtColor(im, cv.COLOR_RGB2GRAY), ((0, 0), (96, 0)), mode="reflect"
            )
            for im in (left, right)
        ]
    )[:, 96:]
    d[d < 0] = np.nan

    def sample(x, y):
        patch = d[y - 3 : y + 4, x - 3 : x + 4]
        return np.nanmedian(patch) if np.isfinite(patch).sum() >= 25 else np.nan

    diffs = {
        k: float(sample(*near) - sample(*far)) for k, (near, far) in probes.items()
    }
    return dict(valid=np.isfinite(d).mean(), **diffs)


def twins(node, out):
    real, flat = basket(), basket(painted=True)
    np.testing.assert_array_equal(real.rgb, flat.rgb)
    base = fit(node, real.rgb)
    Image.fromarray(real.rgb).save(out / "left.png")
    rows = []
    raw = []
    for name, f in [("basket", real), ("print", flat)]:
        for span in (None, 0, 1, 2, 4, 8, 12, 24):
            right = None if span is None else second(f.rgb, 4 + span * (1 - f.distance))
            for noise in (0,) if span is None else (0, 6):
                b = right
                if noise:
                    b = np.clip(
                        right.astype(float)
                        + np.random.default_rng(17).normal(0, noise, right.shape),
                        0,
                        255,
                    ).astype("uint8")
                result, info = predict(base, f.rgb, b, baseline=bool(span))
                label = "single" if span is None else str(span)
                reverse = (
                    opposite(base, f.rgb, 4 + span * (1 - f.distance), noise)
                    if span
                    else "unknown"
                )
                rows.append(
                    dict(
                        scene=name,
                        span=label,
                        noise=noise,
                        **info,
                        opposite=reverse,
                        changed=np.count_nonzero(result != base),
                        **score(f, result),
                        **margins(result, f.probes),
                    )
                )
                if span:
                    raw.append(
                        dict(
                            scene=name,
                            span=span,
                            noise=noise,
                            **probe_disparities(f.rgb, b, f.probes),
                        )
                    )
                if span in (None, 12) and not noise:
                    export(node, out / f"{name}-{label}", result.astype("f"))
                    if b is not None:
                        Image.fromarray(b).save(out / f"{name}-second.png")
    write(out / "twins.csv", rows)
    write(out / "disparity.csv", raw)
    pieces(real, base, out)


def pieces(real, base, out):
    # A rigid piece of the print moves in front of the rest. The first view
    # remains identical. Count catastrophic collapses even for tiny pieces.
    rows = []
    y, x = np.indices(base.shape)
    for label, ((cx, cy), _) in real.probes.items():
        for radius in (8, 16, 32, 64):
            mask = (x - cx) ** 2 + (y - cy) ** 2 <= radius**2
            right = second(real.rgb, 4 + 8 * mask)
            for noise in (0, 6):
                b = np.clip(
                    right.astype(float)
                    + np.random.default_rng(17).normal(0, noise, right.shape),
                    0,
                    255,
                ).astype("uint8")
                result, info = predict(base, real.rgb, b, baseline=True)
                reverse = opposite(base, real.rgb, 4 + 8 * mask, noise)
                rows.append(
                    dict(
                        opposite=reverse,
                        both=int(reverse == "plane" and info["state"] == "plane"),
                        piece=label,
                        radius=radius,
                        area=mask.mean(),
                        noise=noise,
                        **info,
                        unguarded=int(info["worst_patch"] is not None),
                        fixed=int(
                            info["worst_patch"] is not None
                            and info["worst_patch"] <= 14
                        ),
                        collapsed=int(np.ptp(result) == 0),
                        before=margins(base, real.probes)[label],
                        after=margins(result, real.probes)[label],
                    )
                )
    write(out / "pieces.csv", rows)


def replay(node, originals, out):
    rows = []
    for name in ("apples", "bust", "field", "library"):
        with Image.open(originals / f"{name}.png") as im:
            source = np.array(im.convert("RGB"))
        base = fit(node, source)
        rgb = cv.resize(source, base.shape[::-1], interpolation=cv.INTER_AREA)
        for label, right in [
            ("single", None),
            ("simulated_print", second(rgb, np.full(base.shape, 4))),
        ]:
            result, info = predict(base, rgb, right, baseline=right is not None)
            rows.append(
                dict(
                    scene=name,
                    view=label,
                    **info,
                    changed=np.count_nonzero(base != result),
                )
            )
            export(node, out / f"{name}-{label}", result.astype("f"))
    write(out / "originals.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("originals", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    node = nodes()
    replay(node, a.originals, a.out)
    twins(node, a.out)
    photos(node, a.root, a.out)
