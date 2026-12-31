"""Matched flank ownership, polarity controls and continuous terrain recovery."""

import argparse
from hashlib import sha256
from pathlib import Path

import cv2 as cv
import numpy as np
from basin_data import dual_tiles, ownership_tiles, reference
from basin_eval import alignment, scores, shade
from basin_graph import network, standard
from diffusion_score import smooth
from dual_lab import flanks
from dual_traces import crests, drainage
from flank_lab import estimate, polarity, proximity, route, screened, section
from identity_score import write
from scipy.ndimage import laplace


def first_channel(net):
    stop = net.receiver.ravel().copy()
    idx = np.flatnonzero(net.channel)
    stop[idx] = idx
    while True:
        step = stop[stop]
        if np.array_equal(stop, step):
            break
        stop = step
    stop[~net.channel.ravel()[stop]] = -1
    return stop.reshape(net.channel.shape)


def probes(z, high, water):
    """Probe opposing flanks five pixels out from the same reference crest."""
    dy, dx = np.gradient(smooth(z, 4))
    yy, yx = np.gradient(dy)
    xx = np.gradient(dx, axis=1)
    theta = 0.5 * np.arctan2(2 * yx, xx - yy) + np.pi / 2
    y, x = np.indices(z.shape)
    centers = (
        high & (x >= 12) & (x < z.shape[1] - 12) & (y >= 12) & (y < z.shape[0] - 12)
    )
    offset = np.rint(
        5 * np.stack((np.sin(theta[centers]), np.cos(theta[centers])), 1)
    ).astype(int)
    c = np.argwhere(centers)
    ij = np.stack((c + offset, c - offset), 1)
    points = ij[:, :, 0] * z.shape[1] + ij[:, :, 1]
    targets = first_channel(water).ravel()[points]
    valid = (targets >= 0).all(1) & (
        separation(targets[:, 0], targets[:, 1], z.shape[1]) >= 12
    )
    valid &= (z.ravel()[points] < z[centers, None]).all(1)
    return points[valid], targets[valid], c[valid]


def separation(a, b, w):
    return np.hypot(a // w - b // w, a % w - b % w)


def accuracy(owner, points, targets):
    pred = owner.ravel()[points]
    ok = (pred >= 0) & (separation(pred, targets, owner.shape[1]) <= 5)
    return ok.mean(), ok.all(1).mean()


def lights(z, water, high):
    x = np.indices(z.shape)[1]
    pigment = 0.45 * smooth(water.astype(float), 1.5)
    for kind, flip in [
        ("south", x < 0),
        ("north", x >= 0),
        ("split", x >= z.shape[1] // 2),
    ]:
        lum = shade(z / 15, np.where(flip, -np.pi / 2, np.pi / 2))
        for mark, image in [
            ("bare", lum),
            ("marked", lum - pigment),
            ("displaced", lum - np.roll(pigment, 75, 1)),
        ]:
            mask, _ = drainage(image)
            sign, _ = polarity(image, mask)
            pos, _ = crests(image)
            neg, _ = crests(-image)
            yield {
                "light": kind,
                "mark": mark,
                "correct": ((sign < 0) == flip).mean(),
                "fixed": alignment(pos, high),
                "local": alignment(np.where(sign > 0, pos, neg), high),
            }


def run(root, out):
    ownership, geometry, light, inputs = [], [], [], []
    for split, src, tiles in [
        ("repeat", root / "g54", dual_tiles()),
        ("fresh", root / "g58/data", ownership_tiles()),
    ]:
        for key, x, y in tiles:
            tag = {"split": split, "site": key}
            path = src / (key + ".jpg")
            rgb = cv.imread(str(path))[:, :, ::-1] / 255.0
            maps, r, d, nearest, assigned, evidence = estimate(rgb)
            zero = np.zeros_like(r)
            base = maps["local"]
            choices = {
                "nearest": nearest,
                "barrier": route(d, r, zero)[1],
                "slope": route(d, zero, base)[1],
                "owned": assigned,
                "shift": route(d, np.roll(r, 75, 1), base)[1],
            }
            z = smooth(reference(src, key), 2)
            water = network(z)
            high = network(-z).channel
            inputs.append(
                dict(
                    **tag,
                    x=x,
                    y=y,
                    jpg=sha256(path.read_bytes()).hexdigest(),
                    png=sha256((src / (key + ".png")).read_bytes()).hexdigest(),
                )
            )
            points, targets, c = probes(z, high, water)
            seen = proximity(r)[0][tuple(c.T)] <= 3
            dv, choices["true_nearest"] = proximity(water.channel)
            dr, _ = proximity(high)
            v, choices["true_barrier"] = route(water.channel, high, zero)
            v, choices["true_owned"] = route(water.channel, high, standard(z))
            a, _ = route(high, water.channel, -standard(z))
            maps["true_near"] = screened(section(dr, dv))
            maps["true_owned"] = screened(section(a, v))
            for k, owner in choices.items():
                side, pair = accuracy(owner, points, targets)
                ownership.append(
                    dict(
                        **tag,
                        method=k,
                        probes=len(points),
                        seen=seen.sum(),
                        side=side,
                        pair=pair,
                        seen_pair=accuracy(owner, points[seen], targets[seen])[1]
                        if seen.any()
                        else np.nan,
                    )
                )
            measure = flanks(z, high)
            for k, field in maps.items():
                geometry.append(
                    dict(
                        **tag,
                        method=k,
                        flipped=(evidence < -0.15).mean(),
                        crease=np.quantile(
                            abs(laplace(standard(field)))[12:-12, 12:-12], 0.99
                        ),
                        **scores(field, z),
                        **measure(field),
                    )
                )
            light.extend(dict(**tag, **row) for row in lights(z, water.channel, high))
            print(key, len(points), flush=True)
        for file, rows in [
            ("geometry", geometry),
            ("owners", ownership),
            ("lighting", light),
            ("inputs", inputs),
        ]:
            write(out / (file + ".csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    out = args.root / "g58/stats"
    out.mkdir(parents=True, exist_ok=True)
    run(args.root, out)
