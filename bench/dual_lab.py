"""G54–57. Independent image traces, cross-ridge asymmetry and withheld forks."""

import argparse
from hashlib import sha256
from pathlib import Path

import cv2 as cv
import numpy as np
from basin_data import dual_tiles, reference
from basin_eval import alignment, junctions, scores
from basin_graph import network, standard
from basin_light import integrate, orientation
from basin_transfer import illumination
from diffusion_score import smooth
from dual_traces import arms, crests, drainage, vote
from identity_score import write
from scipy.ndimage import distance_transform_edt, map_coordinates


def distance(mask):
    if not mask.any():
        return np.full(mask.shape, 24.0)
    return np.minimum(distance_transform_edt(~mask), 24)


def interpolate(ridge, stream):
    # A point between a ridge and stream takes their relative distance.
    a, b = distance(ridge), distance(stream)
    return standard(smooth((b - a) / (a + b + 2), 3))


def sample(z, points):
    return map_coordinates(z, np.moveaxis(points, -1, 0), order=1, mode="nearest")


def choose(z, forks):
    """Use Y votes only at selection time, after constructing the candidates."""
    y, x = np.indices(z.shape)
    az = np.arange(8) * np.pi / 4
    planes = [standard(x * np.cos(t) + y * np.sin(t)) for t in az]
    options = [z] + [z + 0.65 * p for p in planes]
    values = []
    if not len(forks):
        return options, np.zeros(len(options))
    confidence = vote(forks)["joint"]
    confidence -= confidence.mean(1, keepdims=True)
    for v in options:
        ends = sample(v, forks[:, 1:, :2])
        centered = ends - ends.mean(1, keepdims=True)
        values.append(
            -np.sum(centered * confidence)
            / max(np.linalg.norm(centered) * np.linalg.norm(confidence), 1e-9)
        )
    return options, np.array(values)


def infer(rgb):
    gray = cv.cvtColor(rgb.astype(np.float32), cv.COLOR_RGB2GRAY).astype(float)
    signal = illumination(rgb)
    base = integrate(signal, orientation(signal, None))
    r, _ = crests(signal)
    d, w = drainage(gray)
    f = arms(d, w)
    # Exclude the complete fork neighborhood from both trace fields.
    keep = np.ones(d.shape, np.uint8)
    for i, j, _ in f[:, 0]:
        cv.circle(keep, (int(j), int(i)), 10, 0, -1)
    held = interpolate(r & (keep > 0), d & (keep > 0))
    options, values = choose(standard(base + 0.4 * held), f)
    dual = interpolate(r, d)
    ridge = standard(-smooth(distance(r), 3))
    stream = standard(smooth(distance(d), 3))
    maps = {
        "base": base,
        "ridge": ridge,
        "stream": stream,
        "dual": dual,
        "shift_stream": interpolate(r, np.roll(d, 75, 1)),
        "shift_ridge": interpolate(np.roll(r, 75, 1), d),
        "base_ridge": base + 0.4 * ridge,
        "base_stream": base + 0.4 * stream,
        "fusion": base + 0.4 * dual,
        "masked": options[0],
        "selected": options[values.argmax()],
    }
    return maps, r, d, f, options, values


def flanks(z, crest):
    """Independent scoring probes. Integrate height deficits across two flanks."""
    y, x = np.gradient(smooth(z, 4))
    yy, yx = np.gradient(y)
    xx = np.gradient(x, axis=1)
    theta = 0.5 * np.arctan2(2 * yx, xx - yy) + np.pi / 2
    mask = crest.copy()
    mask[:22] = mask[-22:] = False
    mask[:, :22] = mask[:, -22:] = False
    pos = np.argwhere(mask)
    axis = np.stack([np.sin(theta[mask]), np.cos(theta[mask])], 1)
    # Orient every normal consistently eastward.
    axis[axis[:, 1] < 0] *= -1
    offsets = axis[:, None, :] * np.arange(1, 21)[None, :, None]

    def sections(v):
        center = v[mask]
        left = center[:, None] - sample(v, pos[:, None, :] - offsets)
        right = center[:, None] - sample(v, pos[:, None, :] + offsets)
        drop = np.stack((left.mean(1), right.mean(1)), 1)
        # Remove each crest-to-endpoint chord before comparing flank areas.
        bow = (right - left).mean(1) - (right[:, -1] - left[:, -1]) * 10.5 / 20
        return drop, bow

    truth, bend = sections(z)
    use = truth.min(1) > 0

    def measure(v):
        pair, shape = sections(v)
        pair = pair[use]
        delta = pair[:, 1] - pair[:, 0]
        actual = truth[use, 1] - truth[use, 0]
        if len(actual) < 2:
            return {
                "probes": len(actual),
                "odd": np.nan,
                "side": np.nan,
                "convex": np.nan,
                "bow": np.nan,
            }
        return {
            "probes": len(actual),
            "odd": np.corrcoef(delta, actual)[0, 1],
            "side": (delta * actual > 0).mean(),
            "convex": (pair.min(1) > 0).mean(),
            "bow": np.corrcoef(shape[use], bend[use])[0, 1],
        }

    return measure


def evaluate(src, out):
    out.mkdir(exist_ok=True, parents=True)
    inputs, geometry, discovery, choices, flows = [], [], [], [], []
    for key, x, y in dual_tiles():
        path = src / (key + ".jpg")
        rgb = cv.imread(str(path))[:, :, ::-1] / 255.0
        maps, r, d, f, options, values = infer(rgb)
        z = smooth(reference(src, key), 2)
        inputs.append(
            {
                "site": key,
                "x": x,
                "y": y,
                "jpg": sha256(path.read_bytes()).hexdigest(),
                "png": sha256((src / (key + ".png")).read_bytes()).hexdigest(),
            }
        )
        water = network(z)
        high = network(-z).channel
        forks = np.zeros_like(d)
        i, j = f[:, 0, :2].astype(int).T
        forks[i, j] = True
        for name, rr, dd, ff in [
            ("image", r, d, forks),
            ("shift", *(np.roll(v, 75, 1) for v in (r, d, forks))),
        ]:
            discovery.append(
                {
                    "site": key,
                    "method": name,
                    "ridge": alignment(rr, high),
                    "divide": alignment(rr, water.divide),
                    "stream": alignment(dd, water.channel),
                    "fork": junctions(ff, water.junction),
                    "count": len(f),
                }
            )
        ends = sample(z, f[:, 1:, :2])
        nearby = distance(water.junction)[i, j] <= 5
        for name, v in vote(f).items():
            idx = v.argmax(1)
            correct = idx == ends.argmin(1)
            falls = ends[np.arange(len(idx)), idx] < z[i, j]
            flows.append(
                {
                    "site": key,
                    "method": name,
                    "n": len(f),
                    "correct": correct.sum(),
                    "lower": falls.sum(),
                    "near": nearby.sum(),
                    "near_correct": correct[nearby].sum(),
                }
            )
        measure = flanks(z, high)
        maps.update(
            known_ridge=-smooth(distance(high), 3),
            known_stream=smooth(distance(water.channel), 3),
            known_dual=interpolate(high, water.channel),
            known_divides=interpolate(water.divide, water.channel),
        )
        for method, v in maps.items():
            geometry.append(dict(site=key, method=method, **scores(v, z), **measure(v)))
        for k, v in enumerate(options):
            choices.append(
                dict(
                    site=key,
                    k=k,
                    vote=values[k],
                    selected=int(k == values.argmax()),
                    **scores(v, z),
                    **measure(v),
                )
            )
        print(key, flush=True)
    for name, rows in [
        ("inputs", inputs),
        ("geometry", geometry),
        ("discovery", discovery),
        ("choices", choices),
        ("flows", flows),
    ]:
        write(out / (name + ".csv"), rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    evaluate(args.src, args.out)
