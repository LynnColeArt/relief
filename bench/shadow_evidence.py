"""Monochrome shadow proposals and alternative visibility explanations."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import cv2 as cv
import numpy as np
from cast_lab import overlap, project_mask, save
from multi_shadow import (
    GRID,
    assign,
    bend,
    cases,
    controlled,
    fit,
    fixture,
    proposal,
    score,
)


def candidates(gray, objects):
    raw = proposal(gray, objects)
    model, _ = fit(objects, raw)
    nearby = (
        cv.dilate(
            model.any(0).astype("uint8"),
            cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11)),
        )
        > 0
    )
    # A dark patch with a short footprint relative to the neighborhood
    # is less convincing if the local background is itself very dark.
    bright = cv.dilate(gray, cv.getStructuringElement(cv.MORPH_ELLIPSE, (17, 17)))
    ratio = (gray.astype("f") + 5) / (bright.astype("f") + 5)
    return {
        "dark": raw,
        "supported": raw & nearby,
        "ratio": nearby & (ratio < 0.58) & ~objects.any(0),
    }


def alternatives(objects, obs, fold=False):
    visible = ~objects.any(0)
    bank = []
    for a, b in GRID:
        base = np.array([project_mask(m, a, b) for m in objects])
        for stretch in [1, 1.6, 2.4] if fold else [1]:
            p = bend(base, 74, stretch) & visible
            bank.append((overlap(p.any(0), obs), p))
    bank.sort(key=lambda pair: -pair[0])
    costs = np.array([s for s, _ in bank[:8]])
    weights = np.exp((costs - costs[0]) / 0.05)
    layers = np.stack([assign(objects, obs, p)["joint"] for _, p in bank[:8]])
    # Vote on the entire set of owners. Empty pixels never acquire a caster.
    codes = (layers * (1 << np.arange(len(objects)))[None, :, None, None]).sum(1)
    votes = np.array(
        [
            np.average(codes == i, axis=0, weights=weights)
            for i in range(2 ** len(objects))
        ]
    )
    order = np.argsort(-votes, axis=0, kind="stable")
    masks = (order[0] & (1 << np.arange(len(objects)))[:, None, None]) > 0
    return layers[0], masks, order, votes


def visibility(scene, case, obj, truth):
    best, vote, rank, weights = alternatives(obj, truth.any(0), case == "fold")
    shared = truth.sum(0) > 1
    target = (truth * (1 << np.arange(len(obj)))[:, None, None]).sum(0)
    for name, pred in [("best", best), ("vote", vote)]:
        yield dict(
            scene=scene,
            case=case,
            method=name,
            **score(pred, truth),
            top2=int(
                (
                    shared
                    & (
                        (rank[:2] == target)
                        & (np.take_along_axis(weights, rank[:2], axis=0) > 0)
                    ).any(0)
                ).sum()
            ),
            certain=int((shared & (weights.max(0) > 0.9)).sum()),
            certain_wrong=int(
                (shared & (weights.max(0) > 0.9) & (rank[0] != target)).sum()
            ),
        )


def features(gray, objects):
    """Context of a pixel relative to its neighborhood and plausible contact."""
    g = gray.astype("f") / 255
    data = [g]
    for k in (7, 21, 49):
        avg = cv.blur(g, (k, k))
        data.extend(
            (
                g - avg,
                cv.blur(g * g, (k, k)) - avg * avg,
                g / (0.04 + cv.dilate(g, np.ones((k, k), "uint8"))),
            )
        )
    y, x = np.indices(g.shape)
    distance = np.full_like(g, np.inf)
    for obj in objects:
        u, v, w, h = cv.boundingRect(obj.astype("uint8"))
        distance = np.minimum(distance, np.hypot(x - u - w / 2, y - v - h) / max(h, w))
    data.extend(
        (
            distance,
            cv.distanceTransform((~objects.any(0)).astype("uint8"), cv.DIST_L2, 3),
        )
    )
    return np.stack(data, axis=-1).reshape(g.size, -1).astype("f")


def crossfit(samples):
    cv.setRNGSeed(551)
    rng = np.random.default_rng(817)
    train = []
    for idx, gray, obj, layers in samples:
        visible = np.flatnonzero(~obj.any(0))
        pick = rng.choice(visible, size=900)
        train.append(
            (
                idx % 5,
                features(gray, obj)[pick],
                layers.any(0).ravel()[pick].astype("i"),
            )
        )
    for fold in range(5):
        x, y = zip(*[(x, y) for f, x, y in train if f != fold])
        forest = cv.ml.RTrees_create()
        forest.setMaxDepth(11)
        forest.setMinSampleCount(12)
        forest.setTermCriteria((cv.TERM_CRITERIA_MAX_ITER, 28, 0))
        forest.train(np.vstack(x), cv.ml.ROW_SAMPLE, np.concatenate(y))
        for idx, gray, obj, layers in samples:
            if idx % 5 == fold:
                pred = forest.predict(features(gray, obj))[1].reshape(gray.shape) > 0
                yield idx, pred & ~obj.any(0)


def run(path, out):
    vis = []
    material = []
    for seed in range(48):
        obj, layers = fixture(seed)
        truth = bend(layers, 74, 1.9) & ~obj.any(0)
        vis.extend(visibility(seed, "fold", obj, truth))
    with ZipFile(path) as z:
        samples = [(i, g, o, t) for i, g, o, t, _ in cases(z)]
        fitted = dict(crossfit(samples))
        for idx, gray, obj, layers in samples:
            truth = layers.any(0) & ~obj.any(0)
            for name, m in (candidates(gray, obj) | {"forest": fitted[idx]}).items():
                pred = assign(obj, m, fit(obj, m)[0])["joint"]
                material.append(
                    {
                        "scene": idx,
                        "method": name,
                        "hits": int((truth & m).sum()),
                        "reference": int(truth.sum()),
                        "claimed": int(m.sum()),
                        "iou": overlap(m, truth),
                        "links": score(pred, layers)["links"],
                        "casters": len(obj),
                    }
                )
            pair = controlled(obj, layers)
            if pair is not None:
                vis.extend(visibility(idx, "translated", *pair))
    save(out / "visibility.csv", vis)
    save(out / "material.csv", material)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.archive, args.output)
