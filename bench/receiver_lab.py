"""Receiver geometry, light boundaries and observable changes in curvature."""

import itertools

import numpy as np
from cast_lab import save
from illumination import principal_candidates, tensor_path
from light_lab import direction
from mono_geometry import project, room
from s0_fixtures import corridor


def plane_vote(gray, ids, bound):
    values = np.array([np.median(gray[ids == i]) for i in (1, 2, 3, 4)])
    # Opposing Lambertian faces see ambient plus the positive part of n.L.
    a, b = values[::2], values[1::2]
    lo = a / (1 + bound) - b / (1 - bound)
    hi = a / (1 - bound) - b / (1 + bound)
    return a - b, np.where(lo > 0, 1, np.where(hi < 0, -1, 0))


def architecture(out, photo=None):
    rows = []
    for i in range(24):
        scene = corridor(
            post=[150, 362][i % 2], center=(245 + 7 * (i % 4), 186 + 6 * (i % 3))
        )
        base = corridor(
            post=[150, 362][i % 2],
            center=(245 + 7 * (i % 4), 186 + 6 * (i % 3)),
            textured=False,
        )
        trim = scene.rgb[:, :, 0].astype(float) / base.rgb[:, :, 0]
        L = direction(i * 15 + 7, 37)
        factors = np.random.default_rng(i).uniform(0.65, 1.35, 6)
        for case, rho in [("equal", np.ones(6)), ("mixed", factors)]:
            im = trim * (0.27 + 0.48 * np.maximum(0, scene.normal @ L)) * rho[scene.ids]
            im[scene.ids == 0] = trim[scene.ids == 0] * 0.81
            im[scene.ids == 5] = 0.08
            gray = np.rint(im * 255).astype("uint8")
            fit = room(gray)
            for method in ("known", "recovered"):
                row = {
                    "seed": i,
                    "case": case,
                    "method": method,
                    "fit": 0,
                    "accuracy": "",
                    "wrong": "",
                    "votes": "",
                    "errors": "",
                }
                if method == "known" or fit is not None:
                    ids = (
                        scene.ids
                        if method == "known"
                        else project(gray.shape, fit[0], fit[-1])[0]
                    )
                    diff, votes = plane_vote(gray, ids, 0.35)
                    signs = np.sign(L[:2])
                    row.update(
                        fit=1,
                        accuracy=(ids == scene.ids).mean(),
                        wrong=int((np.sign(diff) != signs).sum()),
                        votes=np.count_nonzero(votes),
                        errors=int((votes * signs < 0).sum()),
                    )
                rows.append(row)
    save(out / "planes.csv", rows)
    if photo is not None:
        import cv2

        im = cv2.imread(str(photo), 0)
        if im is None or im.shape != (2200, 2310):
            raise ValueError("Expected original Natural Image comparison sheet")
        save(
            out / "architecture_photo.csv",
            [
                {
                    "source": "Long Room input panel",
                    "fit": int(room(im[795:1121, 64:496]) is not None),
                }
            ],
        )


def gated(candidates):
    # A cut requires two consistent, independently resolved signs on each side.
    evidence = np.array([b[1] - a[1] for a, b in candidates])
    signs = np.where(abs(evidence) > 0.003, np.sign(evidence), 0)
    cuts = [
        k
        for k in range(2, len(signs) - 1)
        if signs[k] != 0 and signs[k - 2] == signs[k - 1] == -signs[k] == -signs[k + 1]
    ]
    edges = [0, *cuts, len(signs)]
    return cuts, np.vstack(
        [tensor_path(candidates[a:b], 0.08) for a, b in itertools.pairwise(edges)]
    )


def patches(out):
    y, x = np.mgrid[-12:13, -12:13] / 12
    xy = np.column_stack([x.ravel(), y.ravel()])
    rows = []
    for seed in range(32):
        k = 5 + seed % 7
        for case in (
            "steady",
            "paint",
            "rotate",
            "dim",
            "transition",
            "weak",
            "hidden",
            "aligned",
        ):
            rng = np.random.default_rng(seed + 900)
            light = direction(0, 32)
            candidates = []
            images = []
            readings = []
            truth = []
            for i in range(17):
                after = i >= k
                phi = {"weak": 0.025, "hidden": 0, "aligned": 0}.get(case, 0.31)
                R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
                flip = after and case in ("transition", "weak", "hidden")
                H = R @ np.diag([0.53, -0.27 if flip else 0.27]) @ R.T
                L = direction(80, 32) if after and case == "rotate" else light
                slope = xy @ H
                gain = 0.62 * (0.58 if after and case in ("paint", "dim") else 1)
                im = (
                    0.09
                    + gain
                    * (L[2] + slope @ L[:2])
                    / np.sqrt(1 + (slope**2).sum(axis=1))
                    + rng.normal(0, 0.002, len(xy))
                )
                images.append(im)
                odd = (im - im[::-1]) / (im + im[::-1] - 0.18)
                readings.append((np.linalg.lstsq(xy, odd, rcond=None)[0], im.mean()))
                candidates.append(principal_candidates(im, xy, light, 0.09))
                truth.append(np.linalg.det(H) < 0)
            vectors, means = map(np.array, zip(*readings))
            jump = (
                np.flatnonzero(np.linalg.norm(np.diff(vectors, axis=0), axis=1) > 0.12)
                + 1
            )
            brightness = np.flatnonzero(abs(np.diff(means)) > 0.08) + 1
            cuts, fit = gated(candidates)

            def errors(a, truth=truth):
                return int(((np.linalg.det(a) < 0) != truth).sum())

            # On a detected direction jump, hold the last fitted shape fixed
            # for one sample to infer the new light from odd/even responses.
            corrected = fit
            if len(jump):
                j = jump[0]
                H = tensor_path(candidates[:j], 0.08)[-1]
                if np.linalg.cond(H) < 10:
                    estimate = np.r_[np.linalg.solve(H, vectors[j]), 1]
                    estimate /= np.linalg.norm(estimate)
                    if np.linalg.norm(estimate[:2]) > 0.04:
                        revised = [
                            principal_candidates(im, xy, estimate, 0.09)
                            for im in images[j:]
                        ]
                        corrected = gated(candidates[:j] + revised)[1]
            rows.append(
                {
                    "seed": seed,
                    "case": case,
                    "boundary": k,
                    "brightness": int(k in brightness),
                    "direction": int(k in jump),
                    "extra_light": len(jump) - int(k in jump),
                    "cut": int(k in cuts),
                    "extra_cut": len(cuts) - int(k in cuts),
                    "chain_errors": errors(tensor_path(candidates, 0.08)),
                    "gated_errors": errors(fit),
                    "relit_errors": errors(corrected),
                }
            )
    save(out / "patches.csv", rows)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from cast_lab import photos, synthetic

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--diligent", type=Path)
    parser.add_argument("--sheet", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    synthetic(args.output)
    architecture(args.output, args.sheet)
    patches(args.output)
    if args.diligent:
        photos(args.diligent, args.output)
