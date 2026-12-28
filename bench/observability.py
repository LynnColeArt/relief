"""Rank local uncertainty of shape and derivatives given a fixed correspondence fit."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from cast_lab import save
from curve_receiver import (
    FLEX,
    GAP,
    H,
    W,
    X,
    Y,
    combine,
    fit,
    match_table,
    observe,
    surfaces,
    templates,
)
from multi_shadow import height
from s0 import nodes
from scale_fusion import correlation, display, metrics, samples, variants

STEP = 4


def derivatives(z):
    y, x = np.gradient(z, STEP, axis=(0, 1))
    yy, yx = np.gradient(y, STEP, axis=(0, 1))
    _, xx = np.gradient(x, STEP, axis=(0, 1))
    return [(z,), (x, y), (xx, yy, np.sqrt(2) * yx)]


def maps(rows):
    z, q, _, data, penalty = fit(rows, 2, local=True, information=True)
    # Linearized sensitivity of z = -B c / q, q = c_0 / GAP.
    J = -FLEX[::STEP, ::STEP].copy() / q
    J[:, :, 0] = -z[::STEP, ::STEP] / (q * GAP)
    L = np.linalg.cholesky(data + penalty)
    sensitivity = np.linalg.solve(L, J.reshape(-1, J.shape[-1]).T).T.reshape(J.shape)
    uncertainty = [
        np.sqrt(sum((v * v).sum(2) for v in parts))
        for parts in derivatives(sensitivity)
    ]
    seen = np.ones((H, W), "uint8")
    x, y, _ = rows
    seen[y, np.rint(x).astype(int)] = 0
    distance = cv.distanceTransform(seen, cv.DIST_L2, cv.DIST_MASK_PRECISE)
    return z, uncertainty, distance


def rank_errors(z, truth, uncertainty, distance):
    for signal, parts, u in zip(
        ("height", "slope", "bending"),
        derivatives((z - truth)[::STEP, ::STEP]),
        uncertainty,
    ):
        err = sum(a * a for a in parts)[2:-2, 2:-2].ravel()
        for method, risk in [
            ("distance", distance[::STEP, ::STEP]),
            ("sensitivity", u),
        ]:
            r = risk[2:-2, 2:-2].ravel()
            order = np.argsort(r)
            safe, _mid1, _mid2, unsafe = np.array_split(err[order], 4)
            yield {
                "signal": signal,
                "method": method,
                "low": np.sqrt(safe.mean()),
                "high": np.sqrt(unsafe.mean()),
                "all": np.sqrt(err.mean()),
                "rank_win": int(safe.mean() < unsafe.mean()),
                "risk": np.median(r),
            }


def inferred_azimuth(estimate, im, confidence):
    # Regress low-frequency luminance against the estimated surface normals.
    y, x = np.gradient(estimate)
    normals = np.stack([-x, -y, np.ones_like(x)], axis=-1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    A = normals[::3, ::3].reshape(-1, 3)
    b = cv.GaussianBlur(im, (0, 0), 3)[::3, ::3].ravel()
    prior = confidence[::3, ::3].ravel()
    w = prior
    for _ in range(4):
        light = np.linalg.solve(
            A.T @ (w[:, None] * A) + 0.01 * np.eye(3), A.T @ (w * b)
        )
        w = prior / np.hypot(1, (A @ light - b) / 0.04)
    return np.arctan2(light[1], light[0])


def render(truth):
    # Geometric ripples and painted lines occupy different regions.
    detail = 0.18 * np.sin(0.91 * X + 0.28 * Y) * np.cos(0.48 * Y)
    y, x = np.gradient(truth + detail)
    a = 0.56 + 0.07 * np.sin(0.75 * Y) * (X > 112)
    return detail, np.clip(
        a * (0.83 - 0.45 * x - 0.31 * y) / np.sqrt(1 + x * x + y * y), 0, 1
    )


def run(source, out):
    node = nodes()
    with np.load(source) as masks:
        library = [masks[k] for k in masks.files]
    ranks = []
    fusion = []
    examples = []
    diagnostics = []
    guidance = []
    for seed in range(24):
        for case, z in surfaces(seed):
            if case == "plane":
                continue
            rng = np.random.default_rng(1770 + seed)
            q = np.random.default_rng(740 + seed).uniform(0.43, 0.84)
            detail, im = render(z)
            truth = z + detail
            n = height(node, im)
            for mode in (1, 2, 0):
                image = np.ascontiguousarray(
                    np.repeat(im[:, :, None], 3, axis=2), dtype="f"
                )
                test = np.empty_like(n)
                status = node._natural(
                    W,
                    H,
                    image,
                    mode,
                    np.arctan2(0.31, 0.45),
                    0.65,
                    16,
                    test,
                    np.empty_like(n),
                    np.empty(3, "f"),
                )
                if status != b"ok":
                    raise RuntimeError(status)
                hp = test - cv.GaussianBlur(test, (0, 0), 3)
                for area, region in [
                    ("clean", np.s_[8:-8, 8:100]),
                    ("paint", np.s_[8:-8, 120:-8]),
                ]:
                    diagnostics.append(
                        {
                            "seed": seed,
                            "shape": case,
                            "mode": str(mode) + area,
                            "correlation": correlation(hp[region], detail[region]),
                        }
                    )
            patterns = templates(library, seed)
            tables = [match_table(m, observe(m, truth, q, rng)) for m in patterns]
            for count in (1, 3):
                rows = combine(tables[:count])
                estimate, risks, distance = maps(rows)
                for scores in rank_errors(estimate, z, risks, distance):
                    ranks.append(dict(seed=seed, shape=case, probes=count, **scores))
                risk = cv.resize(risks[0], (W, H))
                confidence = 1 / (1 + (risk / 3) ** 2)
                results = dict(variants(n, estimate, confidence))
                azimuth = inferred_azimuth(estimate, im, confidence)
                guided = np.empty_like(n)
                if (
                    node._natural(
                        W,
                        H,
                        image,
                        0,
                        azimuth,
                        0.65,
                        16,
                        guided,
                        np.empty_like(n),
                        np.empty(3, "f"),
                    )
                    != b"ok"
                ):
                    raise RuntimeError("Guided Natural failed")
                guided_maps = dict(variants(guided, estimate, confidence))
                angle = abs(np.angle(np.exp(1j * (azimuth - np.arctan2(0.31, 0.45)))))
                for kind, arr in [
                    ("auto", results["matched"]),
                    ("guided", guided_maps["matched"]),
                ]:
                    hp = arr - cv.GaussianBlur(arr, (0, 0), 3)
                    clean = np.s_[8:-8, 8:100]
                    paint = np.s_[8:-8, 120:-8]
                    guidance.append(
                        {
                            "seed": seed,
                            "shape": case,
                            "mode": kind,
                            "probes": count,
                            "angle": np.degrees(angle),
                            "clean": correlation(hp[clean], detail[clean]),
                            "paint": correlation(hp[paint], detail[paint]),
                        }
                    )
                for mode, result in results.items():
                    fusion.append(
                        dict(
                            seed=seed,
                            shape=case,
                            probes=count,
                            mode=mode,
                            **metrics(result, truth, n),
                        )
                    )
                if seed == 0 and case in ("dome", "waves"):
                    np.savez_compressed(
                        out / f"{case}-{count}-support.npz",
                        height_risk=risks[0],
                        slope_risk=risks[1],
                        bending_risk=risks[2],
                        distance=distance,
                        estimated=estimate,
                        reference=truth,
                        natural=n,
                    )
                    if count == 3:
                        samples(node, out, case, results)
                        samples(node, out, case + "-guided", guided_maps)
                    examples.append(
                        (
                            case,
                            count,
                            distance,
                            risks,
                            abs(z - estimate),
                            truth,
                            results,
                        )
                    )
    save(out / "guidance.csv", guidance)
    save(out / "micro.csv", diagnostics)
    save(out / "rank.csv", ranks)
    save(out / "fusion.csv", fusion)
    gallery(out, examples, node)


def gallery(out, examples, node):
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype("DejaVuSans.ttf", 16)
    for style, labels in [
        (
            "evidence",
            [
                "Shadow traces",
                "Height risk",
                "Slope risk",
                "Bending risk",
                "Height error",
            ],
        ),
        (
            "fusion",
            [
                "Truth",
                "Natural Image",
                "Split preview",
                "Matched preview",
                "Spectral preview",
            ],
        ),
    ]:
        page = Image.new("RGB", (1056, 845), "#102130")
        d = ImageDraw.Draw(page)
        for j, label in enumerate(labels):
            d.text((16 + 207 * j, 15), label, font=font, fill="white")
        for i, (case, count, distance, risks, error, truth, results) in enumerate(
            examples
        ):
            y = 78 + i * 188
            d.text(
                (16, y - 26),
                f"{case.capitalize()}   /   {count} shadow"
                + ("s" if count > 1 else ""),
                font=font,
                fill="#ffd17a",
            )
            if style == "evidence":

                def heat(a, limit):
                    return cv.applyColorMap(
                        np.clip(cv.resize(a, (W, H)) * 255 / limit, 0, 255).astype(
                            "uint8"
                        ),
                        cv.COLORMAP_INFERNO,
                    )[:, :, ::-1]

                images = [
                    ((distance < 1) * 255).astype("uint8"),
                    *[heat(a, b) for a, b in zip(risks, [5, 0.3, 0.02])],
                    heat(error, 3),
                ]
            else:
                images = [
                    display(a)
                    for a in [
                        truth,
                        results["natural"],
                        results["split"],
                        results["matched"],
                    ]
                ]
                rgb = np.empty((H, W, 3), "uint8")
                node._spectral(H * W, 1 - images[-1].astype("f") / 255, rgb)
                images.append(rgb)
            for j, image in enumerate(images):
                page.paste(Image.fromarray(image), (16 + 207 * j, y))
        d.text(
            (16, 808),
            "Brighter means greater uncertainty or error. Each column has a fixed scale."
            if style == "evidence"
            else "Separate display stretches. Spectral color encodes the matched map. Controlled shadows and surface texture.",
            font=font,
            fill="white",
        )
        page.save(out / (style + ".png"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    run(args.source, args.output)
