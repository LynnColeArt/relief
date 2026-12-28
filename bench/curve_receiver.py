"""Shape from an elevated silhouette, with known horizontal projection direction."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from cast_lab import save

H, W = 144, 192
Y, X = np.indices((H, W), dtype="f")
GAP = 42.0
SCALE = 80.0
U = (X - (W - 1) / 2) / SCALE
V = (Y - (H - 1) / 2) / SCALE


def design(x, y, degree):
    u = (x - (W - 1) / 2) / SCALE
    v = (y - (H - 1) / 2) / SCALE
    # Center all nonconstant functions on the full grid, fixing mean depth.
    return np.stack(
        [np.ones_like(u)]
        + [
            u**i * v ** (k - i) - MOMENTS[i, k - i]
            for k in range(1, degree + 1)
            for i in range(k + 1)
        ],
        axis=-1,
    )


MOMENTS = {
    (i, k - i): float((U**i * V ** (k - i)).mean())
    for k in range(1, 5)
    for i in range(k + 1)
}
BASIS = design(X, Y, 4)


def bumps(x, y):
    # Smooth local corrections to the quadratic, independent of surface family.
    cx, cy = np.meshgrid(np.arange(0, W + 1, 32), np.arange(0, H + 1, 36))
    return np.exp(
        -((x[..., None] - cx.ravel()) ** 2 + (y[..., None] - cy.ravel()) ** 2)
        / (2 * 35.0**2)
    )


GAUSS = bumps(X, Y)
MEAN = GAUSS.mean((0, 1))
FLEX = np.concatenate([BASIS[:, :, :6], GAUSS - MEAN], axis=2)


def surfaces(seed):
    rng = np.random.default_rng(314 + seed)
    a = rng.uniform(-1.4, 1.4)
    u, v = U * np.cos(a) + V * np.sin(a), V * np.cos(a) - U * np.sin(a)
    r = rng.uniform(2.35, 3.1)
    for name, z in [
        ("plane", 2 * u - v),
        ("cylinder", 65 * np.sqrt(r * r - u * u)),
        ("dome", 65 * np.sqrt(r * r - u * u - v * v)),
        ("saddle", 12 * (u * u - 0.8 * v * v)),
        ("waves", 6 * np.cos(3 * u) * np.sin(3 * v)),
    ]:
        yield name, z - z.mean()


def templates(library, seed):
    result = []
    for j, (cx, cy, w, h) in enumerate(
        [(75, 72, 102, 118), (39, 67, 66, 110), (119, 74, 70, 118)]
    ):
        m = np.zeros_like(X)
        a = library[3 * seed + j]
        m[cy - h // 2 : cy + h // 2, cx - w // 2 : cx + w // 2] = cv.resize(
            a.astype("f"), (w, h), interpolation=cv.INTER_LINEAR
        )
        result.append(m)
    return result


def observe(mask, z, q, rng):
    source = X - q * (GAP - z)
    shadow = cv.remap(mask, source.astype("f"), Y, cv.INTER_LINEAR)
    return cv.GaussianBlur(shadow, (5, 5), 0.9) + rng.normal(0, 0.023, X.shape)


def crossings(image):
    y, x = np.where(np.diff((image > 0.5).astype("i"), axis=1))
    delta = image[y, x + 1] - image[y, x]
    return y, x + (0.5 - image[y, x]) / delta, np.sign(delta)


def match_table(mask, shadow):
    sy, sx, sp = crossings(mask)
    y, x, p = crossings(shadow)
    # Match transitions of the same polarity along a light ray.
    row = []
    for i, (v, u, sign) in enumerate(zip(y, x, p)):
        d = u - sx[(sy == v) & (sp == sign)]
        d = d[(d > 0) & (d < 65)]
        if len(d):
            row.append((i, d))
    idx = np.array([i for i, d in row], int)
    table = np.full((len(row), max((len(d) for i, d in row), default=1)), np.inf)
    for j, (_, d) in enumerate(row):
        table[j, : len(d)] = d
    return x[idx], y[idx], table


def combine(rows):
    width = max(t.shape[1] for _, _, t in rows)
    x, y, t = zip(*rows)
    return (
        np.concatenate(x),
        np.concatenate(y),
        np.vstack(
            [
                np.pad(a, ((0, 0), (0, width - a.shape[1])), constant_values=np.inf)
                for a in t
            ]
        ),
    )


def fit(rows, degree, oracle=None, local=False, *, information=False):
    x, y, t = rows
    A = design(x, y, degree)
    if local:
        A = np.column_stack([A, bumps(x, y) - MEAN])
    if len(x) < A.shape[1]:
        raise ValueError("Missing contour support")
    # Each edge contributes at most one vote per displacement bin.
    grid = np.arange(10, 45)
    votes = [(np.min(abs(t - d), axis=1) < 4).sum() for d in grid]
    c = np.zeros(A.shape[1])
    c[0] = grid[np.argmax(votes)]
    penalty = np.diag(
        [0]
        + [
            (0.002 if local else 0.12) * k**2
            for k in range(1, degree + 1)
            for _ in range(k + 1)
        ]
        + ([0.18] * len(MEAN) if local else [])
    )
    for scale in [9, 6, 4, 3, 2, 1.5, 1, 1, 0.8, 0.8]:
        pred = A @ c
        observed = (
            t[np.arange(len(x)), abs(t - pred[:, None]).argmin(1)]
            if oracle is None
            else oracle
        )
        weight = 1 / (1 + ((pred - observed) / scale) ** 2)
        c = np.linalg.solve(
            A.T @ (weight[:, None] * A) + penalty, A.T @ (weight * observed)
        )
    light = c[0] / GAP
    z = -((FLEX if local else BASIS)[:, :, 1 : len(c)] @ c[1:]) / max(light, 0.1)
    if information:
        return z, light, observed, A.T @ (weight[:, None] * A), penalty
    return z, light, observed


def curvature(z):
    # Graph Hessian on a 5 px stencil, including both mixed entries.
    a = z[5:-5, 5:-5]
    xx = z[5:-5, 10:] + z[5:-5, :-10] - 2 * a
    yy = z[10:, 5:-5] + z[:-10, 5:-5] - 2 * a
    xy = (z[10:, 10:] + z[:-10, :-10] - z[10:, :-10] - z[:-10, 10:]) / 4
    # Shape operator in an orthonormalized tangent frame. For g = grad(z),
    # G = I + gg^T. Its inverse square root is I - gg^T / (w(w+1)).
    u = (z[5:-5, 10:] - z[5:-5, :-10]) / 10
    v = (z[10:, 5:-5] - z[:-10, 5:-5]) / 10
    w = np.sqrt(1 + u * u + v * v)
    f = 1 / (w * (w + 1))
    a, b, c = 1 - u * u * f, -u * v * f, 1 - v * v * f
    return np.stack(
        [
            a * a * xx + 2 * a * b * xy + b * b * yy,
            b * b * xx + 2 * b * c * xy + c * c * yy,
            np.sqrt(2) * (a * b * xx + (a * c + b * b) * xy + b * c * yy),
        ]
    ) / (25 * w)


def rms(a):
    return np.sqrt(np.mean(a * a))


def mirror(m):
    x, _, w, _ = cv.boundingRect((m > 0.5).astype("uint8"))
    a = m.copy()
    a[:, x : x + w] = m[:, x : x + w][:, ::-1]
    return a


def trial(seed, kind, z, q, patterns):
    rng = np.random.default_rng(1770 + seed)
    images = [observe(m, z, q, rng) for m in patterns]
    rows = [match_table(m, s) for m, s in zip(patterns, images)]
    merged = np.maximum.reduce(patterns)
    single = match_table(merged, observe(merged, z, q, rng))
    full = combine(rows)
    moved = []
    for m in patterns:
        for dx, dy in [(-26, 15), (23, -15)]:
            shifted = cv.warpAffine(m, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H))
            moved.append(match_table(shifted, observe(shifted, z, q, rng)))
    dense = combine(rows + moved)
    wrong = combine([match_table(mirror(m), s) for m, s in zip(patterns, images)])
    H0 = curvature(z)
    for name, data, degree in [
        ("one", rows[0], 2),
        ("union", single, 2),
        ("joint", full, 2),
        ("oracle", full, 2),
        ("quartic", full, 4),
        ("local", full, 2),
        ("moved", dense, 2),
        ("mirror", wrong, 2),
        ("dense_quad", dense, 2),
    ]:
        x, y, t = data
        displacement = q * (
            GAP
            - cv.remap(
                z, x.astype("f")[:, None], y.astype("f")[:, None], cv.INTER_LINEAR
            ).ravel()
        )
        exact = t[np.arange(len(x)), abs(t - displacement[:, None]).argmin(1)]
        estimate, light, chosen = fit(
            data,
            degree,
            exact if name == "oracle" else None,
            local=name in ("local", "moved"),
        )
        h = curvature(estimate)
        row = {
            "seed": seed,
            "shape": kind,
            "method": name,
            "points": len(x),
            "ambiguous": (np.isfinite(t).sum(1) > 1).mean(),
            "matched": (abs(chosen - displacement) < 1.5).mean(),
            "light": q,
            "estimated": light,
            "height_rmse": rms(estimate - z),
            "flat": rms(z),
            "curvature_error": rms(h - H0),
            "curvature": rms(H0),
            "right_strip": rms((estimate - z)[:, 150:]),
        }
        yield row, images[0], estimate


def run(path, out):
    with np.load(path) as archive:
        library = [archive[k] for k in archive.files]
    rows = []
    panels = []
    for seed in range(24):
        patterns = templates(library, seed)
        q = np.random.default_rng(740 + seed).uniform(0.43, 0.84)
        for kind, z in surfaces(seed):
            trials = list(trial(seed, kind, z, q, patterns))
            rows.extend(t[0] for t in trials)
            if seed == 0:
                panels.append(
                    (
                        kind,
                        patterns[0],
                        trials[0][1],
                        z,
                        trials[0][2],
                        trials[2][2],
                        trials[6][2],
                    )
                )
    save(out / "curves.csv", rows)
    gallery(out, panels)


def gallery(out, panels):
    from PIL import Image, ImageDraw, ImageFont

    page = Image.new("RGB", (1248, 994), "#132131")
    d = ImageDraw.Draw(page)
    font = ImageFont.truetype("DejaVuSans.ttf", 16)
    for j, label in enumerate(
        [
            "Caster 1",
            "Shadow 1",
            "True height",
            "One caster",
            "Three casters",
            "Nine, local fit",
        ]
    ):
        d.text((16 + j * 205, 14), label, font=font, fill="white")
    for i, (kind, *arrays) in enumerate(panels):
        y = 69 + 181 * i
        d.text((16, y - 23), kind.capitalize(), font=font, fill="#ffc88a")
        for j, a in enumerate(arrays):
            if j < 2:
                rgb = np.clip(225 - 185 * a, 0, 255).astype("uint8")
            else:
                rgb = cv.applyColorMap(
                    np.clip(128 + 5 * a, 0, 255).astype("uint8"), cv.COLORMAP_VIRIDIS
                )[:, :, ::-1]
            page.paste(Image.fromarray(rgb), (16 + j * 205, y))
    d.text(
        (16, 966),
        "Controlled projections of SOBA silhouettes. Height runs from −25 (purple) to +25 (yellow) pixel units. First seed of 24.",
        font=font,
        fill="white",
    )
    page.save(out / "curves.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("templates", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    run(args.templates, args.output)
