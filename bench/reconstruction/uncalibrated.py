"""Development cases for conditional, misspecified and blind inference."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from dense import TAU, light, render, run, summary, write

N = 16
Y, X = np.indices((N, N))
PRINT = np.cos(TAU * (X + 2 * Y) / N)
L = light(45)


def observe(trial):
    phase = np.random.default_rng(2100 + trial).random(2) * TAU
    a, b = 2 * TAU * X / N + phase[0], TAU * (X + 2 * Y) / N + phase[1]
    z = 0.12 * np.cos(a) + 0.055 * np.cos(b)
    p = -TAU / N * (0.24 * np.sin(a) + 0.055 * np.sin(b))
    q = -TAU / N * 0.11 * np.sin(b)
    return z, p, q


def projection(p, q):
    # Whiten at sigma=.01. The supplied test mode is for scoring only.
    e = 1e-6

    def col(x, y):
        return (
            (render(p + x * e, q + y * e, L) - render(p - x * e, q - y * e, L))
            / (2 * e * 0.01)
        ).ravel()

    mode = col(np.cos(2 * TAU * X / N), 0)
    material = render(p, q, L, 1).ravel() / 0.01
    light_cols = []
    for v in [np.array([1.0, -1.0, 0]), np.cross(L, [1.0, -1.0, 0])]:
        v /= np.linalg.norm(v)
        light_cols.append(
            (
                (render(p, q, L + e * v) - render(p, q, L - e * v)) / (2 * e * 0.01)
            ).ravel()
        )
    cols = [material, *light_cols, col(PRINT, 2 * PRINT)]
    basis, _, _ = np.linalg.svd(np.array(cols).T, full_matrices=False)
    residual = mode - basis @ (basis.T @ mode)
    assert material.min() > 0
    return {
        "raw": np.linalg.norm(mode),
        "restricted": np.linalg.norm(residual),
        "free": np.linalg.norm(mode - material * (mode / material)),
    }


def trial(i):
    z, p, q = observe(i)
    base = render(p, q, L)
    rho = 0.6 + 0.09 * PRINT
    colored = 0.6 + 0.1 * (0.2126 - 0.7152) * PRINT
    textured = render(p, q, L, rho)
    # Exact same image attainable by printing a flat substrate.
    twin = base / (-L[2])
    assert (twin >= 0).all() and (twin <= 1).all()
    np.testing.assert_allclose(render(0, 0, L, twin), base)
    np.testing.assert_allclose(render(-p, -q, L * [-1, -1, 1]), base)
    cases = [
        ("matched", base, L, None),
        ("light_error", base, light(60), None),
        ("print", textured, L, None),
        ("known_print", textured, L, rho),
        ("combined", textured, light(60), None),
        ("color_luminance", render(p, q, L, colored), L, None),
        ("saturation", base.clip(max=0.44), L, None),
        ("cast_shadow", base * np.where(X < 4, 0.3, 1), L, None),
        ("gloss", base + 0.12 * np.exp(-((X - 8) ** 2 + (Y - 8) ** 2) / 8), L, None),
    ]
    records = []
    for name, image, l, r in cases:
        v = run(image, l, reflectance=r, outer=16, inner=60)
        h = v["fields"][0]
        records.append(
            dict(
                case=name,
                trial=i,
                r2=1 - (np.std(h - z) / np.std(z)) ** 2,
                false_rms=np.std(h) if name == "matched" else None,
                **summary(v["reports"][0]),
            )
        )
    candidates = []
    blind = []
    for case, image in [
        ("uniform", base),
        ("print", textured),
        ("flat", np.full_like(z, -L[2] * 0.6)),
    ]:
        # Calibrated intensity scale fixed across all trials. No light/shape input.
        v = run(image / 0.6, [0, 0, -1], albedo=1, blind=True, outer=16, inner=60)
        choice = v["choice"]
        scores = []
        for j, (h, info) in enumerate(zip(v["fields"], v["reports"])):
            score = 1 - (np.std(h - z) / np.std(z)) ** 2 if case != "flat" else None
            scores.append(score)
            candidates.append(
                dict(
                    trial=i,
                    case=case,
                    index=j,
                    tilt=0 if not j else [30, 45, 60][(j - 1) // 8],
                    azimuth=((j - 1) % 8) * 45 if j else 0,
                    r2=score,
                    **summary(info),
                )
            )
        j = choice["preview"]
        blind.append(
            dict(
                trial=i,
                case=case,
                **choice,
                preview_r2=scores[j],
                reverse_r2=1 - (np.std(v["fields"][j] + z) / np.std(z)) ** 2
                if case != "flat"
                else None,
                oracle_upper=max(scores) if case != "flat" else None,
                preview_rms=v["fields"][j].std(),
                status=v["reports"][j]["status"],
            )
        )
    return records, blind, candidates, dict(trial=i, **projection(p, q))


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        groups = list(pool.map(trial, range(12)))
    for idx, name in enumerate(["material", "blind-dense", "candidates"]):
        write(name + ".csv", [row for group in groups for row in group[idx]])
    write("projection.csv", [group[3] for group in groups])
