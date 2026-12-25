"""Allow depth observations to reopen frequencies discarded by image screening."""

import csv
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np
from adaptive import LEVELS, SD, L, N, X, Y
from dense import OUT, render, surface, write


@cache
def dictionary():
    frequencies = [(x, 0) for x in range(1, 8)] + [
        (x, y) for x in range(1, 16) for y in range(-15, 16) if y
    ]
    k = np.array(frequencies) * np.pi / 16
    phase = k @ np.stack([X.ravel(), Y.ravel()])
    b = np.stack([np.cos(phase), np.sin(phase)], axis=1)
    d = np.stack([-np.sin(phase), np.cos(phase)], axis=1)
    return frequencies, b, d * k[:, 0, None, None], d * k[:, 1, None, None]


def reopen(image, noise, sites, values):
    """Enumerate the two uncertain frequencies. Profile out the offset."""
    freq, b, dx, dy = dictionary()
    spectrum = abs(np.fft.rfft2(image))
    spectrum[[0, 16]] = 0
    spectrum[:, [0, 16]] = 0
    j, i = np.unravel_index(spectrum.argmax(), spectrum.shape)
    strong = freq.index((i, j if j < 16 else j - 32))
    other = np.arange(7, len(freq))
    other = other[other != strong]
    pairs = np.array(np.meshgrid(np.arange(7), other)).reshape(2, -1).T
    indices = np.column_stack((np.full(len(pairs), strong), pairs))
    obs = b[:, :, sites][indices].reshape(-1, 6, len(sites))
    obs -= obs.mean(2, keepdims=True)
    target = values - values.mean()
    gram = obs @ obs.swapaxes(1, 2)
    coeff = np.linalg.solve(gram + 1.0e-5 * np.eye(6), (obs @ target)[..., None])[
        ..., 0
    ]

    def field(mat):
        return (coeff[:, None, :] @ mat[indices].reshape(-1, 6, N))[:, 0, :]

    err = (coeff[:, None, :] @ obs)[:, 0, :] - target
    loss = (err**2).sum(1) / SD**2
    # Seven points barely determine six coefficients plus the datum.
    # Break near ties with a fixed image subsample before full rendering.
    pixels = np.random.default_rng(717).choice(N, 64, replace=False)

    def preview(mat):
        block = mat[:, :, pixels][indices].reshape(-1, 6, len(pixels))
        return (coeff[:, None, :] @ block)[:, 0, :]

    error = render(preview(dx), preview(dy), L) - image.ravel()[pixels]
    keep = np.argsort(loss + (error**2).sum(1) / noise**2)[:24]
    indices, coeff = indices[keep], coeff[keep]
    p, q = field(dx), field(dy)
    residual = render(p, q, L) - image.ravel()
    score = loss[keep] + (residual**2).sum(1) / noise**2
    return field(b)[score.argmin()]


def evaluate(job):
    i, sd, method, sites = job
    z, p, q = surface(i, seed=591736)
    image = render(p, q, L) + np.random.default_rng(311000 + i).normal(0, sd, z.shape)
    values = z.ravel() + np.random.default_rng(155000 + i).normal(0, SD, N)
    rows = []
    for n in range(7, 13):
        field = reopen(image, sd, sites[:n], values[sites[:n]])
        rows.append(
            {
                "trial": i,
                "method": method,
                "sigma": sd,
                "count": n,
                "r2": 1 - (field - z.ravel()).var() / z.var(),
            }
        )
    return rows


if __name__ == "__main__":
    paths = {}
    with open(OUT / "adaptive.csv") as f:
        for row in csv.DictReader(f):
            sd = float(row["sigma"])
            if sd in LEVELS[-4:] and int(row["count"]):
                paths.setdefault((int(row["trial"]), sd, row["method"]), []).append(
                    int(row["site"])
                )
    with ProcessPoolExecutor(4) as pool:
        write(
            "adaptive-expand.csv",
            [
                r
                for rows in pool.map(evaluate, [(*key, s) for key, s in paths.items()])
                for r in rows
            ],
        )
