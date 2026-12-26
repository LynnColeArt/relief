"""Paired finite-window chirp fixtures. Only the scorer knows the planted modes."""

import chirp
import continuous
import numpy as np
from adaptive import SD, L, N, X, Y
from dense import render


def scene(i, family, strength, noise, scale=1.0):
    rng = np.random.default_rng(147000 + i)
    angles = rng.uniform(-np.pi, np.pi, 3)
    k = np.array([[4.0, 0], [1.0, 3.0], [-6.0, 1.0]]) + rng.uniform(-0.4, 0.4, (3, 2))
    k[0, 1] = 0
    direction = k / np.linalg.norm(k, axis=1, keepdims=True)
    if family == "bend":
        direction = np.column_stack((-direction[:, 1], direction[:, 0]))
    elif family == "mixed":
        angle = rng.uniform(0, np.pi, 3)
        direction = np.column_stack((np.cos(angle), np.sin(angle)))
    elif family != "stretch":
        raise ValueError(family)
    h = (
        strength
        * direction[:, :, None]
        * direction[:, None, :]
        * np.array([1, -1, 1])[:, None, None]
    )
    x = (X - 15.5) / 32
    y = (Y - 15.5) / 32
    z, p, q = np.zeros((3, 32, 32))
    modes = []
    for amp, theta, (u, v), mat in zip([0.36, 0.19, 0.11], angles, k, h, strict=True):
        amp *= scale
        xx, xy, yy = mat[0, 0], mat[0, 1], mat[1, 1]
        phase = theta + 2 * np.pi * (
            u * x + v * y + 0.5 * (xx * x * x + 2 * xy * x * y + yy * y * y)
        )
        z += amp * np.cos(phase)
        slope = -amp * np.sin(phase) * 2 * np.pi / 32
        p += slope * (u + xx * x + xy * y)
        q += slope * (v + xy * x + yy * y)
        modes.append([amp * np.cos(theta), -amp * np.sin(theta), u, v, xx, xy, yy])
    image = render(p, q, L) + np.random.default_rng(148000 + i).normal(
        0, noise, z.shape
    )
    depths = z.ravel() + np.random.default_rng(149000 + i).normal(0, SD, N)
    return z.ravel(), image, depths, np.array(modes)


def trial(job):
    i, family, strength, noise, method, *options = job
    scale = options[0] if options else 1.0
    z, im, d, _ = scene(i, family, strength, noise, scale)
    solver = continuous if method == "stationary" else chirp
    order = (
        np.random.default_rng(150000 + i).permutation(N) if method == "random" else None
    )
    path = solver.run(im, noise, d.__getitem__, trace=True, budget=20, order=order)
    rows = []
    mask = np.ones(N, bool)
    for n, (field, modes, risk, ready, site) in enumerate(path):
        if n:
            assert mask[site]
            mask[site] = False
        rows.append(
            {
                "trial": i,
                **({"scale": scale} if options else {}),
                "family": family,
                "strength": strength,
                "sigma": noise,
                "method": method,
                "n": n,
                "site": site,
                "risk": risk,
                "ready": int(ready),
                "r2": 1 - (field - z).var() / z.var(),
                "withheld": 1 - (field - z)[mask].var() / z[mask].var(),
                "found": len(modes),
            }
        )
    assert len(rows) == 21
    return rows


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    from dense import write

    with ProcessPoolExecutor(7) as pool:
        rows = []
        for method, family, levels, strengths, start, count in [
            ("adaptive", "mixed", [0.02, 0.005, 0.03], [0, 1, 2, 4], 0, 20),
            ("adaptive", "stretch", [0.02], [1, 2, 4], 0, 15),
            ("adaptive", "bend", [0.02], [1, 2, 4], 0, 15),
            ("stationary", "mixed", [0.02], [0, 1, 2, 4], 0, 10),
            ("random", "mixed", [0.02], [2, 4], 0, 15),
            ("holdout", "mixed", [0.02], [1, 2, 4], 1000, 20),
        ]:
            for noise in levels:
                for strength in strengths:
                    jobs = [
                        (i, family, strength, noise, method)
                        for i in range(start, start + count)
                    ]
                    results = list(pool.map(trial, jobs))
                    rows.extend(r for group in results for r in group)
                    write("chirps.csv", rows)
                    print(
                        method,
                        family,
                        noise,
                        strength,
                        [
                            sum(p[n]["r2"] >= 0.99 for p in results)
                            for n in (0, 4, 8, 12, 16, 20)
                        ],
                        flush=True,
                    )
        jobs = [
            (i, "mixed", 2, 0.02, "scale", scale)
            for scale in (0.6, 1.5)
            for i in range(15)
        ]
        write("chirp-scale.csv", [r for group in pool.map(trial, jobs) for r in group])
        jobs = [
            (i, family, 4, 0.02, "holdout")
            for family in ("stretch", "bend")
            for i in range(1000, 1020)
        ]
        write(
            "chirp-directions.csv",
            [r for group in pool.map(trial, jobs) for r in group],
        )
