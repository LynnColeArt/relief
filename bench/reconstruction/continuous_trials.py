"""Finite-window test scenes with independent analytic slopes."""

import numpy as np
from adaptive import SD, L, N, X, Y
from continuous import run
from dense import render


def scene(i, case, noise):
    rng = np.random.default_rng(72000 + i)
    phase = rng.uniform(0, 2 * np.pi, 3)
    directions = rng.choice([-1, 1], size=(3, 2))
    if case in ("random", "tilted"):
        offsets = rng.uniform(-0.5, 0.5, (3, 2))
    else:
        offsets = directions * float(case)
    if case != "tilted":
        offsets[0, 1] = 0
    frequencies = np.array([[4, 0], [1, 3], [-6, 1]]) + offsets
    z, p, q = np.zeros((3, 32, 32))
    for amp, (u, v), angle in zip([0.36, 0.19, 0.11], frequencies, phase, strict=True):
        kx, ky = 2 * np.pi * np.array([u, v]) / 32
        phi = kx * (X - 15.5) + ky * (Y - 15.5) + angle
        z += amp * np.cos(phi)
        p -= amp * kx * np.sin(phi)
        q -= amp * ky * np.sin(phi)
    im = render(p, q, L) + np.random.default_rng(85000 + i).normal(0, noise, z.shape)
    depths = z.ravel() + np.random.default_rng(94000 + i).normal(0, SD, N)
    return z.ravel(), im, depths, frequencies


def trial(job):
    i, case, noise, method = job
    z, im, d, f = scene(i, case, noise)
    order = (
        np.random.default_rng(132000 + i).permutation(N) if method == "random" else None
    )
    path = run(
        im,
        noise,
        d.__getitem__,
        integer=method == "grid",
        width=6 if method == "wide" else 3,
        budget=16,
        trace=True,
        order=order,
    )
    rows = []
    for n, (field, modes, risk, ready, site) in enumerate(path):
        delta = np.minimum(
            np.linalg.norm(f[:, None] - modes[:, 2:], axis=2),
            np.linalg.norm(f[:, None] + modes[:, 2:], axis=2),
        )
        mask = np.ones(N, bool)
        if n:
            mask[[row["site"] for row in rows[1:]] + [site]] = False
        rows.append(
            {
                "trial": i,
                "case": case,
                "sigma": noise,
                "method": method,
                "n": n,
                "site": site,
                "risk": risk,
                "ready": int(ready),
                "r2": 1 - (field - z).var() / z.var(),
                "withheld": 1 - (field - z)[mask].var() / z[mask].var(),
                "found": len(modes),
                "max_distance": delta.min(1).max(),
            }
        )
    assert len(rows) == 17
    return rows


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    from dense import write

    with ProcessPoolExecutor(5) as pool:
        rows = []
        for method, cases, levels, count in [
            ("adaptive", ["0", "0.25", "0.5", "random", "tilted"], [0.005, 0.03], 30),
            ("adaptive", ["0.5", "random"], [0.01, 0.02], 30),
            ("grid", ["0", "0.5", "random"], [0.005, 0.03], 15),
            ("random", ["0.5", "random"], [0.03], 30),
            ("holdout", ["0.5", "random"], [0.03], 30),
        ]:
            for sd in levels:
                jobs = [
                    (i, case, sd, method)
                    for case in cases
                    for i in (
                        range(1000, 1000 + count)
                        if method == "holdout"
                        else range(count)
                    )
                ]
                rows.extend(r for result in pool.map(trial, jobs) for r in result)
                write("continuous.csv", rows)
                print(method, sd, len(rows), flush=True)
        jobs = [(i, "tilted", 0.03, "wide") for i in range(30)]
        jobs.extend((i, "0.5", 0.03, "wide") for i in range(1000, 1030))
        write(
            "continuous-wide.csv",
            [r for result in pool.map(trial, jobs) for r in result],
        )
