"""Paired replay. Only this module knows the surface parameters."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from adaptive import SD, L, N, X, Y
from dense import render, surface, write
from discovery import recover


def fixture(i, count, fourth=(3, -2)):
    z, p, q = surface(i, seed=591736)
    k = 2 * np.pi / 32
    truth = [(4, 0), (1, 3), (6, -1)]
    for j, (u, v, amp) in enumerate(
        [(*fourth, 0.06), (2, 5, 0.08), (5, 4, 0.07)], start=4
    ):
        if j > count:
            break
        phase = np.random.default_rng(573 + i + 10000 * (j - 4)).uniform(0, 2 * np.pi)
        angle = k * (u * X + v * Y) + phase
        z += amp * np.cos(angle)
        p -= amp * u * k * np.sin(angle)
        q -= amp * v * k * np.sin(angle)
        truth.append((u, v))
    return z, p, q, truth


def trial(job):
    i, noise, count, *variation = job
    z, p, q, truth = fixture(i, count, *variation)
    image = render(p, q, L) + np.random.default_rng(311000 + i).normal(
        0, noise, z.shape
    )
    values = z.ravel() + np.random.default_rng(155000 + i).normal(0, SD, N)
    sites = []

    def read(site):
        sites.append(site)
        return values[site]

    modes, history, path, stop = recover(image, noise, read, trace=True)
    rows = []
    for n, (field, risk) in enumerate(path):
        rows.append(
            {
                "trial": i,
                "sigma": noise,
                "waves": count,
                "found": len(modes),
                "exact": int(set(modes) == set(truth)),
                "count": n,
                "site": sites[n - 1] if n else -1,
                "stop": int(stop == n),
                "risk": risk,
                "r2": 1 - (field - z.ravel()).var() / z.var(),
                "modes": str(modes) if not n else "",
                "history": str(history) if not n else "",
            }
        )
    assert len(rows) == 17
    return rows


def transfer(pool):
    for freq in [(1, -1), (3, 1), (6, 2), (2, -4), (5, 0), (7, 3)]:
        jobs = [(i, sd, 4, freq) for sd in (0.005, 0.03) for i in range(3000, 3020)]
        for rows in pool.map(trial, jobs):
            stop = next((r for r in rows if r["stop"]), None)
            r = stop or rows[-1]
            yield {
                "u": freq[0],
                "v": freq[1],
                "trial": r["trial"],
                "sigma": r["sigma"],
                "found": r["found"],
                "exact": r["exact"],
                "depths": r["count"],
                "stopped": r["stop"],
                "r2": r["r2"],
                "modes": rows[0]["modes"],
            }


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        jobs = [
            (i, sd, c) for c in (4, 3, 5, 6) for sd in (0.005, 0.03) for i in range(30)
        ]
        jobs.extend((i, sd, 4) for sd in (0.005, 0.03) for i in range(2000, 2050))
        write("discovery.csv", [row for rows in pool.map(trial, jobs) for row in rows])
        write("discovery-transfer.csv", list(transfer(pool)))
