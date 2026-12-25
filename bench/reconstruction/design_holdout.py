"""Repeat the adaptive budgets on fresh phase and sensor draws."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from adaptive import SD, L, N, infer, trajectory, winding
from dense import render, surface, write
from expand import reopen


def validate(job):
    i, sd = job
    z, p, q = surface(i, seed=591736)
    im = render(p, q, L) + np.random.default_rng(311000 + i).normal(0, sd, z.shape)
    values = z.ravel() + np.random.default_rng(155000 + i).normal(0, SD, N)
    sites = []

    def measure(site):
        sites.append(site)
        return values[site]

    bank = infer(im, sd)
    rows = []
    for n, (field, risk) in enumerate(trajectory(bank, measure, budget=10)):
        row = {
            "trial": i,
            "sigma": sd,
            "count": n,
            "r2": 1 - (field - z.ravel()).var() / z.var(),
            "risk": risk,
        }
        if sd >= 0.04 and n >= 7:
            recovered = reopen(im, sd, sites, values[sites])
            row["expanded"] = 1 - (recovered - z.ravel()).var() / z.var()
            fixed = winding()[:n]
            alt = reopen(im, sd, fixed, values[fixed])
            row["winding"] = 1 - (alt - z.ravel()).var() / z.var()
        rows.append(row)
    return rows


if __name__ == "__main__":
    jobs = [
        (i, s) for s in (0.01, 0.02, 0.03, 0.04, 0.05, 0.075) for i in range(1000, 1050)
    ]
    with ProcessPoolExecutor(4) as pool:
        write(
            "adaptive-holdout.csv",
            [row for rows in pool.map(validate, jobs) for row in rows],
        )
