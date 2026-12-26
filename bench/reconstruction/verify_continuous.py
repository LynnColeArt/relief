"""Independent renderer, Jacobian, oracle and live acquisition checks."""

import csv
from pathlib import Path

import numpy as np
from continuous import fields, run, system
from continuous_report import integer_bound
from continuous_trials import scene


def derivatives():
    amp = np.array([0.36, 0.19, 0.11])
    z, im, d, f = scene(0, "0.5", 0)
    phase = np.random.default_rng(72000).uniform(0, 2 * np.pi, 3)
    modes = np.column_stack((amp * np.cos(phase), -amp * np.sin(phase), f))
    height, dz, prediction, j, *_ = fields(modes)
    np.testing.assert_allclose(height, z, atol=2e-14)
    np.testing.assert_allclose(prediction, im.ravel(), atol=2e-14)
    sites = [0, 35, 700, 1023]

    def loss(a):
        return system(a, im.ravel(), 0.03, sites, d[sites])

    _, _, rhs = loss(modes)
    for k in range(modes.size):
        plus = modes.copy()
        minus = modes.copy()
        plus.flat[k] += 1e-6
        minus.flat[k] -= 1e-6
        a, b = fields(plus), fields(minus)
        np.testing.assert_allclose((a[0] - b[0]) / 2e-6, dz[k], atol=1e-8)
        np.testing.assert_allclose((a[2] - b[2]) / 2e-6, j[k], atol=1e-8)
        np.testing.assert_allclose(
            (loss(plus)[0] - loss(minus)[0]) / 4e-6, -rhs[k], atol=1e-5
        )
    bound, count = integer_bound(scene(0, "0", 0)[0])
    assert count == 3 and abs(bound - 1) < 1e-12
    assert integer_bound(z)[0] < 0.99


def replay(i, case, noise, method):
    z, im, d, _ = scene(i, case, noise)
    file = "continuous-wide.csv" if method == "wide" else "continuous.csv"
    with (Path("bench/results") / file).open() as stream:
        target = [
            r
            for r in csv.DictReader(stream)
            if r["case"] == case
            and int(r["trial"]) == i
            and r["method"] == method
            and float(r["sigma"]) == noise
        ]
    assert len(target) == 17
    sites = []

    def read(j):
        assert j not in sites
        sites.append(j)
        return d[j]

    live = list(
        run(
            im,
            noise,
            read,
            budget=16,
            integer=method == "grid",
            width=6 if method == "wide" else 3,
        )
    )
    expected = next((int(r["n"]) for r in target if int(r["ready"])), 16)
    assert len(sites) == expected == len(live) - 1
    for (field, modes, risk, _, j), r in zip(live, target[: len(live)], strict=True):
        assert j == int(r["site"])
        if method == "grid":
            np.testing.assert_array_equal(modes[:, 2:], np.rint(modes[:, 2:]))
        np.testing.assert_allclose(
            [1 - (field - z).var() / z.var(), risk],
            [float(r["r2"]), float(r["risk"])],
            atol=1e-8,
        )


if __name__ == "__main__":
    derivatives()
    for job in [
        (17, "0.5", 0.03, "adaptive"),
        (3, "random", 0.005, "adaptive"),
        (0, "0.5", 0.03, "grid"),
        (1000, "0.5", 0.03, "holdout"),
        (1004, "0.5", 0.03, "wide"),
    ]:
        replay(*job)
