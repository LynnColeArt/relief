"""Check projection math, archived inputs and early stopping independently."""

import csv
from pathlib import Path

import numpy as np
from adaptive import FLAT, SD, L, N, infer, trajectory
from dense import render
from discovery import discover, recover, screen
from discovery_trials import fixture


def projections():
    rng = np.random.default_rng(83)
    residual = rng.normal(size=97)
    columns = rng.normal(size=(60, 2, 97))
    results = np.empty((60, 3))
    assert screen()(60, 97, residual, columns, results)
    for (gain, u, v), pair in zip(results, columns, strict=True):
        coeff = np.linalg.lstsq(pair.T, residual, rcond=None)[0]
        np.testing.assert_allclose([u, v], coeff, atol=1e-12)
        error = residual - coeff @ pair
        np.testing.assert_allclose(
            gain, residual @ residual - error @ error, atol=1e-12
        )
    assert discover(np.full((32, 32), FLAT), 0.005)[0] == ()


def replay():
    root = Path("bench/results")
    with (root / "adaptive/adaptive-control.csv").open() as f:
        archived = list(csv.DictReader(f))
    with (root / "discovery.csv").open() as f:
        stops = {
            (int(r["trial"]), float(r["sigma"])): r
            for r in csv.DictReader(f)
            if r["waves"] == "4" and r["stop"] == "1"
        }
    assert len(archived) == 60 * 17
    for start in range(0, len(archived), 17):
        target = archived[start : start + 17]
        i = int(target[0]["trial"])
        sd = float(target[0]["sigma"])
        z, p, q, _ = fixture(i, 4)
        image = render(p, q, L) + np.random.default_rng(311000 + i).normal(
            0, sd, z.shape
        )
        values = z.ravel() + np.random.default_rng(155000 + i).normal(0, SD, N)
        old = trajectory(infer(image, sd), values.__getitem__)
        for (estimate, risk), r in zip(old, target, strict=True):
            np.testing.assert_allclose(
                [1 - (estimate - z.ravel()).var() / z.var(), risk],
                [float(r["r2"]), float(r["risk"])],
                atol=1e-9,
                rtol=1e-8,
            )
        stop = stops[i, sd]
        requests = []

        def read(j, requests=requests, values=values):
            requests.append(j)
            return values[j]

        _, _, path, n = recover(image, sd, read)
        assert n == int(stop["count"]) == len(requests) == len(set(requests))
        estimate, risk = path[-1]
        np.testing.assert_allclose(
            [1 - (estimate - z.ravel()).var() / z.var(), risk],
            [float(stop["r2"]), float(stop["risk"])],
            atol=1e-9,
        )


if __name__ == "__main__":
    projections()
    replay()
