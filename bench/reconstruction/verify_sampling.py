"""Replay adaptive designs through the Zig CLI without providing a mode or start."""

import csv
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from anchors import evaluate
from dense import OUT, light, render, surface

ROOT = Path("bench/results/sampling")


def read(name):
    with (ROOT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def replay(item):
    case, i, expected = item
    z, p, q = surface(i, seed=591736)
    if case == "single":
        z = np.repeat(z.mean(axis=0, keepdims=True), 32, axis=0)
        p = np.repeat(p.mean(axis=0, keepdims=True), 32, axis=0)
        q = np.zeros_like(p)
    l = light(90)
    image = render(p, q, l)
    obs = {
        "model": {"light": list(l), "albedo": 0.6, "stencil": "cubic_periodic"},
        "image": image.ravel().tolist(),
        "sigma": 0.01,
    }
    req = {
        "width": 32,
        "height": 32,
        "periodic": True,
        "transverse": True,
        "input": obs,
        "options": {"eta": 3, "outer": 60, "inner": 96, "delta": 3},
    }
    discrepancy = 0
    with tempfile.TemporaryDirectory() as folder:
        src = Path(folder) / "in.json"
        dst = Path(folder) / "out.json"
        for name in ("image", "pair"):
            src.write_text(json.dumps(req))
            subprocess.run([OUT / "bin/dense", src, dst], check=True)
            result = json.loads(dst.read_text())
            m = result["mode"]
            assert m["cycles"] == 4
            j = result["choice"]["preview"]
            if name == "image":
                assert result["choice"]["ambiguous"] == (case == "single")
                a = m["sites"]
                assert " ".join(map(str, a)) == expected["pair"]["sites"]
                values = z.ravel()[a] + np.random.default_rng(155000 + i).normal(
                    0, 0.005, 2
                )
                target = np.zeros(z.size)
                weights = np.zeros(z.size)
                target[a] = values
                weights[a] = 1 / 0.005**2
                obs["anchors"] = {
                    "height": target.tolist(),
                    "precision": weights.tolist(),
                }
                if case == "single":
                    continue  # exact tie, the preview sign is not evidence
            field = np.array(result["fields"]).reshape(-1, 32, 32)[j]
            r2 = 1 - np.var(field - z) / np.var(z)
            saved = float(expected[name]["r2"])
            discrepancy = max(discrepancy, abs(r2 - saved))
            assert (r2 >= 0.99) == (saved >= 0.99), (case, i, name, r2, saved)
            assert result["reports"][j]["status"] == expected[name]["status"]
    return discrepancy


if __name__ == "__main__":
    with open("bench/results/dense/transverse.csv") as file:
        previous = list(csv.DictReader(file))
    for i in (0, 100):
        g5 = next(
            r
            for r in previous
            if int(r["trial"]) == i
            and r["layout"] == "jitter"
            and r["method"] == "refined"
        )
        assert abs(float(g5["r2"]) - evaluate((i, True))[-1]["r2"]) < 1e-9
    from sampling import fixed, lattice

    for key in ["sampling-fixed", "sampling-repeat"]:
        sample = read(key)
        for row in sample:
            a = np.fromstring(row["sites"], dtype=int, sep=" ")
            n = int(row["n"])
            assert len(a) == len(set(a)) == n and min(a) >= 0 and max(a) < 1024
            if row["method"] == "lattice":
                np.testing.assert_array_equal(a, lattice(n, int(row["step"])))
            if int(row["trial"]) % 100 == 0:
                result = fixed(
                    (
                        int(row["trial"]),
                        row["method"],
                        n,
                        int(row["step"]),
                        int(row["eta"]),
                        False,
                    )
                )
                assert abs(float(row["r2"]) - result["r2"]) < 1e-9
    jobs = []
    for case, count in [("mixture", 200), ("single", 100)]:
        rows = read("mode-" + case)
        for i in range(count):
            expected = {r["method"]: r for r in rows if int(r["trial"]) == i}
            jobs.append((case, i, expected))
    with ThreadPoolExecutor(6) as pool:
        worst = max(pool.map(replay, jobs))
        print(len(jobs), "paired Zig replays. Maximum R² difference", worst)
        assert worst < 1e-6
