"""Point-depth design on the 32-square transverse G5 fixture.

Only the simulator and scorer see the surface. The adaptive designs request
depth values after receiving the image, never from a ground-truth map.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
from dense import light, render, run, score, summary, surface, write

SIDE = 32
Y, X = np.indices((SIDE, SIDE))
L = light(90)
SD = 0.005
# Rank-one lattice chosen by worst development R², then mean. See --search.
PITCH = {
    16: 11,
    17: 10,
    18: 6,
    19: 6,
    20: 13,
    21: 10,
    22: 9,
    23: 11,
    24: 11,
    25: 13,
    26: 11,
    27: 13,
    28: 15,
    29: 13,
    30: 14,
    31: 15,
    32: 17,
}


def lattice(n, s):
    i = np.arange(n)
    return (i * s % n * SIDE // n) * SIDE + i * SIDE // n


@lru_cache(maxsize=512)
def nearest(indices):
    # Match G5 raster-order tie breaking.
    a = np.asarray(indices)
    d = ((X[:, :, None] - a % SIDE + 16) % SIDE - 16) ** 2 + (
        (Y[:, :, None] - a // SIDE + 16) % SIDE - 16
    ) ** 2
    return a[d.argmin(axis=2)]


def refine(image, a, values, seed, eta):
    target = np.zeros_like(image)
    precision = np.zeros_like(image)
    target.flat[a] = values
    precision.flat[a] = 1 / SD**2
    return run(
        image,
        L,
        seed=seed,
        anchors=(target, precision) if len(a) else None,
        sigma=0.01,
        delta=3,
        regularization=eta,
    )


def record(i, name, scene, a, seed, fit, eta):
    truth, p, q = scene
    z = fit["fields"][0]
    e = z - truth
    held = np.ones_like(z, bool)
    held.flat[a] = False
    s = score(z, truth, p, q)
    # G2 score omits R² if bin (4,0) is absent. Shifted tests still have height variance.
    s["r2"] = 1 - np.var(e) / np.var(truth)
    offsets = e[held]
    report = fit["reports"][0]
    return dict(
        trial=i,
        method=name,
        n=len(a),
        eta=eta,
        sites=" ".join(map(str, a)),
        seed_r2=1 - np.var(seed - truth) / np.var(truth),
        withheld=np.sqrt(np.mean(offsets**2)),
        withheld_r2=1 - np.var(offsets) / np.var(truth[held]),
        absolute_r2=1 - np.mean(e**2) / truth.var(),
        **s,
        **summary(report),
    )


def fixed(job, preview=False):
    i, name, n, s, eta, design = job
    scene = surface(i, seed=810231 if design else 591736)
    truth, p, q = scene
    image = render(p, q, L)
    rng = np.random.default_rng((46000 if design else 155000) + i)
    noise = rng.normal(0, SD, n)
    if name == "jitter32":
        ry, rx = np.indices((4, 8))
        a = (
            (8 * ry + rng.integers(8, size=ry.shape)) * 32
            + 4 * rx
            + rng.integers(4, size=rx.shape)
        ).ravel()
    elif name == "random":
        a = rng.choice(SIDE**2, n, replace=False)
    elif name == "jitter":
        ry, rx = np.indices((8, 8))
        a = (
            (4 * ry + rng.integers(4, size=ry.shape)) * 32
            + 4 * rx
            + rng.integers(4, size=rx.shape)
        ).ravel()
    elif name == "stripe":
        a = np.arange(n) * 32 // n + 512 * (np.arange(n) % 2)
    else:
        a = lattice(n, s)
    assert len(np.unique(a)) == n
    v = truth.ravel()[a] + noise
    target = np.zeros_like(truth)
    target.flat[a] = v
    seed = target.ravel()[nearest(tuple(sorted(a)))]
    fit = refine(image, a, v, seed, eta)
    if preview:
        return fit["fields"][0]
    return dict(step=s, **record(i, name, scene, a, seed, fit, eta))


def jobs(search, repeat):
    if search:
        for n in range(16, 33):
            for step in range(n // 2 - 3, n // 2 + 5):
                for i in range(12):
                    yield i, "lattice", n, step, 10, True
    else:
        for i in range(100, 200) if repeat else range(100):
            for n in [16, 20, *range(21, 33)]:
                yield i, "lattice", n, PITCH[n], 10, False
            for n in [12, 16, 24, 32]:
                yield i, "stripe", n, 0, 10, False
            for n in [10, 12, 14, 16]:
                yield i, "stripe", n, 0, 5, False
            if repeat:
                yield i, "jitter32", 32, 0, 10, False
                for n in (8, 9, 11, 13, 15):
                    yield i, "stripe", n, 0, 5, False
            yield i, "random", 28, 0, 10, False
            yield i, "jitter", 64, 0, 10, False


def search_summary(rows):
    results = []
    for n in range(16, 33):
        for step in range(n // 2 - 3, n // 2 + 5):
            values = np.array(
                [r["r2"] for r in rows if r["n"] == n and r["step"] == step]
            )
            results.append(
                {
                    "n": n,
                    "step": step,
                    "mean": values.mean(),
                    "minimum": values.min(),
                    "hits": sum(values >= 0.99),
                }
            )
        assert (
            max(results[-8:], key=lambda r: (r["minimum"], r["mean"]))["step"]
            == PITCH[n]
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--search", action="store_true")
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    with ThreadPoolExecutor(7) as pool:
        rows = list(pool.map(fixed, jobs(args.search, args.repeat)))
    if args.search:
        write("sampling-search.csv", search_summary(rows))
    else:
        write("sampling-repeat.csv" if args.repeat else "sampling-fixed.csv", rows)
