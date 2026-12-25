"""Image-conditioned transverse hypotheses. Separate from placement-only tests."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from dense import OUT, render, run, surface, write
from sampling import SD, L, X, record

ETA = 3
EMPTY = np.array([], dtype=int)


def detect(image):
    # Average along the projected light direction. For a single transverse
    # ripple the first nonconstant term is at twice its frequency.
    spectrum = np.fft.rfft(image.mean(axis=0)) / image.shape[1]
    j = np.argmax(abs(spectrum[1:])) + 1
    if j % 2 or 2 * j == image.shape[1] or abs(spectrum[j]) < 1e-10:
        return None
    k = np.pi * j / image.shape[1]
    amplitude = np.sqrt(8 * abs(spectrum[j]) / (-L[2] * 0.6)) / k
    return j // 2, amplitude * np.cos(k * X + np.angle(spectrum[j]) / 2)


def extremes(mode):
    # Use one peak and one trough of the inferred mode. Ties go to the
    # first column. Separate the two rows by half the tile.
    row = mode[0]
    hi = np.flatnonzero(row >= row.max() - 1e-10)[0]
    lo = np.flatnonzero(row <= row.min() + 1e-10)[0]
    return np.array([hi, 512 + lo])


def fit(image, a, values, seed):
    target = np.zeros_like(image)
    precision = np.zeros_like(image)
    target.flat[a] = values
    precision.flat[a] = 1 / SD**2
    return run(
        image,
        L,
        seed=seed,
        anchors=(target, precision) if a.size else None,
        sigma=0.01,
        delta=3,
        regularization=ETA,
        outer=60,
    )


def cost(result):
    return sum(result["reports"][0]["cost"].values())


def evaluate(job):
    i, case = job
    scene = surface(i, seed=591736)
    truth, p, q = scene
    if case == "single":
        # One transverse wave. Its negative gives exactly the same image.
        truth, p = (
            truth.mean(axis=0, keepdims=True) + 0 * X,
            p.mean(axis=0, keepdims=True) + 0 * X,
        )
        q = np.zeros_like(truth)
        scene = truth, p, q
    if case in ("freq3", "freq5"):
        # Change only the primary in the synthetic generator. The estimator
        # receives the same calibration and never receives this frequency.
        w = int(case[-1]) * 2 * np.pi / 32
        phase = np.random.default_rng(72800 + i).uniform(0, 2 * np.pi)
        truth = truth - truth.mean(0) + 0.36 * np.cos(w * X + phase)
        p = p - p.mean(0) - 0.36 * w * np.sin(w * X + phase)
        scene = truth, p, q
    image = render(p, q, L)
    if case == "single":
        np.testing.assert_array_equal(image, render(-p, -q, L))
    if case == "print":
        image = render(p, q, L, 0.6 + 0.04 * np.cos(2 * np.pi * 6 * X / 32))
    if case in ("noise", "low_noise", "moderate"):
        sd = {"noise": 0.005, "low_noise": 0.001, "moderate": 0.002}[case]
        image += np.random.default_rng(311000 + i).normal(0, sd, image.shape)
    prior = np.array(run(image, L, seed="linear", outer=0)["initial"]).reshape(
        image.shape
    )
    detected = detect(image)
    if detected is None:
        return [
            {"trial": i, "case": case, "method": m, "status": "no_mode"}
            for m in ("image", "pair")
        ]
    frequency, mode = detected
    rng = np.random.default_rng(155000 + i)
    noise = rng.normal(0, SD, 2)
    rows = []

    def add(name, a, seed, result, contrast=0.0, gap=None):
        row = record(i, name, scene, a, seed, result, ETA)
        if case.startswith("freq"):
            for key in ("gain", "phase", "ghost"):
                row.pop(key, None)
        rows.append(
            dict(case=case, frequency=frequency, contrast=contrast, cost_gap=gap, **row)
        )

    # Both fits must finish before consulting the truth for scoring.
    seeds = [prior + mode, prior - mode]
    fits = [fit(image, EMPTY, [], seed) for seed in seeds]
    idx = int(cost(fits[1]) < cost(fits[0]))
    gap = abs(cost(fits[1]) - cost(fits[0]))
    add("image", EMPTY, seeds[idx], fits[idx], gap=gap)
    add("alternate", EMPTY, seeds[1 - idx], fits[1 - idx], gap=gap)
    if i < 100 and case == "mixture":
        add("linear", EMPTY, prior, fit(image, EMPTY, [], prior))
    sites = extremes(mode)
    selections = [("pair", sites)]
    if i < 100 and case == "mixture":
        selections += [
            ("random_pair", rng.choice(1024, 2, replace=False)),
            ("fixed_pair", np.array([0, 516])),
        ]
    for name, a in selections:
        # Simulated measurements, the only depth information supplied.
        values = truth.ravel()[a] + noise
        contrast = mode.flat[a[0]] - mode.flat[a[1]]
        residual = values - prior.ravel()[a]
        sign = 1 if (residual[0] - residual[1]) * contrast >= 0 else -1
        seed = prior + sign * mode
        seed = seed + (values - seed.ravel()[a]).mean()
        result = fit(image, a, values, seed)
        add(name, a, seed, result, abs(contrast))
        if name == "pair" and i == 0:
            fields = {
                "truth": truth.tolist(),
                "image": image.tolist(),
                "positive": seeds[0].tolist(),
                "negative": seeds[1].tolist(),
                "unaided": fits[idx]["fields"][0].tolist(),
                "anchored": result["fields"][0].tolist(),
                "sites": a.tolist(),
            }
            (OUT / f"mode-{case}.json").write_text(json.dumps(fields))
    return rows


def stress():
    with ThreadPoolExecutor(5) as pool:
        jobs = [
            (i, case)
            for case in ["freq3", "freq5", "low_noise", "moderate"]
            for i in range(30)
        ]
        write(
            "mode-stress.csv", [v for group in pool.map(evaluate, jobs) for v in group]
        )


if __name__ == "__main__":
    stress()
    with ThreadPoolExecutor(6) as pool:
        for case, count in [
            ("mixture", 200),
            ("single", 100),
            ("noise", 30),
            ("print", 30),
        ]:
            rows = [
                v
                for group in pool.map(evaluate, [(i, case) for i in range(count)])
                for v in group
            ]
            write("mode-" + case + ".csv", rows)
            print(case, flush=True)
