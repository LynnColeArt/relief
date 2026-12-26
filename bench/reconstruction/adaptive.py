"""Sequential depth experiment. Run with OPENBLAS_NUM_THREADS=1."""

import ctypes as ct
import itertools
from concurrent.futures import ProcessPoolExecutor
from functools import cache

import numpy as np
from dense import OUT, render, surface, write
from sampling import SD, L, X, Y

N = X.size
FLAT = -L[2] * 0.6
LEVELS = (0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075)
BUDGET = 16


@cache
def selector():
    fn = ct.CDLL(str(OUT / "lib/libdesign.so")).selectDepth
    floats = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [
        ct.c_size_t,
        ct.c_size_t,
        floats,
        floats,
        floats,
        np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS"),
    ]
    fn.restype = ct.c_size_t
    return fn


def proposals(image):
    """One transverse and two oblique modes. No supplied frequencies."""
    spectrum = np.fft.rfft2(image) / N
    even = np.arange(2, 16, 2)
    peaks = even[np.argsort(-abs(spectrum[0, even]))[:2]]
    strength = abs(spectrum)
    strength[[0, 16]] = 0
    strength[:, [0, 16]] = 0
    tilted = np.array(
        np.unravel_index(np.argsort(-strength.ravel())[:5], strength.shape)
    ).T
    branches = list(itertools.product(peaks, (1, -1), tilted[1:]))
    modes, starts = [], []
    for peak, sign, other in branches:
        c = spectrum[0, peak]
        k = np.pi * peak / 32
        start = [sign * np.sqrt(8 * abs(c) / FLAT) / k * np.exp(0.5j * np.angle(c))]
        freq = [(k, 0)]
        for y, x in (tilted[0], other):
            ky = (y if y < 16 else y - 32) * np.pi / 16
            freq.append((x * np.pi / 16, ky))
            start.append(2 * spectrum[y, x] / (1j * ky * FLAT))
        modes.append(freq)
        starts.append(start)
    kx, ky = np.moveaxis(np.array(modes), -1, 0)
    phase = (
        X.ravel()[None, :, None] * kx[:, None, :]
        + Y.ravel()[None, :, None] * ky[:, None, :]
    )
    basis = np.concatenate((np.cos(phase), -np.sin(phase)), axis=2)
    derivative = np.concatenate((-np.sin(phase), -np.cos(phase)), axis=2)
    starts = np.array(starts)
    return (
        basis,
        derivative * np.tile(kx, 2)[:, None, :],
        derivative * np.tile(ky, 2)[:, None, :],
        np.concatenate((starts.real, starts.imag), axis=1),
    )


def predict(basis, params):
    return (basis @ params[..., None])[..., 0]


def infer(image, noise):
    basis, dx, dy, params = proposals(image)

    def evaluate(a):
        p, q = predict(dx, a), predict(dy, a)
        inv = 1 / (1 + p * p + q * q)
        scale = FLAT * np.sqrt(inv)
        intensity = scale * (1 + q)
        common = intensity * inv
        j = dx * (-common * p)[..., None] + dy * (scale - common * q)[..., None]
        residual = image.ravel() - intensity
        return (
            (residual**2).sum(1),
            j.swapaxes(1, 2) @ j,
            predict(j.swapaxes(1, 2), residual),
        )

    loss, gram, rhs = evaluate(params)
    damping = np.full(len(loss), 0.01)
    for _ in range(12):
        trial = (
            params
            + np.linalg.solve(
                gram + damping[:, None, None] * np.eye(6), rhs[..., None]
            )[..., 0]
        )
        new, g, b = evaluate(trial)
        good = new < loss
        damping *= np.where(good, 0.3, 10.0)
        params[good], loss[good], gram[good], rhs[good] = (
            trial[good],
            new[good],
            g[good],
            b[good],
        )
    var = max(noise, 0.0001) ** 2
    covariance = var * np.linalg.inv(gram + 1e-7 * np.eye(6))
    return basis, params, covariance, -0.5 * (loss - loss.min()) / var


def trajectory(bank, read, order=None, budget=BUDGET):
    """Free vertical datum until the first observation. Yield before reading."""
    basis, a, cov, logw = bank
    dimensions = a.shape[1]
    used = np.zeros(N, np.uint8)
    for count in range(budget + 1):
        weights = np.exp(logw - logw.max())
        weights /= weights.sum()
        means = predict(basis, a)
        variances = np.maximum(0.0, ((basis @ cov) * basis).sum(2))
        estimate = weights @ means
        shapes = means - means.mean(1, keepdims=True)
        # Each spatial sine and cosine has squared norm N/2 and zero mean.
        trace = np.trace(cov[:, :dimensions, :dimensions], axis1=1, axis2=2) / 2
        risk = weights @ (trace + ((shapes - weights @ shapes) ** 2).mean(1))
        yield estimate, risk / (risk + estimate.var() + 1e-30)
        if count == budget:
            break
        site = (
            selector()(len(weights), N, weights, means, variances, used)
            if order is None
            else order[count]
        )
        assert 0 <= site < N and not used[site]
        used[site] = 1
        value = read(int(site))
        if count == 0:
            # Flat offset prior: the first observation gives no shape evidence.
            row = basis[:, site, :]
            cross = -predict(cov, row)
            cov = np.pad(cov, ((0, 0), (0, 1), (0, 1)))
            cov[:, -1, :-1] = cov[:, :-1, -1] = cross
            cov[:, -1, -1] = SD**2 + variances[:, site]
            a = np.column_stack((a, value - means[:, site]))
            basis = np.pad(basis, ((0, 0), (0, 0), (0, 1)), constant_values=1)
            continue
        residual = value - means[:, site]
        s = variances[:, site] + SD**2
        logw = logw - 0.5 * (np.log(s) + residual**2 / s)
        cross = predict(cov, basis[:, site, :])
        a = a + cross * (residual / s)[:, None]
        cov = cov - cross[:, :, None] * cross[:, None, :] / s[:, None, None]


def winding():
    idx = np.arange(BUDGET)
    return (32 * ((15 * idx) % 31) // 31) * 32 + 32 * idx // 31


def evaluate(job):
    trial, noise = job
    z, p, q = surface(trial, seed=591736)
    im = render(p, q, L) + np.random.default_rng(311000 + trial).normal(
        0, noise, z.shape
    )
    bank = infer(im, noise)
    values = z.ravel() + np.random.default_rng(155000 + trial).normal(0, SD, N)
    fixed = winding()
    random = np.random.default_rng(260000 + trial).permutation(N)
    rows = []
    for name, order in (("adaptive", None), ("random", random), ("winding", fixed)):
        sites = []

        def read(i, sites=sites):
            sites.append(i)
            return values[i]

        for n, (estimate, risk) in enumerate(trajectory(bank, read, order)):
            err = estimate - z.ravel()
            rows.append(
                {
                    "trial": trial,
                    "sigma": noise,
                    "method": name,
                    "count": n,
                    "site": sites[-1] if sites else -1,
                    "r2": 1 - err.var() / z.var(),
                    "risk": risk,
                }
            )
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        results = []
        for sd in LEVELS:
            groups = list(pool.map(evaluate, [(i, sd) for i in range(100)]))
            results.extend(itertools.chain.from_iterable(groups))
            print(sd, flush=True)
        write("adaptive.csv", results)
