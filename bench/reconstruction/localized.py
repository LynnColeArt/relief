"""Multiscale local wave proposals with continuous joint refinement."""

from functools import cache

import numpy as np
from adaptive import SD, X, Y
from continuous import FLAT, acquire, fields, fit


@cache
def windows():
    grid = []
    for radius, step in [(2, 4), (4, 6), (8, 10), (14, 16)]:
        for cy in range(-12, 13, step):
            for cx in range(-12, 13, step):
                grid.append((cx, cy, radius))
    grid = np.array(grid, dtype=float)
    cx, cy, r = grid.T[:, :, None]
    x = X.ravel() - 15.5 - cx
    y = Y.ravel() - 15.5 - cy
    w = np.exp(-0.5 * (x * x + y * y) / (r * r))
    return grid, w, -w * x / (r * r), -w * y / (r * r)


def seeds(modes, image):
    """Correlate residual with the two quadratures of a windowed wave."""
    grid, w, wx, wy = windows()
    _, _, pred, _, gx, gy = fields(modes)
    residual = image - pred

    def fft(a):
        return np.fft.rfft2((a * residual).reshape(-1, 32, 32))

    u = np.arange(17)[None, None, :] * 2 * np.pi / 32
    v = np.fft.fftfreq(32)[None, :, None] * 2 * np.pi
    x = w * gx
    y = w * gy
    edge = wx * gx + wy * gy

    def total(a):
        return a.sum(1)[:, None, None]

    # Derivative of exp(-i k.r) times the envelope along the shading gradient.
    corr = fft(edge) - 1j * (u * fft(x) + v * fft(y))
    energy = (
        total(edge**2)
        + u * u * total(x * x)
        + 2 * u * v * total(x * y)
        + v * v * total(y * y)
    )
    score = abs(corr) ** 2 / np.maximum(energy, 1e-12)
    score[:, (u * u + v * v < 0.04)[0]] = 0
    score[:, 16, :] = 0
    score[:, :, 16] = 0
    for _ in range(3):
        i, j, k = np.unravel_index(score.argmax(), score.shape)
        cx, cy, r = grid[i]
        freq = j if j < 16 else j - 32
        near = ((grid[:, 0] - cx) ** 2 + (grid[:, 1] - cy) ** 2) < np.maximum(
            grid[:, 2], r
        ) ** 2
        score[near, max(0, j - 1) : j + 2, max(0, k - 1) : k + 2] = 0
        seed = np.array([0.0, 0.0, k, freq, 0, 0, 0, cx, cy, np.log(r)])
        jac = fields(np.vstack((modes, seed)))[3][-10:-8]
        seed[:2] = np.linalg.solve(jac @ jac.T + 1.0e-7 * np.eye(2), jac @ residual)
        if np.linalg.norm(seed[:2]) <= 1.5:
            yield seed


def discover(image, noise, limit=5):
    if (
        image.shape != (32, 32)
        or not np.isfinite(image).all()
        or not (noise > 0 and np.isfinite(noise))
    ):
        raise ValueError("Expected finite 32 by 32 observations and positive noise")
    obs = image.ravel()
    modes = np.empty((0, 10))
    cost = np.sum(((obs - FLAT) / noise) ** 2)
    penalty = 34.0
    for _ in range(limit):
        best = cost
        chosen = None
        for seed in seeds(modes, obs):
            loss, trial, _ = fit(np.vstack((modes, seed)), obs, noise, steps=24)
            if loss < best:
                best, chosen = loss, trial
        if cost - best <= penalty:
            break
        modes, cost = chosen, best
    return [modes] if len(modes) else []


def local_design(modes, predictions, weights, factors, sites):
    """Minimize expected integrated error in the least certain estimated region."""
    mean = weights @ predictions
    spread = predictions - mean
    spread -= spread.mean(1, keepdims=True)
    # B.T @ B is the complete centered shape covariance, including sign twins.
    b = np.vstack(
        [
            *(np.sqrt(w) * f for w, f in zip(weights, factors, strict=True)),
            np.sqrt(weights[:, None]) * spread,
        ]
    )
    whole = (b * b).sum(0)
    risk = whole.mean() / (whole.mean() + mean.var() + 1e-30)
    target = b
    for m in modes:
        cx, cy, log_width = m[7:]
        inside = (
            ((X - 15.5 - cx) ** 2 + (Y - 15.5 - cy) ** 2) <= 4 * np.exp(2 * log_width)
        ).ravel()
        packet = fields(m[None, :])[0]
        local = whole[inside].sum() / (1e-20 + (packet[inside] ** 2).sum())
        if local > risk:
            risk = local
            target = b[:, inside]
    if not sites:
        # The first point establishes the datum. No expected shape gain yet.
        return risk, whole
    contrast = b - b[:, sites].mean(1, keepdims=True)
    variance = (contrast**2).sum(0) + SD**2 * (1 + 1 / len(sites))
    gain = (contrast * ((target @ target.T) @ contrast)).sum(0) / variance
    return risk, gain


def run(image, noise, read, *, budget=20, trace=False, order=None, local=False):
    yield from acquire(
        discover(image, noise),
        image,
        noise,
        read,
        budget=budget,
        trace=trace,
        order=order,
        design=local_design if local else None,
    )
