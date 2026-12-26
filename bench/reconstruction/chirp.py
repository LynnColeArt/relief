"""Discover quadratic-phase components and refine them against depth."""

from functools import cache

import numpy as np
from continuous import FLAT, N, acquire, fields, fit, starts


@cache
def templates():
    # Scan a coarse set of rank-one Hessians. Refits are full symmetric.
    y, x = (np.indices((32, 32)) - 15.5) / 32
    angle = np.arange(4) * np.pi / 4
    h = np.array(
        [[0.0, 0.0, 0.0]]
        + [
            [s * np.cos(t) ** 2, s * np.cos(t) * np.sin(t), s * np.sin(t) ** 2]
            for t in angle
            for s in (-4.0, -2.0, 2.0, 4.0)
        ]
    )
    xx, xy, yy = h.T[:, :, None, None]
    carrier = np.exp(-1j * np.pi * (xx * x * x + 2 * xy * x * y + yy * y * y))
    return h, carrier, xx * x + xy * y, xy * x + yy * y


def chirp_seeds(modes, obs):
    _, _, pred, _, gx, gy = fields(modes)
    h, carrier, du, dv = templates()
    r = obs - pred
    rx = (gx * r).reshape(32, 32)
    ry = (gy * r).reshape(32, 32)
    size = 64
    u = np.arange(size // 2)[None, None, :] / 2
    v = np.fft.fftfreq(size)[None, :, None] * 32

    def spectrum(data):
        return np.fft.fft2(carrier * data, s=(size, size), axes=(-2, -1))[
            :, :, : size // 2
        ]

    # Match the derivative of the chirp, including its local frequency.
    correlation = u * spectrum(rx) + v * spectrum(ry) + spectrum(du * rx + dv * ry)
    offset = du * gx.reshape(32, 32) + dv * gy.reshape(32, 32)

    def dot(a):
        return (offset * a.reshape(32, 32)).sum((1, 2), keepdims=True)

    norm = (
        (gx @ gx) * u * u
        + 2 * (gx @ gy) * u * v
        + (gy @ gy) * v * v
        + 2 * u * dot(gx)
        + 2 * v * dot(gy)
        + (offset**2).sum((1, 2), keepdims=True)
    )
    scores = abs(correlation) ** 2 / np.maximum(norm, 1e-9)
    scores[:, (u * u + v * v < 0.6)[0]] = 0
    for _ in range(2 if len(modes) else 1):
        i, j, k = np.unravel_index(scores.argmax(), scores.shape)
        a, b = u[0, 0, k], v[0, j, 0]
        scores[:, ((u - a) ** 2 + (v - b) ** 2 < 0.7**2)[0]] = 0
        candidate = np.array([[0.0, 0.0, a, b, *h[i]]])
        jac = fields(np.vstack((modes, candidate)))[3][-7:-5]
        candidate[0, :2] = np.linalg.solve(jac @ jac.T + 1e-7 * np.eye(2), jac @ r)
        if np.linalg.norm(candidate[0, :2]) < 1:
            yield candidate[0]
    # A purely transverse mode also leaves a doubled phase with twice
    # the chirp rate. Consider both orientations of the height.
    if len(modes) == 1:
        x = (np.arange(32) - 15.5) / 32
        line = r.reshape(32, 32).mean(0)
        sweep = np.arange(-4, 5)
        columns = np.exp(-2j * np.pi * sweep[:, None] * x * x) * (line - line.mean())
        spec = np.fft.fft(columns, n=128, axis=1)[:, :64] / 32
        spec[:, :8] = 0
        for _ in range(2):
            i, j = np.unravel_index(abs(spec).argmax(), spec.shape)
            k = np.pi * j / 128
            phase = 0.5 * np.angle(spec[i, j]) + k * 15.5
            amp = np.sqrt(8 * abs(spec[i, j]) / FLAT) / k
            for sign in (1, -1):
                yield np.array(
                    [
                        sign * amp * np.cos(phase),
                        -sign * amp * np.sin(phase),
                        j / 8,
                        0,
                        sweep[i],
                        0,
                        0,
                    ]
                )
            spec[:, abs(np.arange(64) - j) < 5] = 0


def discover(image, noise, limit=6, width=2):
    if (
        image.shape != (32, 32)
        or not np.isfinite(image).all()
        or not (noise > 0 and np.isfinite(noise))
    ):
        raise ValueError("Expected finite 32 by 32 observations and positive noise")
    obs = image.ravel()
    frontier = [(np.sum(((obs - FLAT) / noise) ** 2), np.empty((0, 7)))]
    penalty = 7 * np.log(N)
    finalists = []
    while frontier:
        cost, modes = frontier.pop()
        options = []
        if len(modes) < limit:
            for a in starts(modes):
                for seed in chirp_seeds(a, obs):
                    trial = np.vstack((a, seed))
                    loss, updated, _ = fit(trial, obs, noise, steps=14)
                    if loss + penalty < cost:
                        options.append((loss, updated))
        if not options:
            if len(modes):
                finalists.append((cost + len(modes) * penalty, modes))
            continue
        kept = []
        for loss, trial in sorted(options, key=lambda pair: pair[0]):
            if all(abs(loss - prev) > 1.0e-3 for prev in kept):
                frontier.append((loss, trial))
                kept.append(loss)
                if len(kept) == (width if len(modes) == 1 else 1):
                    break
    finalists.sort(key=lambda pair: pair[0])
    return [m for loss, m in finalists if loss <= finalists[0][0] + 80]


def run(image, noise, read, *, budget=20, trace=False, order=None, width=2):
    yield from acquire(
        discover(image, noise, width=width),
        image,
        noise,
        read,
        budget=budget,
        trace=trace,
        order=order,
    )
