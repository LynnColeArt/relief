"""Grow a periodic height model from a flat sheet, then request depths."""

import ctypes as ct
from functools import cache

import numpy as np
from adaptive import FLAT, OUT, N, trajectory
from expand import dictionary


@cache
def screen():
    fn = ct.CDLL(str(OUT / "lib/libdesign.so")).screenPairs
    arr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [ct.c_size_t, ct.c_size_t, arr, arr, arr]
    fn.restype = ct.c_bool
    return fn


def linearize(dx, dy, a, image):
    p, q = a @ dx, a @ dy
    inv = 1 / (1 + p * p + q * q)
    scale = FLAT * np.sqrt(inv)
    prediction = scale * (1 + q)
    common = prediction * inv
    return image - prediction, -p * common, scale - q * common


def fit(image, modes, start):
    _, _, dx, dy = dictionary()
    x, y = (d[list(modes)].reshape(-1, N) for d in (dx, dy))
    a = np.array(start, dtype=float)
    r, g, h = linearize(x, y, a, image)
    damping = 0.001
    for _ in range(16):
        j = x * g + y * h
        step = np.linalg.solve(j @ j.T + damping * np.eye(len(a)), j @ r)
        if np.linalg.norm(step) < 1e-9:
            break
        v, s, t = linearize(x, y, a + step, image)
        if v @ v < r @ r:
            a += step
            r, g, h = v, s, t
            damping *= 0.3
        else:
            damping *= 10
    return r @ r, a, r, g, h


def candidates(current, modes):
    _, a, r, g, h = current
    freq, _, dx, dy = dictionary()
    gains = np.empty((len(freq), 3))
    if not screen()(len(freq), N, r, dx * g + dy * h, gains):
        raise ValueError("Invalid projection")
    gains[list(modes), 0] = -1
    for i in np.argsort(-gains[:, 0])[:2]:
        if gains[i, 0] > 0:
            yield int(i), np.r_[a, gains[i, 1:]]
    # Horizontal waves can have exactly zero first derivative at flatness.
    if not any(freq[i][1] == 0 for i in modes):
        spectrum = np.fft.rfft(r.reshape(32, 32).mean(0)) / 32
        even = np.arange(2, 16, 2)
        j = even[np.argmax(abs(spectrum[even]))]
        c = spectrum[j]
        amp = np.sqrt(8 * abs(c) / FLAT) / (np.pi * j / 32)
        seed = amp * np.array([np.cos(np.angle(c) / 2), -np.sin(np.angle(c) / 2)])
        for sign in (1, -1):
            yield int(j // 2 - 1), np.r_[a, sign * seed]


def branches(obs, modes, current):
    yield current
    freq = dictionary()[0]
    for k, i in enumerate(modes):
        if freq[i][1] == 0:
            start = current[1].copy()
            start[2 * k : 2 * k + 2] *= -1
            yield fit(obs, modes, start)


def grow(image, noise, limit, harmonic_first):
    if not (np.isfinite(noise) and noise > 0):
        raise ValueError("Positive image noise required")
    freq = dictionary()[0]
    threshold = 2 * noise**2 * np.log(len(freq) / 0.001)
    obs = image.ravel()
    modes = ()
    current = fit(obs, modes, [])
    history = []
    while True:
        best = current
        selected = None
        for branch in branches(obs, modes, current):
            for i, start in candidates(branch, modes):
                if harmonic_first and not modes and freq[i][1] != 0:
                    continue
                result = fit(obs, (*modes, i), start)
                if result[0] < best[0]:
                    best, selected = result, i
        if current[0] - best[0] <= threshold:
            break
        if len(modes) >= limit:
            raise RuntimeError("Search budget exhausted")
        history.append(("+", freq[selected], (current[0] - best[0]) / noise**2))
        modes = (*modes, selected)
        current = best
        # Drop redundant early choices after a nonlinear interaction settles.
        while len(modes) > 1:
            gain = threshold
            drop = None
            for k in range(len(modes)):
                subset = modes[:k] + modes[k + 1 :]
                start = np.delete(current[1].reshape(-1, 2), k, axis=0).ravel()
                result = fit(obs, subset, start)
                if result[0] - current[0] < gain:
                    gain = result[0] - current[0]
                    drop = k, subset, result
            if drop is None:
                break
            k, subset, result = drop
            history.append(("-", freq[modes[k]], gain / noise**2))
            modes, current = subset, result
    return current[0] + threshold * len(modes), modes, history, current


def discover(image, noise, limit=16):
    if image.shape != (32, 32) or not np.isfinite(image).all():
        raise ValueError("Expected a finite 32 by 32 image")
    # A strong sideband may outscore the transverse wave that produced it.
    # Compare a harmonic-first path against unrestricted forward selection.
    _, modes, history, current = min(
        (grow(image, noise, limit, first) for first in (False, True)),
        key=lambda x: x[0],
    )
    if not modes:
        return (), history, None
    obs = image.ravel()
    freq, b, dx, dy = dictionary()
    # Refit the opposite transverse signs before evaluating confidence.
    fits = list(branches(obs, modes, current))
    cov = []
    for _, _, _, g, h in fits:
        j = (dx[list(modes)] * g + dy[list(modes)] * h).reshape(-1, N)
        cov.append(noise**2 * np.linalg.inv(j @ j.T + 1e-7 * np.eye(len(j))))
    basis = b[list(modes)].reshape(-1, N).T.copy()
    losses = np.array([f[0] for f in fits])
    bank = (
        np.stack([basis] * len(fits)),
        np.stack([f[1] for f in fits]),
        np.array(cov),
        -0.5 * (losses - losses.min()) / noise**2,
    )
    return tuple(freq[i] for i in modes), history, bank


def recover(image, noise, read, budget=16, trace=False):
    """Stop on the image alone or confirm a depth-based stop with another probe.
    trace=True continues past the decision for offline scoring only.
    """
    modes, history, bank = discover(image, noise)
    if bank is None:
        return modes, history, [], None
    path = []
    stop = None
    previous = False
    for n, (field, risk) in enumerate(trajectory(bank, read, budget=budget)):
        path.append((field, risk))
        low = risk <= 0.0025
        if stop is None and low and (n == 0 or previous):
            stop = n
            if not trace:
                break
        previous = low
    return modes, history, path, stop
