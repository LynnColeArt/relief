"""Off-grid wave discovery and sequential depth fitting on finite tiles."""

import ctypes as ct
from functools import cache

import numpy as np
from adaptive import FLAT, OUT, SD, N, selector


@cache
def kernel(columns=4):
    lib = ct.CDLL(str(OUT / "lib/libdesign.so"))
    fn = {4: lib.waveFields, 7: lib.chirpFields, 10: lib.packetFields}[columns]
    arr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [ct.c_size_t, arr, arr, ct.c_size_t]
    fn.restype = ct.c_bool
    return fn


def fields(modes):
    if modes.ndim != 2 or modes.shape[1] not in (4, 7, 10):
        raise ValueError("Expected one row of four, seven or ten parameters per mode")
    data = np.empty((1 + modes.size, 3, N))
    if not kernel(modes.shape[1])(
        len(modes), np.ascontiguousarray(modes, dtype=float), data, data.size
    ):
        raise ValueError("Invalid wave parameters")
    z, p, q = data[0]
    dz, dp, dq = data[1:].transpose(1, 0, 2)
    inv = 1 / (1 + p * p + q * q)
    scale = FLAT * np.sqrt(inv)
    radiance = scale * (1 + q)
    gx = -radiance * inv * p
    gy = scale - radiance * inv * q
    return z, dz, radiance, gx * dp + gy * dq, gx, gy


def system(modes, image, noise, sites, values):
    z, dz, intensity, j, _, _ = fields(modes)
    r = (image - intensity) / noise
    j /= noise
    if sites:
        d = values - z[sites]
        block = dz[:, sites]
        r = np.r_[r, (d - d.mean()) / SD]
        j = np.column_stack((j, (block - block.mean(1, keepdims=True)) / SD))
    cost, gram, rhs = r @ r, j @ j.T, j @ r
    if modes.shape[1] == 10:
        # Small windows provide very little information on phase curvature.
        # Independent unit Gaussian prior on each Hessian coefficient.
        idx = np.flatnonzero(np.isin(np.arange(modes.size) % 10, [4, 5, 6]))
        curvature = modes.ravel()[idx]
        cost += curvature @ curvature
        gram[idx, idx] += 1.0
        rhs[idx] -= curvature
    return cost, gram, rhs


def outside_band(modes):
    if modes.shape[1] == 4:
        return np.max(abs(modes[:, 2:])) >= 16
    if modes.shape[1] == 10 and (
        np.max(abs(modes[:, 7:9])) > 16
        or np.any((modes[:, 9] < 0) | (modes[:, 9] > np.log(32)))
    ):
        return True
    # The extrema of each affine frequency coordinate occur at corners.
    radius = 0.5 * (abs(modes[:, [4, 6]]) + abs(modes[:, 5:6]))
    return np.max(abs(modes[:, 2:4]) + radius) >= 16


def fit(start, image, noise, sites=(), values=None, *, integer=False, steps=18):
    a = start.copy()
    cost, gram, rhs = system(a, image, noise, sites, values)
    active = np.arange(a.size)
    if integer:
        active = active[active % 4 < 2]
    damping = 0.01
    for _ in range(steps):
        h = gram[np.ix_(active, active)]
        diag = np.maximum(h.diagonal(), 1.0)
        delta = np.linalg.solve(h + damping * np.diag(diag), rhs[active])
        if np.linalg.norm(delta) < 1.0e-8:
            break
        trial = a.copy()
        trial.flat[active] += delta
        if outside_band(trial) or np.max(abs(trial[:, :2])) > 2:
            damping *= 10
            continue
        updated = system(trial, image, noise, sites, values)
        if updated[0] < cost:
            reduction = cost - updated[0]
            cost, gram, rhs = updated
            a = trial
            damping = max(damping * 0.25, 1.0e-10)
            if reduction < 1e-8:
                break
        else:
            damping *= 8
    return cost, a, gram


def proposals(modes, image, integer):
    _, _, prediction, _, gx, gy = fields(modes)
    residual = image - prediction
    # Sample the continuous residual spectrum only to seed local optimization.
    scale = 1 if integer else 4
    size = 32 * scale
    u = np.arange(size // 2 + 1)[None, :] / scale
    v = np.fft.fftfreq(size)[:, None] * 32

    def fft(f):
        return np.fft.rfft2(f.reshape(32, 32), s=(size, size))

    energy = (gx @ gx) * u * u + 2 * (gx @ gy) * u * v + (gy @ gy) * v * v
    score = abs(u * fft(gx * residual) + v * fft(gy * residual)) ** 2 / np.maximum(
        energy, 1e-10
    )
    score[(u >= 15.5) | (abs(v) >= 15.5) | (u * u + v * v < 0.5)] = 0
    for _ in range(2 if len(modes) else 1):
        iy, ix = np.unravel_index(score.argmax(), score.shape)
        x, y = u[0, ix], v[iy, 0]
        score[(u - x) ** 2 + (v - y) ** 2 < 0.75**2] = 0
        candidate = np.array([[0.0, 0.0, x, y]])
        j = fields(np.vstack((modes, candidate)))[3][-4:-2]
        ab = np.linalg.solve(j @ j.T + 1e-7 * np.eye(2), j @ residual)
        if np.linalg.norm(ab) < 1.0:
            yield np.array([*ab, x, y])
    if any(abs(m[3]) < 0.4 for m in modes):
        return
    # A transverse mode can have zero first-order shading signal.
    line = residual.reshape(32, 32).mean(0)
    spectrum = np.fft.rfft(line - line.mean(), n=size) / 32
    bins = np.arange(2 * scale, 16 * scale, 2 if integer else 1)
    for _ in range(3 if len(modes) == 1 and not integer else 1):
        peak = bins[np.argmax(abs(spectrum[bins]))]
        k = np.pi * peak / size
        amp = np.sqrt(8 * abs(spectrum[peak]) / FLAT) / k
        phase = 0.5 * np.angle(spectrum[peak]) + 15.5 * k
        for sign in (1, -1):
            yield np.array(
                [
                    sign * amp * np.cos(phase),
                    -sign * amp * np.sin(phase),
                    peak / (2 * scale),
                    0.0,
                ]
            )
        bins = bins[np.abs(bins - peak) >= scale]


def starts(a):
    yield a
    for i, m in enumerate(a):
        if abs(m[3]) < 0.4:
            alt = a.copy()
            alt[i, :2] *= -1
            yield alt


def sidebands(a, obs):
    """Two nearby rows can carry the sum and difference of two slopes."""
    residual = obs - fields(a)[2]
    size = 128
    spectrum = (
        np.fft.rfft2((residual - residual.mean()).reshape(32, 32), s=(size, size)) / N
    )
    x = np.arange(size // 2 + 1) / 4
    y = np.fft.fftfreq(size)[:, None] * 32
    mag = abs(spectrum)
    mag[(x < 1) | (abs(y) > 2)] = 0
    peaks = []
    for _ in range(4):
        j, k = np.unravel_index(mag.argmax(), mag.shape)
        u, v = x[k], y[j, 0]
        c = spectrum[j, k] * np.exp(1j * (u + v) * 15.5 * np.pi / 16)
        peaks.append((u, v, c))
        mag[(x - u) ** 2 + (y - v) ** 2 < 0.8**2] = 0
    for i, peak in enumerate(peaks):
        for other in peaks[i + 1 :]:
            (lo, l, t), (hi, h, s) = sorted((peak, other))
            if abs(l - h) > 0.5 or hi - lo < 2:
                continue
            u = (hi - lo) / 2
            v = (hi + lo) / 2
            # Peak phases are alpha + beta and beta - alpha + pi.
            phase = 0.5 * np.angle(-s * t.conjugate())
            beta = np.angle(s) - phase
            product = 4 * np.sqrt(abs(s * t)) / FLAT
            for sign in (1, -1):

                def wave(freq, row, angle, sign=sign, product=product):
                    amp = sign * np.sqrt(product) / (freq * np.pi / 16)
                    return [amp * np.cos(angle), -amp * np.sin(angle), freq, row]

                yield np.vstack((a, wave(u, 0, phase), wave(v, (l + h) / 2, beta)))
            return


def discover(image, noise, integer=False, limit=8, width=3):
    if (
        image.shape != (32, 32)
        or not np.isfinite(image).all()
        or not (noise > 0 and np.isfinite(noise))
    ):
        raise ValueError("Expected 32-square finite image and positive noise")
    obs = image.ravel()
    modes = np.empty((0, 4))
    cost = np.sum(((obs - FLAT) / noise) ** 2)
    penalty = 4 * np.log(N)
    # Keep distinct two-mode explanations until the next interaction is visible.
    frontier = [(cost, modes)]
    finalists = []
    while frontier:
        cost, modes = frontier.pop()
        choices = []
        if len(modes) < limit:
            for a in starts(modes):
                for seed in proposals(a, obs, integer):
                    loss, trial, _ = fit(
                        np.vstack((a, seed)), obs, noise, integer=integer
                    )
                    if cost - loss > penalty:
                        choices.append((loss, trial))
        if len(modes) == 1 and not integer and limit >= 3:
            for candidate in sidebands(modes, obs):
                loss, trial, _ = fit(candidate, obs, noise)
                if cost - loss > 2 * penalty:
                    choices.append((loss + penalty, trial))
        if not choices:
            if len(modes):
                finalists.append((cost + penalty * len(modes), modes))
            continue
        keep_count = width if len(modes) == 1 and not integer else 1
        kept = []
        for loss, trial in sorted(choices, key=lambda c: c[0]):
            if all(abs(loss - prev) > 1e-4 for prev in kept):
                frontier.append((loss - penalty * (len(trial) - len(modes) - 1), trial))
                kept.append(loss)
                if len(kept) == keep_count:
                    break
    finalists.sort(key=lambda c: c[0])
    return [a for loss, a in finalists if loss <= finalists[0][0] + 80]


def run(
    image, noise, read, *, integer=False, budget=16, trace=False, order=None, width=3
):
    models = discover(image, noise, integer, width=width)
    yield from acquire(
        models,
        image,
        noise,
        read,
        integer=integer,
        budget=budget,
        trace=trace,
        order=order,
    )


def acquire(
    models,
    image,
    noise,
    read,
    *,
    integer=False,
    budget=16,
    trace=False,
    order=None,
    design=None,
):
    if not models:
        return
    obs = image.ravel()
    sites = []
    values = []
    solutions = [a for modes in models for a in starts(modes)]
    low = False
    for n in range(budget + 1):
        fits = [
            fit(a, obs, noise, sites, np.array(values), integer=integer)
            for a in solutions
        ]
        solutions = [r[1] for r in fits]
        losses = np.array([r[0] + np.log(N) * r[1].size for r in fits])
        weights = np.exp(-0.5 * (losses - losses.min()))
        weights /= weights.sum()
        predictions = []
        variances = []
        within = []
        factors = []
        for _, a, gram in fits:
            z, dz, *_ = fields(a)
            if integer:
                active = np.arange(a.size) % 4 < 2
                gram = gram[active][:, active]
                dz = dz[active]
            cov = np.linalg.inv(gram + 1e-9 * np.eye(len(gram)))
            centered = dz - dz.mean(1, keepdims=True)
            if design is not None:
                factors.append(
                    np.linalg.solve(
                        np.linalg.cholesky(gram + 1e-9 * np.eye(len(gram))), centered
                    )
                )
            within.append(((cov @ centered) * centered).sum() / N)
            if sites:
                z = z + (values - z[sites]).mean()
                centered = dz - dz[:, sites].mean(1, keepdims=True)
            predictions.append(z)
            variances.append(((cov @ centered) * centered).sum(0))
        predictions = np.array(predictions)
        estimate = weights @ predictions
        risk = weights @ (within + (predictions - estimate).var(1))
        risk /= risk + estimate.var() + 1e-30
        if design is not None:
            risk, scores = design(
                solutions[weights.argmax()], predictions, weights, factors, sites
            )
        ready = risk <= 0.0025 and (n == 0 or low)
        low = risk <= 0.0025
        yield (
            estimate,
            solutions[weights.argmax()],
            risk,
            ready,
            sites[-1] if sites else -1,
        )
        if n == budget or (ready and not trace):
            break
        mask = np.zeros(N, np.uint8)
        mask[sites] = 1
        if order is not None:
            site = int(order[n])
        elif design is not None:
            scores[sites] = -np.inf
            site = int(np.argmax(scores))
        else:
            site = selector()(
                len(weights), N, weights, predictions, np.maximum(0, variances), mask
            )
        if not 0 <= site < N or mask[site]:
            raise ValueError("Invalid probe")
        sites.append(site)
        values.append(read(site))
