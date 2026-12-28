"""Separate geometry and local relief in an orthonormal cosine basis."""

import cv2 as cv
import numpy as np
from curve_receiver import rms


def center(a):
    return a - a.mean()


def frequencies(shape):
    h, w = shape
    return np.hypot(np.arange(h)[:, None] / (2 * h), np.arange(w) / (2 * w))


def transform(a):
    return cv.dct(np.ascontiguousarray(a, dtype="d"))


def low(a):
    f = frequencies(a.shape)
    weight = np.clip(2 - 48 * f, 0, 1)
    return cv.idct(transform(a) * (0.5 - 0.5 * np.cos(np.pi * weight)))


def fuse(natural, shape, confidence=1.0):
    # Filter after spatial weighting. Multiplication otherwise leaks into detail.
    return center(natural) + low(confidence * center(shape - natural))


def display(a, levels=255):
    scale = max(0.05, np.quantile(abs(a), 0.995))
    return np.clip(np.rint(levels * 0.5 * (1 + a / scale)), 0, levels).astype(
        "uint8" if levels == 255 else "uint16"
    )


def correlation(a, b):
    x, y = center(a), center(b)
    return np.mean(x * y) / max(1e-14, rms(x) * rms(y))


def metrics(result, truth, natural):
    f = frequencies(truth.shape)
    hi = f >= 1 / 24
    broad = (f > 0) & (f <= 1 / 48)
    n = transform(natural)
    d = transform(result)
    t = transform(truth)
    a = transform(display(center(natural.astype(float))))[hi]
    b = transform(display(result))[hi]
    hi16 = transform(np.rint(result * 65535 / max(0.1, 2 * abs(result).max())))[hi]
    return {
        "full16_corr": correlation(hi16, n[hi]),
        "export_broad": correlation(low(display(result)), low(truth)),
        "broad": rms((d - t)[broad]) / max(1e-9, rms(t[broad])),
        "detail_change": rms((d - n)[hi]) / max(1e-9, rms(n[hi])),
        "display_gain": rms(b) / max(1e-9, rms(a)),
        "display_corr": correlation(a, b),
        "fine_truth": correlation(d[hi], t[hi]),
        "broad_corr": correlation(low(result), low(truth)),
    }


def variants(natural, shape, confidence):
    n = center(natural.astype(float))
    g = center(shape.astype(float))
    yield "natural", n
    yield "geometry", g
    yield "average", (g + n) / 2
    yield "split", fuse(n, g)
    yield "gated", fuse(n, g, confidence)
    # Presentation option limits broad amplitude before auto-stretch.
    b = low(g)
    gain = min(1.0, rms(n) / max(rms(b), 1e-9))
    yield "balanced", fuse(n, g * gain)
    # Match the raw 99.5th-percentile limit before quantization, avoiding
    # truth-dependent rescaling and avoiding a geometry-free fallback.
    detail = n - low(n)
    target = max(0.05, np.quantile(abs(n), 0.995))
    left, right = 0.0, 1.0
    for _ in range(14):
        k = (left + right) / 2
        if np.quantile(abs(detail + k * b), 0.995) < target:
            left = k
        else:
            right = k
    yield "matched", detail + max(gain * 0.25, right) * b


def samples(node, out, name, result):
    from PIL import Image

    for mode in ("split", "matched"):
        a = result[mode]
        img = display(a)
        Image.fromarray(img).save(out / f"{name}-{mode}.png")
        rgb = np.empty((*img.shape, 3), "uint8")
        node._spectral(img.size, 1 - img.astype("f") / 255, rgb)
        Image.fromarray(rgb).save(out / f"{name}-{mode}-spectral.png")
    z = result["split"]
    integer = np.clip(
        np.rint(32768 + z * 65535 / max(0.1, 2 * abs(z).max())), 0, 65535
    ).astype("uint16")
    Image.fromarray(integer).save(out / f"{name}-split16.png")
    np.save(out / f"{name}-split.npy", z)
