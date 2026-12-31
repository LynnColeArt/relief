"""G78–80. Bidirectional structural registration and selective luma transport."""

import cv2 as cv
import numpy as np
from diffusion_score import smooth
from ownership_votes import LUMA


def coords(shape):
    y, x = np.indices(shape, dtype="f")
    return np.stack((x, y), axis=-1)


def warp(a, flow):
    return cv.remap(
        a,
        coords(flow.shape[:2]) + flow.astype("f"),
        None,
        cv.INTER_CUBIC,
        borderMode=cv.BORDER_REFLECT_101,
    )


def descriptor(y):
    # Local contrast reduces lighting differences. Add polarity-free contours.
    z = smooth(y, 1.5)
    hp = z - smooth(z, 9)
    unit = hp / np.sqrt(smooth(hp**2, 9) + 0.001)
    grad = np.hypot(*np.gradient(z))
    return np.uint8(np.clip(105 + 38 * unit + 420 * grad, 0, 255))


def flow_pair(a, b):
    engine = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    engine.setFinestScale(0)
    x, y = descriptor(a), descriptor(b)
    return engine.calc(x, y, None), engine.calc(y, x, None)


def confidence(a, b, f, r):
    pos = coords(a.shape) + f
    h, w = a.shape
    valid = (
        (pos[:, :, 0] >= 1)
        & (pos[:, :, 0] < w - 2)
        & (pos[:, :, 1] >= 1)
        & (pos[:, :, 1] < h - 2)
    )
    cycle = np.linalg.norm(f + warp(r, f), axis=2)
    x = descriptor(a).astype("f")
    y = warp(descriptor(b).astype("f"), f)

    def mean(v):
        return smooth(v, 5)

    x -= mean(x)
    y -= mean(y)
    corr = mean(x * y) / np.sqrt((mean(x * x) + 36) * (mean(y * y) + 36))
    fy, fx = np.gradient(f, axis=(0, 1))
    det = (1 + fx[:, :, 0]) * (1 + fy[:, :, 1]) - fx[:, :, 1] * fy[:, :, 0]
    ok = valid & (det > 0.35) & (det < 2.8)
    return ok * np.exp(-0.5 * (cycle / 2.5) ** 2) * np.clip((corr - 0.15) / 0.55, 0, 1)


def boundary(y):
    # Protect a strip around strong persistent anchor edges, leaving texture interiors alone.
    grad = np.hypot(*np.gradient(smooth(y, 2.2)))
    peaks = cv.dilate(grad, cv.getStructuringElement(cv.MORPH_ELLIPSE, (17, 17)))
    strength = np.clip((peaks - 0.022) / 0.036, 0, 1)
    return smooth(strength, 2.5)


def band(y):
    return y - smooth(y, 3)


def transfer(anchor, residual):
    return np.clip(anchor + residual[:, :, None], 0, 1)


def variants(anchor, donor):
    a = (anchor @ LUMA).astype("f")
    b = (donor @ LUMA).astype("f")
    f, r = flow_pair(a, b)
    conf = confidence(a, b, f, r)
    guard = boundary(a)
    raw = band(b) - band(a)
    registered = warp(b, f)
    transported = warp(band(b), f) - band(a)
    # Move high frequencies only near supported correspondences. In ambiguous
    # contour neighborhoods retain the anchor. Keep the donor in interiors.
    trust = smooth(conf, 2)
    selective = (1 - guard) * raw + guard * trust * transported
    yield "anchor", anchor.clip(0, 1)
    yield "directional", transfer(anchor, directional(a, raw))
    yield "direct", transfer(anchor, raw)
    yield "warped", transfer(anchor, band(registered - a))
    yield "transport", transfer(anchor, transported)
    yield "local", transfer(anchor, raw + guard * (transported - raw))
    yield "guard", transfer(anchor, (1 - guard) * raw)
    yield "selective", transfer(anchor, selective)
    yield "constant", transfer(anchor, raw * (1 - guard + guard * trust).mean())
    yield "reflected", transfer(anchor, (1 - guard[::-1, ::-1]) * raw)
    for k, d in protected(a, b, raw, transported, trust):
        yield k, transfer(anchor, d)


def contour_gate(a):
    # Narrow cores for strong structural edges. Wider shoulders taper the
    # donor contrast on either side without excluding an entire bookshelf.
    y, x = np.gradient(smooth(a, 1.7))
    mag = np.hypot(x, y)
    t = max(0.035, np.quantile(mag, 0.91))
    ridge = mag >= t
    d = cv.distanceTransform((~ridge).astype("uint8"), cv.DIST_L2, 5)
    return smooth(np.exp(-0.5 * (d / 2.4) ** 2), 1.1)


def protected(a, b, raw, transported, trust):
    mask = contour_gate(a)
    # Keep the anchor edge itself. Do not subtract the anchor band at
    # unregistered strong contours. Pass a smaller scale of donor grain.
    grain = 0.65 * (b - smooth(b, 1.2))
    safe = (1 - mask) * raw + mask * grain
    yield "narrow", safe
    yield "matched", safe + mask * trust * (transported - grain)
    yield "misplaced", raw + mask[::-1, ::-1] * (grain - raw)


def directional(a, raw):
    # Estimate dominant edge orientation from the local structure tensor.
    y, x = np.gradient(smooth(a, 1.6))
    xx, xy, yy = [smooth(v, 4) for v in (x * x, x * y, y * y)]
    strength = np.sqrt(xx + yy)
    angle = 0.5 * np.arctan2(2 * xy, xx - yy)
    weight = np.clip((strength - 0.01) / 0.024, 0, 1)
    # Subtract residuals coherent along the tangent. Keep rapidly varying texture.
    u, v = np.mgrid[-9:10, -9:10]
    line = np.zeros_like(raw)
    for i in range(8):
        theta = i * np.pi / 8
        axis = u * np.sin(theta) + v * np.cos(theta)
        across = v * np.sin(theta) - u * np.cos(theta)
        kernel = np.exp(-0.5 * ((axis / 0.59) ** 2 + (across / 4.5) ** 2))
        distance = abs((angle - theta + np.pi / 2) % np.pi - np.pi / 2)
        line += cv.filter2D(raw, -1, kernel / kernel.sum()) * np.maximum(
            1 - distance * 8 / np.pi, 0
        )
    return raw - line * weight


def competing(a, b):
    # Keep matches separated by several pixels. A near tie can signal a
    # different bay or shelf even when the local cycle closes perfectly.
    h, w = a.shape
    dy, dx = h // 8, w // 8
    scores = cv.matchTemplate(
        descriptor(b), descriptor(a)[dy:-dy, dx:-dx], cv.TM_CCOEFF_NORMED
    )
    _, best, _, (x, y) = cv.minMaxLoc(scores)
    scores[max(0, y - 5) : y + 6, max(0, x - 5) : x + 6] = -np.inf
    _, second, _, (xx, yy) = cv.minMaxLoc(scores)
    return (x - dx, y - dy), (xx - dx, yy - dy), best, second


def seeded_flow(a, b, offset):
    initial = np.empty((*a.shape, 2), "f")
    initial[:] = offset
    engine = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    engine.setFinestScale(0)
    return engine.calc(descriptor(a), descriptor(b), initial)
