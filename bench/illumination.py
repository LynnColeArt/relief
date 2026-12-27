"""Independent directional evidence and signed constraints on a surface graph."""

import itertools

import numpy as np

# Four equally tilted planar reference faces and one front-facing face.
SLOPE = 0.48
Z = np.sqrt(1 - SLOPE**2)
FACES = np.array(
    [[SLOPE, 0, Z], [-SLOPE, 0, Z], [0, SLOPE, Z], [0, -SLOPE, Z], [0, 0, 1]]
)


def unit(v):
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-10 else np.zeros_like(v)


def shadow(im):
    """Direction toward the source from an overhead view of a post and its shadow."""
    y, x = np.indices(im.shape)
    top = im > 0.85
    if top.sum() < 9:
        return np.zeros(2)
    u = x - x[top].mean()
    v = y - y[top].mean()
    darkness = np.maximum(np.median(im) - im - 0.12, 0)
    if (darkness > 0).sum() < 15:
        return np.zeros(2)
    points = np.column_stack((u.ravel(), v.ravel()))
    moment = points.T @ (points * darkness.ravel()[:, None])
    values, axes = np.linalg.eigh(moment)
    if values[1] < 4 * values[0]:
        return np.zeros(2)
    axis = axes[:, 1]
    projection = points @ axis
    signed = projection @ darkness.ravel()
    if abs(signed) < 0.7 * (abs(projection) @ darkness.ravel()):
        return np.zeros(2)
    return -np.sign(signed) * axis


def planes(readings, normals=FACES):
    """Solve radiance = ambient + normal dot scaled light for known equal-albedo faces."""
    fit, _, rank, _ = np.linalg.lstsq(
        np.column_stack((normals, np.ones(len(normals)))), readings, rcond=None
    )
    if rank < 4 or np.linalg.norm(fit[:2]) < 0.04 or fit[2] <= 0:
        return np.zeros(3)
    return unit(fit[:3])


def fuse(a, b):
    """Keep a lone direction. Withhold a direction if two measurements disagree."""
    if not a.any():
        return b
    if not b.any():
        return a
    return unit(a + b) if a @ b >= 0.94 else np.zeros(2)


def direct(vectors, light):
    """Estimate each sign directly when a directed cue is available."""
    # For parallel or antiparallel light the product is the ordinary edge
    # sign corrected by the measured illumination reversal.
    aligned = []
    for v, l in zip(vectors, light):
        axis = unit(v)
        if np.linalg.norm(v) < 3 or abs(axis @ l) < 0.94:
            aligned.append(0)
        else:
            aligned.append(1 if axis @ l > 0 else -1)
    return np.array(aligned)


def illumination_edges(aligned, neighbors):
    return [
        (i, j, aligned[i] * aligned[j])
        for i, j in neighbors
        if aligned[i] and aligned[j]
    ]


def audit_site(predicted, vectors, light, anchor):
    """Pick the strongest independent challenge to the initial propagation."""
    eligible = (np.arange(len(predicted)) != anchor) & (predicted != 0)
    challenge = (
        -predicted
        * np.sum(vectors * light, axis=1)
        / np.maximum(1e-8, np.linalg.norm(vectors, axis=1))
    )
    if not eligible.any():
        return None
    return int(np.argmax(np.where(eligible, challenge, -np.inf)))


def principal_candidates(image, xy, light, ambient):
    """Quadratic patch hypotheses from even and odd responses to one light.

    xy contains an odd, centered grid in row-major order, coordinates in
    units of aperture radius. The positive slope convention is n_xy=H x.
    """
    z = light[2]
    t = light[:2]
    if z <= 0 or np.linalg.norm(t) < 0.04:
        raise ValueError("Insufficient directional light")
    u = unit(t)
    basis = np.array([u, [-u[1], u[0]]])
    x, y = (xy @ basis.T).T
    observed = image.ravel() - ambient
    even = (observed + observed[::-1]) / 2
    odd = (observed - observed[::-1]) / 2
    if even.min() <= 0:
        raise ValueError("Unlit pair")
    a, b = (
        np.linalg.lstsq(np.column_stack((x, y)), odd / even, rcond=None)[0]
        * z
        / np.linalg.norm(t)
    )
    # 1/even^2 is a constant times (1 + x^T H^2 x).
    design = np.column_stack((np.ones_like(x), x * x, 2 * x * y, y * y))
    coeff = np.linalg.lstsq(design, 1 / even**2, rcond=None)[0]
    _, _, cross, square = coeff / coeff[0]
    magnitude = np.sqrt(max(0, square - b * b))
    candidates = []
    for c in (magnitude, -magnitude):
        H = basis.T @ np.array([[a, b], [b, c]]) @ basis
        candidates.append((H, abs(cross - b * (a + c))))
    return candidates


def tensor_path(candidates, weight):
    """Dynamic programming over two possible transverse curvatures per patch."""
    cost = np.array([e for _, e in candidates[0]])
    back = []
    for prev, current in itertools.pairwise(candidates):
        transition = np.array(
            [[np.linalg.norm(a - b) for b, _ in current] for a, _ in prev]
        )
        choices = cost[:, None] + weight * transition
        back.append(choices.argmin(axis=0))
        cost = choices.min(axis=0) + [e for _, e in current]
    order = [int(cost.argmin())]
    for step in reversed(back):
        order.append(int(step[order[-1]]))
    return np.array([pair[i][0] for pair, i in zip(candidates, reversed(order))])


def extend(light, neighbors, min_length=0.65):
    """Harmonic extension of two light components, retaining directional cancellation."""
    measured = np.linalg.norm(light, axis=1) > 0
    n = len(light)
    L = np.zeros((n, n))
    for i, j in neighbors:
        L[i, i] += 1
        L[j, j] += 1
        L[i, j] -= 1
        L[j, i] -= 1
    filled = light.copy()
    if not measured.all():
        missing = ~measured
        b = -L[missing][:, measured] @ light[measured]
        # Minimum norm gives zero on components without observations.
        filled[missing] = np.linalg.lstsq(L[missing][:, missing], b, rcond=None)[0]
    lengths = np.linalg.norm(filled, axis=1)
    filled[lengths < min_length] = 0
    return filled / np.maximum(lengths[:, None], 1e-10)
