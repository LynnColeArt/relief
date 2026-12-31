"""G58–60. Infer local polarity, route opposite flanks and integrate a shared surface."""

import numpy as np
from basin_graph import standard
from basin_light import integrate
from basin_transfer import illumination
from diffusion_score import smooth
from dual_traces import crests, drainage
from scipy.fft import dctn, idctn
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def polarity(signal, water):
    """Expect negative southward derivatives at channels in southern light."""
    response = standard(
        sum(s * np.gradient(smooth(signal, s), axis=0) for s in (2, 4, 7))
    )
    support = smooth(water.astype(float), 24)
    evidence = -smooth(response * water, 24) / np.maximum(support, 0.01)
    return np.where(evidence < -0.15, -1.0, 1.0), evidence


def proximity(mask):
    if not mask.any():
        return np.full(mask.shape, np.inf), np.full(mask.shape, -1, int)
    d, idx = distance_transform_edt(~mask, return_indices=True)
    return d, np.ravel_multi_index(tuple(idx), mask.shape)


def route(seed, barrier, surface, strict=False):
    """Propagate labels uphill from valley seeds. Return physical path lengths."""
    if not seed.any():
        return proximity(seed)
    ids = np.arange(seed.size).reshape(seed.shape)
    pairs = [
        (ids[:, 1:], ids[:, :-1]),
        (ids[1:], ids[:-1]),
        (ids[1:, 1:], ids[:-1, :-1]),
        (ids[1:, :-1], ids[:-1, 1:]),
    ]
    a, b = [np.concatenate([pair[i].ravel() for pair in pairs]) for i in (0, 1)]
    a, b = np.r_[a, b], np.r_[b, a]
    w = seed.shape[1]
    length = np.hypot(a // w - b // w, a % w - b % w)
    z = np.asarray(surface, dtype=float).ravel()
    blocked = barrier.ravel()[a] | barrier.ravel()[b]
    if strict:
        # A diagonal move touches both side cells. Crossing either can jump a
        # one-pixel oblique divide. Permit crossings only at very high cost.
        blocked |= barrier[a // w, b % w] | barrier[b // w, a % w]
    cost = length * (1 + (1e4 if strict else 6) * blocked) + 22 * np.maximum(
        z[a] - z[b], 0
    )
    graph = csr_matrix((cost, (a, b)), shape=(seed.size, seed.size))
    _, prev, owner = dijkstra(
        graph, indices=np.flatnonzero(seed), min_only=True, return_predecessors=True
    )
    prev[prev < 0] = np.flatnonzero(prev < 0)
    # Pointer doubling adds true path lengths without charging crossing penalties.
    steps = np.hypot(prev // w - ids.ravel() // w, prev % w - ids.ravel() % w)
    while True:
        second = prev[prev]
        if np.array_equal(second, prev):
            break
        steps += steps[prev]
        prev = second
    return steps.reshape(seed.shape), owner.reshape(seed.shape)


def screened(field, scale=2):
    """Minimize squared data residual plus a squared Laplacian with reflecting edges."""
    h, w = field.shape
    x, y = [4 * np.sin(np.pi * np.arange(n) / (2 * n)) ** 2 for n in (w, h)]
    return idctn(
        dctn(field, norm="ortho") / (1 + scale**4 * (x + y[:, None]) ** 2), norm="ortho"
    )


def section(dr, dv):
    r, v = np.minimum(dr, 24), np.minimum(dv, 24)
    return (v - r) / (r + v + 2)


def estimate(rgb, valid=None):
    signal = illumination(rgb)
    water, _ = drainage(rgb.mean(2))
    if valid is not None:
        water &= valid
    sign, evidence = polarity(signal, water)
    positive, _ = crests(signal)
    negative, _ = crests(-signal)
    ridge = np.where(sign > 0, positive, negative)
    if valid is not None:
        ridge &= valid
    base = integrate(signal, np.pi / 2)
    terrain = standard(base * smooth(sign, 8))
    dv, near = proximity(water)
    dr, _ = proximity(ridge)
    v, owner = route(water, ridge, terrain)
    r, _ = route(ridge, water, -terrain)
    maps = {"fixed": base, "local": terrain}
    for name, field in [("near", section(dr, dv)), ("owned", section(r, v))]:
        maps[name] = terrain + 0.4 * standard(screened(field))
        if name == "owned":
            maps["raw"] = terrain + 0.4 * standard(field)
    return maps, ridge, water, near, owner, evidence
