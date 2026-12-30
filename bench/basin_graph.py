"""G52. Drainage topology on an overhead height hypothesis, rows point south."""

from dataclasses import dataclass

import numpy as np
from diffusion_score import smooth
from scipy.ndimage import distance_transform_edt


@dataclass
class Network:
    area: np.ndarray
    receiver: np.ndarray
    channel: np.ndarray
    junction: np.ndarray
    divide: np.ndarray
    distance: np.ndarray
    rank: np.ndarray


def network(z, threshold=80):
    """Steepest of eight downhill steps. Flats, pits and clipped outlets terminate."""
    h, w = z.shape
    ids = np.arange(z.size).reshape(z.shape)
    receiver = ids.copy()
    slope = np.zeros_like(z, dtype=float)
    pad = np.pad(z.astype(float), 1, constant_values=np.inf)
    for dy, dx in (
        (0, 1),
        (0, -1),
        (1, 0),
        (-1, 0),
        (1, 1),
        (1, -1),
        (-1, 1),
        (-1, -1),
    ):
        s = (z - pad[1 + dy : h + 1 + dy, 1 + dx : w + 1 + dx]) / np.hypot(dx, dy)
        take = s > slope
        receiver[take] = ids[take] + dy * w + dx
        slope[take] = s[take]
    out = receiver.ravel()
    area = np.ones(z.size, dtype=int)
    length = np.zeros(z.size)
    sinks = np.arange(z.size)
    pixels = ids.ravel()
    flowing = out != pixels
    # Accumulate one topological layer at a time. A receiver is ready
    # only when its last incoming branch has supplied its upstream area.
    pending = np.bincount(out[flowing], minlength=z.size)
    layer = np.flatnonzero((pending == 0) & flowing)
    layers = []
    while layer.size:
        layers.append(layer)
        targets = out[layer]
        np.add.at(area, targets, area[layer])
        np.subtract.at(pending, targets, 1)
        layer = np.unique(targets[(pending[targets] == 0) & flowing[targets]])
    channel = area >= threshold
    indegree = np.bincount(out[channel & flowing], minlength=z.size)
    rank = np.zeros(z.size, dtype=int)
    for layer in reversed(layers):
        targets = out[layer]
        sinks[layer] = sinks[targets]
        length[layer] = length[targets] + np.hypot(
            layer // w - targets // w, layer % w - targets % w
        )
        rank[layer] = rank[targets] + (indegree[targets] >= 2)
    # Boundaries of major terminal catchments. Small sinks have no vote.
    major = area[sinks].reshape(z.shape) >= threshold * 3
    labels = sinks.reshape(z.shape)
    divide = np.zeros_like(z, dtype=bool)
    for a, b in ((np.s_[1:, :], np.s_[:-1, :]), (np.s_[:, 1:], np.s_[:, :-1])):
        different = (labels[a] != labels[b]) & major[a] & major[b]
        divide[a] |= different
        divide[b] |= different
    return Network(
        area.reshape(z.shape),
        receiver,
        channel.reshape(z.shape),
        (indegree >= 2).reshape(z.shape),
        divide,
        length.reshape(z.shape),
        rank.reshape(z.shape),
    )


def standard(a):
    return (a - a.mean()) / max(a.std(), 1e-9)


def reconstruct(net):
    """Discard all source heights. Compare line location with connected structure."""
    c = net.channel
    if not c.any():
        return {}
    d, idx = distance_transform_edt(~c, return_indices=True)
    d = np.minimum(d, 48)
    div = net.divide
    r = (
        np.minimum(distance_transform_edt(~div), 48)
        if div.any()
        else np.full_like(d, 48)
    )
    local = standard(smooth(d, 3))
    relative = standard(smooth(d / (r + d + 1), 3))
    # Propagate stream order upstream. A junction adds one unit of rank,
    # irrespective of the number of pixels in the unbranched reach.
    address = tuple(idx)
    steps = standard(smooth(net.distance[address], 9))
    forks = standard(smooth(net.rank[address].astype(float), 9))
    shuffled = np.random.default_rng(386).permutation(np.flatnonzero(c))
    scramble = np.zeros_like(d)
    scramble[c] = net.distance.ravel()[shuffled]
    broken = standard(smooth(scramble[address], 9))
    return {
        "shuffle": standard(local + broken),
        "lines": local,
        "divides": relative,
        "length": standard(local + steps),
        "branches": standard(local + forks),
        "no_divides": standard(local + 0.5 * steps + 0.5 * forks),
        "full": standard(0.7 * local + 0.3 * relative + 0.5 * steps + 0.5 * forks),
    }
