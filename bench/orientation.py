"""Signed constraints between curved patches, independent of their true signs."""

from collections import deque
from dataclasses import dataclass

import numpy as np


def moment(gray, circle, valid=None):
    """First odd moment over a symmetric interior. Fit slopes on partial patches."""
    cx, cy, r = circle
    limit = int(0.64 * r)
    dy, dx = np.mgrid[-limit : limit + 1, -limit : limit + 1]
    x, y = round(cx) + dx, round(cy) + dy
    keep = (
        (dx * dx + dy * dy < (0.64 * r) ** 2)
        & (x >= 0)
        & (y >= 0)
        & (x < gray.shape[1])
        & (y < gray.shape[0])
    )
    if valid is not None:
        keep[keep] = valid[y[keep], x[keep]]
    keep &= keep[::-1, ::-1]
    if keep.sum() < 0.25 * np.pi * (0.64 * r) ** 2:
        return np.zeros(2)
    sample = gray[y[keep], x[keep]].astype(float)
    xy = np.column_stack([dx[keep], dy[keep]]) / r
    # Opposite samples cancel ambient and any rotationally symmetric brightness.
    slopes, _, rank, singular = np.linalg.lstsq(
        xy, (sample - sample[::-1]) / 2, rcond=None
    )
    if rank < 2 or singular[-1] < 0.25 * singular[0]:
        return np.zeros(2)
    return slopes


def links(vectors, neighbors, threshold=0.94):
    strengths = np.linalg.norm(vectors, axis=1)
    unit = vectors / np.maximum(strengths[:, None], 1e-12)
    edges = []
    for i, j in neighbors:
        if min(strengths[i], strengths[j]) < 3:
            continue
        cos = unit[i] @ unit[j]
        if abs(cos) >= threshold:
            edges.append((i, j, 1 if cos > 0 else -1))
    return edges


@dataclass
class Result:
    signs: np.ndarray
    components: int
    conflicts: int
    blocked: int


def solve(n, edges, anchor, sign, *, check_cycles=True):
    """Solve s_i s_j = label. A contradictory component retains only its anchor."""
    if sign not in (-1, 1) or not 0 <= anchor < n:
        raise ValueError("Invalid orientation anchor")
    graph = [[] for _ in range(n)]
    for i, j, value in edges:
        if value not in (-1, 1) or not (0 <= i < n and 0 <= j < n):
            raise ValueError("Invalid edge")
        graph[i].append((j, value))
        graph[j].append((i, value))
    parity = np.zeros(n, np.int8)
    out = np.zeros_like(parity)
    components = conflicts = blocked = 0
    for root in range(n):
        if parity[root]:
            continue
        components += 1
        parity[root] = 1
        queue = deque([root])
        members = []
        inconsistent = False
        while queue:
            i = queue.popleft()
            members.append(i)
            for j, value in graph[i]:
                expected = parity[i] * value
                if not parity[j]:
                    parity[j] = expected
                    queue.append(j)
                elif parity[j] != expected:
                    inconsistent = True
        conflicts += int(inconsistent)
        if anchor in members:
            if check_cycles and inconsistent:
                blocked = len(members) - 1
            else:
                out[members] = sign * parity[anchor] * parity[members]
    out[anchor] = sign
    return Result(out, components, conflicts, blocked)
