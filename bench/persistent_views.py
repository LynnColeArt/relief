"""G22–23. Keep unresolved offsets and price the next discriminating view."""

import numpy as np
from active_view import decide


class Evidence:
    def __init__(self, count):
        self.samples = {}
        self.possible = np.ones(count, bool)

    def add(self, key, cost):
        if cost is None or key in self.samples:
            return
        flat, moved, signal = cost.T
        self.possible &= ~((signal >= 100) & (moved - flat > 0.5 * signal))
        self.samples[key] = cost

    def state(self):
        return decide(list(self.samples.values()))[0]


def gain(signal, possible):
    """Idealized bits if each visible offset has a unique signature.
    Nonvisible alternatives are indistinguishable from the plane.
    """
    n = 1 + int(possible.sum())
    unresolved = n - ((signal >= 100) & possible).sum(axis=1)
    return np.log2(n) - unresolved * np.log2(unresolved) / n


def plan(power, memory, cost, available, policy):
    reward = gain(power, memory.possible)
    feasible = available & (reward > 0)
    if not feasible.any():
        return None
    priority = reward / cost if policy == "priced" else reward
    return int(np.argmax(np.where(feasible, priority, -np.inf)))
