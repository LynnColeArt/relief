"""Separate physical evidence, generated proposals and authorized design choices."""

from enum import IntEnum

import numpy as np


class State(IntEnum):
    UNKNOWN = 0
    PROPOSED = 1
    SEEN = 2
    SUPPORTED = 3
    CONSENSUS = 4
    DISPUTED = 5
    VERIFIED = 6


class Evidence:
    """Bounded three-capture trial on a registered chart.

    Only independent calibrated acquisitions belong in capture(). Origin and
    lighting identifiers come from the acquisition path, never pixel inference.
    """

    def __init__(self, shape, tolerance=0.08):
        self.shape = shape
        self.tolerance = tolerance
        self.proposal = np.zeros((*shape, 3), "f")
        self.filled = np.zeros(shape, bool)
        self.values = np.zeros((3, *shape, 3), "f")
        self.valid = np.zeros((3, *shape), bool)
        self.roots = set()
        self.lights = set()

    def propose(self, rgb, mask):
        # First proposal survives re-rendering, but contributes no votes.
        new = mask & ~self.filled
        self.proposal[new] = rgb[new]
        self.filled |= new

    def capture(self, rgb, mask, root, light):
        if root in self.roots or light in self.lights:
            return False
        if len(self.roots) == 3:
            raise ValueError("Full evidence window")
        if (
            mask.shape != self.shape
            or mask.dtype != bool
            or rgb.shape != self.proposal.shape
        ):
            raise ValueError("Unregistered capture")
        if not np.isfinite(rgb[mask]).all() or np.any(
            (rgb[mask] < 0) | (rgb[mask] > 1)
        ):
            raise ValueError("Expected normalized RGB")
        slot = len(self.roots)
        self.values[slot, mask] = rgb[mask]
        self.valid[slot] = mask
        self.roots.add(root)
        self.lights.add(light)
        return True

    def resolve(self):
        n = self.valid.sum(0)
        votes = self.valid[..., None]
        low = np.where(votes, self.values, 1).min(0)
        high = np.where(votes, self.values, 0).max(0)
        conflict = (high - low).max(-1) > self.tolerance
        status = np.where(self.filled, State.PROPOSED, State.UNKNOWN).astype("uint8")
        status[n == 1] = State.SEEN
        status[n == 2] = State.SUPPORTED
        status[n == 3] = State.CONSENSUS
        status[conflict] = State.DISPUTED
        value = self.proposal.copy()
        accepted = status == State.CONSENSUS
        value[accepted] = np.median(self.values[:, accepted], axis=0)
        return value, status

    def confirm(self, rgb, mask, root, light, *, changed_setup):
        """Require an acquisition outside the nomination set, under a changed setup."""
        value, status = self.resolve()
        if not changed_setup or root in self.roots or light in self.lights:
            return value, status
        if mask.shape != self.shape or mask.dtype != bool or rgb.shape != value.shape:
            raise ValueError("Unregistered confirmation")
        if not np.isfinite(rgb[mask]).all() or np.any(
            (rgb[mask] < 0) | (rgb[mask] > 1)
        ):
            raise ValueError("Expected normalized confirmation")
        check = (status == State.CONSENSUS) & mask
        agrees = np.max(abs(value - rgb), axis=-1) <= self.tolerance
        status[check & agrees] = State.VERIFIED
        status[check & ~agrees] = State.DISPUTED
        value[check & ~agrees] = self.proposal[check & ~agrees]
        return value, status


class History:
    """Sparse patches with immutable parent links and a movable branch head."""

    def __init__(self, base, owners):
        self.owners = owners.copy()
        self.rgb = base.copy()
        self.authored = np.zeros(owners.shape, bool)
        self.head = 0
        self.nodes = [None]

    def apply(self, parent, owner, mask, color):
        if parent != self.head:
            raise ValueError("Stale parent")
        if (
            mask.dtype != bool
            or mask.shape != self.owners.shape
            or not mask.any()
            or owner <= 0
            or not np.all(self.owners[mask] == owner)
        ):
            raise ValueError("Invalid surface selection")
        if color.shape != (3,) and color.shape != self.rgb.shape:
            raise ValueError("Invalid color dimensions")
        new = np.broadcast_to(color, self.rgb.shape)[mask]
        if not np.isfinite(new).all() or np.any((new < 0) | (new > 1)):
            raise ValueError("Invalid paint")
        idx = np.where(mask)
        self.nodes.append((parent, idx, self.rgb[idx], self.authored[idx], new, True))
        self.rgb[idx] = new
        self.authored[idx] = True
        self.head = len(self.nodes) - 1
        return self.head

    def checkout(self, target):
        if not 0 <= target < len(self.nodes):
            raise ValueError("Unknown revision")
        path = []
        while target:
            path.append(target)
            target = self.nodes[target][0]
        while self.head:
            parent, idx, old, authored, _, _ = self.nodes[self.head]
            self.rgb[idx] = old
            self.authored[idx] = authored
            self.head = parent
        for node in reversed(path):
            _, idx, _, _, new, active = self.nodes[node]
            self.rgb[idx] = new
            self.authored[idx] = active
            self.head = node

    def undo_local(self, target):
        """Append a compensating patch only if no descendant touches its support."""
        if not 0 < target < len(self.nodes):
            raise ValueError("Unknown patch")
        _, idx, old, authored, _, _ = self.nodes[target]
        mask = np.zeros_like(self.authored)
        mask[idx] = True
        current = self.head
        while current != target:
            if not current:
                raise ValueError("Not on the current branch")
            parent, later, *_ = self.nodes[current]
            if mask[later].any():
                raise ValueError("Overlapping later change")
            current = parent
        # Store both prior and resulting authorship for exact redo.
        self.nodes.append(
            (self.head, idx, self.rgb[idx], self.authored[idx], old, authored)
        )
        self.rgb[idx] = old
        self.authored[idx] = authored
        self.head = len(self.nodes) - 1
        return self.head
