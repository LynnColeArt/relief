"""Rank interventions by local RGB sensitivity on a registered surface."""

import numpy as np


def directions():
    """Equal travel in either the light or camera control plane."""
    angles = np.arange(8) * np.pi / 4
    ring = np.column_stack([np.cos(angles), np.sin(angles)])
    zero = np.zeros_like(ring)
    return np.block([[ring, zero], [zero, ring]])


def choose(pairs, region, actions, floor=0.06, min_fraction=0.005):
    """Estimate a response Gram matrix from symmetric, equal-step probes.

    pairs has shape (controls, 2, H, W, channels). Use only the common
    registered region. A null choice means there is too little response.
    """
    if pairs.ndim != 5 or pairs.shape[:4] != (actions.shape[1], 2, *region.shape):
        raise ValueError("Expected paired probes for each control")
    if region.dtype != bool or not np.any(region):
        raise ValueError("Need shared visible samples")
    delta = pairs[:, 1, region] - pairs[:, 0, region]
    if not np.isfinite(delta).all():
        raise ValueError("Invalid probe")
    active = np.max(abs(delta), axis=(0, 2)) > floor
    if active.mean() < min_fraction:
        return None, np.zeros(len(actions))
    response = delta[:, active].reshape(len(delta), -1).astype(float)
    gram = response @ response.T / region.sum()
    scores = np.einsum("ij,jk,ik->i", actions, gram, actions)
    # Opposite directions are indistinguishable in the local quadratic model.
    return int(np.argmax(scores)), scores


def complement(pairs, remaining, actions, first):
    """Select a response poorly explained by the first on unchallenged samples."""
    if first is None or not remaining.any():
        return None
    delta = (
        (pairs[:, 1, remaining] - pairs[:, 0, remaining])
        .reshape(len(pairs), -1)
        .astype(float)
    )
    observed = actions[first] @ delta
    energy = observed @ observed
    if energy > 0:
        delta -= np.outer((delta @ observed) / energy, observed)
    residual = np.zeros_like(pairs)
    residual[:, 1, remaining] = delta.reshape(len(pairs), -1, pairs.shape[-1])
    return choose(residual, remaining, actions)[0]
