"""A second observation separates fixed paint from relief under opposite lights."""

import argparse
from pathlib import Path

import numpy as np
from diffusion_score import smooth
from identity_score import write
from ridge_channels import low
from ridge_controls import cases, channels, render
from ridge_flow import flow
from volume_lab import axis_front
from volume_shape import bend, interior


def recover(left, right, y):
    # Equal exposure and calibrated equal, opposite lateral light components.
    # Taking this ratio cancels a fixed multiplicative reflectance.
    h, w = left.shape
    valid = interior(y, h)
    base = axis_front(y, h)
    x = np.linspace(-1, 1, w)
    ratio = (left - right) / np.maximum(left + right, 0.05)
    response = ratio[valid]
    if np.std(response) < 0.015:
        return base, base, "no_baseline"
    z = base
    ambient = 0.14 * np.linalg.norm([0.78, 0.45, 0.65]) / 0.79
    slope0 = np.gradient(h * base, axis=1)
    basis = np.gradient(h * base * x, axis=1)
    for _ in range(3):
        dy, dx = np.gradient(h * z)
        observed = (
            ratio * (0.65 + 0.45 * dy + ambient * np.sqrt(1 + dx**2 + dy**2)) / 0.78
        )
        residual = (observed - slope0)[valid]
        b = basis[valid]
        skew = np.clip((residual @ b) / max(1e-9, b @ b), -0.6, 0.6)
        z = base * (1 + skew * x)
    # Integrate only excess horizontal slope. Remove row offsets and slow
    # drift, then taper the correction at the silhouette.
    difference = observed - np.gradient(z * h, axis=1)
    integral = np.cumsum(valid * difference, axis=1) / h
    detail = smooth(integral, 2) - low(integral)
    return z, z + detail * smooth(valid.astype(float), 6), "paired"


def has_detail(left, right, y):
    ratio = (left - right) / np.maximum(left + right, 0.05)
    dx = np.gradient(smooth(ratio, 2), axis=1)
    return np.quantile(abs((dx - smooth(dx, 8))[interior(y, len(left))]), 0.97) > 0.0095


def observations(t, y, variant):
    left = render(t, y, "side")
    right = render(t, y, "reverse")
    if variant == "repeat":
        right = left.copy()
    if variant in ("paint", "changed"):
        h, w = t.shape
        pattern = 0.8 + 0.17 * np.sin(
            27 * np.linspace(-1, 1, w) + np.arange(h)[:, None] * 0.02
        )
        left = left * pattern
        if variant == "paint":
            right = right * pattern
    return tuple(np.rint(255 * v) / 255 for v in (left, right))


def evaluate(out, seed):
    records = []
    for i, y, skew, body in cases(seed):
        if skew == 0:
            continue
        for variant in ("side", "gully", "paint", "changed", "repeat"):
            t = channels(body) if variant == "gully" else body
            h, w = t.shape
            mask = interior(y, h)
            left, right = observations(t, y, variant)
            broad, detail, status = recover(left, right, y)
            use = has_detail(left, right, y)
            rec = {
                "use_detail": int(use),
                "case": i,
                "skew": skew,
                "variant": variant,
                "status": status,
            }
            row = int(y.max()) + 12
            starts = np.linspace(42, w - 42, 33)
            ref = flow(t, starts, row)
            for key, v in (
                ("prior", axis_front(y, h)),
                ("broad", broad),
                ("detail", detail),
                ("selected", detail if use else broad),
            ):
                v = v * (t[mask].sum() / v[mask].sum())
                rec[key + "_error"] = np.std((v - t)[mask]) / np.std(t[mask])
                rec[key + "_bend"] = bend(v - t, mask, t)
                rec[key + "_path"] = abs(flow(v, starts, row) - ref).mean()
            records.append(rec)
    write(out, records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=33067)
    args = p.parse_args()
    evaluate(args.out, args.seed)
