"""Recover relative coordinates for a cylindrical sheet and a rigid convex layer."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np
from persistence import run
from scipy.optimize import least_squares
from scipy.spatial import cKDTree


def layers(depth):
    return (depth > 50).astype("uint8") + (depth > 175).astype("uint8")


def sheet_pose(depth):
    y, x = np.where(layers(depth) == 1)
    cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
    # Recover radius from the sagitta identity x^2 + z^2 = 2 R z.
    dz = (0.48 - depth[y, x] / 255) * 640
    if np.ptp(dz) == 0:
        return cx, cy, 0.0
    r2 = (x - cx) ** 2 + dz**2
    return cx, cy, 2 * np.dot(r2, dz) / np.dot(r2, r2)


def stone_features(depth):
    mask = (layers(depth) == 2).astype("uint8")
    y, x = np.where(mask)
    # The depth of a shallow paraboloid is quadratic in image coordinates.
    coeff = np.linalg.lstsq(
        np.column_stack([x * x + y * y, x, y, np.ones_like(x)]),
        depth[y, x] / 255,
        rcond=None,
    )[0]
    center = -coeff[1:3] / (2 * coeff[0])
    y, x = np.where(mask - cv.erode(mask, np.ones((3, 3), "uint8")))
    edge = np.column_stack([x, y]).astype(float)
    return center, edge


def rotate(points, a):
    c, s = np.cos(a), np.sin(a)
    return points @ np.array([[c, s], [-s, c]])


def fit_stone(ref, obs):
    base, src = ref
    center, dst = obs
    tree = cKDTree(dst)
    h, w = 512, 448

    def residual(offset):
        points = rotate(src - base, offset[2]) + offset[:2] + center
        dist = tree.query(points)[0]
        # Projected points beyond a crop carry no contour constraint.
        inside = np.minimum(points, [w - 1, h - 1] - points).min(1)
        return np.minimum(dist, 14) * np.clip(inside, 0, 1)

    candidates = np.radians(np.arange(-180, 180, 5))
    costs = [np.mean(residual([0, 0, a]) ** 2) for a in candidates]
    coarse = candidates[np.argmin(costs)]
    fit = least_squares(
        residual,
        [0.0, 0.0, coarse],
        loss="soft_l1",
        f_scale=1,
        x_scale=[1, 1, 0.01],
        diff_step=1e-5,
        max_nfev=50,
    )
    return (*center, np.degrees(coarse)), (*(center + fit.x[:2]), np.degrees(fit.x[2]))


def discover(depths):
    ref = stone_features(depths[0])
    coarse = []
    refined = []
    for d in depths:
        cx, cy, k = sheet_pose(d)
        rough, fine = fit_stone(ref, stone_features(d))
        coarse.append((cx, cy, np.round(k, 3), *np.rint(rough)))
        refined.append((cx, cy, k, *fine))
    return coarse, refined


def read_depths(folder):
    return [cv.imread(str(f), 0) for f in sorted(folder.glob("depth-*.png"))]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--server")
    p.add_argument("--arm", choices=["estimated", "trust"], default="estimated")
    args = p.parse_args()
    depths = read_depths(args.folder)
    coarse, poses = discover(depths)
    for pair in zip(coarse, poses, strict=True):
        print(np.round(pair, 6))
    if args.server:
        run(
            args.folder,
            None,
            args.server,
            [args.arm],
            poses,
            [layers(d) for d in depths],
        )
