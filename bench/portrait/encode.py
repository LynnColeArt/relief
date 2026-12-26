"""Build Relief Geometry RGB from the original mesh using the pinned head renderer."""

import argparse
import csv
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def curvature(v, faces):
    """Cotangent mean curvature in inverse metres, convex positive. Skip open rims."""
    a, b, c = v[faces].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    twice_area = np.linalg.norm(cross, axis=1)
    normals = np.zeros_like(v)
    lap = np.zeros_like(v)
    mass = np.zeros(len(v))
    for i in range(3):
        k, j, l = np.roll(faces, i, axis=1).T
        np.add.at(normals, k, cross)
        np.add.at(mass, k, twice_area / 6)
        cot = np.sum((v[j] - v[k]) * (v[l] - v[k]), axis=1) / np.maximum(
            twice_area, 1e-16
        )
        weight = cot[:, None] * (v[j] - v[l])
        np.add.at(lap, j, weight)
        np.add.at(lap, l, -weight)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
    if normals[np.argmax(v[:, 2]), 2] < 0:
        normals = -normals
    h = np.sum(lap * normals, axis=1) / np.maximum(4 * mass, 1e-15)
    edges = np.sort(
        np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1
    )
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    h[unique[counts != 2].ravel()] = 0
    return h


def pack(z, h, extent):
    mask = np.isfinite(z)
    values = np.where(mask, z, 0)
    low = gaussian_filter(values, 8) / np.maximum(
        gaussian_filter(mask.astype(float), 8), 1e-10
    )
    detail = (values - low) * extent
    rgb = np.stack(
        [
            (values + 1) / 2,
            0.5 + 0.5 * np.tanh(detail / 0.006),
            0.5 + 0.5 * np.tanh(h / 60),
        ],
        axis=-1,
    )
    rgb[~mask] = [0, 0.5, 0.5]
    return np.rint(255 * rgb.clip(0, 1)).astype(np.uint8)


@cache
def model(root):
    sys.path.insert(0, str(root))
    from fast_raster import raster_points_normals
    from flame_comfy import rotation

    config = json.loads(
        (root / "data/flame-comfy-dns-1000-v2/manifest.json").read_bytes()
    )
    path = root / "models/flame-neutral.npz"
    if sha(path) != config["model_sha256"]:
        raise ValueError("model mismatch")
    with np.load(path, allow_pickle=False) as z:
        return (
            config,
            z["vertices"],
            z["faces"],
            z["identity_basis"],
            rotation,
            raster_points_normals,
        )


def encode(args):
    root, out, identity, rows = args
    config, t, f, basis, rotation, raster = model(root)
    controls = root / "data/flame-comfy-dns-1000-v2"
    photo_dir = root / "data/flame-comfy-dn-full-v1"
    label = controls / (identity + "-identity.json")
    label_hash = sha(label)
    beta = json.loads(label.read_bytes())["beta"]
    v = t + np.einsum("vck,k->vc", basis, np.asarray(beta))
    extent = config["camera_extent_m"]
    size = config["size"]
    # Homogeneous interpolation: the renderer normalizes the interpolated
    # three-vector. Taking x/y cancels normalization exactly.
    attributes = np.column_stack([curvature(v, f), np.ones(len(v)), np.zeros(len(v))])
    results = []
    for row in rows:
        key = row["key"]
        meta = json.loads((controls / (key + ".json")).read_bytes())
        if (
            meta["identity_label_sha256"] != label_hash
            or row["partition"] != meta["partition"]
        ):
            raise ValueError("label mismatch")
        x, y, z = (
            (v - config["camera_centre_m"])
            @ rotation(*meta["yaw_pitch_roll_degrees"]).T
            / extent
        ).T
        points = np.column_stack(
            ((x + 1) * (size - 1) / 2, (1 - y) * (size - 1) / 2, z)
        )
        depth, attr = raster(points, f, attributes, size)
        h = np.divide(
            attr[:, :, 0],
            attr[:, :, 1],
            out=np.zeros_like(depth),
            where=attr[:, :, 1] > 0,
        )
        rgb = pack(depth, h, extent)
        ref = controls / meta["depth"]
        if not np.array_equal(rgb[:, :, 0], np.asarray(Image.open(ref))):
            raise ValueError(f"depth mismatch {key}")
        photo = photo_dir / (key + "-photo.png")
        if sha(photo) != row["photo_sha256"]:
            raise ValueError("photo changed")
        path = out / row["partition"] / (key + ".png")
        Image.fromarray(rgb).save(path, compress_level=2)
        results.append(
            {
                "key": key,
                "partition": row["partition"],
                "conditioning_image": str(path.relative_to(out)),
                "condition_sha256": sha(path),
                "image": str(photo.relative_to(root)),
                "photo_sha256": row["photo_sha256"],
                "text": "Studio portrait of a bald adult, head and neck, plain background.",
                "review_required": True,
            }
        )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    out = args.folder / "geometry"
    for split in ["train", "validation", "test"]:
        (out / split).mkdir(parents=True, exist_ok=True)
    groups = {}
    with (args.folder / "audit.csv").open() as fp:
        for row in csv.DictReader(fp):
            if row["tier"] == "strict" and int(row["closer_of20"]) >= 18:
                groups.setdefault(row["key"].rsplit("-v", 1)[0], []).append(row)
    with (
        ProcessPoolExecutor(args.workers) as pool,
        (out / "review.jsonl").open("w") as fp,
    ):
        for batch in pool.map(
            encode, [(args.root.resolve(), out, k, v) for k, v in groups.items()]
        ):
            for item in batch:
                print(json.dumps(item), file=fp)
    print("Encoded", sum(map(len, groups.values())), "review candidates")


if __name__ == "__main__":
    main()
