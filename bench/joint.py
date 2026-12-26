"""Lighting and ownership ablations. Run from the repository root after zig build comfy."""

import argparse
import csv
import ctypes as ct
import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from ownership import kernel, occlusion, overlap, probe, stability
from PIL import Image, ImageOps
from portrait.volume import spectral
from references import read
from scene import solve


@cache
def bridge():
    lib = kernel()
    args = lib.relief_ownership.argtypes
    lib.relief_joint_ownership.argtypes = [
        *args[:8],
        ct.c_float,
        ct.c_uint8,
        ct.c_float,
        ct.c_float,
        *args[8:],
        args[2],
    ]
    lib.relief_joint_ownership.restype = ct.c_char_p
    args = lib.relief_joint_ownership.argtypes
    lib.relief_boundary_ownership.argtypes = [*args[:12], ct.c_float, *args[12:]]
    lib.relief_boundary_ownership.restype = ct.c_char_p
    args = lib.relief_boundary_ownership.argtypes
    lib.relief_staged_ownership.argtypes = [*args[:13], ct.c_uint8, *args[13:]]
    lib.relief_staged_ownership.restype = ct.c_char_p
    args = lib.relief_staged_ownership.argtypes
    lib.relief_refined_ownership.argtypes = [*args[:14], ct.c_uint8, *args[14:]]
    lib.relief_refined_ownership.restype = ct.c_char_p
    args = lib.relief_refined_ownership.argtypes
    lib.relief_structural_ownership.argtypes = [
        *args[:15],
        ct.c_uint8,
        *args[15:],
        args[-2],
    ]
    lib.relief_structural_ownership.restype = ct.c_char_p
    return lib


def joint(
    rgb,
    z,
    strength,
    angle=None,
    slant=1.0,
    transport=0.0,
    boundary=0.30,
    stage="both",
    passes=0,
    structural="off",
    extra=None,
):
    rgb = np.ascontiguousarray(rgb, np.float32)
    z = np.ascontiguousarray(z, np.float32)
    h, w = z.shape
    assert rgb.shape == (h, w, 3)
    ids = np.empty((h, w), np.uint32)
    kinds = np.empty((h, w), np.uint8)
    fit = np.empty_like(z)
    stats = np.empty(6, np.uintp)
    light = np.zeros(2, np.float32)
    if extra is None:
        extra = np.zeros(11, np.uintp)
    if extra.shape != (11,):
        raise ValueError("expected 11 structural counters")
    status = bridge().relief_structural_ownership(
        w,
        h,
        rgb,
        z,
        400,
        0.10,
        boundary,
        2,
        strength,
        int(angle is not None),
        angle or 0.0,
        slant,
        transport,
        ("both", "construction", "pruning", "compete").index(stage),
        passes,
        ("off", "linked", "gate", "primitive", "repeat", "joint").index(structural),
        ids,
        kinds,
        fit,
        stats,
        light,
        extra,
    )
    if status != b"ok":
        raise ValueError(status)
    assert np.all((fit >= 0) & (fit <= 1)) and sum(stats[2:5]) == stats[1]
    return (
        ids,
        kinds,
        fit,
        stats,
        ["off", "supplied", "inferred", "ambiguous", "unsupported"][int(light[0])],
        float(np.rad2deg(light[1])),
    )


def render(shape, k, angle, seed):
    y, x = np.mgrid[-1:1:128j, -1:1:128j]
    rng = np.random.default_rng(seed)
    u, v = {
        "dome": (k, k),
        "dent": (-k, -k),
        "saddle": (k, -k),
        "cylinder": (k, 0),
    }.get(shape, (0, 0))
    z = u * x * x + v * y * y
    z = 0.5 + z - z.mean()
    p, q = 2 * u * x, 2 * v * y
    normals = (1 + np.cos(angle) * p + np.sin(angle) * q) / np.sqrt(
        2 * (1 + p * p + q * q)
    )
    albedo = {
        "paint": 0.6 + 0.15 * np.sign(np.sin(12 * x)),
        "texture": 0.6 + 0.12 * np.sin(25 * x + 6 * y),
        "gradient": 0.6 + 0.16 * x,
    }.get(shape, 0.6)
    image = albedo * normals + rng.normal(0, 0.002, z.shape)
    return np.repeat(image[..., None], 3, axis=-1).clip(0, 1), z


def synthetic(strength):
    for shape in [
        "dome",
        "dent",
        "saddle",
        "cylinder",
        "flat",
        "paint",
        "texture",
        "gradient",
    ]:
        for k in (
            [0.06, 0.12, 0.18]
            if shape in ("dome", "dent", "saddle", "cylinder")
            else [0]
        ):
            for i in range(12):
                angle = np.deg2rad(i * 30 - 165)
                rgb, truth = render(shape, k, angle, i)
                for prior_name, prior in [
                    ("flat", np.full_like(truth, 0.5)),
                    ("weak", 0.5 + 0.25 * (truth - 0.5)),
                    ("scene", solve(kernel(), rgb.astype(np.float32), 0.65)[0]),
                ]:
                    if k == 0 and prior_name == "weak":
                        continue
                    for mode, s, a in [
                        ("depth", 0, None),
                        ("auto", strength, None),
                        ("known", strength, angle),
                    ]:
                        _, kinds, z, _, status, az = joint(rgb, prior, s, a)
                        yield {
                            "shape": shape,
                            "k": k,
                            "angle": i * 30 - 165,
                            "prior": prior_name,
                            "mode": mode,
                            "status": status,
                            "estimated": az,
                            "mae": np.mean(abs(z - truth)),
                            "quadratic": np.mean(kinds == 2),
                            "span": np.ptp(z),
                        }


def compare(rgb, strength):
    scene = solve(kernel(), rgb, 0.65)[0]
    return [joint(rgb, scene, v) for v in (0, strength)]


def evaluate(job):
    args, row, points = job
    index = int(row["id"])
    with read(args.root / row["name"]) as source:
        source.thumbnail((512, 512))
        im = ImageOps.exif_transpose(source).convert("RGB")
    t = np.arange(256, dtype=np.float32) / 255
    lut = np.where(t <= 0.04045, t / 12.92, ((t + 0.055) / 1.055) ** 2.4)
    rgb = lut[np.asarray(im)]
    maps = compare(rgb, args.strength)
    small = compare(
        lut[
            np.asarray(
                im.resize(
                    tuple(round(s * 0.75) for s in im.size), Image.Resampling.LANCZOS
                )
            )
        ],
        args.strength,
    )
    test, truth = occlusion(rgb, index)
    synth = compare(test, args.strength)
    record = {
        "id": index,
        "lighting": maps[1][4],
        "azimuth": maps[1][5],
        "mean_change": float(np.mean(abs(maps[0][2] - maps[1][2]))),
    }
    folder = args.out / str(index)
    folder.mkdir()
    im.save(folder / "source.jpg", quality=92)
    for j, name in enumerate(["depth", "joint"]):
        ids, kinds, z, stats, _, _ = maps[j]
        record[name + "_owners"] = int(stats[1])
        record[name + "_quadratic"] = int(stats[4])
        record[name + "_curved_fraction"] = float(np.mean(kinds == 2))
        record[name + "_ari"] = stability(ids, small[j][0])
        record[name + "_iou"] = overlap(synth[j][0], truth)[0]
        for key, value in zip(
            ["same", "different", "both"], probe(ids, points) if points else [""] * 3
        ):
            record[name + "_" + key] = value
        spectral(kernel(), z).save(folder / (name + ".png"))
        Image.fromarray(
            np.array([[72, 82, 110], [38, 185, 166], [249, 179, 76]], np.uint8)[kinds]
        ).save(folder / (name + "-models.png"))
    return record


def write_table(path, rows):
    with path.open("w") as f:
        for i, row in enumerate(rows):
            if i == 0:
                writer = csv.DictWriter(f, row.keys())
                writer.writeheader()
            writer.writerow(row)
            f.flush()


def gallery(out):
    with (out / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    template = Path(__file__).with_suffix(".html").read_text()
    (out / "index.html").write_text(template.replace("/*ROWS*/", json.dumps(rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "baseline", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--probes", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--strength", type=float, default=0.25)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    probes = {}
    if args.probes:
        with args.probes.open() as f:
            for r in csv.DictReader(f):
                probes[int(r["id"])] = [
                    (float(r[c + "x"]), float(r[c + "y"])) for c in "abc"
                ]
    with (args.baseline / "results.csv").open() as f:
        files = [row for row in csv.DictReader(f) if row["changed"]]
    write_table(args.out / "synthetic.csv", synthetic(args.strength))
    with ProcessPoolExecutor(args.workers) as pool:
        write_table(
            args.out / "results.csv",
            pool.map(evaluate, ((args, r, probes.get(int(r["id"]))) for r in files)),
        )
    gallery(args.out)
