"""Evaluate pose competition against the previous multiscale solver."""

import argparse
import csv
import ctypes as ct
import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from multiscale_heads import bridge, recover, refine, relit, score_fields
from PIL import Image
from portrait.volume import corr
from scipy.ndimage import gaussian_filter


@cache
def templates(path):
    bank = np.ascontiguousarray(np.load(path, allow_pickle=False), dtype=np.float32)
    if bank.ndim != 2 or bank.shape[1] != 3 + 2 * 128**2:
        raise ValueError("invalid bank")
    return bank


def pose(rgb, z, m, bank):
    fn = bridge().relief_pose
    plane = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    fn.argtypes = [
        ct.c_size_t,
        ct.c_size_t,
        plane,
        plane,
        plane,
        plane,
        ct.c_size_t,
        plane,
        plane,
        plane,
    ]
    fn.restype = ct.c_char_p
    base = np.empty_like(z)
    out = np.empty_like(z)
    stats = np.full(9, np.nan, np.float32)
    status = fn(*z.shape[::-1], rgb, z, m, bank, len(bank), base, out, stats)
    if status not in (b"ok", b"unsupported") or not np.isfinite(out).all():
        raise ValueError(status)
    return base, out, stats


def measure(job):
    args, key = job
    folder = args.heads / "data/flame-comfy-dns-1000-v2"
    with Image.open(folder / (key + "-source.png")) as im:
        rgb, z, m = recover(im)
    bank = templates(args.bank)
    old, light = refine(rgb, z, m, 3)
    base, new, stats = pose(rgb, z, m, bank)
    fields = {"multi": old, "base": base, "pose": new}
    result = {"key": key, "old_lx": light[0], "old_ly": light[1]}
    result.update(
        zip(
            (
                "yaw",
                "pitch",
                "roll",
                "lx",
                "ly",
                "overlap",
                "score",
                "initial",
                "final",
            ),
            stats,
            strict=True,
        )
    )
    true = json.loads((folder / (key + ".json")).read_bytes())["yaw_pitch_roll_degrees"]
    result["true_yaw"] = true[0]
    result["exact"] = int(np.array_equal(stats[:3], true))
    result["before"] = int(
        np.isfinite(stats[7]) and np.array_equal(bank[int(stats[7]), :3], true)
    )
    truth, mask, region = score_fields(args, key, rgb, fields, result)

    def detail(z):
        return (z - gaussian_filter(z, 4))[region]

    target = detail(truth)
    result["correction_r"] = corr(
        detail(base.astype(float) - new), target + detail(base.astype(float))
    )
    if true[0] == -30:
        for angle, data in relit(truth, mask):
            previous = refine(*data, 3)[0]
            template, updated, fit = pose(*data, bank)
            for name, d in [("multi", previous), ("base", template), ("pose", updated)]:
                result[f"{name}{angle}"] = corr(detail(-d.astype(float)), target)
            result[f"azimuth{angle}"] = (
                np.degrees(np.arctan2(fit[4], fit[3])) if np.any(fit[3:5]) else np.nan
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("heads", "audit", "bank", "csv"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--examples", nargs="*")
    parser.set_defaults(relight=False)
    args = parser.parse_args()
    with (args.audit / "geometry/review.jsonl").open() as f:
        keys = [r["key"] for r in map(json.loads, f) if r["partition"] == "test"]
    train = set(json.loads(args.bank.with_suffix(".json").read_text()))
    if train.intersection(k.rsplit("-", 1)[0] for k in keys):
        raise ValueError("identity leakage")
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(measure, ((args, k) for k in keys)))
    with args.csv.open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)
