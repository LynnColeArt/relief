"""Run the unmodified pose and multiscale pipelines on photographic crops."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from portrait.photos import records
from pose_heads import pose, recover, refine, templates


def moments(m):
    a = m.sum(dtype=float)
    return np.array(
        [m.sum(axis=i, dtype=float) @ np.arange(len(m)) / a for i in (0, 1)] + [a]
    )


def measure(job):
    args, (name, key, box, native) = job
    row = {
        "set": name,
        "id": Path(key).stem,
        "native": native,
        **dict(zip("xyuv", box, strict=True)),
    }
    with Image.open(args.root / name / key) as im:
        data = recover(im)
    bank = templates(args.bank)
    base, new, fit = pose(*data, bank)
    old, stats = refine(*data, 3)
    mask = data[2]
    used = np.isfinite(fit[8])
    row.update(coverage=float(mask.mean()), used=int(used), old_used=int(stats[3]))
    row.update(
        zip(
            ("yaw", "pitch", "roll", "lx", "ly", "overlap", "fit", "initial", "final"),
            fit,
            strict=True,
        )
    )
    scale = tx = ty = np.nan
    if used:
        mx, my, area = moments(mask)
        rx, ry, ref = moments(bank[int(fit[8]), 3 : 3 + 128**2].reshape(128, 128))
        scale = np.sqrt(area / ref)
        tx = mx - scale * rx
        ty = my - scale * ry
    row.update(scale=scale, tx=tx, ty=ty)
    for label, z in [("multi", old), ("pose", new), ("base", base)]:
        if label == "base" and not used:
            continue
        if not (np.isfinite(z).all() and z.min() >= 0 and z.max() <= 1):
            raise ValueError(key)
        Image.fromarray(np.rint((1 - z) * 65535).astype(np.uint16)).save(
            args.out / label / key, compress_level=1
        )
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "bank", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    for folder in ("multi", "pose", "base"):
        (args.out / folder).mkdir(parents=True, exist_ok=True)
    tasks = list(records(args.root))
    with (
        (args.out / "photos.csv").open("x") as f,
        ProcessPoolExecutor(args.workers) as pool,
    ):
        for i, row in enumerate(pool.map(measure, ((args, r) for r in tasks)), 1):
            if i == 1:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            if i % 100 == 0:
                f.flush()
                print(i, len(tasks), flush=True)
