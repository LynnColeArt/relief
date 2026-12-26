"""Local visual regression gallery for the native portrait solver on mixed scenes.

Run after zig build comfy. Only the first frame is used. ImageMagick is
optional for HEIC and AVIF. Keep the gallery private alongside the photos.
"""

import argparse
import csv
import io
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from portrait.volume import kernel, solve, spectral


def read(path):
    try:
        return Image.open(path)
    except UnidentifiedImageError:
        if path.suffix.lower() not in (".heic", ".avif"):
            raise
        return Image.open(
            io.BytesIO(
                subprocess.check_output(
                    ["convert", str(path.resolve()) + "[0]", "-auto-orient", "png:-"],
                    stderr=subprocess.DEVNULL,
                )
            )
        )


def evaluate(job):
    index, path, args = job
    row = {"id": index, "name": str(path.relative_to(args.root))}
    try:
        with read(path) as source:
            source.thumbnail((512, 512))
            im = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, subprocess.CalledProcessError) as exc:
        return dict(row, status=type(exc).__name__)
    lib = kernel(args.library)
    depth, alpha, relief, _, status = solve(lib, im)
    # Compare the same pixels with two nearby boundary thresholds.
    loose = solve(lib, im, contrast=0.07)[1]
    strict = solve(lib, im, contrast=0.11)[1]
    change = np.mean((loose >= 0.5) != (strict >= 0.5))
    folder = args.out / str(index)
    folder.mkdir()
    im.save(folder / "source.jpg", quality=90)
    spectral(lib, depth).save(folder / "depth.png")
    Image.fromarray(np.rint(alpha * 255).astype("uint8")).save(folder / "mask.png")
    Image.fromarray(np.rint((1 - depth) * 65535).astype("uint16")).save(
        folder / "near.png"
    )
    local = 0.5 - 0.5 * np.tanh(relief / (12 * max(im.size) / 512))
    spectral(lib, local).save(folder / "local.png")
    return dict(
        row,
        status=status,
        coverage=round(float(alpha.mean()), 4),
        changed=round(float(change), 4),
    )


def patch_median(image, x, y):
    """Median in a clipped 7x7 patch at normalized coordinates."""
    h, w = image.shape
    if not (0 <= x < 1 and 0 <= y < 1):
        raise ValueError("Coordinates must be in [0,1)")
    i, j = int(y * h), int(x * w)
    return np.median(image[max(0, i - 3) : i + 4, max(0, j - 3) : j + 4])


def score_pairs(out, rows, pairs, plane="near"):
    ids = {row["name"]: row["id"] for row in rows if "changed" in row}
    filename = "checks.csv" if plane == "near" else f"checks-{plane}.csv"
    with pairs.open() as src, (out / filename).open("w") as dest:
        writer = csv.writer(dest)
        writer.writerow(
            ["id", "pair", "near_x", "near_y", "far_x", "far_y", "margin", "result"]
        )
        for row in csv.DictReader(src):
            index = ids[row["name"]]
            with Image.open(out / str(index) / f"{plane}.png") as im:
                image = np.asarray(im) / 65535
            x, y, u, v = (float(row[k]) for k in ("near_x", "near_y", "far_x", "far_y"))
            margin = patch_median(image, x, y) - patch_median(image, u, v)
            result = (
                "ordered"
                if margin > 0.02
                else "reversed"
                if margin < -0.02
                else "unresolved"
            )
            writer.writerow([index, row["pair"], x, y, u, v, margin, result])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--library",
        type=Path,
        default=Path("zig-out/ComfyUI-Relief/librelief_comfy.so"),
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--pairs",
        type=Path,
        help="CSV with name,pair,near_x,near_y,far_x,far_y in normalized coordinates",
    )
    args = parser.parse_args()
    files = sorted(p for p in args.root.rglob("*") if p.is_file())
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(evaluate, ((i, p, args) for i, p in enumerate(files))))
    with (args.out / "results.csv").open("w") as f:
        writer = csv.DictWriter(f, ["id", "name", "status", "coverage", "changed"])
        writer.writeheader()
        writer.writerows(rows)
    template = Path(__file__).with_suffix(".html").read_text()
    (args.out / "index.html").write_text(
        template.replace("/*ROWS*/", json.dumps(rows).replace("<", r"\u003c"))
    )

    if args.pairs:
        score_pairs(args.out, rows, args.pairs)


if __name__ == "__main__":
    main()
