"""Generate matched-resolution RGB8 geometry proxies for the Portabella portraits."""

import argparse
import ctypes as ct
import hashlib
import io
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

LIB = Path("zig-out/ComfyUI-Relief/librelief_comfy.so")
SETS = ("pose_crops", "pose_crops_male")


@cache
def kernel():
    fn = ct.CDLL(str(LIB.resolve())).relief_natural
    plane = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    fn.argtypes = [
        ct.c_size_t,
        ct.c_size_t,
        plane,
        ct.c_uint8,
        ct.c_float,
        ct.c_float,
        ct.c_size_t,
        plane,
        plane,
        plane,
    ]
    fn.restype = ct.c_char_p
    return fn


def solve(image):
    n = image.shape[0]
    if image.dtype != np.uint8 or image.shape != (n, n, 3) or n not in (512, 1024):
        raise ValueError("expected 512 or 1024 square RGB8")
    srgb = np.arange(256, dtype=np.float32) / 255
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    rgb = np.ascontiguousarray(linear[image])
    height = np.empty((n, n), np.float32)
    confidence = np.empty_like(height)
    stats = np.empty(3, np.float32)
    status = kernel()(n, n, rgb, 1, 0, 0.65, n // 32, height, confidence, stats)
    if status != b"ok":
        raise ValueError(status)
    return height, confidence, stats


def geometry(height):
    """Positive toward camera. Express derivatives in 512-frame pixel units."""
    scale = len(height) / 512
    h = height / scale
    low = gaussian_filter(h, 8 * scale)
    detail = h - low
    # Signed mean curvature of the smoothed height graph, convex positive.
    y, x = np.gradient(gaussian_filter(h, 2.0 * scale), 1 / scale)
    norm = np.sqrt(1 + x * x + y * y)
    curvature = (
        -0.5 * scale * (np.gradient(x / norm, axis=1) + np.gradient(y / norm, axis=0))
    )
    pitch = 0.48 / 511
    channels = np.stack(
        (h / 12, detail * pitch / 0.006, curvature / (pitch * 60)), axis=2
    )
    if not np.isfinite(channels).all():
        raise ValueError("nonfinite geometry")
    return 0.5 + 0.5 * np.tanh(channels)


def records(root):
    seen = set()
    for name in SETS:
        with (root / name / "_processing/manifest.jsonl").open() as f:
            for line in f:
                r = json.loads(line)
                if r["status"] != "accepted":
                    continue
                key = r["output"]
                if key in seen or key != str(int(Path(key).stem)) + ".png":
                    raise ValueError(key)
                seen.add(key)
                x, y, w, h, _ = r["faces"][0]
                x0, y0, x1, y1 = r["crop_box"]
                sx, sy = np.divide(r["original_size"], r["detection_size"])
                x, y, w, h = x * sx - x0, y * sy - y0, w * sx, h * sy
                box = (
                    np.rint(
                        [
                            512 * x / (x1 - x0),
                            512 * y / (y1 - y0),
                            512 * (x + w) / (x1 - x0),
                            512 * (y + h) / (y1 - y0),
                        ]
                    )
                    .clip(0, 512)
                    .astype(int)
                    .tolist()
                )
                if box[0] >= box[2] or box[1] >= box[3]:
                    raise ValueError(key)
                yield name, key, box, min(x1 - x0, y1 - y0)


def run(job):
    root, out, (name, key, box, native), portrait = job
    path = root / name / key
    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as image:
        if image.mode != "RGB" or image.size != (512, 512):
            raise ValueError(path)
        if portrait:
            import volume

            lib = volume.kernel(LIB)
            distance, alpha, h, c, status = volume.solve(lib, image)
            values = geometry(h)
            values[..., 0] = 1 - distance
            values[..., 1:] = 0.5 + alpha[..., None] * (values[..., 1:] - 0.5)
            meta = {
                "method": "portrait",
                "status": status,
                "coverage": float(alpha.mean()),
            }
        else:
            h, c, s = solve(np.asarray(image))
            values = geometry(h)
            meta = {
                "method": "natural",
                "azimuth": round(math.degrees(s[0]), 3),
                "anisotropy": float(s[2]),
            }
    rgb = np.rint(values * 255).astype(np.uint8)
    dest = out / "maps" / key
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG", compress_level=2)
    encoded = buf.getvalue()
    dest.write_bytes(encoded)
    x, y, u, v = box
    face = rgb[y:v, x:u]
    return {
        "image": f"{name}/{key}",
        "conditioning_image": f"maps/{key}",
        "native_side": native,
        "face_box": box,
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "map_sha256": hashlib.sha256(encoded).hexdigest(),
        **meta,
        "support": float(c[y:v, x:u].mean()),
        "face_std": face.std(axis=(0, 1)).round(4).tolist(),
        "face_clipped": ((face == 0) | (face == 255)).mean((0, 1)).round(6).tolist(),
        "geometry_verified": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--portrait",
        action="store_true",
        help="Use the native portrait volume for R and mask G/B",
    )
    parser.add_argument("--pilot", action="store_true")
    a = parser.parse_args()
    rows = list(records(a.root))
    if len(rows) != 4204:
        raise ValueError(len(rows))
    if a.pilot:
        rows = rows[::200]
    (a.out / "maps").mkdir(parents=True, exist_ok=False)
    with (
        ProcessPoolExecutor(a.workers) as pool,
        (a.out / "manifest.jsonl").open("w") as f,
    ):
        for i, row in enumerate(
            pool.map(run, [(a.root, a.out, r, a.portrait) for r in rows]), 1
        ):
            print(json.dumps(row), file=f, flush=True)
            if i % 200 == 0 or i == len(rows):
                print(i, len(rows), flush=True)


if __name__ == "__main__":
    main()
