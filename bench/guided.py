"""Controlled click simulation. Only the depth readout sees the mesh at query time."""

import csv
import ctypes as ct
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from material import run
from portrait.volume import corr
from scipy.ndimage import gaussian_filter, minimum_filter


@cache
def library():
    lib = ct.CDLL("./zig-out/guided.so")
    f = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    s = ct.c_size_t
    for name, args in {
        "guide": [s, s, f, f, f, s, ct.c_float, ct.c_uint8, f, f, f],
        "anatomy": [s, s, f, f, f, s, f],
        "evidence": [s, s, f, f, f, f, f],
        "pick": [s, f, f],
    }.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = s if name == "pick" else ct.c_char_p
    return lib


def check(status):
    if status != b"ok":
        raise ValueError(status)


def diagnose(rgb, z, m):
    planes = np.empty((4, *z.shape), np.float32)
    clean = np.empty_like(rgb)
    check(library().evidence(*z.shape[::-1], rgb, z, m, planes, clean))
    return planes, clean


def edit(z, m, clicks, affine=False):
    out, v, r = np.empty((3, *z.shape), np.float32)
    check(
        library().guide(
            *z.shape[::-1],
            z,
            m,
            np.array([(*c, float(sys.argv[4])) for c in clicks], np.float32),
            len(clicks),
            float(sys.argv[3]),
            affine,
            out,
            v,
            r,
        )
    )
    return out, v, r


def anatomy(z, m):
    # Explicit centered portrait template in 512 px coordinates, cropped by 160.
    params = np.array(
        [
            [96, 83, 10, 12, 0.036],
            [96, 68, 6, 16, 0.014],
            [96, 116, 21, 8, 0.016],
            [66, 56, 15, 10, -0.019],
            [126, 56, 15, 10, -0.019],
            [60, 93, 15, 15, 0.012],
            [132, 93, 15, 15, 0.012],
        ],
        np.float32,
    )
    out = np.empty_like(z)
    check(library().anatomy(*z.shape[::-1], z, m, params, len(params), out))
    return out


def placed(key, eligible):
    # Additional side information. Simulate pointing at projected landmarks
    # with known camera angles and one fixed, approximate face layout.
    from scipy.spatial.transform import Rotation

    angles = [
        (0, 0, 0),
        (-30, 0, 0),
        (30, 0, 0),
        (-60, 0, 0),
        (60, 0, 0),
        (-90, 0, 0),
        (90, 0, 0),
        (0, -10, 0),
        (0, 10, 0),
        (-45, 10, 0),
        (45, -10, 0),
        (0, 0, 5),
    ]
    rotation = Rotation.from_euler("yxz", angles[int(key[-2:])], degrees=True)
    points = [
        [0, 13, 95],
        [-30, 40, 60],
        [30, 40, 60],
        [0, -20, 80],
        [-38, -2, 64],
        [38, -2, 64],
        [0, 55, 72],
        [0, -40, 75],
    ]
    y, x = np.nonzero(eligible)
    return [
        int(y[i] * eligible.shape[1] + x[i])
        for u, v, _ in rotation.apply(points)
        for i in [np.argmin((x - 96 - u) ** 2 + (y - 96 + v) ** 2)]
    ]


def measure(path):
    key = path.stem
    seed = int(key.split("-")[-2]) * 100 + int(key[-2:])
    rng = np.random.default_rng(seed)
    a = np.load(path)
    sl = np.s_[160:352, 160:352]
    z, m = [a[k][sl].copy() for k in ("z", "m")]
    truth = 1 - a["truth"][sl]
    mm = float(a["mm"])
    maps, _clean = diagnose(a["rgb"], a["z"], a["m"])
    _residual, obs, member, ambiguity = maps[:, 160:352, 160:352]
    y, x = np.indices(z.shape)
    roi = (((x - 96) / 54) ** 2 + ((y - 86) / 54) ** 2 <= 1) & (
        minimum_filter(m, 9) > 0.9
    )
    v0 = np.ones_like(z)
    center = np.exp(-((x - 96) ** 2 + (y - 86) ** 2) / 1000)
    policies = {
        "spread": 1 + 0.01 * center,
        "evidence": (1 - obs + 0.5 * ambiguity) * member,
        "artist": 0.2 + center,
    }
    # Landmark priorities are fixed in screen space, with no pose oracle.
    for u, v in [(66, 56), (126, 56), (96, 115), (62, 95), (130, 95)]:
        policies["artist"] += 0.8 * np.exp(-((x - u) ** 2 + (y - v) ** 2) / 200)
    results = {"base": z, "template": anatomy(z, m)}
    selected = {}
    for name in [*policies, "placed", "random0", "random1", "random2", "random3"]:
        clicks = []
        if name in policies:
            p = np.float32(roi * policies[name] / max(1, policies[name].max()))
        else:
            random = (
                placed(key, minimum_filter(m, 9) > 0.9)
                if name == "placed"
                else rng.choice(np.flatnonzero(roi), 8, replace=False)
            )
        variance = v0
        for i in range(8):
            if name in policies:
                idx = library().pick(z.size, variance, p)
                if idx == z.size:
                    raise ValueError("no candidate")
                p.flat[idx] = 0
            else:
                idx = random[i]
            y0, x0 = divmod(int(idx), z.shape[1])
            if not a["mask"][160 + y0, 160 + x0]:
                raise ValueError((key, "missed click"))
            clicks.append((x0, y0, truth[y0, x0]))
            if name in policies or i in (0, 2, 4, 7):
                out, variance, _r = edit(z, m, clicks)
            if i in (0, 2, 4, 7):
                results[f"{name}-{i + 1}"] = out
                results[f"{name}-plane-{i + 1}"] = edit(z, m, clicks, True)[0]
        selected[name] = clicks
        if name in ("artist", "evidence", "placed"):
            noisy = [
                (u, v, np.clip(d + noise * 3 / mm, 0, 1))
                for (u, v, d), noise in zip(
                    clicks, np.random.default_rng(seed + 2026).normal(size=8)
                )
            ]
            for k in (3, 5, 8):
                results[f"{name}-noisy-{k}"] = edit(z, m, noisy[:k])[0]
                results[f"{name}-plane-noisy-{k}"] = edit(z, m, noisy[:k], True)[0]
                if name == "artist":
                    results[f"combined-{k}"] = edit(results["template"], m, clicks[:k])[
                        0
                    ]
    dy, dx = np.gradient(truth * 512)
    region = (
        a["face"][sl]
        & minimum_filter(a["mask"][sl], 33)
        & minimum_filter(np.hypot(dx, dy) < 2, 9)
    )
    for clicks in selected.values():
        for u, v, _ in clicks:
            region[v, u] = False

    def hp(z):
        return (z - gaussian_filter(z, 2))[region]

    high = hp(truth)
    rows = []
    for name, out in results.items():
        err = (out[region] - truth[region]) * mm
        fine = hp(out.astype(float))
        rows.append(
            {
                "key": key,
                "method": name,
                "n": len(err),
                "rmse": np.sqrt(np.mean(err**2)),
                "shape": err.std(),
                "fine": corr(fine, high),
                "detail": mm * np.sqrt(np.mean((fine - high) ** 2)),
                "failed": int(np.mean((fine - high) ** 2) >= np.mean(high**2)),
            }
        )
    if key.endswith(("00005-v00", "00005-v01", "00519-v00")):
        np.savez(
            str(Path(sys.argv[1]).parent / (key + ".npz")),
            rgb=a["rgb"][sl],
            m=m,
            mask=a["mask"][sl],
            truth=truth,
            region=region,
            diagnostics=maps[:, 160:352, 160:352],
            clicks=selected["artist"],
            placed=selected["placed"],
            evidence=selected["evidence"],
            variance=edit(z, m, selected["evidence"][:5])[1],
            **results,
        )
    return rows


def texture(path):
    a = np.load(path)
    seed = int(path.stem.split("-")[-2])
    rng = np.random.default_rng(seed)
    rgb, z, m = [a[k] for k in ("rgb", "z", "m")]
    truth = 1 - a["truth"]
    dy, dx = np.gradient(truth * 512)
    region = (
        a["face"]
        & minimum_filter(a["mask"], 33)
        & minimum_filter(np.hypot(dx, dy) < 2, 9)
    )

    def hp(v):
        return (v - gaussian_filter(v, 2))[region]

    high = hp(truth)
    rows = []
    for name, sigma, color in [
        ("spots", 1.4, [0.18, 0.55, 0.66]),
        ("brush", (6, 1), [0.65, 0.32, 0.14]),
        ("shadow", 8, [0.55] * 3),
    ]:
        field = gaussian_filter(rng.standard_normal(z.shape), sigma)
        field = np.clip((field / field.std() - 0.6) * 1.4, 0, 1)
        dirty = np.float32(rgb * (1 - field[..., None] * color))
        raw = run(dirty, m)[0]
        _maps, clean = diagnose(dirty, raw, m)
        for method, image in [("raw", dirty), ("clean", clean)]:
            out = (raw if method == "raw" else run(image, m)[0]).astype(float)
            f = hp(out)
            rows.append(
                {
                    "key": path.stem,
                    "material": name,
                    "method": method,
                    "intensity_error": np.mean(
                        abs(
                            np.sqrt(image[region] @ np.array([0.2126, 0.7152, 0.0722]))
                            - np.sqrt(rgb[region] @ np.array([0.2126, 0.7152, 0.0722]))
                        )
                    ),
                    "rgb_error": np.mean(abs(image[region] - rgb[region])),
                    "fine": corr(f, high),
                    "detail": float(a["mm"]) * np.sqrt(np.mean((f - high) ** 2)),
                    "failed": int(np.mean((f - high) ** 2) >= np.mean(high**2)),
                }
            )
    return rows


if __name__ == "__main__":
    mode = sys.argv[1]
    paths = sorted(
        Path(sys.argv[2]).glob("*-v00.npz" if mode == "texture" else "*.npz")
    )
    with ProcessPoolExecutor(8) as pool, open(mode + ".csv", "w") as f:
        for i, rows in enumerate(
            pool.map(texture if mode == "texture" else measure, paths)
        ):
            if not i:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
            writer.writerows(rows)
