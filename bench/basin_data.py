"""USGS overhead photography and separately stored Mapzen elevation references."""

import argparse
from pathlib import Path
from subprocess import run

import cv2 as cv

SITES = {
    "panamint": (1433, 3210),
    "zion": (1525, 3180),
    "sanjuan": (1646, 3161),
    "henry": (1574, 3158),
    "badlands": (1767, 2986),
    "bighorn": (1656, 2970),
}


def tiles(extra=False):
    for name, (x, y) in SITES.items():
        for suffix, ox, oy in [("", 0, 0), ("a", 4, -3), ("b", -3, 4)]:
            yield name + suffix, x + ox, y + oy
        if extra:
            yield name + "c", x + 6, y + 3
            yield name + "d", x - 5, y - 6


def reference(folder, key):
    a = cv.imread(str(folder / f"{key}.png")).astype(float)
    return a[:, :, 2] * 256 + a[:, :, 1] + a[:, :, 0] / 256 - 32768


def dual_tiles():
    for name, (x, y) in SITES.items():
        for suffix, dx, dy in [("e", 1, 8), ("f", -8, 1), ("g", 8, -1), ("h", -1, -8)]:
            yield name + suffix, x + dx, y + dy


def ownership_tiles():
    for name, (x, y) in SITES.items():
        yield name + "i", x + 7, y + 7
        yield name + "j", x - 7, y - 7


def coordinate_tiles():
    for name, (x, y) in SITES.items():
        yield name + "k", x + 9, y - 5
        yield name + "l", x - 9, y + 5


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--dual", action="store_true")
    group.add_argument("--ownership", action="store_true")
    group.add_argument("--coordinates", action="store_true")
    args = p.parse_args()
    folder = args.folder
    folder.mkdir(parents=True, exist_ok=True)
    jobs = dual_tiles() if args.dual else tiles(extra=True)
    if args.ownership:
        jobs = ownership_tiles()
    if args.coordinates:
        jobs = coordinate_tiles()
    for name, x, y in jobs:
        for ext, url in [
            (
                "jpg",
                f"https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/13/{y}/{x}",
            ),
            (
                "png",
                f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/13/{x}/{y}.png",
            ),
        ]:
            target = folder / f"{name}.{ext}"
            if not target.exists():
                tmp = target.with_suffix(".part")
                run(
                    [
                        "curl",
                        "--retry",
                        "2",
                        "--max-time",
                        "30",
                        "-fsSL",
                        url,
                        "-o",
                        str(tmp),
                    ],
                    check=True,
                )
                if cv.imread(str(tmp)).shape != (256, 256, 3):
                    raise ValueError(name)
                tmp.replace(target)
