"""Orthographic test targets. Positive z is near. The camera looks down -Z."""

from typing import NamedTuple

import numpy as np

SIDE = 518


class Target(NamedTuple):
    name: str
    image: np.ndarray
    truth: np.ndarray
    mask: np.ndarray
    calibration: bool = False


def srgb(linear):
    v = np.clip(linear, 0, 1)
    return np.rint(
        np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055) * 255
    ).astype(np.uint8)


def targets(sweep=False):
    y, x = np.mgrid[:SIDE, :SIDE] - (SIDE - 1) / 2
    flat = x * 0
    inner = np.maximum(abs(x), abs(y)) < SIDE * 0.45

    def make(name, intensity, truth, mask=inner, cal=False):
        return Target(
            name, np.repeat(srgb(intensity)[..., None], 3, axis=2), truth, mask, cal
        )

    # A half-plane light blocker and a spatially varying reflectance
    # produce identical radiance on a flat Lambertian receiver.
    light = 0.65
    visibility = 0.25 + 0.75 / (1 + np.exp((x - 0.35 * y) / 3))
    shadow = make("shadow", light * visibility, flat)
    paint = make("paint", visibility * light, flat)
    assert np.array_equal(shadow.image, paint.image)

    def shade(p, q, angle):
        a = np.radians(angle)
        return 0.10 + 0.72 * np.maximum(
            0, (1 - p * np.cos(a) - q * np.sin(a)) / np.sqrt(2 * (1 + p * p + q * q))
        )

    r = SIDE * 0.32
    z = np.sqrt(np.maximum(0, r * r - x * x - y * y))
    p, q = -x / np.maximum(z, 1), -y / np.maximum(z, 1)

    def sphere(name, angle, texture=1, cal=False):
        return make(
            name,
            np.where(z > 0, texture * shade(p, q, angle), 0.18),
            z,
            z > r * 0.25,
            cal,
        )

    if sweep:
        for i in range(16):
            yield sphere(f"light_{i}", 22.5 * i)
        return
    yield make("plane", flat + light, flat, cal=True)
    yield sphere("sphere", -135, cal=True)

    def wave(cycles, angle, cal=False):
        a = np.radians(angle)
        k = 2 * np.pi * cycles / SIDE
        phase = k * (x * np.cos(a) + y * np.sin(a)) + 0.4
        slope = 0.48 * np.cos(phase)
        return make(
            f"wave_{cycles}_{angle}",
            shade(slope * np.cos(a), slope * np.sin(a), 0),
            0.48 / k * np.sin(phase),
            cal=cal,
        )

    yield wave(6, 0, True)
    yield make(
        "paint_stripes", 0.45 + 0.25 * np.sin(0.11 * x + 0.04 * y), flat, cal=True
    )
    yield sphere("relit", 45)
    yield sphere("textured", -135, 0.76 + 0.23 * np.sin(0.19 * x) * np.cos(0.17 * y))
    yield shadow
    yield paint
    for cycles in (3, 12, 32):
        for angle in (0, 45, 90):
            yield wave(cycles, angle)


def heads(folder):
    import cv2

    for view in ("00", "01", "02"):
        stem = f"flame-21123-00005-v{view}"

        def read(kind, flag, stem=stem):
            a = cv2.imread(str(folder / (stem + "-" + kind + ".png")), flag)
            if a is None:
                raise FileNotFoundError(stem)
            return cv2.resize(a, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)

        image = read("source", 1)
        depth = read("depth", 0)
        yield Target("head_" + view, image, depth.astype(float), depth > 0)
