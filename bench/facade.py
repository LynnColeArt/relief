"""Perspective tests on an upright rectangular plane, without image-height cues."""

import ctypes as ct
import unittest
from pathlib import Path

import numpy as np


def kernel(path=Path("zig-out/ComfyUI-Relief/librelief_comfy.so")):
    lib = ct.CDLL(str(path.resolve()))
    buf = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    lib.relief_facade.argtypes = [ct.c_size_t, ct.c_size_t, buf, buf]
    lib.relief_facade.restype = ct.c_char_p
    return lib


def estimate(lib, rgb):
    h, w, c = rgb.shape
    if c != 3:
        raise ValueError("RGB required")
    stats = np.empty(4, np.float32)
    status = lib.relief_facade(
        w, h, np.ascontiguousarray(rgb, dtype=np.float32), stats
    ).decode()
    if status not in {"estimated", "ambiguous", "parallel", "insufficient"}:
        raise ValueError(status)
    return status, *map(float, stats)


def render(k, seed):
    rng = np.random.default_rng(seed)
    h, w = 192, 256
    y, x = np.mgrid[:h, :w]
    x = (x - (w - 1) / 2) / w
    y = (y - (h - 1) / 2) / w
    inv = 1 + k * x
    u = x / inv
    v = (y - rng.uniform(-0.12, 0.12) * x) / inv
    wall = 0.7 - 0.35 * ((v * 12 + 0.2) % 1 < 0.17) - 0.18 * ((u * 8) % 1 < 0.08)
    noise = rng.normal(0, 0.025, wall.shape)
    return np.repeat(np.clip(wall + noise, 0, 1)[..., None], 3, axis=2)


class TestFacade(unittest.TestCase):
    def test_signed_gradient(self):
        lib = kernel()
        errors = []
        for k in [-1.2, -0.8, -0.4, -0.2, 0, 0.2, 0.4, 0.8, 1.2]:
            for seed in range(10):
                with self.subTest(k=k, seed=seed):
                    status, gradient, *_ = estimate(lib, render(k, seed))
                    if k == 0:
                        self.assertNotEqual(status, "estimated")
                    else:
                        self.assertEqual(status, "estimated")
                        self.assertGreater(k * gradient, 0)
                        errors.append(abs(gradient - k))
        self.assertLess(np.median(errors), 0.02)
        print(f"Median absolute gradient error {np.median(errors):.5f}")


if __name__ == "__main__":
    unittest.main()
