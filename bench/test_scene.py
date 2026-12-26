"""Native smoke and rotational tests. Run after zig build comfy."""

import unittest
from pathlib import Path

import numpy as np
from scene import library, solve


class Junctions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = library(Path("zig-out/ComfyUI-Relief/librelief_comfy.so"))

    def test_oblique_ownership(self):
        # A foreground half plane cuts off the seam between two rear surfaces.
        y, x = np.mgrid[:96, :96] - 47.5
        for angle in range(0, 360, 5):
            a = np.deg2rad(angle)
            front = x * np.cos(a) + y * np.sin(a) > 0
            left = y * np.cos(a) - x * np.sin(a) > 0
            field = np.where(front, 0.5, np.where(left, 0.05, 0.95))
            rgb = np.repeat(field[..., None], 3, axis=2).astype(np.float32)
            depth, prior, _, stats = solve(self.lib, rgb, 0)
            self.assertTrue(np.all(prior == 0.5))
            self.assertEqual(stats[0], 3)
            self.assertGreater(stats[1], 0, angle)
            self.assertLess(depth[front].mean(), depth[~front].mean(), angle)

    def test_disconnected_colors(self):
        rgb = np.zeros((48, 48, 3), np.float32)
        rgb[:, 20:28] = 1
        z, _, ids, stats = solve(self.lib, rgb, 0)
        self.assertEqual(tuple(stats), (3, 0, 0))
        self.assertNotEqual(ids[0, 0], ids[0, -1])
        self.assertTrue(np.all(z == 0.5))


if __name__ == "__main__":
    unittest.main()
