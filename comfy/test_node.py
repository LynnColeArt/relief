"""Run after zig build comfy, from the repository root."""

import importlib
import sys
import unittest
from pathlib import Path

import numpy as np
import torch


def surface(h, w):
    """Diffuse relief lit from the right at 60 degrees from the camera."""
    y, x = np.mgrid[:h, :w]
    phase = 2 * np.pi * x / 32
    z = 1.8 * np.sin(phase + 1.2 * np.cos(2 * np.pi * y / h)) + 0.35 * np.cos(2 * phase)
    p = np.diff(z, axis=1)
    q = np.diff(z, axis=0)
    p = np.column_stack((p, p[:, -1]))
    q = np.vstack((q, q[-1]))
    length = np.sqrt(1 + p*p + q*q)
    intensity = (0.5 + np.sqrt(0.75) * p) / length
    normals = np.stack((p, -q, np.ones_like(p)), axis=-1) / length[..., None]
    return z, normals, torch.tensor(intensity).float()[None, :, :, None].expand(-1, -1, -1, 3)


class TestRelief(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "zig-out"))
        module = importlib.import_module("ComfyUI-Relief")
        cls.node = module.NODE_CLASS_MAPPINGS["ReliefFromShading"]()

    def test_calibrated(self):
        z, expected, image = surface(48, 64)
        depth, normals, error, status = self.node.reconstruct(image, "linear", 0, 60, 0.001, 12, 64)
        self.assertGreater(np.corrcoef(-z.ravel(), depth[0, :, :, 0].flatten())[0, 1], 0.98)
        self.assertLess(np.abs(2 * normals[0].numpy() - 1 - expected).mean(), 0.025)
        self.assertLess(error.mean().item(), 0.005)
        self.assertIn(status, ("converged", "iteration_limit"))

    def test_batch_resize_and_flat(self):
        image = torch.full((2, 32, 48, 3), 0.5)
        image[1] = surface(32, 48)[2][0]
        depth, normals, error, status = self.node.reconstruct(image, "linear", 0, 60, 0.001, 4, 24)
        for result in (depth, normals, error):
            self.assertEqual(result.shape, (2, 16, 24, 3))
            self.assertEqual(result.dtype, torch.float32)
            self.assertTrue(torch.isfinite(result).all())
        self.assertTrue((depth[0] == 0.5).all())
        self.assertGreater(depth[1].std().item(), 0.1)
        self.assertEqual(len(status.split(", ")), 2)

    def test_nonfinite(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            self.node.reconstruct(torch.full((1, 8, 8, 3), float("nan")), "sRGB", 0, 60, 0.001, 4, 24)


if __name__ == "__main__":
    unittest.main()
