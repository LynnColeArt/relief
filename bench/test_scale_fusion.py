import unittest

import numpy as np
from light_facing import project_volume
from observability import inferred_azimuth
from physical_tracks import tracks
from scale_fusion import center, frequencies, fuse, transform, variants


class Fusion(unittest.TestCase):
    def test_spatial_gate_cannot_leak_into_protected_detail(self):
        rng = np.random.default_rng(913)
        n, g, w = rng.normal(size=(3, 144, 192))
        result = fuse(n, g, w > 0)
        hi = frequencies(n.shape) >= 1 / 24
        np.testing.assert_allclose(transform(result)[hi], transform(n)[hi], atol=1e-11)
        np.testing.assert_allclose(fuse(n, g, 0), center(n), atol=1e-11)

    def test_broad_band_and_zero(self):
        rng = np.random.default_rng(311)
        n, g = rng.normal(size=(2, 144, 192))
        f = frequencies(n.shape)
        keep = (f > 0) & (f <= 1 / 48)
        np.testing.assert_allclose(
            transform(fuse(n, g))[keep], transform(g)[keep], atol=1e-10
        )
        for _, a in variants(n * 0, g * 0, 1):
            self.assertTrue((a == 0).all())

    def test_silhouette(self):
        m = np.zeros((40, 50), bool)
        m[12:26, 1:20] = True
        np.testing.assert_array_equal(project_volume(m, 0), m)
        self.assertTrue(project_volume(m, 2)[m].all())
        self.assertFalse(project_volume(m, 2)[:, -1].any())

    def test_tracks(self):
        rng = np.random.default_rng(12)
        a = rng.uniform(0, 1, (1, 72, 160)).astype("f")
        b = np.roll(a, -13, axis=2)
        pairs = tracks(a, b)
        self.assertGreater(len(pairs), 25)
        self.assertEqual(np.median(pairs[:, 2]), 13)

    def test_light(self):
        y, x = np.indices((144, 192))
        z = 0.002 * (x - 93) ** 2 + 0.003 * (y - 71) ** 2
        v, u = np.gradient(z)
        im = (0.65 + 0.2 * u - 0.3 * v) / np.sqrt(1 + u * u + v * v)
        a = inferred_azimuth(z, im, np.ones_like(z))
        self.assertAlmostEqual(a, np.arctan2(0.3, -0.2), places=2)
