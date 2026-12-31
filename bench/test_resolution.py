import unittest

import numpy as np
from bandwidth_lab import LOW, envelope, local_gain, pool, variants
from observable import BANDS, octaves
from resolution_lab import double
from resolution_score import flips, narrow


class ResolutionTests(unittest.TestCase):
    def setUp(self):
        self.base = np.full((96, 128), 0.5)
        self.image = np.repeat(self.base[:, :, None], 3, axis=2)
        self.noise = np.random.default_rng(17).normal(0, 0.02, self.base.shape)
        self.parts = octaves(self.noise)
        self.maps = dict(variants(self.image, self.base, self.base + self.noise))

    def test_double_phase_and_contrast(self):
        def signal(scale):
            y, x = np.indices((81 * scale, 96 * scale))
            return 0.3 + np.cos(np.pi * 51 * (x + 0.5) / (96 * scale)) * np.cos(
                np.pi * 19 * (y + 0.5) / (81 * scale)
            )

        np.testing.assert_allclose(double(signal(1)), signal(2), atol=1e-12)
        parts = octaves(double(self.noise), [2 * k for k in BANDS])
        for k in BANDS:
            np.testing.assert_allclose(double(self.parts[k]), parts[2 * k], atol=1e-12)

    def test_leave_one_out(self):
        self.assertEqual(tuple(self.maps), LOW)
        for k in BANDS:
            np.testing.assert_allclose(
                self.maps[f"drop{k}"] + self.parts[k], self.base + self.noise
            )
        np.testing.assert_allclose(
            self.maps["coarse"] + self.parts[2] + self.parts[4], self.base + self.noise
        )

    def test_pool_respects_noncontiguous_owners(self):
        gain = np.array([[0.1, 0.3], [0.9, 0.5]])
        labels = np.array([[4, 0], [4, 0]])
        np.testing.assert_allclose(pool(gain, labels), [[0.5, 0.4], [0.5, 0.4]])

    def test_local_is_bounded(self):
        g = local_gain(self.image, self.parts)
        self.assertTrue(np.all((g >= 0.05 - 1e-12) & (g <= 1)))
        np.testing.assert_allclose(
            self.maps["local"] - self.maps["coarse"],
            g * (self.parts[2] + self.parts[4]),
            atol=1e-12,
        )

    def test_carrier_band_and_budget(self):
        for arm in ["envelope", "shifted"]:
            v = self.maps[arm] - self.maps["coarse"]
            b = octaves(v)
            np.testing.assert_allclose(v, b[16] + b[32], atol=1e-12)
            self.assertAlmostEqual(self.maps[arm].std(), self.noise.std())
        np.testing.assert_allclose(envelope(self.base), 0, atol=1e-12)

    def test_bins_keep_sign(self):
        for k, r in narrow(self.noise, -self.noise):
            self.assertAlmostEqual(r, -1, msg=str(k))

    def test_order_ignores_ties_in_base(self):
        _y, x = np.indices(self.base.shape)
        z = x / 128
        self.assertEqual(flips(z, z), 0)
        self.assertEqual(flips(z, -z), 1)
        self.assertEqual(flips(self.base, self.noise), 0)
