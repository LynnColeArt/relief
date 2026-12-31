import unittest

import numpy as np
from observable import normalize, octaves
from observable_fusion import fuse
from observable_material import pigment_weight, render
from observable_random import random_pattern
from observable_repeat import jitter, repeat
from observable_score import projection


class ObservableTests(unittest.TestCase):
    def test_octave_centers_and_constant(self):
        _y, x = np.indices((64, 128))
        for k in (2, 4, 8, 16, 32):
            wave = np.cos(np.pi * (x + 0.5) * (1.5 / k))
            parts = octaves(wave + 3)
            np.testing.assert_allclose(parts[k], wave, atol=1e-12)
            for other in parts:
                if other != k:
                    np.testing.assert_allclose(parts[other], 0, atol=1e-12)
        np.testing.assert_array_equal(normalize(np.zeros_like(x)), 0)

    def test_projection_and_shift(self):
        x = random_pattern((72, 96), 396)
        y = 3 * np.gradient(x)[0] - x
        p = projection(x, y)
        self.assertAlmostEqual(p["aligned"], 1)
        self.assertLess(p["p95"], 0.05)
        self.assertAlmostEqual(jitter(x, np.roll(x, 2, axis=0))[0], 1)
        self.assertLess(projection(x, np.roll(x, 37, axis=1))["aligned"], 0.05)
        self.assertEqual(projection(x, np.zeros_like(x))["aligned"], 0)

    def test_prediction_requires_consistency(self):
        x = random_pattern((63, 91), 15)
        self.assertAlmostEqual(repeat(x, x, x), 1)
        self.assertAlmostEqual(repeat(x, x, -x), -3)

    def test_equal_power(self):
        a = random_pattern((96, 128), 7)
        for k, v in octaves(a).items():
            self.assertAlmostEqual(v.std(), 0.01, msg=str(k))

    def test_equal_appearance(self):
        _, a = render(8, 0.5, 0)
        _, b = render(8, 0.5, np.pi)
        np.testing.assert_array_equal(a["relief"], a["print"])
        np.testing.assert_array_equal(a["colored_relief"], a["colored_print"])
        np.testing.assert_array_equal(a["print"], b["print"])
        self.assertGreater((b["relief"] - a["relief"]).std(), 0.02)
        np.testing.assert_allclose(pigment_weight(a["print"]), 1)

    def test_fusion_budget(self):
        base = np.full((96, 128), 0.5)
        result = fuse(
            np.repeat(base[:, :, None], 3, axis=2), base, random_pattern(base.shape, 2)
        )
        for v in result.values():
            self.assertAlmostEqual((v - base).std(), 0.025)
            self.assertAlmostEqual(v.mean(), 0.5)
