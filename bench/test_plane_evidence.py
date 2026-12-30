import unittest

import numpy as np
from plane_evidence import predict
from plane_lab import second
from s0 import score
from s0_fixtures import basket


class PlaneEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.real = basket()
        self.flat = basket(painted=True)
        self.left = self.real.rgb
        self.base = self.real.distance

    def test_twins_require_baseline(self):
        np.testing.assert_array_equal(self.left, self.flat.rgb)
        shifted = second(self.left, 4 + 12 * (1 - self.flat.distance))
        for other, baseline in ((None, True), (shifted, False), (self.left, True)):
            z, info = predict(self.base, self.left, other, baseline=baseline)
            self.assertEqual(info["state"], "unknown")
            np.testing.assert_array_equal(z, self.base)
        z, info = predict(self.base, self.left, shifted, baseline=True)
        self.assertEqual(info["state"], "plane")
        self.assertEqual(score(self.flat, z)["false_orders"], 0)

    def test_parallax_preserves_input(self):
        other = second(self.left, 4 + 12 * (1 - self.base))
        z, info = predict(self.base, self.left, other, baseline=True)
        self.assertEqual(info["state"], "variable")
        np.testing.assert_array_equal(z, self.base)

    def test_untextured_pair_abstains(self):
        a = np.zeros_like(self.left)
        _, info = predict(self.base, a, a, baseline=True)
        self.assertEqual(info["state"], "unknown")

    def test_local_contradiction_vetoes_plane(self):
        other = second(self.left, np.full(self.base.shape, 4))
        other[100:120, 200:220] = 255
        z, info = predict(self.base, self.left, other, baseline=True)
        self.assertEqual(info["state"], "disputed")
        np.testing.assert_array_equal(z, self.base)
