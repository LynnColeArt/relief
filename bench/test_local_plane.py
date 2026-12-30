import unittest

import numpy as np
from board_lab import support
from local_plane import compare, solve
from local_plane_lab import observe
from s0_fixtures import basket


class LocalPlaneTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f = basket()
        (x, y), _ = f.probes["rim"]
        cls.rgb = f.rgb[y - 48 : y + 48, x - 48 : x + 48].copy()
        yy, xx = np.indices(cls.rgb.shape[:2])
        cls.mask = (xx - 48) ** 2 + (yy - 48) ** 2 <= 64

    def views(self, d, noise=0, layered=False):
        return [
            observe(self.rgb, self.mask, d, noise, v, 17, layered)
            for v in (False, True)
        ]

    def test_rim_needs_another_axis(self):
        views = self.views(8)
        self.assertFalse(solve(views[:1], np.arange(13)).any())
        checked, _ = compare(views, np.arange(13))
        np.testing.assert_array_equal(checked, 8 * self.mask)

    def test_visible_background(self):
        _, combined = compare(self.views(8, layered=True), np.arange(13))
        self.assertGreater((combined[self.mask] == 8).mean(), 0.9)

    def test_noisy_flat_print(self):
        for h in compare(self.views(0, 6), np.arange(13)):
            self.assertFalse(h.any())

    def test_search_requires_plane_and_positive_shift(self):
        for shifts in ([1, 2], [0], [0, 2, 1]):
            with self.assertRaises(ValueError):
                solve(self.views(4), shifts)

    def test_fold_preserves_physical_slope(self):
        y, x = np.indices((120, 144))
        plane = 20 + 0.1 * abs(x - 72) + 0.02 * y
        d = plane.copy()
        d[45:65, 45:85] += 8
        fitted, fold = support(d)
        self.assertEqual(fold, 72)
        np.testing.assert_allclose(fitted, plane, atol=0.05)
