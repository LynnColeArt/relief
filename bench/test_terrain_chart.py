import unittest

import numpy as np
from basin_data import coordinate_tiles, dual_tiles, ownership_tiles, tiles
from chart_paths import follow
from terrain_chart import along, bridge, fine, harmonic, select


class ChartTests(unittest.TestCase):
    def test_holdout(self):
        previous = {
            (x, y) for _, x, y in [*tiles(True), *dual_tiles(), *ownership_tiles()]
        }
        self.assertEqual(len({(x, y) for _, x, y in coordinate_tiles()} - previous), 12)

    def test_plane(self):
        _, x = np.indices((25, 42))
        d = x == 0
        r = x == 41
        for ratio in (0.25, 1.0, 4.0):
            u = harmonic(r, d, ratio)
            np.testing.assert_allclose(u, x / 41, atol=1e-10)
            v, ok, interior = along(u, r | d)
            self.assertTrue(ok[interior].all())
            self.assertTrue(np.all(v[-1, 2:-2] > v[0, 2:-2]))
            points = np.array([[21, 30], [95, 100]])
            np.testing.assert_array_equal(
                follow(u, d, points, ratio), points // 42 * 42
            )

    def test_holes(self):
        r = np.zeros((32, 43), bool)
        r[12:18, 15] = True
        np.testing.assert_array_equal(harmonic(r, r), 0.5)
        self.assertEqual(select(r, r)[0], 1)
        np.testing.assert_allclose(fine(np.ones(r.shape)), 0, atol=1e-12)

    def test_no_crossing(self):
        r = np.zeros((48, 48), bool)
        r[24, 3:18] = r[24, 30:44] = True
        for curve in (True, False):
            d = np.zeros_like(r)
            self.assertTrue(bridge(r, d, 24, curve)[24, 3:44].all())
            d[:, 25] = True
            np.testing.assert_array_equal(bridge(r, d, 24, curve), r)

    def test_curved_boundaries(self):
        y, x = np.indices((37, 61))
        r = x == np.rint(32 + 8 * np.cos(y / 8))
        d = (x == 0) | (x == 60)
        u = harmonic(r, d)
        np.testing.assert_array_equal(u[r], 1)
        np.testing.assert_array_equal(u[d], 0)
        self.assertTrue(np.all((u >= 0) & (u <= 1)))
        avg = (u[1:-1, :-2] + u[1:-1, 2:] + u[:-2, 1:-1] + u[2:, 1:-1]) / 4
        m = ~r[1:-1, 1:-1]
        np.testing.assert_allclose(u[1:-1, 1:-1][m], avg[m])
