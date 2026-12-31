import unittest

import numpy as np
from basin_data import dual_tiles, tiles
from dual_lab import choose, flanks, interpolate
from dual_traces import arms, crests, drainage, thin, vote


class Watersheds(unittest.TestCase):
    def test_new_positions(self):
        old = {(x, y) for _, x, y in tiles(True)}
        new = {(x, y) for _, x, y in dual_tiles()}
        self.assertEqual(len(new), 24)
        self.assertFalse(old & new)

    def test_no_evidence(self):
        flat = np.zeros((64, 64))
        r, _ = crests(flat)
        d, w = drainage(flat)
        self.assertFalse((r | d).any())
        np.testing.assert_array_equal(interpolate(r, d), 0)
        options, scores = choose(flat, arms(d, w))
        np.testing.assert_array_equal(options[scores.argmax()], flat)

    def test_thinning(self):
        a = np.zeros((60, 60), bool)
        a[9:51, 20:27] = True
        b = thin(a)
        self.assertTrue(30 < b.sum() < 43)
        np.testing.assert_array_equal(thin(b), b)

    def test_fork(self):
        a = np.zeros((64, 64), bool)
        a[32:50, 32] = True
        for i in range(1, 18):
            a[32 - i, 32 - i] = a[32 - i, 32 + i] = True
        f = arms(a, np.ones_like(a, dtype=float))
        self.assertEqual(len(f), 1)
        self.assertGreater(f[0, vote(f)["angle"].argmax() + 1, 0], 32)

    def test_crossing(self):
        a = np.zeros((64, 64), bool)
        a[32, :] = a[:, 32] = True
        self.assertEqual(len(arms(a, a)), 0)

    def test_swap(self):
        x = np.indices((64, 64))[1]
        forward = interpolate(x == 15, x == 42)
        self.assertGreater(forward[32, 15], forward[32, 42])
        np.testing.assert_allclose(forward, -interpolate(x == 42, x == 15))

    def test_bow_invariant_to_plane(self):
        y, x = np.indices((100, 100))
        z = -((x - 50.0) ** 2) * (1 + 0.005 * (x - 50) * np.sin(y / 16))
        measure = flanks(z, x == 50)
        self.assertAlmostEqual(measure(z + 7 * x - 2 * y)["bow"], 1.0)
