import unittest

import numpy as np
from basin_data import dual_tiles, ownership_tiles, tiles
from basin_graph import network
from flank_control import profiles
from flank_lab import proximity, route, screened, section
from flank_reach import common, reaches
from flank_score import first_channel
from flank_spans import spans


class FlankLab(unittest.TestCase):
    def test_positions(self):
        previous = {(x, y) for _, x, y in [*tiles(True), *dual_tiles()]}
        self.assertEqual(len({(x, y) for _, x, y in ownership_tiles()} - previous), 12)

    def test_unseen(self):
        mask = np.zeros((8, 9), bool)
        d, owner = route(mask, mask, mask)
        self.assertTrue(np.isinf(d).all())
        np.testing.assert_array_equal(owner, -1)
        np.testing.assert_array_equal(section(d, d), 0)

    def test_route_distance_excludes_penalties(self):
        z = np.arange(12, dtype=float)[None, :]
        d, o = route(z == 11, z == 5, z, True)
        np.testing.assert_array_equal(d, 11 - z)
        np.testing.assert_array_equal(o, 11)

    def test_strict_connected_crest(self):
        z, r, d, left = profiles(36)
        _, owner = route(d, r, np.zeros_like(z), True)
        np.testing.assert_array_equal((owner % 129 == 0)[~r], left[~r])
        self.assertFalse(np.array_equal(proximity(d)[1], owner))

    def test_spans(self):
        z, r, d, left = profiles(36)
        owner, u = spans(r, d)
        self.assertTrue((owner[~r] >= 0).all())
        np.testing.assert_array_equal((owner % 129 == 0)[~r], left[~r])
        self.assertLess(np.mean((screened(u) - z) ** 2) ** 0.5, 0.01)

    def test_smoothing_preserves_volume(self):
        z = np.random.default_rng(1).normal(size=(72, 81))
        v = screened(z)
        self.assertAlmostEqual(v.mean(), z.mean())
        self.assertLess(v.std(), z.std())

    def test_confluence(self):
        z = np.array([[2, 1, 2], [1, 0, 1], [2, 1, 2]], float)
        n = network(z, 2)
        np.testing.assert_array_equal(first_channel(n), 4)
        self.assertTrue(common(reaches(n, 1), 2, 8))
        self.assertFalse(common(reaches(n, 0), 2, 8))
