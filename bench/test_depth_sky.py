import unittest

import numpy as np
from depth_regions import weights
from depth_response import check_graph
from depth_sky import controls, graph, remap, ridge


class DepthSkyTest(unittest.TestCase):
    def test_curve(self):
        z = remap(np.arange(256) / 255)
        self.assertEqual((z[0], z[-1]), (0, 1))
        self.assertTrue(np.all(np.diff(z) > 0))

    def test_shift(self):
        z = np.full((160, 64), 0.2)
        z[100:] += 0.24
        maps = controls(z)
        for key, y in (("original", 100), ("range", 100), ("up", 52)):
            np.testing.assert_allclose(ridge(maps[key]), y, atol=1)
        self.assertAlmostEqual(maps["erase"][-1, 0], 0.2)
        np.testing.assert_allclose(weights(z).sum(axis=2), 1)

    def test_generator_inputs(self):
        w = graph(1701, ("range",))
        allowed = {"field-range.png"}
        check_graph(w, allowed)
        with self.assertRaises(ValueError):
            check_graph(w, set())
        sampler = next(n for n in w.values() if n["class_type"] == "KSampler")
        sampler["inputs"]["denoise"] = 0.54
        with self.assertRaises(ValueError):
            check_graph(w, allowed)
