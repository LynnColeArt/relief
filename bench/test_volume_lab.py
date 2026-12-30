import unittest

import numpy as np
from depth_response import check_graph
from volume_echo import swap
from volume_lab import arms_for, axis, graph, volume
from volume_lake import layers
from volume_score import upper_line
from volume_shape import extrema, models, synthetic


class MountainTests(unittest.TestCase):
    def test_contour_and_order(self):
        _, y, _, t = next(synthetic())
        peaks, saddles = extrema(y)
        self.assertGreater(len(peaks), 1)
        self.assertEqual(len(peaks) - 1, len(saddles))
        for key, z in models(y, len(t)).items():
            self.assertTrue(np.isfinite(z).all())
            self.assertTrue(0 <= z.min() <= z.max() <= 1)
            if key in ("flow", "axis"):
                self.assertTrue(np.all(np.diff(z, axis=0) >= -1e-8))
                # Check sharp rise separately from slowly varying interior.
                np.testing.assert_allclose(np.gradient(z, axis=0).argmax(0), y, atol=4)

    def test_symmetric(self):
        y = np.arange(128)
        y = 18 + np.minimum(y, y[::-1])
        for fun in (axis, volume):
            z = fun(y, 140)
            np.testing.assert_allclose(z, z[:, ::-1], atol=1e-7)

    def test_chroma(self):
        m = np.full((96, 180, 3), 0.5)
        c = m * 0.2
        land, sky = swap(m, c, np.full(180, 50))
        np.testing.assert_allclose(land + sky, m + c)
        np.testing.assert_allclose(land[0], m[0])
        np.testing.assert_allclose(sky[-1], m[-1])

    def test_water(self):
        a = np.zeros((160, 160, 3))
        y = np.full(160, 24)
        with self.assertRaises(ValueError):
            layers(a, y)
        a[60:100, :, 1] = 0.5
        top, shore = layers(a, y)
        self.assertLess(abs(shore - 100), 8)
        self.assertLess(np.max(abs(top - 60)), 8)

    def test_upper_contour(self):
        y = np.full(180, 96)
        a = np.zeros((144, 180), np.uint8)
        a[96:] = 240
        self.assertEqual(upper_line(a, y), 0)
        a[20:60] = 150
        self.assertGreater(upper_line(a, y), 100)

    def test_inputs(self):
        arms = arms_for("lake", 1701)
        w = graph("lake", 384, 1701, arms)
        check_graph(w, {f"lake-{key}.png" for key in arms})
        self.assertEqual(
            sum(v["class_type"] == "KSampler" for v in w.values()), len(arms)
        )
