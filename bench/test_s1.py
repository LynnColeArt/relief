"""Regression checks for S1 inputs, geometry and negative controls."""

import unittest

import numpy as np
from s0 import score
from s0_fixtures import basket, corridor
from s1 import convergence, fruit_caps, room_ratio, sample_owners, shape_error, shift


class Controls(unittest.TestCase):
    def test_contacts(self):
        for post in (150, 362):
            f = corridor(post)
            vp = convergence(f.ids)
            np.testing.assert_allclose(vp, f.camera["center"], atol=0.1)
            ratio = room_ratio(f.ids, vp)
            self.assertLess(abs(ratio - f.z / 12).mean(), 0.003)
            self.assertGreater(
                abs(room_ratio(f.ids, vp + [8, 8]) - f.z / 12).mean(), 0.02
            )
            self.assertAlmostEqual(ratio[f.ids == 5].mean(), 0.3, places=2)

    def test_missing_contacts(self):
        with self.assertRaises(ValueError):
            convergence(np.zeros((40, 40), np.uint8))

    def test_anchors_and_shape(self):
        f = basket()
        clicks = sample_owners(f.ids, f.distance, f.probes)
        self.assertEqual(len(clicks), 7)
        for i, (x, y, _) in enumerate(clicks):
            self.assertEqual(f.ids[y, x], i)
            for pair in f.probes.values():
                for px, py in pair:
                    self.assertGreater(max(abs(x - px), abs(y - py)), 6)
        delta = fruit_caps(f.ids, f.camera["span"], {})
        convex = shift(f.ids, delta, clicks)
        concave = shift(f.ids, -delta, clicks)
        for x, y, d in clicks:
            self.assertAlmostEqual(convex[y, x], d)
            self.assertAlmostEqual(concave[y, x], d)
        self.assertLess(shape_error(f.ids, convex, f.distance), 0.001)
        self.assertGreater(shape_error(f.ids, concave, f.distance), 0.08)
        self.assertEqual(score(f, convex)["correct"], 8)


if __name__ == "__main__":
    unittest.main()
