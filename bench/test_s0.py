"""Geometry and scoring controls independent of the native solver."""

import unittest

import numpy as np
from s0 import cuts, gray, score
from s0_fixtures import basket, cases, corridor


class Controls(unittest.TestCase):
    def test_truth(self):
        for name, f in cases():
            with self.subTest(name=name):
                np.testing.assert_allclose(np.linalg.norm(f.normal, axis=2), 1)
                if name == "print":
                    continue
                self.assertEqual(score(f, f.distance)["correct"], 8)
                self.assertEqual(score(f, 1 - f.distance)["reversed"], 8)
                self.assertEqual(score(f, f.distance * 0)["unresolved"], 8)
                self.assertEqual(score(f, f.distance)["cut_precision"], 1)
                self.assertEqual(score(f, f.distance)["cut_recall"], 1)

    def test_print(self):
        a, b = basket(), basket(painted=True)
        np.testing.assert_array_equal(a.rgb, b.rgb)
        self.assertEqual(score(b, a.distance)["false_orders"], 8)
        self.assertEqual(a.ids[213, 111], 1)
        self.assertEqual(a.ids[95, 256], 0)

    def test_post(self):
        a, b = corridor(), corridor(362)
        np.testing.assert_array_equal(a.z != b.z, (a.ids == 5) | (b.ids == 5))
        self.assertEqual(a.z[192, 256], 12)
        self.assertEqual(a.z[192, 150], 3.6)
        self.assertEqual(score(a, b.distance)["cut_recall"], 0)
        self.assertFalse(any(edge.any() for edge in cuts(a.distance * 0)))

    def test_row_and_polarity(self):
        f = corridor()
        ramp = np.broadcast_to(np.linspace(1, 0, 384)[:, None], f.z.shape)
        self.assertEqual(score(f, ramp)["reversed"], 2)
        self.assertEqual(gray(f.distance).getpixel((256, 192)), 0)


if __name__ == "__main__":
    unittest.main()
