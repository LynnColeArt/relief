import unittest

import numpy as np
from depth_response import check_graph
from peak_lab import arms_for, calibrate, mass, outline, workflow
from peak_score import edges, support


class PeakTest(unittest.TestCase):
    def test_steep_bright_peak(self):
        x = np.arange(100)
        y = np.minimum(98, 15 + 3 * abs(x - 50))
        a = np.repeat(
            (np.arange(128)[:, None] >= y)[:, :, None].astype(float), 3, axis=2
        )
        np.testing.assert_allclose(outline(a), y, atol=3)
        self.assertEqual(support(edges(a), y, 50)[0], 1)

    def test_curve(self):
        y = np.full(80, 40)
        z = np.broadcast_to(np.linspace(0.12, 0.82, 100)[:, None], (100, 80))
        a, k = calibrate(z, y)
        b, l = calibrate(0.25 + 0.6 * z, y)
        np.testing.assert_allclose(0.25 + 0.6 * k[1:-1], l[1:-1])
        np.testing.assert_allclose(a[40:90], b[40:90])
        with self.assertRaises(ValueError):
            calibrate(z * 0, y)
        self.assertTrue((np.diff(mass(y, 100), axis=0) >= -1e-9).all())

    def test_controls(self):
        arms = arms_for("horn", 1701)
        for group in (arms[:4], arms[4:]):
            w = workflow("horn", 1701, 344, group)
            check_graph(w, {f"horn-{arm}.png" for arm in group})
            for i, arm in enumerate(group):
                args = w[str(20 + 5 * i)]["inputs"]
                self.assertEqual(
                    args["negative"][0], "15" if arm in ("guard", "clear") else "11"
                )
