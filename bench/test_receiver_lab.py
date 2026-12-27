import unittest

import numpy as np
from cast_lab import dark, overlap, project_mask
from receiver_lab import gated, plane_vote


class ReceiverTests(unittest.TestCase):
    def test_hinge(self):
        m = np.zeros((9, 12), bool)
        m[2:7, 3] = True
        projected = project_mask(m, 1, 1)
        self.assertTrue(projected[6, 3] and projected[2, 7])
        self.assertEqual(overlap(m, projected), 1 / 9)

    def test_common_exclusion(self):
        x = np.ones((5, 20))
        x[:, 2:4] = 0.1
        visible = np.ones_like(x, bool)
        visible[:, 8:12] = False
        a = dark(x, visible)
        x[~visible] = 100
        np.testing.assert_array_equal(a, dark(x, visible))
        self.assertEqual(a.sum(), 10)

    def test_reflectance_uncertainty(self):
        _, votes = plane_vote(np.array([30, 10, 20, 21]), np.arange(1, 5), 0.35)
        np.testing.assert_array_equal(votes, [1, 0])

    def test_two_sided_support(self):
        def hypotheses(e):
            return [
                (np.diag([0.5, 0.2]), max(0, -e)),
                (np.diag([0.5, -0.2]), max(0, e)),
            ]

        for signs, expected in [
            ([1, 1, -1, -1], [2]),
            ([1, 1, -1, 1], []),
            ([1, 0, -1, -1], []),
        ]:
            cuts, fit = gated([hypotheses(0.01 * s) for s in signs])
            self.assertEqual(cuts, expected)
            self.assertEqual(len(fit), 4)


if __name__ == "__main__":
    unittest.main()
