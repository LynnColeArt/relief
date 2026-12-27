import unittest

import numpy as np
from illumination import (
    FACES,
    audit_site,
    extend,
    fuse,
    planes,
    principal_candidates,
    shadow,
    unit,
)
from light_lab import direction, post_image


class Illumination(unittest.TestCase):
    def test_plane_rank(self):
        L = direction(31, 40)
        values = 0.09 + 0.65 * FACES @ L
        np.testing.assert_allclose(planes(values), L, atol=1e-10)
        self.assertFalse(planes(values[-1:], FACES[-1:]).any())
        np.testing.assert_allclose(FACES[-1] @ L, FACES[-1] @ (L * [-1, -1, 1]))

    def test_shadow(self):
        rng = np.random.default_rng(123)
        for a in range(0, 360, 15):
            L = direction(a, 36)
            v = shadow(post_image(L, rng))
            self.assertGreater(unit(L[:2]) @ v, 0.995)
            self.assertFalse(shadow(post_image(L, rng, True)).any())
            self.assertFalse(fuse(v, -v).any())

    def test_no_crossing_at_cancellation(self):
        field = np.array([[1.0, 0.0], [0.0, 0.0], [-1.0, 0.0], [0.0, 0.0]])
        np.testing.assert_allclose(extend(field, [(0, 1), (1, 2)]), field)

    def test_query(self):
        v = np.array([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])
        self.assertEqual(audit_site(np.ones(3), v, np.ones((3, 2)), 0), 2)

    def test_unobservable_curvature(self):
        y, x = np.mgrid[-8:9, -8:9] / 8
        xy = np.column_stack([x.ravel(), y.ravel()])
        L = direction(0, 32)

        def image(H):
            grad = xy @ H
            return 0.09 + 0.62 * (L[2] + grad @ L[:2]) / np.sqrt(
                1 + (grad**2).sum(axis=1)
            )

        pos = np.diag([0.53, 0.27])
        neg = np.diag([0.53, -0.27])
        np.testing.assert_array_equal(image(pos), image(neg))
        (a, ea), (b, eb) = principal_candidates(image(pos), xy, L, 0.09)
        np.testing.assert_allclose(a, pos, atol=1e-10)
        np.testing.assert_allclose(b, neg, atol=1e-10)
        self.assertAlmostEqual(ea, eb)


if __name__ == "__main__":
    unittest.main()
