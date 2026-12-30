import unittest

import numpy as np
from ridge_controls import cases, channels, render
from ridge_flow import flow
from ridge_lab import deform, solve
from ridge_pair import has_detail, observations, recover
from ridge_photos import boundary
from volume_lab import axis


class RidgeTests(unittest.TestCase):
    def test_gravity(self):
        r, x = np.indices((80, 100))
        a = flow((0.5 * x + 0.2 * r) / 80, np.array([50.0]), 0)
        np.testing.assert_allclose(a[:, 0], 50 - 0.08 * np.arange(80))

    def test_abstain(self):
        y = np.full(120, 30)
        a = np.full((100, 120), 0.5)
        r = solve(a, y)
        self.assertEqual(r.status, "weak_signal")
        np.testing.assert_array_equal(r.depth, axis(y, 100))
        self.assertEqual(solve(a, y * 0).status, "no_skyline")
        self.assertIsNone(boundary(np.repeat(a[..., None], 3, axis=2), y))

    def test_foreground(self):
        z = np.full((100, 120), 0.5)
        a = deform(z, 0.4, np.full(120, 65))
        np.testing.assert_array_equal(a[65:], z[65:])
        self.assertLess(a[10, 0], a[10, -1])

    def test_reversed_lighting(self):
        _, y, s, t = next(cases(8361))
        for light in ("side", "reverse"):
            fit = solve(render(t, y, light), y)
            self.assertGreater(fit.scores["line"] * s, 0)
            self.assertGreater(np.count_nonzero(fit.lines), 80)

    def test_repeated_exposure(self):
        _, y, _, t = next(cases(33067))
        a = render(t, y, "side")
        z, detail, status = recover(a, a, y)
        self.assertEqual(status, "no_baseline")
        np.testing.assert_array_equal(z, detail)

    def test_pair(self):
        _, y, _, t = next(cases(33067))
        a, b = observations(t, y, "paint")
        self.assertFalse(has_detail(a, b, y))
        a, b = observations(channels(t), y, "gully")
        self.assertTrue(has_detail(a, b, y))
