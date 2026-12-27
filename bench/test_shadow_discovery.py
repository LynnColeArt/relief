import unittest

import numpy as np
from multi_shadow import bend, fixture
from shadow_discovery import (
    CENTERS,
    HEIGHT,
    WIDTH,
    discover,
    render,
    surface,
    trace,
    warp_search,
)
from shadow_evidence import alternatives


class Discovery(unittest.TestCase):
    def test_shape_scale_ambiguity(self):
        def capture(q, s):
            return render(
                surface(70, 0.1, s), q, CENTERS, np.random.default_rng(9), "strong"
            )

        a = capture(1, 0.2)
        np.testing.assert_array_equal(a, capture(0.5, 0.4))
        seam, tilt, scale = discover(a)
        self.assertLess(abs(seam - 70), 2)
        self.assertLess(abs(tilt - 0.1), 0.025)
        self.assertLess(abs(scale - 0.2), 0.02)
        a[:, 216:] = 0
        self.assertEqual(discover(a), (seam, tilt, scale))

    def test_no_evidence(self):
        self.assertIsNone(discover(np.full((HEIGHT, WIDTH), 200)))
        strip = np.full((HEIGHT, 72), 200)
        strip[40:, 10:15] = 0
        self.assertIsNone(trace(strip))

    def test_row_lookup(self):
        obj, base = fixture(4)
        visible = ~obj.any(0)
        truth = bend(base, 66, 1.9) & visible
        (s, k), gain, p = warp_search(base[None], visible, truth.any(0))
        self.assertGreater(gain, 0.035)
        np.testing.assert_array_equal(p, truth)
        self.assertEqual((s, k), (66, 1.9))

    def test_ownership_votes(self):
        obj, base = fixture(0)
        obs = base.any(0) & ~obj.any(0)
        _, pred, _, votes = alternatives(obj, obs)
        np.testing.assert_allclose(votes.sum(0), 1)
        np.testing.assert_array_equal(pred.any(0), obs)
