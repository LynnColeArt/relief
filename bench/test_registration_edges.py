import unittest

import numpy as np
from registration_controls import fixture
from registration_edges import competing, confidence, flow_pair, seeded_flow, warp
from registration_repair import deformation
from registration_score import Profiles


class RegistrationTests(unittest.TestCase):
    def test_profiles_separate_loss_and_doubling(self):
        a = np.zeros((128, 160), "f")
        a[:, 80:] = 0.45
        p = Profiles(a)
        self.assertGreater(len(p.main), 10)
        self.assertEqual(p.measure(a)["clean"], len(p.main))
        self.assertEqual(p.measure(a * 0)["lost"], len(p.main))
        self.assertEqual(p.measure(a + np.roll(a, 9, axis=1))["doubled"], len(p.main))
        inverted = 0.45 - a
        self.assertEqual(p.measure(inverted)["lost"], len(p.main))

    def test_blank(self):
        a = np.zeros((100, 100), "f")
        self.assertEqual(Profiles(a).measure(a)["profiles"], 0)

    def test_truth_on_visible_interior(self):
        _, b, z, f, valid, hidden = fixture(41, 10, False, False)
        self.assertFalse(hidden.any())
        error = warp(b, f) - z
        self.assertLess(np.sqrt(np.mean(error[valid] ** 2)), 0.01)

    def test_nonperiodic_seed(self):
        a, b, _, f, valid, _ = fixture(45, 20, False, False)
        first, _, best, second = competing(a, b)
        self.assertEqual(first[0], 20)
        self.assertGreater(best - second, 0.02)
        initialized = seeded_flow(a, b, first)
        self.assertLess(np.median(np.linalg.norm(initialized - f, axis=2)[valid]), 1)

    def test_ambiguous_alternatives(self):
        a, b, _, _, _, _ = fixture(45, 0, True, False)
        first, second, best, alternate = competing(a, b)
        self.assertGreaterEqual(abs(first[0] - second[0]), 32)
        self.assertLess(best - alternate, 0.001)

    def test_round_trip_bounds(self):
        a, b, _, _, _, _ = fixture(45, 4, True, False)
        f, r = flow_pair(a, b)
        q = confidence(a, b, f, r)
        self.assertTrue(np.all((q >= 0) & (q <= 1)))
        f[:, :, 0] += 2 * a.shape[1]
        self.assertFalse(confidence(a, b, f, r).any())

    def test_vertical_inverse(self):
        target = np.full(512, 216)
        f = deformation((768, 1024), target + 20, target)
        np.testing.assert_allclose(f[432, :, 1], 40)
        self.assertGreater((1 + np.diff(f[:, :, 1], axis=0)).min(), 0)
        np.testing.assert_allclose(f[[0, -1]], 0)
