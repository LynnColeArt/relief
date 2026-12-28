import unittest

import numpy as np
from boundary_lab import signed
from persistent_edges import restore, support


class BoundaryTest(unittest.TestCase):
    def setUp(self):
        self.base = np.full((64, 64), 0.5)
        self.surface = self.base.copy()
        self.surface[:, 32:] += 0.25
        self.levels = {
            s: ((self.surface[::step, ::step] > 0.5).astype("uint32"),)
            for s, step in [(256, 2), (384, 1), (512, 1)]
        }

    def test_evidence_and_orientation(self):
        y, x = support(self.levels)
        self.assertEqual(x[:, 31].min(), 3)
        self.assertFalse(y.any())
        self.assertFalse(x[:, :28].any())
        self.levels[512][0][:] = 0
        self.levels[384][0][:] = 0
        np.testing.assert_array_equal(
            restore(self.base, self.surface, support(self.levels)), self.base
        )

    def test_jump(self):
        votes = support(self.levels)
        z = restore(self.base, self.surface, votes)
        self.assertGreater(np.diff(z, axis=1)[:, 31].min(), 0.15)
        self.assertAlmostEqual(z.mean(), self.base.mean())
        np.testing.assert_allclose(z[:, 0], 0.5, atol=1e-4)
        self.assertEqual(signed(self.surface, z)["signed_recall"], 1)
        self.assertEqual(signed(self.surface, 1 - z)["signed_recall"], 0)
        transposed = restore(
            self.base.T, self.surface.T, [v.T for v in reversed(votes)]
        )
        np.testing.assert_allclose(transposed, z.T)

    def test_unconfirmed_texture(self):
        stripe = self.base.copy()
        stripe[:, ::2] += 0.18
        z = restore(stripe, self.base, support(self.levels), limit=0.035)
        self.assertLess(abs(np.diff(z, axis=1)).max(), 0.08)
        self.assertAlmostEqual(z.mean(), stripe.mean())
