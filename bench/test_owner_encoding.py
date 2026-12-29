import unittest

import numpy as np
from ownership_votes import LUMA, encode, pair_votes, signed_gate
from seam_lab import KINDS, captures, classify


class TestOwnerEncoding(unittest.TestCase):
    def test_same_seam(self):
        for kind in KINDS:
            sample = captures(kind, 5)
            np.testing.assert_array_equal(sample[0], captures("material", 5)[0])
            self.assertEqual(classify(*sample), kind)
        for kind in ("occlusion", "shadow"):
            np.testing.assert_array_equal(
                captures(kind, 5, travel=0), captures("material", 5)
            )

    def test_owner_pair(self):
        labels = np.zeros((64, 64), np.uint32)
        labels[:, 32:] = 1
        levels = {512: (labels,), 384: (1 - labels,), 256: (labels * 0,)}
        for local in (True, False):
            y, x = pair_votes(levels, local)
            self.assertTrue((x[:, 31] == 2).all())
            self.assertFalse(y.any())
            valid = signed_gate([y, x], labels.astype(float), labels.astype(float))
            self.assertTrue((valid[1][:, 31] == 2).all())
            denied = signed_gate([y, x], labels.astype(float), -labels.astype(float))
            self.assertFalse(denied[1][:, 31].any())

    def test_luma(self):
        rng = np.random.default_rng(1)
        depth = np.linspace(0, 1, 1024).reshape(32, 32)
        for rgb in encode(depth, rng.random((32, 32, 3))).values():
            np.testing.assert_allclose(rgb @ LUMA, depth, atol=1e-12)
            self.assertLessEqual(
                abs(np.rint(rgb * 255) @ LUMA - depth * 255).max(), 0.5
            )
