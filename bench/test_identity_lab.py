import unittest

import numpy as np
from identity_controls import calibrated, glyph, pair, rms
from identity_lab import ARMS, separate, workflow
from identity_score import landmarks
from identity_transfer import transfer


class IdentityTest(unittest.TestCase):
    def test_equivalent_observations(self):
        z = glyph(0)
        angles = np.radians([0, 120, -120])
        a, b = pair(z, angles)
        np.testing.assert_array_equal(a[0], b[0])
        weight, base, appearance = separate(a)
        self.assertLess(weight.max(), 1e-6)
        self.assertGreater(rms(base - appearance), 0.001)
        self.assertGreater(separate(b)[0].max(), 0.8)
        self.assertLess(rms(calibrated(a, angles)[0]), 1e-6)
        estimate, _ = calibrated(b, angles)
        self.assertLess(rms(estimate - z + z.mean()) / rms(z), 0.1)
        with self.assertRaises(ValueError):
            calibrated(a, np.zeros(3))

    def test_protocol(self):
        w = workflow("Cloth3", 6019, ARMS)
        samplers = [v["inputs"] for v in w.values() if v["class_type"] == "KSampler"]
        self.assertEqual(len(samplers), len(ARMS))

        def src(node, port):
            return w[node[port][0]]["inputs"]

        for arm, s in zip(ARMS, samplers, strict=True):
            self.assertEqual(s["seed"], 6019)
            if arm in ("raw", "appearance", "base", "ungated"):
                self.assertEqual(s["denoise"], 0.45)
                expected = {"raw": "source", "ungated": "appearance"}.get(arm, arm)
                self.assertEqual(
                    src(src(s, "latent_image"), "pixels")["image"],
                    f"Cloth3-{expected}.png",
                )
                control = "full" if arm == "ungated" else "gated"
            else:
                self.assertEqual(s["latent_image"], ["12", 0])
                self.assertEqual(s["denoise"], 1.0)
                control = arm
            self.assertEqual(
                src(src(s, "positive"), "image")["image"], f"Cloth3-{control}.png"
            )

    def test_transfer_respects_evidence(self):
        rng = np.random.default_rng(7)
        a, b = rng.random((2, 64, 64, 3), dtype=np.float32)
        weights = np.ones(a.shape[:2], dtype=np.float32)
        np.testing.assert_array_equal(transfer(a, b, weights), a)
        np.testing.assert_array_equal(transfer(a, a, 1 - weights), a)
        self.assertGreater(rms(transfer(a, b, 1 - weights) - a), 0.1)

    def test_landmarks(self):
        a = np.random.default_rng(22).random((512, 448), dtype=np.float32)
        for scene in ["Aloe", "Flowerpots", "Rocks2", "Cloth3"]:
            np.testing.assert_allclose(landmarks(a, a, scene), 1)
            np.testing.assert_allclose(landmarks(a, np.zeros_like(a), scene), 0)
