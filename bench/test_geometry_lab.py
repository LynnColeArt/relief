import unittest
from unittest.mock import patch

import numpy as np
from geometry_diffusion import ARMS, build
from geometry_fit import joint
from junction_audit import audit, track
from surface_proposals import perspective, rounds


class GeometryTest(unittest.TestCase):
    def test_contours(self):
        labels = np.zeros((60, 60), np.uint32)
        labels[30:, :30] = 1
        labels[30:, 30:] = 2
        low = audit(labels, 3)
        self.assertEqual(low, {(30, 30): "pass"})
        high = audit(labels.repeat(2, 0).repeat(2, 1), 6)
        self.assertEqual(list(track(low, high)), [(30, 30, 60, 60, "pass")])
        labels[:30, :30] = 3
        self.assertFalse(audit(labels, 3))

    def test_segment_layouts(self):
        gray = np.zeros((128, 128), np.uint8)
        lines = np.array(
            [[x, y, 64, 64] for x in (4, 124) for y in (4, 32, 96, 124)],
            dtype=np.float32,
        )
        with patch("surface_proposals.cv.createLineSegmentDetector") as detector:
            for segments in (lines[:, None, :], lines):
                with self.subTest(shape=segments.shape):
                    detector.return_value.detect.return_value = (segments,)
                    np.testing.assert_allclose(perspective(gray), [64, 64])

    def test_ambiguous(self):
        gray = np.zeros((128, 128), np.uint8)
        self.assertIsNone(perspective(gray))
        self.assertEqual(rounds(gray), [])

    def test_screened_fit(self):
        z = np.random.default_rng(1).uniform(0.1, 0.9, (96, 128))
        np.testing.assert_allclose(joint(z, z, 1), z, atol=1e-6)
        self.assertAlmostEqual(joint(z, z).mean(), z.mean(), places=5)

    def test_controls(self):
        graph = build("library", 1701, 512, 387)
        for i, arm in enumerate(ARMS, 1):
            self.assertEqual(graph[str(i)]["inputs"]["image"], f"library-{arm}.png")
        self.assertEqual(graph["12"]["inputs"]["height"], 384)
        for item in graph.values():
            if item["class_type"] == "KSampler":
                self.assertEqual(item["inputs"]["seed"], 1701)
