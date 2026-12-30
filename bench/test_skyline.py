import unittest
from itertools import product

import numpy as np
from channel_checks import fixture
from skyline import normalize, path, register
from skyline_source import paired


class SkylineTest(unittest.TestCase):
    def test_against_exhaustive_paths(self):
        scores = np.random.default_rng(415).random((4, 6))

        def value(rows):
            return (
                scores[list(rows), np.arange(6)].sum() - 0.15 * abs(np.diff(rows)).sum()
            )

        best = max(
            value(r) for r in product(range(4), repeat=6) if max(abs(np.diff(r))) <= 1
        )
        found = path(scores)
        self.assertLessEqual(abs(np.diff(found)).max(), 1)
        self.assertAlmostEqual(value(found), best)

    def test_normalization(self):
        y, _, _ = fixture(77)
        np.testing.assert_allclose(normalize(0.55 * y), normalize(y), atol=1e-6)
        self.assertIsNone(register(np.zeros_like(y)))
        self.assertIsNone(register(np.ones_like(y)))

    def test_trace(self):
        y, truth, _ = fixture(77)
        ridge, _ = register(y)
        self.assertLess(abs(ridge - truth).mean(), 2)
        np.testing.assert_array_equal(register(0.55 * y)[0], ridge)

    def test_only_depth_differs(self):
        graph = paired("day", 6019)
        self.assertEqual(graph["12"]["class_type"], "VAEEncode")
        plain, guided = [
            v["inputs"].copy() for v in graph.values() if v["class_type"] == "KSampler"
        ]
        for key in ("positive", "negative"):
            self.assertEqual(graph[guided.pop(key)[0]]["inputs"][key], plain.pop(key))
        self.assertEqual(plain, guided)
