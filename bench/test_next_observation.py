import unittest

import numpy as np
from next_observation import choose, complement, directions


class ObservationTest(unittest.TestCase):
    def setUp(self):
        self.probes = np.zeros((4, 2, 10, 10, 3), dtype="f")
        self.roi = np.ones((10, 10), bool)
        self.actions = directions()

    def test_no_response(self):
        self.assertIsNone(choose(self.probes, self.roi, self.actions)[0])
        self.assertIsNone(complement(self.probes, self.roi, self.actions, None))

    def test_common_visibility(self):
        self.probes[2, 1, :5] = 0.2
        self.roi[:5] = False
        self.assertIsNone(choose(self.probes, self.roi, self.actions)[0])

    def test_correlated_controls(self):
        self.probes[:2, 1] = 0.2
        self.probes[2, 1] = 0.25
        first, scores = choose(self.probes, self.roi, self.actions)
        self.assertIn(first, (1, 5))
        self.assertAlmostEqual(scores[1], scores[5])
        self.assertIsNone(complement(self.probes, self.roi, self.actions, first))

    def test_complement(self):
        self.probes[0, 1, :5] = 0.3
        self.probes[3, 1, 5:] = 0.2
        first, _ = choose(self.probes, self.roi, self.actions)
        self.assertIn(first, (0, 4))
        self.assertIn(complement(self.probes, self.roi, self.actions, first), (10, 14))
        self.roi[5:] = False
        self.assertIsNone(complement(self.probes, self.roi, self.actions, first))

    def test_invalid(self):
        self.probes[0, 0] = np.nan
        with self.assertRaises(ValueError):
            choose(self.probes, self.roi, self.actions)
