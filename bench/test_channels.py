import unittest

import numpy as np
from channel_checks import fixture
from channel_lab import boundaries, channels, strata


class ChannelTests(unittest.TestCase):
    def test_persistence(self):
        y = np.zeros((80, 160))
        y[:, 80:] = 1
        self.assertGreater(boundaries(y)[:, 80].mean(), 0.9)
        self.assertLess(boundaries(np.zeros_like(y)).max(), 0.01)
        stripes = np.indices(y.shape)[1] % 4 < 2
        self.assertLess(boundaries(stripes.astype(float))[:, 32:-32].max(), 0.05)

    def test_no_change_when_stable(self):
        y = np.random.default_rng(3).random((96, 128))
        _, local, guide, traces = channels(y, np.ones_like(y), 1 - y, y)
        self.assertIsNone(traces)
        np.testing.assert_array_equal(local, y)
        np.testing.assert_array_equal(guide, y)

    def test_visible_is_independent(self):
        y, _, _ = fixture(7)
        v, a, _, _ = channels(y, np.ones_like(y), y, 1 - y)
        u, b, _, _ = channels(y, np.zeros_like(y), y, 1 - y)
        np.testing.assert_array_equal(v, u)
        self.assertGreater(abs(a - b).max(), 0.01)

    def test_layers(self):
        y, upper, lower = fixture(42)
        a, b = strata(y)
        self.assertLess(abs(a - upper).mean(), 1)
        self.assertLess(abs(b - lower).mean(), 6)
        self.assertTrue(np.all(a < b))
        self.assertIsNone(strata(y[::-1]))
        np.testing.assert_allclose(strata(y[:, ::-1])[0][::-1], a)
