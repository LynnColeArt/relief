import unittest

import numpy as np
from persistent_views import Evidence, gain, plan
from transfer_maps import agreement, combine, protect


class PersistentTest(unittest.TestCase):
    def test_repeated_and_missing_views(self):
        memory = Evidence(2)
        left = np.array([[0, 400, 400], [0, 0, 0]])
        memory.add("left", left)
        memory.add("left", left[::-1])
        memory.add("missing", None)
        self.assertEqual(memory.state(), "unknown")
        np.testing.assert_array_equal(memory.possible, [False, True])
        memory.add("right", left[::-1])
        self.assertEqual(memory.state(), "flat")

    def test_contradiction(self):
        memory = Evidence(1)
        memory.add(0, np.array([[400, 0, 400]]))
        self.assertEqual(memory.state(), "raised")
        memory.add(1, np.array([[0, 400, 400]]))
        self.assertEqual(memory.state(), "unknown")

    def test_no_observable_offsets(self):
        s = np.zeros((2, 3))
        m = Evidence(3)
        np.testing.assert_array_equal(gain(s, m.possible), 0)
        self.assertIsNone(plan(s, m, np.array([1, 2]), np.ones(2, bool), "gain"))

    def test_price(self):
        s = np.array([[400, 0, 0], [400, 400, 400]])
        m = Evidence(3)
        self.assertEqual(gain(s, m.possible)[1], 2)
        args = (s, m, np.array([1, 4]), np.ones(2, bool))
        self.assertEqual(plan(*args, "gain"), 1)
        self.assertEqual(plan(*args, "priced"), 0)


class TransferTest(unittest.TestCase):
    def test_identical_hypotheses(self):
        a = np.random.default_rng(8).uniform(0.1, 0.9, (47, 51))
        result, weight = combine([a, a.copy(), a])
        np.testing.assert_allclose(weight, 1)
        for m in result.values():
            np.testing.assert_allclose(m, a, atol=1e-10)

    def test_conflicting_detail(self):
        a = np.full((40, 42), 0.5)
        a[:, ::2] += 0.1
        a[:, 1::2] -= 0.1
        result, weight = combine([a, 1 - a, a])
        self.assertLess(result["adaptive"].std(), a.std() * 0.3)
        self.assertAlmostEqual(result["adaptive"].mean(), 0.5, places=4)
        self.assertTrue(np.all(weight >= 0.25))
        np.testing.assert_array_equal(agreement(a, -a), 0)

    def test_aligned_ridges(self):
        _, x = np.indices((60, 70))
        z = 0.5 + 0.12 * np.sin(x / 3)
        reduced = np.full_like(z, 0.5)
        protected = protect(z, reduced)
        self.assertGreater(protected.std(), 0.9 * z.std())
        self.assertTrue(np.all(abs(protected - 0.5) <= abs(z - 0.5) + 1e-10))
        np.testing.assert_allclose(protect(reduced, reduced), reduced)

    def test_flat_field(self):
        a = np.full((43, 70), 0.3)
        result, _ = combine([a, a])
        for m in result.values():
            np.testing.assert_allclose(m, a, atol=1e-10)
