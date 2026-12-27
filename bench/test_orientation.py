"""Signed propagation invariants and indistinguishable lighting reversals."""

import unittest

import numpy as np
from orientation import links, solve
from orientation_lab import GRID, N, scene


class GraphTests(unittest.TestCase):
    def test_components(self):
        result = solve(5, [(0, 1, -1), (1, 2, -1), (3, 4, 1)], 1, 1)
        self.assertEqual(result.components, 2)
        np.testing.assert_array_equal(result.signs, [-1, 1, -1, 0, 0])

    def test_cycle(self):
        edges = [(0, 1, -1), (1, 2, -1), (0, 2, -1)]
        fit = solve(3, edges, 0, -1)
        self.assertEqual(fit.blocked, 2)
        self.assertEqual(fit.conflicts, 1)
        np.testing.assert_array_equal(fit.signs, [-1, 0, 0])
        self.assertFalse(solve(4, edges, 3, -1).blocked)

    def test_weak(self):
        self.assertFalse(links(np.array([[0.0, 0.0], [6.0, 2.0]]), [(0, 1)]))

    def test_silent_failure(self):
        for case, wrong in [
            ("shared", 0),
            ("drift", 0),
            ("reverse_one", 23),
            ("reverse_half", 12),
        ]:
            _, obs, truth, _ = scene(case, 2)
            fit = solve(N, links(obs, GRID), 0, int(truth[0]))
            self.assertEqual(fit.conflicts, 0)
            self.assertEqual(int((fit.signs == -truth).sum()), wrong)
            self.assertTrue(fit.signs.all())


if __name__ == "__main__":
    unittest.main()
