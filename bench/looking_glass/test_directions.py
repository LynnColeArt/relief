"""CPU checks of offset sign, boundary behavior and stimulus independence."""

import unittest

import torch
from directions import N, R, fixed, grid, novel, stencil


class DirectionTests(unittest.TestCase):
    def test_asymmetric_neighbor_and_even_average(self):
        index, _ = grid("cpu")
        x = torch.arange(N * N, dtype=torch.float32)
        k = torch.zeros(2 * R + 1, 2 * R + 1)
        k[R, R + 1] = 0.7
        m = fixed(k, index)
        torch.testing.assert_close(stencil(m), k / k.sum())
        self.assertEqual(float((m @ x)[0]), 1)
        self.assertEqual(float((m @ x)[N - 1]), N - 1)
        expected = x.reshape(N, N).roll(-1, 1)
        expected[:, -1] = x.reshape(N, N)[:, -1]
        torch.testing.assert_close(m @ x, expected.flatten())
        even = fixed(k + k.flip((0, 1)), index)
        torch.testing.assert_close(even @ x, (x[index(1, 0)] + x[index(-1, 0)]) / 2)
        torch.testing.assert_close(even.sum(1), torch.ones(N * N))

    def test_relighting_fixes_geometry(self):
        examples = list(novel())
        self.assertEqual(len(examples), 32)
        for start in (0, 16):
            first = examples[start]
            for other in examples[start + 1 : start + 16]:
                self.assertTrue((other.truth == first.truth).all())
                self.assertTrue((other.mask == first.mask).all())
                self.assertFalse((other.image == first.image).all())


if __name__ == "__main__":
    unittest.main()
