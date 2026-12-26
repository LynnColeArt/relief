"""CPU checks for signed components, projected power and strip orientation."""

import unittest

import torch
from edges import noise_fields
from strips import strips
from transport import SIDE, B, N, energies, indices, parts


class TransportTests(unittest.TestCase):
    def test_components_and_energy(self):
        torch.manual_seed(42)
        idx = indices("cpu")
        v = torch.randn(6, N * N, 4, dtype=torch.double)
        w = torch.randn(6, 8, 4, dtype=torch.double)
        scores, names = energies(v, {"exact": v}, idx, w)
        for a, m, (f, b), row in zip(v, w, idx, scores, strict=True):
            odd, even = parts(a, f, b)
            torch.testing.assert_close(even + odd, a[f])
            torch.testing.assert_close(even - odd, a[b])
            self.assertAlmostEqual(row[0], float((odd @ m.T).square().sum()))
            self.assertEqual(row[names.index("exact")], 0)

    def test_strip_orientation(self):
        x = torch.arange(SIDE).remainder(B).float()
        ramp = (x + 2 * x[:, None]).expand(1, 3, SIDE, SIDE)
        normalized = (
            ramp - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        ) / torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        near, far = [strips(normalized, s)[:, 0, 0] for s in (1, -1)]
        torch.testing.assert_close(near, torch.tensor([14, 25, 8.5, 30.5, 25, 14.0]))
        torch.testing.assert_close(near + far, torch.full_like(near, 39))

    def test_paired_noise(self):
        fields = noise_fields(5, "cpu")
        for axis, key in [(3, (0, 1)), (5, (1, 0))]:
            a = fields[key].view(1, 3, N, B, N, B)
            b = fields[tuple(-v for v in key)].view_as(a)
            self.assertTrue(torch.equal(a.flip(axis), b))
            self.assertEqual(a.narrow(axis, 3, B - 3).count_nonzero(), 0)


if __name__ == "__main__":
    unittest.main()
