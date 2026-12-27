import unittest

import numpy as np
from curve_photo import predict
from curve_receiver import X, Y, curvature, fit, mirror
from curve_transfer import integrate


class Curves(unittest.TestCase):
    def test_displacement(self):
        z = 0.001 * (X - 96) ** 2 - 0.002 * (Y - 72) ** 2
        z -= z.mean()
        y, x = np.indices(z.shape)
        chosen = (x % 10 == 0) & (y % 7 == 0)
        d = 0.62 * (42 - z[chosen])
        candidates = np.column_stack((d, d + 18))
        height, light, _ = fit((x[chosen], y[chosen], candidates), 2)
        self.assertAlmostEqual(light, 0.62, places=3)
        self.assertLess(np.abs(z - height).mean(), 0.05)

    def test_sign(self):
        h = curvature(0.005 * (X - 96) ** 2 - 0.01 * (Y - 72) ** 2)
        np.testing.assert_allclose(h[:, 67, 91], [0.01, -0.02, 0], atol=1e-6)
        np.testing.assert_allclose(curvature(2 * X + Y), 0)

    def test_measurement(self):
        y, x = np.indices((36, 48))
        z = 0.002 * x * x + 0.01 * x * y - 0.12 * y
        gx = 0.004 * x + 0.01 * y
        gy = 0.01 * x - 0.12
        np.testing.assert_allclose(integrate(gx, gy), z - z.mean(), atol=1e-10)

    def test_hidden_rows(self):
        mask = np.zeros((64, 64), bool)
        mask[12:50, 29:38] = True
        mask[12:19, 38:42] = True
        np.testing.assert_array_equal(mirror(mirror(mask)), mask)
        test = np.indices(mask.shape)[0] % 2 == 0

        def predictions(target):
            return list(predict(mask, ~mask, target, test, 49, 38))

        target = np.roll(mask, 10, axis=1)
        for a, b in zip(predictions(target), predictions(target ^ test)):
            np.testing.assert_array_equal(a[0], b[0])
            self.assertEqual(a[1:], b[1:])

    def test_unobserved_cap_pair(self):
        from curve_blind import counterexample

        m = ((X > 20) & (X < 65) & (Y > 10) & (Y < 112)).astype("f")
        result = counterexample([m], 0.65)
        self.assertGreater(result["peak"], 1)
        self.assertAlmostEqual(result["mean"], 0, places=6)
        self.assertEqual(result["difference"], 0)
