import unittest

import numpy as np
from multi_shadow import assign, bend, intervene, pair_fit, project_mask, score


class Shadows(unittest.TestCase):
    def test_shared(self):
        truth = np.array([[[1, 1, 0]], [[0, 1, 1]]], bool)
        obs = truth.any(0)
        owners = assign(truth, obs, truth)
        self.assertEqual(score(owners["single"], truth)["exact"], 0)
        self.assertEqual(score(owners["joint"], truth)["exact"], 1)
        self.assertEqual(score(np.zeros_like(truth), truth)["links"], 0)
        self.assertEqual(score(truth[::-1], truth)["links"], 0)

    def test_removal(self):
        truth = np.array([[[1, 1, 0]], [[0, 1, 1]]], bool)
        recovered = intervene(truth.any(0), truth[::-1], truth)
        self.assertFalse(recovered["difference"][:, 0, 1].any())
        np.testing.assert_array_equal(recovered["geometry_two"], truth)

    def test_hinge(self):
        a = np.arange(10).reshape(1, 10, 1)
        np.testing.assert_array_equal(bend(a, 6, 1), a)
        np.testing.assert_array_equal(bend(a, 6, 2)[:, 6:], a[:, 6:])
        self.assertEqual(bend(a, 6, 2)[0, 2, 0], 4)

    def test_pair(self):
        objects = np.zeros((2, 30, 45), bool)
        objects[0, 4:23, 10:14] = True
        objects[1, 5:20, 31:35] = True
        obs = (
            project_mask(objects[0], 0.8, 1) | project_mask(objects[1], -0.35, 0.55)
        ) & ~objects.any(0)
        np.testing.assert_array_equal(pair_fit(objects, obs).any(0), obs)

    def test_capture(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import cv2 as cv
        from shadow_capture import evaluate

        with TemporaryDirectory() as root:

            def write(name, a):
                self.assertTrue(
                    cv.imwrite(str(Path(root) / (name + ".png")), a.astype("uint8"))
                )

            y, x = np.indices((32, 48))
            a = (x > 10) & (x < 30) & (y > 24)
            b = (x > 20) & (x < 40) & (y > 24)
            write("empty", np.full_like(x, 200))
            write("full", 200 - 150 * (a | b))
            for i, layer in enumerate([a, b]):
                write(f"mask_{i}", 255 * ((x == 10 + i * 30) & (y < 20)))
                write(f"solo_{i}", 200 - 150 * layer)
                write(f"without_{1 - i}", 200 - 150 * layer)
            results = {r["method"]: r for r in evaluate(Path(root))}
            self.assertEqual(results["difference"]["exact"], 0)
            self.assertEqual(results["geometry_two"]["exact"], 63)
