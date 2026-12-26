import unittest

import numpy as np
from encode import curvature, pack
from photo_agreement import alignment_probe
from screen import metrics, passes


class ProjectionTests(unittest.TestCase):
    def test_nose_is_excluded_from_alignment(self):
        p = np.random.default_rng(42).normal(size=(468, 2))
        target = p @ np.array([[0, 2], [-2, 0]]) + [7, 11]
        self.assertAlmostEqual(alignment_probe(p, target), 0)
        target[1] += [3, 4]
        self.assertAlmostEqual(alignment_probe(p, target), 5)

    def test_no_alignment_and_missing_detection(self):
        src = np.zeros((4, 468, 2))
        dst = src.copy()
        dst[:, :, 0] = np.array([4, 5, 8, np.nan])[:, None]
        measurements = metrics(src, dst)
        edge = np.ones((4, 4))
        np.testing.assert_array_equal(
            passes(measurements, edge, "strict"), [True, False, False, False]
        )
        np.testing.assert_array_equal(
            passes(measurements, edge, "coarse"), [True, True, False, False]
        )
        edge[:, 1] = 0.74
        self.assertFalse(passes(measurements, edge, "strict").any())

    def test_single_bad_region(self):
        m = np.array([[3.0, 7.0, 3.0, 4.0, 7.0, 4.0]])
        self.assertFalse(passes(m, np.ones((1, 4)), "strict")[0])

    def test_constant_depth_at_mask_boundary(self):
        z = np.full((41, 41), -np.inf)
        z[5:35, 8:29] = 0.25
        rgb = pack(z, np.zeros_like(z), 0.24)
        np.testing.assert_array_equal(rgb[0, 0], [0, 128, 128])
        self.assertLessEqual(np.abs(rgb[:, :, 1:].astype(int) - 128).max(), 1)
        self.assertTrue((rgb[np.isfinite(z), 0] == 159).all())

    def test_sphere_sign_and_scale(self):
        vertices = np.vstack([np.eye(3), -np.eye(3)])
        faces = np.array(
            [
                [0, 1, 2],
                [1, 3, 2],
                [3, 4, 2],
                [4, 0, 2],
                [1, 0, 5],
                [3, 1, 5],
                [4, 3, 5],
                [0, 4, 5],
            ]
        )
        np.testing.assert_allclose(curvature(vertices, faces), 1.0)
        np.testing.assert_allclose(curvature(vertices * 2, faces[:, ::-1]), 0.5)


if __name__ == "__main__":
    unittest.main()
