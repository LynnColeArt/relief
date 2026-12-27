"""Falsification controls for monochrome geometry."""

import unittest

import cv2 as cv
import numpy as np
from mono_geometry import circles, project, room
from mono_lab import render
from mono_shape import compare, relative
from PIL import Image
from s0_fixtures import corridor
from s2 import jpeg


class Controls(unittest.TestCase):
    def test_sign_equivalence(self):
        direction = np.array([-0.5, -0.5, np.sqrt(0.5)])
        dome = render("convex", direction, "clean")
        other = direction * [-1, -1, 1]
        np.testing.assert_array_equal(dome, render("concave", other, "clean"))
        fit = compare(dome, (64, 64, 54), direction)
        self.assertEqual(fit["blind"][0], "unsigned")
        self.assertAlmostEqual(fit["blind"][2], fit["blind"][3])
        self.assertEqual(fit["known"][0], "convex")
        self.assertEqual(compare(dome, (64, 64, 54), other)["known"][0], "concave")
        self.assertEqual(
            relative(dome, render("concave", direction, "clean")), "opposite"
        )
        self.assertEqual(relative(dome, render("concave", other, "clean")), "same")

    def test_plane(self):
        frame = render("flat", np.array([0.0, 0.0, 1.0]), "clean")
        self.assertEqual(compare(frame, (64, 64, 54))["blind"][0], "flat")
        empty = np.zeros_like(frame)
        self.assertIsNone(room(empty))
        self.assertEqual(circles(empty), [])

    def test_compressed_room(self):
        f = corridor(textured=False)
        im = np.asarray(Image.fromarray(jpeg(f.rgb, 90)).convert("L"))
        panel, _, _, joint = room(im)
        np.testing.assert_allclose(joint[:2], f.camera["center"], atol=0.2)
        ids, d = project(im.shape, panel, joint)
        self.assertLess(abs(d - f.z / 12).mean(), 0.004)
        self.assertGreater((ids == f.ids).mean(), 0.99)


if __name__ == "__main__":
    cv.setNumThreads(1)
    unittest.main()
