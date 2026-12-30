import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
from basin_data import reference
from basin_eval import junctions, shade
from basin_graph import network, reconstruct
from basin_light import integrate
from basin_outlets import drain
from basin_pair import angle


class BasinLab(unittest.TestCase):
    def test_convergence(self):
        z = np.array([[2.0, 1.0, 2.0], [1.0, 0.0, 1.0], [2.0, 1.0, 2.0]])
        net = network(z, 1)
        np.testing.assert_array_equal(net.receiver, 4)
        self.assertEqual(net.area[1, 1], 9)
        self.assertTrue(net.junction[1, 1])
        self.assertEqual(net.rank.sum(), 8)
        self.assertAlmostEqual(net.distance[0, 0], np.sqrt(2))

    def test_area_and_scale(self):
        z = np.random.default_rng(4).normal(size=(45, 53))
        n = network(z)
        np.testing.assert_array_equal(n.receiver, network(7 * z + 3).receiver)
        self.assertEqual(n.area[n.distance == 0].sum(), z.size)
        self.assertTrue((z.ravel()[n.receiver] <= z).all())

    def test_pit(self):
        z = np.ones((12, 15))
        self.assertEqual(reconstruct(network(z)), {})
        z[4, 6] = -10
        self.assertTrue((network(drain(z)).distance[1:-1, 1:-1] > 0).all())

    def test_junctions_are_one_to_one(self):
        a = np.zeros((48, 48), bool)
        a[20, 20] = True
        b = a.copy()
        self.assertEqual(junctions(a, b), 1)
        b[20, 21] = True
        self.assertAlmostEqual(junctions(a, b), 2 / 3)

    def test_albedo_and_light_baseline(self):
        pair = np.array([[0.6, 0, 0.8], [-0.6, 0, 0.8]])
        t = np.array([-0.3, 0.1, 0.45])
        a, b = (pair[:, [0]] * np.sin(t) + pair[:, [2]] * np.cos(t)) * [0.1, 1.0, 0.3]
        np.testing.assert_allclose(angle(pair, a, b)[1], t)
        with self.assertRaises(ValueError):
            angle(pair[[0, 0]], a, a)

    def test_signed_shading(self):
        z = np.cos(np.indices((120, 120))[0] * np.pi / 15)
        est = integrate(shade(z, np.pi / 2), np.pi / 2)
        self.assertGreater(
            np.corrcoef(z[12:-12].ravel(), est[12:-12].ravel())[0, 1], 0.95
        )

    def test_terrarium(self):
        with TemporaryDirectory() as d:
            cv.imwrite(
                str(Path(d) / "tile.png"),
                np.array([[[128, 2, 128], [0, 255, 127]]], np.uint8),
            )
            np.testing.assert_array_equal(reference(Path(d), "tile"), [[2.5, -1.0]])
