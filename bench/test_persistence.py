import unittest

import numpy as np
from material_tracking import discover, layers
from persistence import TRACK, batch, observe
from transport_lab import byte, geometry
from transport_score import masks


class TestMemory(unittest.TestCase):
    def test_recovery(self):
        depths = [byte(geometry(p)[1]) for p in TRACK]
        _, fine = discover(depths)
        for t, (target, pose) in enumerate(zip(TRACK, fine, strict=True)):
            self.assertLess(abs(target[2] - pose[2]), 0.0001)
            self.assertLess(abs(target[5] - pose[5]), 2 if t == 3 else 0.25)
            np.testing.assert_array_equal(layers(depths[t]), geometry(target)[0])

    def test_source_priority(self):
        a = np.full((512, 448, 3), 0.4, "f")
        b = np.full_like(a, 0.7)
        region = masks(TRACK[2])["face"]
        _, _, prev = observe([a, b], 2, "previous")
        _, _, latest = observe([a, b], 2, "latest")
        _, _, fixed = observe([a, b], 2, "anchor")
        self.assertTrue((prev[region] < 0).mean() > 0.95)
        self.assertTrue((latest[region] >= 0).all())
        self.assertTrue((latest[region] == 1).any())
        self.assertTrue((fixed[region] == 0).all())

    def test_generated_inputs_affect_broad_shape(self):
        a = np.full((512, 448, 3), 0.4, "f")
        b = np.full_like(a, 0.7)
        init, mask, origin = observe([a, b], 2, "plain")
        label = masks(TRACK[2])["label"]
        self.assertFalse(mask.any())
        self.assertTrue((origin[label] == 0).all())
        np.testing.assert_allclose(init[label], 0.505, atol=1e-5)

    def test_mask_trust(self):
        images = np.random.default_rng(4).random((3, 512, 448, 3), dtype="f")
        domains = [geometry(p)[0] for p in TRACK]
        a, m, k = observe(images, 3, "estimated", TRACK, domains)
        b, n, l = observe(images, 3, "trust", TRACK, domains)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(k, l)
        self.assertTrue((n <= m).all())
        self.assertFalse(n[k != 0].any())
        self.assertTrue((n < m).any())

    def test_graph_isolation(self):
        graph = batch(1701, 5, ["previous", "latest"])
        for key, node in graph.items():
            for v in node["inputs"].values():
                if isinstance(v, list):
                    self.assertIn(v[0], graph)
                    if "-" in v[0]:
                        self.assertEqual(key.split("-")[0], v[0].split("-")[0])
        self.assertEqual(
            len([v for v in graph.values() if v["class_type"] == "KSampler"]), 2
        )
