import unittest

import numpy as np
from transport_lab import POSES, X, geometry
from transport_protect import graph, protect
from transport_reveal import initialize
from transport_score import XY, gather, inject, masks, project, visible


class Transport(unittest.TestCase):
    def test_inverse_projection(self):
        for pose in POSES:
            owner, _, sheet, stone, *_ = geometry(pose)
            uv = project(sheet, stone, owner, pose)
            np.testing.assert_allclose(uv[owner > 0], XY[owner > 0], atol=1e-4)

    def test_cover(self):
        owner, _, sheet, stone, *_ = geometry("reveal")
        uv = project(sheet, stone, owner, "cover")
        seen = visible(geometry("cover")[0], owner, uv)
        self.assertLess(seen[masks("reveal")["face"]].mean(), 0.05)
        self.assertTrue(seen[masks("reveal")["label"]].all())

    def test_no_foreground_ghost(self):
        images = {}
        for pose in ("rest", "cover"):
            images[pose] = np.eye(3, dtype="f")[geometry(pose)[0]]
        owner = geometry("reveal")[0]
        values, known = gather(images, "reveal", ["cover", "rest"])
        np.testing.assert_array_equal(values[known], np.eye(3)[owner[known]])
        self.assertTrue(known[masks("reveal")["face"]].all())
        init = initialize(values, known, owner)
        self.assertTrue(np.isfinite(init).all())
        noise = np.random.default_rng(1).random((*X.shape, 3), dtype=np.float32)
        protected = protect(noise, owner, known)
        self.assertFalse(protected[~known].any())
        output = inject(noise, values, known, owner)
        np.testing.assert_array_equal(output[~known], noise[~known])

    def test_graph_withholds_rgb(self):
        w = graph(1701)
        self.assertEqual(
            {
                n["inputs"]["image"]
                for n in w.values()
                if n["class_type"] == "LoadImage"
            },
            {"reveal-gated.png", "noise.png", "archive.png"},
        )
        self.assertEqual(sum(n["class_type"] == "KSampler" for n in w.values()), 1)
        for n in w.values():
            for v in n["inputs"].values():
                if isinstance(v, list):
                    self.assertIn(v[0], w)
