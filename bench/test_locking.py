import unittest

import numpy as np
from locking_detail import support
from locking_lab import graph, jobs, sample, shape_at
from locking_score import highpass, transplant
from resolution_lab import SEED


class LockingTests(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(len(set(jobs())), 48)
        self.assertEqual(shape_at((512, 408), 768), (768, 608))
        for size in (768, 1024, 1536):
            shape = shape_at((64, 512), size)
            x = np.arange(512)
            wave = np.tile(np.cos(np.pi * 65 * (x + 0.5) / 512), (64, 1))
            expected = np.cos(np.pi * 65 * (np.arange(size) + 0.5) / size)
            np.testing.assert_allclose(sample(wave, shape)[0], expected, atol=1e-12)

    def test_staged_noise_once(self):
        g = graph("field", "color", SEED, 1024, (768, 1024))
        self.assertEqual(g["2"]["inputs"]["image"], "field-anchorcolor-23887.png")
        self.assertEqual(g["4"]["class_type"], "VAEEncode")
        self.assertEqual(g["6"]["inputs"]["image"], ["5", 0])
        a, b = g["7"]["inputs"], g["36"]["inputs"]
        self.assertEqual(a["end_at_step"], b["start_at_step"])
        self.assertEqual(a["return_with_leftover_noise"], "enable")
        self.assertEqual(b["add_noise"], "disable")
        self.assertEqual(b["latent_image"], ["7", 0])
        self.assertEqual(b["noise_seed"], a["noise_seed"])
        self.assertEqual(b["end_at_step"] - a["start_at_step"], 8)

    def test_controls_and_anchor_only(self):
        for scene, enc, seed, size in jobs():
            g = graph(scene, enc, seed, size, (size, size))
            names = [
                n["inputs"]["image"]
                for n in g.values()
                if n["class_type"] == "LoadImage"
            ]
            self.assertEqual(sum("anchor" in n for n in names), 1)
            self.assertTrue(
                all(
                    n.startswith((scene + "-anchor", scene + "-d", scene + "-wide"))
                    for n in names
                )
            )
            self.assertTrue(
                all(n["class_type"] != "EmptyLatentImage" for n in g.values())
            )

    def test_isolation(self):
        mask = np.zeros((36, 48), np.int32)
        mask[5:30, 7:28] = 2
        z = mask.astype(float)
        np.testing.assert_allclose(highpass(z, mask), 0, atol=1e-10)
        self.assertGreater(np.max(np.abs(highpass(z))), 0.1)
        z[15, 10] = 5
        self.assertTrue(np.all(highpass(z, mask)[mask == 0] == 0))

    def test_transfer_preserves_chroma(self):
        anchor = np.full((36, 48, 3), [0.3, 0.4, 0.5])
        donor = np.random.default_rng(72).uniform(0.42, 0.52, anchor.shape)
        out = transplant(anchor, donor)
        np.testing.assert_allclose(np.diff(out, axis=2), np.diff(anchor, axis=2))
        np.testing.assert_allclose(transplant(anchor, anchor), anchor)
        np.testing.assert_allclose(
            support(np.zeros(anchor.shape[:2]), donor[:, :, 0]), 0
        )
