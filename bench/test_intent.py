import unittest

import numpy as np
from change_evidence import Edit, Ledger
from intent_chain import workflow
from surface_atlas import INK, MARKS, Atlas, V, scene


class IntentTests(unittest.TestCase):
    def setUp(self):
        self.atlas = Atlas(np.full((512, 448, 3), 0.4, "f"))
        self.ledger = Ledger(self.atlas, np.where(V <= 332, 1, 2).astype("uint8"))

    def test_authority_and_revision(self):
        m = MARKS["paint"]
        for event in [
            Edit(2, 0, m, INK),
            Edit(1, 1, m, INK),
            Edit(1, 0, m, np.full(3, np.nan)),
        ]:
            with self.assertRaises(ValueError):
                self.ledger.commit(event)
        self.assertEqual(self.ledger.revision, 0)
        self.ledger.commit(Edit(1, 0, m, INK))
        self.assertTrue(np.all(self.atlas.trusted[m] == INK))
        with self.assertRaises(ValueError):
            self.ledger.commit(Edit(1, 0, m, None))
        self.ledger.commit(Edit(1, 1, m, None))
        np.testing.assert_array_equal(self.atlas.trusted, self.atlas.original)
        np.testing.assert_array_equal(self.atlas.trusted, self.atlas.dynamic)

    def test_repetition_does_not_grant_authority(self):
        m = MARKS["ghost"]
        obs = self.atlas.original.copy()
        obs[m] = INK
        self.ledger.observe(obs, m)
        self.ledger.observe(obs, m)
        self.assertFalse(self.ledger.observe(obs, ~m).any())
        self.assertTrue(self.ledger.observe(obs, m)[m].all())
        np.testing.assert_array_equal(self.atlas.trusted, self.atlas.original)
        self.assertFalse(self.ledger.observe(self.atlas.original, m).any())

    def test_neutral_change_and_exposure(self):
        region = MARKS["paint"]
        valid = self.atlas.known
        for gain in [0.85, 1.1, 0.95]:
            appearance = self.atlas.original * gain
            appearance[region] *= 0.6
            flagged = self.ledger.observe(appearance, valid)
        self.assertTrue(flagged[region].all())
        self.assertFalse(flagged[~region].any())
        self.assertFalse(self.ledger.hits.any())
        self.ledger.commit(Edit(1, 0, region, INK))
        self.assertFalse(self.ledger.tone_hits.any())

    def test_folds_and_capacity(self):
        size = self.atlas.nbytes
        for t in [0, 5, 15, 25, 35, 45, 50]:
            owner, depth, uv, light, count = scene(t)
            self.assertEqual(count > 0, t % 10 == 5)
            self.assertLess(depth[owner == 1].max(), depth[owner == 2].min())
            self.assertTrue((uv >= 0).all())
            self.assertTrue((uv[..., 0] < 337).all())
            self.assertTrue((uv[..., 1] < 560).all())
            self.atlas.update(
                np.ones_like(uv[..., 0, None]) * np.ones(3), owner, uv, light
            )
            self.assertEqual(self.atlas.nbytes, size)
        np.testing.assert_array_equal(self.atlas.trusted, self.atlas.original)

    def test_sampler_seeds(self):
        self.assertEqual(
            len({workflow(i)["102"]["inputs"]["seed"] for i in range(1, 51)}), 50
        )
