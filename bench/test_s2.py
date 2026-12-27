"""RGB proposal regressions, including known ambiguity and abstention."""

import unittest

import numpy as np
from s0 import nodes
from s0_fixtures import FRUIT, basket, corridor
from s2 import jpeg, matches
from s2_detect import detect


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.node = nodes()

    def test_arcs(self):
        rgb = basket().rgb
        for sample in (rgb, jpeg(rgb, 90)):
            _, arcs, room, _ = detect(self.node, sample)
            self.assertIsNone(room)
            self.assertEqual(len(arcs), 3)
            self.assertEqual(len(matches(arcs, FRUIT)), 3)
        # Identical flat paint cannot be distinguished from the rendered caps.
        self.assertEqual(
            detect(self.node, rgb)[1], detect(self.node, basket(painted=True).rgb)[1]
        )

    def test_box(self):
        for center, focal, post in [((256, 192), 320, 150), ((273, 207), 365, 160)]:
            f = corridor(post, center=center, focal=focal)
            _, arcs, room, _ = detect(self.node, f.rgb)
            self.assertFalse(arcs)
            vp, _, surfaces, d = room
            np.testing.assert_allclose(vp, center, atol=0.1)
            self.assertGreater((surfaces == f.ids).mean(), 0.99)
            self.assertLess(abs(d - f.z / 12).mean(), 0.004)

    def test_uniform(self):
        _, arcs, room, _ = detect(self.node, np.full((100, 124, 3), 127, np.uint8))
        self.assertEqual(arcs, [])
        self.assertIsNone(room)
        with self.assertRaises(ValueError):
            detect(self.node, np.zeros((24, 24), np.uint8))


if __name__ == "__main__":
    unittest.main()
