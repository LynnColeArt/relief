import unittest

import numpy as np
from active_lab import CENTER, DEPTHS, render
from active_view import (
    align,
    choose,
    decide,
    directions,
    observe,
    register,
    retry,
    sensitivity,
    templates,
)
from alias_lab import patterns
from s0_fixtures import basket


class ActiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = basket().rgb[167:295, 192:320].copy()
        cls.model = templates(cls.ref, CENTER, directions(), DEPTHS)

    def test_rim_direction_precedes_side_view(self):
        energy = sensitivity(self.model)
        self.assertEqual(choose(energy), 6)
        self.assertFalse(energy[0].any())
        for d, expected in ((0, "flat"), (8, "raised")):
            b, m = render(self.ref, d, directions()[6], 6, 4000)
            fit = register(self.ref, b)
            self.assertIsNotNone(fit)
            np.testing.assert_allclose(m, fit, atol=0.25)
            costs = observe(self.model[6], align(b, fit))
            self.assertEqual(decide([costs])[0], expected)
            self.assertEqual(decide([costs], baseline=False)[0], "unknown")

    def test_uniform_cannot_certify_plane(self):
        _, a = next(patterns())
        model = templates(a, CENTER, directions(), 4 * DEPTHS)
        self.assertIsNone(retry(sensitivity(model), 0, None))
        self.assertEqual(decide([observe(model[0], a)])[0], "unknown")

    def test_registration_failure_is_unknown(self):
        a = np.zeros_like(self.ref)
        self.assertIsNone(register(a, a))
        self.assertEqual(decide([None])[0], "unknown")

    def test_unobserved_alternative(self):
        a = np.array([[0, 400, 400], [0, 0, 0]])
        self.assertEqual(decide([a])[0], "unknown")
        self.assertEqual(decide([a, a[::-1]])[0], "flat")

    def test_repeated_texture_requires_oblique_view(self):
        bars = dict(patterns())["bars"]
        energy = sensitivity(templates(bars, CENTER, directions(), DEPTHS))
        self.assertEqual(energy[0, -1], 0)
        self.assertEqual(choose(energy) % 2, 1)
