import unittest

import numpy as np
from surface_admission import Evidence, History, State


class TestAdmission(unittest.TestCase):
    def setUp(self):
        self.a = np.full((3, 4, 3), 0.5, "f")
        self.m = np.ones((3, 4), bool)
        self.bank = Evidence(self.m.shape)

    def test_no_self_confirmation(self):
        for _ in range(50):
            self.bank.propose(self.a, self.m)
        self.assertTrue((self.bank.resolve()[1] == State.PROPOSED).all())
        self.assertTrue(self.bank.capture(self.a, self.m, 1, 1))
        self.assertFalse(self.bank.capture(self.a, self.m, 1, 2))
        self.assertFalse(self.bank.capture(self.a, self.m, 2, 1))
        self.assertTrue((self.bank.resolve()[1] == State.SEEN).all())

    def test_challenge(self):
        for i in range(3):
            self.bank.capture(self.a, self.m, i, i)
        for root, light, changed in [(1, 4, True), (4, 1, True), (4, 4, False)]:
            _, s = self.bank.confirm(self.a, self.m, root, light, changed_setup=changed)
            self.assertTrue((s == State.CONSENSUS).all())
        alt = self.a.copy()
        alt[1] = 0
        mask = self.m.copy()
        mask[0] = False
        _, s = self.bank.confirm(alt, mask, 4, 4, changed_setup=True)
        for i, v in enumerate([State.CONSENSUS, State.DISPUTED, State.VERIFIED]):
            self.assertTrue((s[i] == v).all())

    def test_shadow_cannot_be_outvoted(self):
        for i in range(3):
            self.bank.capture(self.a if i else self.a * 0.5, self.m, i, i)
        _, s = self.bank.confirm(self.a, self.m, 4, 4, changed_setup=True)
        self.assertTrue((s == State.DISPUTED).all())
        with self.assertRaises(ValueError):
            self.bank.capture(self.a, self.m, 4, 4)

    def test_no_cross_owner_or_stale_writes(self):
        ids = np.ones(self.m.shape, int)
        ids[0] = 2
        book = History(self.a, ids)
        with self.assertRaises(ValueError):
            book.apply(0, 1, self.m, self.a)
        book.apply(0, 2, ids == 2, self.a)
        with self.assertRaises(ValueError):
            book.apply(0, 2, ids == 2, self.a)
        self.assertEqual(book.head, 1)

    def test_local_undo_and_branch(self):
        book = History(self.a, self.m)
        left = self.m.copy()
        left[:, 2:] = False
        one = book.apply(0, 1, left, self.a * 0.2)
        two = book.apply(one, 1, ~left, self.a * 0.3)
        undone = book.undo_local(one)
        np.testing.assert_array_equal(book.rgb[left], self.a[left])
        self.assertTrue(book.authored[~left].all())
        book.checkout(two)
        self.assertTrue(book.authored.all())
        book.checkout(undone)
        np.testing.assert_array_equal(book.authored, ~left)
        book.checkout(one)
        book.apply(one, 1, left, self.a * 0.4)
        with self.assertRaises(ValueError):
            book.undo_local(one)
        with self.assertRaises(ValueError):
            book.undo_local(two)
        book.checkout(0)
        np.testing.assert_array_equal(book.rgb, self.a)
        self.assertFalse(book.authored.any())
