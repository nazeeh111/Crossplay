import unittest

import numpy as np

from uncertainty import DRAWS, by_pair, group_sum, interval, multiplicities


class BootstrapTests(unittest.TestCase):
    def test_unequal_support(self):
        data = np.array([[.4, .5], [.3, .4], [1., 1.]])
        rows, cols = [101, 101, 110], [1, 2]
        np.testing.assert_allclose(group_sum(data, rows, cols), [[.7, .9], [1., 1.]])
        rec = by_pair(data, rows, cols)
        self.assertAlmostEqual(rec["estimate"], .6)
        self.assertEqual(rec["valid"], DRAWS)
        mask = np.array([[1, 0], [1, 1], [0, 1]])
        self.assertAlmostEqual(by_pair(data, rows, cols, mask)["estimate"], 2.1/4)
        only = by_pair(data, rows, cols, [[0, 0], [0, 0], [1, 0]])
        self.assertEqual((only["lo"], only["hi"]), (1., 1.))
        self.assertTrue(0 < only["valid"] < DRAWS)
        self.assertIsNone(by_pair(data, rows, cols, np.zeros_like(data))["estimate"])

    def test_paired(self):
        a, b = multiplicities(8, 0), multiplicities(5, 1)
        self.assertTrue((a.sum(1) == 8).all() and (b.sum(1) == 5).all())
        self.assertTrue((a == multiplicities(8, 0)).all())
        self.assertFalse((a == multiplicities(8, 1)).all())
        self.assertEqual(interval(np.zeros((8, 5)))["hi"], 0.)
