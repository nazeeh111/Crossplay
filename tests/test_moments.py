"""Finite checks for the covariance qualifications in the manuscript."""
import itertools
import unittest
from fractions import Fraction as F
from statistics import mean, pvariance


class MomentTests(unittest.TestCase):
    def test_independent_filler_scores_can_have_correlated_credits(self):
        half = F(1, 2)
        for d in (0, 1):
            terms = [((d-v)*(u-half), (d-u)*(v-half))
                     for u, v in itertools.product((0, 1), repeat=2)]
            x, y = zip(*terms, strict=True)
            self.assertEqual(mean(x), 0)
            self.assertEqual(mean(y), 0)
            self.assertEqual(mean(i*j for i, j in terms), F(1, 16))

    def test_role_gradient_covariance(self):
        terms = [((p-F(1, 2)), (e-F(1, 2)), p*e-F(1, 4))
                 for p, e in itertools.product((0, 1), repeat=2)]
        self.assertEqual(mean(p*e for p, e, _ in terms), 0)
        g1 = mean(p*r for p, _, r in terms)
        g2 = mean(e*r for _, e, r in terms)
        self.assertEqual(mean((p*r-g1)*(e*r-g2) for p, e, r in terms), F(1, 64))

    def test_leave_one_out_batch(self):
        # A fair Bernoulli signal and either zero or one irrelevant draw.
        for n, count in itertools.product((2, 3, 4), (0, 1)):
            first, estimates = [], []
            for sample in itertools.product((0, 1), repeat=n*(1+count)):
                reward = sample[:n]
                centered = [r-F(sum(reward)-r, n-1) for r in reward]
                score = [r-F(1, 2) for r in reward]
                if count:
                    score = [v+u-F(1, 2) for v, u in zip(score, sample[n:], strict=True)]
                out = [a*b for a, b in zip(score, centered, strict=True)]
                first.append(out[0])
                estimates.append(mean(out))
            g = mean(first)
            self.assertEqual(g, F(1, 4))
            self.assertEqual(pvariance(estimates), (pvariance(first)+g**2/(n-1))/n)
