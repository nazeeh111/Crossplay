import itertools
import unittest
from math import prod

import torch as t

from games import TASKS, cases
from horizon import sender_variance
from lm import prompts, shapes
from probes import plurality, stochastic_matrix, value
from train import logits


class ProbeTests(unittest.TestCase):
    def test_plurality(self):
        p = t.tensor([[.3, .15, .55]], dtype=t.float64)
        for length in (1, 2, 3, 8):
            expected = [0., 0., 0.]
            probs = p[0].tolist()
            for word in itertools.product(range(3), repeat=length):
                counts = [word.count(m) for m in range(3)]
                ties = sum(c == max(counts) for c in counts)
                for i, count in enumerate(counts):
                    if count == max(counts):
                        expected[i] += prod(probs[m] for m in word)/ties
            for a, b in zip(plurality(p, length)[0], expected, strict=True):
                self.assertAlmostEqual(a.item(), b, places=11)

    def test_expected_reward(self):
        t.manual_seed(54)
        for task in TASKS:
            rows = cases(task)
            for family in ("gated", "product"):
                w = t.cat([t.randn(2, 2, *s).flatten(2)*.2 for s in shapes(family)], dim=2)
                p, e = [lg.double().softmax(-1) for lg in logits(w, prompts(task), family)]
                direct = value(w, prompts(task), t.tensor(rows), family)
                matrix = stochastic_matrix(p, e, t.tensor(rows), 1)
                for i, j in itertools.product(range(2), repeat=2):
                    total = sum(p[i, x, m]*e[j, 3*y+m, a] for (x, y, a) in rows
                                for m in range(3))/len(rows)
                    self.assertAlmostEqual(matrix[i, j], total.item(), places=12)
                    if i == j:
                        self.assertAlmostEqual(direct[i].item(), total.item(), places=12)
                result = sender_variance(task, w[:, 0], family)
                self.assertAlmostEqual(result["expected_reward"], direct[0].item(), places=6)
                self.assertGreater(result["l8_over_l1"], 1.)

    def test_singular_kernel_is_not_independent(self):
        # J(p,e)=p*e in one dimension. Independent zero-mean noise adds
        # nothing, shared unit-variance noise adds sigma^2.
        for s in (.075, .15):
            draws = list(itertools.product((-1, 1), repeat=2))
            shared = sum((2+s*z)*(3+s*z) for z, _ in draws)/4
            indep = sum((2+s*z)*(3+s*v) for z, v in draws)/4
            self.assertAlmostEqual(shared-indep, s**2)
