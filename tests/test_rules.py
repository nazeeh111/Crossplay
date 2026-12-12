"""Adverse controls and an exhaustive check of calibration guarantees."""
import itertools
import unittest
from unittest.mock import patch

import games
from games import A, PERMS, TASKS, cases, contexts, episode, validate
from horizon import exact
from replay import supports
from scoring import evaluate_pair, one_anchor, withheld


def native(task, p, choices):
    """An independently constructed perfect protocol. Only illegal observations are free."""
    e = []
    for i, y in enumerate(contexts(task)):
        for m in A:
            x = p.index(m)
            if task == "schedule":
                e.append(choices[i] if x == y else next(iter(set(A)-{x, y})))
            else:
                e.append(next(a for a in A if y[a] == x))
    return p, e


class GameTests(unittest.TestCase):
    def test_referee(self):
        fixture = validate()
        for task in TASKS:
            self.assertEqual([list(row) for row in cases(task)], supports(task))
            self.assertEqual(fixture[task]["matrix"]["translated"], [[1, 1], [1, 1]])
        with patch("games.solve", return_value=0), self.assertRaises(ValueError):
            validate()
        with patch("games.accepts", return_value=True), self.assertRaises(ValueError):
            validate()
        self.assertFalse(games.accepts("schedule", 0, 0, 1))
        self.assertFalse(games.accepts("circuit", 1, [1, 1, 2], 1))

    def test_episode(self):
        calls = []
        def planner(task, x, length):
            calls.append((task, x, length))
            return [x] * length

        def executor(task, y, wire):
            calls.append((task, y, wire))
            return 0

        r = [(0, 1, 2), (1, 2, 0)]
        score, trace = episode("schedule", r, planner, executor, 2)
        self.assertEqual((score, len(trace)), (0, 2))
        self.assertEqual(calls, [("schedule", 0, 2), ("schedule", 1, [0, 0]),
                                 ("schedule", 1, 2), ("schedule", 2, [1, 1])])
        self.assertEqual(episode("schedule", r[1:], planner, executor)[0], 1)
        for bad in (True, -1, 3, None):
            with self.assertRaises(ValueError):
                episode("schedule", r, planner, lambda *_: bad)
            with self.assertRaises(ValueError):
                episode("schedule", r, lambda *_: [bad], executor)
        with self.assertRaises(ValueError):
            episode("schedule", r, planner, executor, translate=(0, 0, 0))

    def test_perfect_codes(self):
        """Test every code pair and all 27 off-support schedule completions."""
        for task in TASKS:
            rows = supports(task)
            for p, q in itertools.product(PERMS, repeat=2):
                source = native(task, p, (0, 1, 2))
                choices = itertools.product(A, repeat=3) if task == "schedule" else [None]
                for extra in choices:
                    target = native(task, q, extra)
                    e = target[1]
                    raw, translated, _ = evaluate_pair(task, source, target)
                    self.assertEqual(translated[0], 1.)
                    self.assertEqual(raw[0] == 1., p == q)
                    c = sum(extra[i] != i for i in A) if extra else 0
                    uniform = sum(e[3*y+d[p[x]]] == a for d in PERMS for x, y, a in rows)/(6*len(rows))
                    self.assertAlmostEqual(uniform, 1/3+c/18)
                    calibrated = []
                    for h in A:
                        maps = [d for d in PERMS if d[p[h]] == q[h]]
                        self.assertEqual(len(maps), 2)
                        self.assertIn(one_anchor(p[h], q[h]), maps)
                        calibrated.extend(e[3*y+d[p[x]]] == a for d in maps for x, y, a in rows if x != h)
                    self.assertAlmostEqual(sum(calibrated)/len(calibrated), .5+c/24)
                    partial = sum(withheld(task, source, target))/3
                    fixed = sum(i == j for i, j in zip(p, q, strict=True))
                    lo, hi = {3: (1, 1), 1: (2/3, 5/6), 0: (0, 1/4)}[fixed]
                    self.assertTrue(lo <= partial <= (hi if extra else lo))

    def test_injectivity(self):
        for task in TASKS:
            for p in itertools.product(A, repeat=3):
                required = {}
                for x, y, a in cases(task):
                    required.setdefault((p[x], y), set()).add(a)
                self.assertEqual(all(len(s) == 1 for s in required.values()), p in PERMS)

    def test_horizon(self):
        result = exact()
        self.assertEqual(result["interacting_baselines"]["actual"], .375)
        for r in result["filler"]:
            if r["baseline"] == 0:
                self.assertEqual(r["ratio"], 1+2*r["fillers"]*r["credit"]*r["overlap"])
