"""Post hoc single-observation controls never use a conditional missing clue."""
import unittest

from scoring import scripts
from sensitivity import single_view, restrict


class SingleClueTests(unittest.TestCase):
    def test_literal(self):
        for game, limit in [("schedule", .5), ("circuit", 1/3)]:
            team = scripts(game, 1)["protocol"]
            self.assertEqual(single_view(game, team), (limit, limit))

    def test_always_choosing_own_block(self):
        team = [2, 2, 2], [y for y in range(3) for _ in range(3)]
        self.assertEqual(single_view("schedule", team), (1/3, 0.))

    def test_bad_split(self):
        row = dict(planner="main.gated.credit.301.0", executor="panel.gated.anchor.501.0")
        with self.assertRaisesRegex(ValueError, "Wrong split"):
            restrict([row], "original")

    def test_bootstrap_keeps_empty_blocks(self):
        rows = []
        for arm in ["credit", "anchor"]:
            a, b = f"main.gated.{arm}.301.0", "panel.gated.credit.501.0"
            for i, j in [(a, b), (b, a)]:
                rows.append(dict(planner=i, executor=j, raw=1, uniform=1/3,
                                 one=1, one_null=.5, translated=1))
        out = restrict(rows, "no_focal_anchor")
        self.assertEqual(out["directed"], 2)
        self.assertEqual(out["one_excess"]["estimate"], .5)
        self.assertTrue(0 < out["raw"]["valid"] < 10000)
