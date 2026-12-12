import gzip
import itertools
import tempfile
import unittest
from pathlib import Path

import torch as t

from campaign import EPISODES, OPEN_SEEDS, ROOT, STEPS, jobs
from evaluation import matrix
from games import PERMS, cases
from lm import shapes
from replay import verify_cell
from scoring import scripts
from train import (B, CONTROL, ES, N, POP, anchor_logits, es_gradient,
                   order_at, pg_loss, play, save, train)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        (ROOT/"work").mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=ROOT/"work", ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.base = self.path/"base.pt"
        t.manual_seed(4)
        save(self.base, t.cat([t.randn(*s).flatten()*.15 for s in shapes("gated")])[None])

    def test_resume(self):
        for method in ("shared-rotate", "credit", "population", "anchor", "masked"):
            def run(name, n, rate=.012):
                return train(self.path/name, self.base, "schedule", 1223, method, n, rate, 2, 8)
            run("split", 4)
            a, b = run("split", 9), run("full", 9)
            self.assertEqual(a["log"], b["log"])
            for k in ("w", "rng", "m", "v", "noise"):
                self.assertTrue(t.equal(a[k], b[k]), (k, method))
            with self.assertRaises(ValueError):
                run("split", 10, .02)

    def test_gradients(self):
        order = t.tensor([2, 0, 1])
        z = t.randn(2, N, POP//2, 5)
        z = t.cat([z, -z], dim=2)
        r = t.rand(N, POP)
        ind = es_gradient(z, r, "ind-rotate", order)
        raw = es_gradient(z, r, "ind-fixed", t.arange(N))
        self.assertTrue(t.equal(ind[1, order], raw[1]))
        proj = es_gradient(z, r, CONTROL, t.arange(N))
        self.assertTrue(t.equal(proj[0], raw.mean(0)))
        self.assertTrue(t.equal(proj[0], proj[1]))
        for method in ("shared-fixed", CONTROL):
            ck = train(self.path, self.base, "schedule", 132, method, 8, .026)
            t.manual_seed(132)
            w = t.load(self.base, weights_only=True)
            initial = w + .055*t.randn(2, N, w.numel())
            delta = ck["w"] - initial
            self.assertTrue(t.allclose(delta[0], delta[1], atol=3e-7))
        for method in ES:
            for i in range(N):
                paired = {order_at(method, s)[i].item() for s in (1, 2, 3)}
                self.assertEqual(len(paired), N if "rotate" in method else 1)

    def test_terminal_and_filler_invariance(self):
        rows = t.tensor(cases("schedule"))
        data = t.tensor(list(itertools.product(range(6), repeat=2)))
        batch = rows[data].unsqueeze(0).repeat(N, 1, 1, 1)
        lg = [t.randn(N, n, 3, requires_grad=True) for n in (3, 9)]
        u = t.rand(*batch.shape[:-1], 9)
        v = u.clone()
        v[..., 1:8] = 1-v[..., 1:8]
        wire = t.tensor(PERMS[:N])
        a, b = (play(lg, batch, noise, wire, 8) for noise in (u, v))
        self.assertFalse(t.equal(a[1], b[1]))
        self.assertTrue(t.equal(a[0], b[0]) and t.equal(a[2], b[2]))
        self.assertTrue(t.equal(a[0], (a[2] == batch[..., -1]).all(-1).float()))
        short = t.cat((u[..., :1], u[..., -1:]), -1)
        self.assertTrue(t.equal(pg_loss(lg, batch, u, wire, 8, "masked")[0],
                                pg_loss(lg, batch, short, wire, 1, "terminal")[0]))
        for role in (0, 1):
            seen = []
            for s in range(1, 4):
                anchored = anchor_logits("schedule", lg, s)
                seen.extend(i for i in range(3) if (anchored[role][i] < -1e5).any())
            self.assertEqual(sorted(seen), list(range(3)))

    def test_schedule(self):
        choices = {task+"."+m: {"lr": .012} for task in ("schedule", "circuit")
                   for m in ("credit", "terminal")}
        self.assertEqual(EPISODES, N*POP*B*STEPS)
        self.assertEqual((len(list(jobs(choices))), len(list(jobs(choices, OPEN_SEEDS)))), (272, 60))

    def test_reject_trace_and_score_corruption(self):
        panel = scripts("schedule", 8)
        target = self.path/"matrices"
        target.mkdir()
        matrix(target, "schedule", 2, 8, panel)
        self.assertEqual(verify_cell(self.path, "schedule", 2, 8, panel), 4)
        for suffix in ("traces", "translated", "raw"):
            path = target/f"schedule-k2l8-{suffix}.csv.gz"
            original = path.read_bytes()
            lines = gzip.decompress(original).splitlines(keepends=True)
            bad = lines[1].split(b",")
            bad[3 if suffix == "traces" else 1] = b"9"
            for changed in ([lines[0], b",".join(bad), *lines[2:]], lines[:-1]):
                path.write_bytes(gzip.compress(b"".join(changed)))
                with self.assertRaises((ValueError, StopIteration)):
                    verify_cell(self.path, "schedule", 2, 8, panel)
            path.write_bytes(original)
