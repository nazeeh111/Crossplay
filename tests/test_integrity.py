"""Negative controls for checkpoint integrity and separation of panel types."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from campaign import OPEN_SEEDS, ROOT, EPISODES, manifest, verify, work_path, write
from checkpoints import make_bundle
from reproduce import seal_analysis
from replay import verify_files


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        (ROOT/"work").mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=ROOT/"work", ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_analysis_lock(self):
        a = seal_analysis(self.root)
        self.assertEqual(a, seal_analysis(self.root))
        write(self.root/"measures.json", {})
        with self.assertRaises(ValueError):
            seal_analysis(self.root)
        with self.assertRaises(ValueError):
            work_path(ROOT/"artifacts")

    def test_panel_split(self):
        for stage, seeds in (("open", [15_000_000+i for i in range(5)]),
                             ("sealed", list(OPEN_SEEDS))):
            path = self.root/stage
            path.mkdir()
            write(path/"seeds.json", seeds)
            with self.assertRaises(ValueError):
                make_bundle(self.root, stage)
            self.assertFalse((path/"report").exists())

    def test_manifest(self):
        for name in ("gated", "product", "pilot", "tuning"):
            write(self.root/(name+".json"), {})
        (self.root/"runs").mkdir()
        path = self.root/"runs"/"only.pt"
        cfg = dict(seed=310, method="credit", task="schedule", lr=.01, family="gated", k=1, length=1)
        torch.save(dict(config=cfg, step=120, episodes=EPISODES, log=[.5]*120), path)
        write(self.root/"freeze.json", manifest(self.root, self.root))
        rows = [("schedule", 310, "credit", 120, .01, 1, 1, "gated")]
        with patch("campaign.jobs", return_value=rows):
            self.assertEqual(len(verify(self.root)), 64)
            old = path.read_bytes()
            path.write_bytes(old+b"drift")
            with self.assertRaisesRegex(ValueError, "Freeze mismatch"):
                verify(self.root)
            path.write_bytes(old)
            write(self.root/"pilot.json", {"status": "drift"})
            with self.assertRaisesRegex(ValueError, "Freeze mismatch"):
                verify(self.root)

    def test_reject_unexpected_files(self):
        (self.root/"sha256.json").write_text(json.dumps({}))
        verify_files(self.root)
        (self.root/"extra.txt").write_text("intentionally extra")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            verify_files(self.root)
