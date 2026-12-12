"""End-to-end positive control with exact expectations. No learned results are used."""
import csv
import itertools
import tempfile
import json
from pathlib import Path

from analysis import analyze
from campaign import CELLS, ROOT, jobs
from checkpoints import key, label
from evaluation import matrix
from games import PERMS, TASKS, cases, require
from replay import replay
from scoring import scripts
from tests.test_rules import native


def test_grid(folder):
    choices = {task+"."+m: {"lr": .01} for task in TASKS for m in ("credit", "terminal")}
    plans = list(jobs(choices))
    panel = list(jobs(choices, tuple(range(701, 706))))
    (folder/"matrices").mkdir(exist_ok=True)
    tables, counts = {}, {}
    for task, (k, length) in itertools.product(TASKS, CELLS):
        name = key(task, k, length)
        teams = scripts(task, length)
        for game, seed, method, _, _, nk, nl, family in plans:
            if (game, nk, nl) == (task, k, length):
                # Focal scripts all emit the identity.
                teams[label("main", family, method, seed, 0)] = native(task, PERMS[0], (0, 1, 2))
        for game, seed, method, _, _, nk, nl, family in panel:
            if game != task:
                continue
            for j in range(3):
                # Exactly uniform over all permutations in every unanchored block.
                code = 0 if method == "anchor" else (3*int(family == "product") + j)
                teams[label("panel", family, method, seed, j)] = native(task, PERMS[code], (0, 1, 2))
        tables[name] = teams
        counts[name] = matrix(folder/"matrices", task, k, length, teams)
    (folder/"policies.json").write_text(json.dumps(tables))
    (folder/"evaluation.json").write_text(json.dumps(dict(
        order={t: cases(t) for t in TASKS}, panel="open", cells=counts, pairs=sum(counts.values()))))
    replay(folder, check_hashes=False)
    match = analyze(folder)
    for task in TASKS:
        rec = match[task]["unanchored"]
        require(rec["directed"] == 9600, "Wrong matched panel size")
        for metric, value in dict(raw=1/3, translated=1., one=.5, uniform=1/3, one_null=.5,
                                  identical=1/6, one_excess=0., gain=2/3).items():
            require(abs(rec[metric]["estimate"]-value) < 1e-12, f"{task} {metric}")
    out = folder/"statistics"
    for row in csv.DictReader((out/"summary.csv").open()):
        if row["panel"] not in ("anchored", "unanchored") or row["method"] in ("coding", "protocol"):
            continue
        k = int(row["k"])
        # Uniform permutations have zero, one or three fixed points.
        raw = (1+3*(1/3)**k)/6 if row["panel"] == "unanchored" else 1.
        for keyname, value in dict(raw=raw, gap=1-raw, native=1., translated=1.,
                                   weakest=float(row["panel"] == "anchored")).items():
            require(abs(float(row[keyname])-value) < 1e-12, f"{keyname} {row['method']}")
    effects = json.loads((out/"effects.json").read_text())
    for task in TASKS:
        for contrast in effects[task]["raw"].values():
            require(contrast["lo"] == contrast["hi"] == 0., "Unpaired inference")
    print("Synthetic grid matched native, swap, weakest, both translation nulls and paired effects.")


if __name__ == "__main__":
    (ROOT/"work").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT/"work", ignore_cleanup_errors=True) as tmp:
        test_grid(Path(tmp))
