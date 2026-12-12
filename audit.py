"""Independently audit the published primary estimates using only Python's standard library."""
import argparse
import csv
import gzip
import itertools
import json
from pathlib import Path
from statistics import mean

from replay import ROOT, check, supports

TOL = 1e-11


def equal(actual, expected, label):
    check(abs(float(actual)-float(expected)) < TOL, f"{label}: {actual} vs {expected}")


def load_square(root, task, kind):
    with gzip.open(root/"matrices"/f"{task}-k1l1-{kind}.csv.gz", "rt") as f:
        rows = csv.reader(f)
        names = next(rows)[1:]
        return {r[0]: dict(zip(names, map(float, r[1:]), strict=True)) for r in rows}


def conditional(task, policies, a, b):
    """Empirical null from all six permutations and both solutions of each one-anchor fit."""
    p = policies[a][0]
    q, e = policies[b]
    cases = supports(task)
    maps = list(itertools.permutations(range(3)))
    def hit(code, row):
        x, y, answer = row
        return e[3*y+code[p[x]]] == answer
    full = mean(hit(d, r) for d in maps for r in cases)
    one, null = [], []
    for h in range(3):
        aligned = [d for d in maps if d[p[h]] == q[h]]
        check(len(aligned) == 2, "Expected two possible dictionaries")
        best = min(aligned, key=lambda code: sum(i != j for i, j in enumerate(code)))
        for row in cases:
            if row[0] != h:
                one.append(hit(best, row))
                null.extend(hit(d, row) for d in aligned)
    return full, mean(one), mean(null)


def audit(root):
    stats = root/"statistics"
    data = json.loads((root/"policies.json").read_text())
    matches = json.loads((stats/"matched.json").read_text())
    effects = json.loads((stats/"effects.json").read_text())
    with (stats/"metrics.csv").open() as f:
        metrics = list(csv.DictReader(f))
    with (stats/"summary.csv").open() as f:
        summaries = list(csv.DictReader(f))
    for task in ("schedule", "circuit"):
        panel = data[task+"-k1l1"]
        raw = load_square(root, task, "raw")
        translated = load_square(root, task, "translated")
        candidates = [a for a in panel if a.startswith("main.")]
        others = [a for a in panel if a.startswith("panel.") and ".anchor." not in a]
        check((len(candidates), len(others), len(panel)) == (240, 60, 332), "Primary dimensions")
        def select(rows):
            return [r for r in rows if r["task"] == task and r["k"] == r["length"] == "1"
                    and r["panel"] == "unanchored"]
        rows = {r["name"]: r for r in select(metrics)}
        groups = {r["method"]: r for r in select(summaries)}
        check(set(rows) == set(candidates) | {"coding", "protocol"}, "Missing team")
        fields = ("native", "raw", "weakest", "weakest_pair", "replace_planner", "replace_executor",
                  "gap", "translated", "blind", "planner_solo", "executor_solo")
        support = supports(task)
        def blind(a, b):
            return mean(panel[b][1][3*y+m] == ans for m in panel[a][0] for _, y, ans in support)
        for i, row in rows.items():
            p, e = [raw[i][j] for j in others], [raw[j][i] for j in others]
            v = mean(p+e)
            t = mean((translated[i][j]+translated[j][i])/2 for j in others)
            z = mean((blind(i, j)+blind(j, i))/2 for j in others)
            solo = .5 if task == "schedule" else 1/3
            actual = (raw[i][i], v, min(p+e), min((a+b)/2 for a, b in zip(p, e, strict=True)),
                      mean(e), mean(p), raw[i][i]-v, t, z, solo, solo)
            for key, value in zip(fields, actual, strict=True):
                equal(row[key], value, i+" "+key)
        for name, group in groups.items():
            eligible = [r for i, r in rows.items()
                        if (i in candidates if name == "pooled" else name == r["method"])]
            for field in fields:
                equal(group[field], mean(float(r[field]) for r in eligible), name+" "+field)
        for field in ("native", "raw", "gap", "translated"):
            a, b, c, d = [float(groups[n][field]) for n in
                         ("ind-fixed", "shared-fixed", "ind-rotate", "shared-rotate")]
            for key, effect in (("shared", (b+d-a-c)/2), ("rotation", (c+d-a-b)/2),
                                ("interaction", d-b-c+a)):
                equal(effects[task][field][key]["estimate"], effect, field+" "+key)
        both = [(i, j) for i in candidates for j in others if raw[i][i] == raw[j][j] == 1]
        directed = both + [(j, i) for i, j in both]
        m = matches[task]["unanchored"]
        check(m["directed"] == len(directed) and m["lost"] == sum(raw[i][j] < 1 for i, j in directed),
              "Wrong matched denominator or losses")
        if directed:
            values = [conditional(task, panel, i, j) for i, j in directed]
            for col, field in enumerate(("uniform", "one", "one_null")):
                equal(m[field]["estimate"], mean(v[col] for v in values), "Matched "+field)
            equal(m["raw"]["estimate"], mean(raw[i][j] for i, j in directed), "Matched swap")
            equal(m["translated"]["estimate"], mean(translated[i][j] for i, j in directed), "Recovery")
        print(task, len(rows), "team rows and", len(directed), "matched directions verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT/"artifacts")
    audit(parser.parse_args().report)
