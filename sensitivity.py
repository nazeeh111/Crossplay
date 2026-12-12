"""Post hoc checks on the open panel. These do not select or retrain any policy."""
import csv
import gzip
import json
from statistics import mean

import numpy as np

from replay import ROOT, check, supports, verify_files
from uncertainty import interval


def single_view(task, policy):
    """Native pair with one genuine clue and one independently imputed clue."""
    p, e = policy
    requests = supports(task)
    n_y = 3 if task == "schedule" else 6
    planner = mean(e[3*dummy+p[x]] == a for x, _, a in requests for dummy in range(n_y))
    executor = mean(e[3*y+p[dummy]] == a for _, y, a in requests for dummy in range(3))
    bound = .5 if task == "schedule" else 1/3
    check(max(planner, executor) <= bound+1e-12, "Single-view ceiling violated")
    return planner, executor


def views(task, teams):
    result = {}
    focal = [i for i in teams if i.startswith("main.")]
    for arm in ["pooled"]+sorted({i.split(".")[2] for i in focal}):
        members = [i for i in focal if arm == "pooled" or i.split(".")[2] == arm]
        rates = [single_view(task, teams[i]) for i in members]
        seeds = [int(i.split(".")[3]) for i in members]
        check(set(seeds) == set(range(301, 309)), "Missing focal seed")
        result[arm] = {
            key: interval([mean(a[k] for a, s in zip(rates, seeds, strict=True) if s == seed)
                           for seed in sorted(set(seeds))])
            for k, key in enumerate(("planner_clue", "executor_clue"))
        }
    return result


def restrict(rows, group):
    """Keep all seed blocks, including those with no eligible matched teams."""
    n = np.zeros((8, 5))
    values = {k: np.zeros_like(n) for k in ("raw", "uniform", "one", "one_null", "translated")}
    focal, panel = set(), set()
    for row in rows:
        a, b = row["planner"], row["executor"]
        if a.startswith("panel."):
            a, b = b, a
        check(a.startswith("main.") and b.startswith("panel.") and ".anchor." not in b, "Wrong split")
        if group == "no_focal_anchor" and ".anchor." in a:
            continue
        if group == "credit_only" and (".credit." not in a or ".credit." not in b):
            continue
        i, j = int(a.split(".")[3])-301, int(b.split(".")[3])-501
        check(0 <= i < 8 and 0 <= j < 5, "Unexpected seed")
        n[i, j] += 1
        focal.add(a)
        panel.add(b)
        for key in values:
            values[key][i, j] += float(row[key])
    check(n.sum() == 2*len(focal)*len(panel) > 0, "Unbalanced conditional set")
    values["raw_excess"] = values["raw"]-values["uniform"]
    values["one_excess"] = values["one"]-values["one_null"]
    return dict(focal=len(focal), partners=len(panel), directed=int(n.sum()),
                **{key: interval(x, n) for key, x in values.items()})


def run():
    base = ROOT/"artifacts"
    verify_files(base)
    check(json.loads((base/"evaluation.json").read_text())["panel"] == "open", "Public only")
    policies = json.loads((base/"policies.json").read_text())
    matches = json.loads((base/"statistics"/"matched.json").read_text())
    with gzip.open(base/"statistics"/"matched-directions.csv.gz", "rt") as stream:
        all_rows = list(csv.DictReader(stream))
    result = {"scope": "Post hoc. Open panel, one request, one symbol. No parameter updates."}
    for task in ("schedule", "circuit"):
        rows = [r for r in all_rows if r["task"] == task]
        out = {s: restrict(rows, s) for s in ("original", "no_focal_anchor", "credit_only")}
        for key, v in out["original"].items():
            ref = matches[task]["unanchored"][key]
            if isinstance(v, dict):
                check(all(abs(ref[k]-x) < 1e-10 for k, x in v.items()), "Reaggregation error "+key)
            else:
                check(ref == v, "Count error "+key)
        out["imputed"] = views(task, policies[task+"-k1l1"])
        result[task] = out
        print(task, "original interval check passed")
    destination = ROOT/"verification"/"sensitivity.json"
    destination.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    run()
