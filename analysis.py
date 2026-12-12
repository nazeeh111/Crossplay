"""Analyze frozen partner matrices without accessing the trainer or mutating policies."""
import argparse
import csv
import gzip
import itertools
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean

import numpy as np

from games import A, PERMS, TASKS, cases, require, solo
from scoring import withheld
from uncertainty import BOOT_SEED, DRAWS, by_pair, group_sum, interval

ES = ("ind-fixed", "shared-fixed", "ind-rotate", "shared-rotate")
CELLS = ((1, 1), (1, 8), (2, 1), (2, 8))
LIKES = ("credit", "ind-fixed")
METRICS = ("native", "raw", "gap", "translated", "gain", "weakest", "weakest_pair",
           "min_with_new_executor", "min_with_new_planner", "replace_executor", "replace_planner",
           "blind", "planner_solo", "executor_solo", "request_native", "request_swap", "cohort")


def csv_write(path, rows):
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def parse(name):
    if "." not in name:
        return "script", "program", name, 0, 0
    split, family, method, seed, member = name.split(".")
    return split, family, method, int(seed), int(member)


def load_square(folder, prefix, names, kind):
    with gzip.open(folder/"matrices"/f"{prefix}-{kind}.csv.gz", "rt") as f:
        reader = csv.reader(f)
        require(next(reader)[1:] == names, "Column order")
        data = []
        for name, row in zip(names, reader, strict=True):
            require(row[0] == name, "Row order")
            data.append(row[1:])
    matrix = np.asarray(data, dtype=float)
    require(matrix.shape == (len(names), len(names)) and ((matrix >= 0) & (matrix <= 1)).all(),
            "Incorrect score matrix")
    return matrix


def crossed(data, row_ids, col_ids):
    """Per seed-pair mean of a balanced block matrix."""
    counts = group_sum(np.ones_like(data), row_ids, col_ids)
    require(counts.min() == counts.max() > 0, "Unbalanced full grid")
    return group_sum(data, row_ids, col_ids)/counts


def blind_matrix(task, k, senders, receivers):
    # Average over a new independent uniform sender input, for each actual request.
    # This keeps a collapsed sender's marginal, and can be evaluated exactly.
    rows = cases(task)
    hits = np.array([[sum(e[3*y+m] == a for _, y, a in rows)/len(rows)
                      for m in A] for e in receivers])
    freq = np.array([[s.count(m)/3 for m in A] for s in senders])
    return (freq @ hits.T)**k


def cohort_values(names, matrix):
    groups = defaultdict(list)
    for i, name in enumerate(names):
        groups[parse(name)[:4]].append(i)
    return {i: float((matrix[i, ids].mean()+matrix[ids, i].mean())/2)
            for ids in groups.values() for i in ids}


def slice_scores(task, k, names, native, raw, post, blind, focal, partners, cohort):
    """Return individual rows and arrays retaining the partner axis."""
    def both(m):
        return m[np.ix_(focal, partners)], m[np.ix_(partners, focal)].T

    out, incoming = both(raw)
    swapped = (out+incoming)/2
    cal = sum(both(post))/2
    sp = native[focal, None]
    minimum = np.minimum(out.min(1), incoming.min(1))
    pairs = dict(native=sp+np.zeros_like(swapped), raw=swapped, gap=sp-swapped, translated=cal,
                 gain=cal-swapped, replace_executor=out, replace_planner=incoming,
                 blind=sum(both(blind))/2,
                 request_swap=(out**(1/k)+incoming**(1/k))/2)
    rates = {metric: m.mean(1) for metric, m in pairs.items()}
    rates.update(weakest=minimum, weakest_pair=swapped.min(1), min_with_new_executor=out.min(1),
                 min_with_new_planner=incoming.min(1), request_native=native[focal]**(1/k),
                 cohort=[cohort[i] for i in focal],
                 planner_solo=[solo(cases(task), 0)**k]*len(focal),
                 executor_solo=[solo(cases(task), 1)**k]*len(focal))
    rows = []
    for j, index in enumerate(focal):
        name = names[index]
        _, family, method, seed, member = parse(name)
        rows.append(dict(method=method, family=family, seed=seed, member=member, name=name,
                         **{x: float(rates[x][j]) for x in METRICS}))
    return rows, pairs


def summarize(prefix, names, focal, partners, rows, pairs):
    fblocks = [parse(names[i])[3] for i in focal]
    pblocks = [parse(names[j])[3] for j in partners]
    blocks = {}
    report = {**prefix, "n_focal": len(focal), "n_partners": len(partners),
              "focal_seeds": len(set(fblocks)), "partner_seeds": len(set(pblocks))}
    for metric in METRICS:
        if metric in pairs:
            block = crossed(pairs[metric], fblocks, pblocks)
        else:
            block = np.array([mean(r[metric] for r in rows if r["seed"] == s)
                              for s in sorted(set(fblocks))])[:, None]
        blocks[metric] = block
        ci = interval(block)
        report[metric] = ci["estimate"]
        for suffix in ("lo", "hi"):
            report[metric+"_"+suffix] = ci[suffix] if block.size > 1 else None
    return report, blocks


@lru_cache(None)
def partial_record(task, p, q, e):
    """Both native teams must be perfect. The anchor null never sees an executor action."""
    require(p in PERMS and q in PERMS, "A non-injective perfect sender is impossible")
    fixed = sum(a == b for a, b in zip(p, q, strict=True))
    kind = {3: "identical", 1: "transposition", 0: "cycle"}[fixed]
    # Only invalid native messages can invoke an unconstrained scheduling response.
    c = sum(e[3*y+q[y]] != y for y in A) if task == "schedule" else 0
    scores = withheld(task, (p, e), (q, e))
    return kind, mean(scores), .5+c/24, 1/3+c/18


def matched(task, names, teams, raw, post, focal, panel, save_rows=None):
    """Complete native-competence match. Keep the denominator in the bootstrap."""
    good = raw.diagonal() == 1
    mask = good[focal, None] & good[None, panel]
    selected = int(mask.sum())
    outcome = dict(focal=int(good[focal].sum()), partners=int(good[panel].sum()),
                   paired=selected, directed=2*selected)
    if not selected:
        return {**outcome, "raw": None}
    fblocks = [parse(names[i])[3] for i in focal]
    pblocks = [parse(names[j])[3] for j in panel]
    records = defaultdict(list)
    data = {m: np.zeros(mask.shape) for m in ("raw", "translated", "one", "one_null", "uniform",
                                               "replace_executor", "replace_planner", "identical")}
    failures = 0
    for i, j in zip(*np.where(mask), strict=True):
        a, b = focal[i], panel[j]
        data["replace_executor"][i, j] = raw[a, b]
        data["replace_planner"][i, j] = raw[b, a]
        for frm, to in ((a, b), (b, a)):
            source, target = names[frm], names[to]
            p = tuple(teams[source][0])
            q, e = map(tuple, teams[target])
            kind, part, baseline, uniform = partial_record(task, p, q, e)
            r, s = float(raw[frm, to]), float(post[frm, to])
            require(s == 1 and (r == 1) == (kind == "identical"), "Calibration invariant")
            failures += int(r < 1)
            record = dict(raw=r, translated=s, one=part, one_null=baseline, uniform=uniform,
                          identical=float(kind == "identical"))
            records[kind].append(record)
            for metric, v in record.items():
                data[metric][i, j] += v/2
            if save_rows is not None:
                save_rows.append(dict(task=task, planner=source, executor=target, code=kind, **record))
    outcome["lost"] = failures
    outcome["by_code"] = {kind: dict(directed=len(rows), **{
        field: mean(row[field] for row in rows) for field in rows[0]}) for kind, rows in records.items()}
    data.update(one_excess=data["one"]-data["one_null"], raw_excess=data["raw"]-data["uniform"],
                gain=data["translated"]-data["raw"])
    for metric, scores in data.items():
        outcome[metric] = by_pair(scores, fblocks, pblocks, mask)
    return outcome


def effects(blocks, task):
    """Common resamples for all paired differences. 2x2 and projection controls."""
    def at(m, metric, k=1, length=1, panel="unanchored"):
        return blocks[task, k, length, panel, m][metric]
    out = {}
    for field in ("raw", "native", "gap", "translated"):
        a, b, c, d = [at(m, field) for m in ES]
        projected = at("project-fixed", field)
        out[field] = {label: interval(value) for label, value in {
            "shared_fixed": b-a, "shared_rotating": d-c, "shared": (b-a+d-c)/2,
            "rotation": (c-a+d-b)/2, "interaction": d-c-b+a,
            "common_update": projected-a, "shared_vs_projected": b-projected,
            "credit_vs_terminal": at("credit", field)-at("terminal", field),
            "population_vs_credit": at("population", field)-at("credit", field),
            "anchor_vs_credit": at("anchor", field)-at("credit", field),
            "anchor_vs_credit_anchored": at("anchor", field, panel="anchored")-
                                           at("credit", field, panel="anchored"),
        }.items()}
    out["length"] = {}
    for k, method, field in itertools.product((1, 2), ("ind-fixed", "shared-fixed", "terminal",
                                                      "credit", "masked"), ("native", "raw")):
        left = at("terminal" if method == "masked" else method, field, k)[:4]
        right = at(method, field, k, 8)
        require(left.shape == right.shape == (4, 5), "Mismatched length blocks")
        out["length"][f"k{k}.{method}.{field}"] = dict(
            short=float(left.mean()), long=float(right.mean()), **interval(right-left))
        if method == "masked":
            out["length"][f"k{k}.mask_effect.{field}"] = interval(right-at("terminal", field, k, 8))
    return out


def analyze(folder):
    policies = json.loads((folder/"policies.json").read_text())
    all_metrics, summary, seed_rows, conditional, matches = [], [], [], [], {}
    blocks = {}
    for task, (k, length) in itertools.product(TASKS, CELLS):
        prefix = f"{task}-k{k}l{length}"
        teams = policies[prefix]
        names = sorted(teams)
        roles = [parse(n) for n in names]
        raw, post = [load_square(folder, prefix, names, field) for field in ("raw", "translated")]
        native = raw.diagonal()
        blind = blind_matrix(task, k, *zip(*(teams[n] for n in names), strict=True))
        cohort = cohort_values(names, raw)
        learned = [i for i, tag in enumerate(roles) if tag[0] == "main"]
        anchors = [i for i, tag in enumerate(roles) if tag[0] == "panel" and tag[2] == "anchor"]
        primary = [i for i, tag in enumerate(roles) if tag[0] == "panel" and tag[2] in LIKES]
        require(len(primary) == 60 and len(anchors) == 30, "Incomplete replacement panel")
        panels = dict(unanchored=primary, anchored=anchors)
        main = k == length == 1
        if main:
            panels.update({name: [i for i in primary if roles[i][field] == name]
                           for field, values in ((1, ("gated", "product")), (2, LIKES)) for name in values})
            matches[task] = {kind: matched(task, names, teams, raw, post, learned, indices,
                                           conditional if kind == "unanchored" else None)
                             for kind, indices in panels.items()}
            matches[task]["methods"] = {m: matched(task, names, teams, raw, post,
                [i for i in learned if roles[i][2] == m], primary) for m in sorted({roles[i][2] for i in learned})}
        groups = defaultdict(list)
        for i, (split, _, method, _, _) in enumerate(roles):
            if split != "panel":
                groups[method].append(i)
        groups["pooled"] = learned
        for stratum, partners in panels.items():
            for method, focal in groups.items():
                rows, values = slice_scores(task, k, names, native, raw, post, blind, focal, partners, cohort)
                common = dict(task=task, k=k, length=length, panel=stratum)
                rec, group = summarize(dict(**common, method=method), names, focal, partners, rows, values)
                summary.append(rec)
                blocks[task, k, length, stratum, method] = group
                if method != "pooled" and stratum in ("unanchored", "anchored"):
                    all_metrics.extend({**common, **r} for r in rows)
                    for seed in sorted({r["seed"] for r in rows}):
                        seed_rows.append(dict(**common, method=method, seed=seed, **{
                            x: mean(r[x] for r in rows if r["seed"] == seed) for x in METRICS}))
        print("Analyzed", prefix, flush=True)
    folder = folder/"statistics"
    folder.mkdir(exist_ok=True)
    csv_write(folder/"metrics.csv", all_metrics)
    csv_write(folder/"summary.csv", summary)
    csv_write(folder/"seeds.csv", seed_rows)
    save(folder/"matched.json", matches)
    save(folder/"effects.json", {task: effects(blocks, task) for task in TASKS})
    save(folder/"bootstrap.json", dict(resamples=DRAWS, seed=BOOT_SEED, numpy=np.__version__))
    if conditional:
        with (folder/"matched-directions.csv.gz").open("wb") as out:
            columns = list(conditional[0])
            out.write(gzip.compress((",".join(columns)+"\n"+"".join(
                ",".join(str(r[c]) for c in columns)+"\n" for r in conditional)).encode(), mtime=0))
    return matches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("open", "sealed"))
    parser.add_argument("--folder", type=Path, default=Path("work/study"))
    args = parser.parse_args()
    from campaign import work_path
    from checkpoints import verify_bundle
    path = work_path(args.folder)/args.stage/"report"
    verify_bundle(path, args.stage)
    analyze(path)
