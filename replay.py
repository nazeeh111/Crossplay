"""Independent score replay, including every trace and both wide matrices.

Default: only the Python standard library. Pass --weights to re-decode the
archived FP32 models before scoring. No training or network access.
"""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ALPHABET = range(3)
CODES = list(itertools.permutations(ALPHABET))
CELLS = ((1, 1), (1, 8), (2, 1), (2, 8))


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def supports(task):
    rows = []
    for x in ALPHABET:
        for y in range(3 if task == "schedule" else 6):
            if task == "schedule":
                if x == y:
                    continue
                target, = set(ALPHABET) - {x, y}
            else:
                target, = (i for i, lamp in enumerate(CODES[y]) if lamp == x)
            rows.append([x, y, target])
    return rows


def verify_cell(folder, task, k, length, teams, destination=None):
    rows = supports(task)
    name = f"{task}-k{k}l{length}"
    labels = sorted(teams)
    frozen = {n: tuple(map(tuple, teams[n])) for n in labels}
    for p, e in frozen.values():
        check(len(p) == 3 and len(e) == (9 if task == "schedule" else 18)
              and all(type(a) is int and a in ALPHABET for a in p+e), name+" alphabet")

    @lru_cache(None)
    def independent(p, q, e):
        code = min(CODES, key=lambda c: (sum(c[p[x]] != q[x] for x in ALPHABET), c))
        trace = ["".join(map(str, code))]
        values = []
        for mapping in (ALPHABET, code):
            acts = [e[3*y+mapping[p[x]]] for x, y, _ in rows]
            hits = [int(action == item[2]) for action, item in zip(acts, rows, strict=True)]
            values.append((sum(hits)/len(rows))**k)
            trace.extend(("".join(map(str, acts)), "".join(map(str, hits))))
        return values, trace

    with ExitStack() as opened:
        def reader(suffix):
            return csv.reader(opened.enter_context(gzip.open(
                folder/"matrices"/f"{name}-{suffix}.csv.gz", "rt", newline="")))

        saved = [reader("raw"), reader("translated")]
        events = reader("traces")
        check(next(events) == ["planner", "executor", "dictionary", "actions", "hits",
                               "translated_actions", "translated_hits"], name+" trace header")
        outputs = []
        for saved_csv, kind in zip(saved, ("raw", "translated"), strict=True):
            header = ["planner / executor", *labels]
            check(next(saved_csv) == header, name+" order")
            if destination:
                target = opened.enter_context((destination/f"{name}-{kind}.csv").open("w", newline=""))
                outputs.append(csv.writer(target, lineterminator="\n"))
                outputs[-1].writerow(header)
        for a in labels:
            generated = [[a], [a]]
            for b in labels:
                scores, trace = independent(frozen[a][0], *frozen[b])
                check(next(events) == [a, b, *trace], f"Trace mismatch {name} {a} {b}")
                for record, score in zip(generated, scores, strict=True):
                    record.append(str(score))
            for idx, record in enumerate(generated):
                check(next(saved[idx]) == record, f"Score mismatch {name} {a} {idx}")
                if outputs:
                    outputs[idx].writerow(record)
        check(all(next(r, None) is None for r in saved+[events]), name+" extra records")
    return len(labels)**2


def verify_files(folder):
    manifest = folder/"sha256.json"
    expected = json.loads(manifest.read_text())
    actual = {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(folder.rglob("*")) if p.is_file() and p != manifest and p.name != ".DS_Store"}
    check(expected == actual, "Artifact hash mismatch")


def replay(folder, weights=False, destination=None, stage="open", check_hashes=True):
    if check_hashes:
        verify_files(folder)
    meta = json.loads((folder/"evaluation.json").read_text())
    check(meta["panel"] == stage, "Wrong panel")
    policies = json.loads((folder/"policies.json").read_text())
    if weights:
        from checkpoints import from_weights, verify_bundle
        check(verify_bundle(folder, stage)["seals"] == meta["seals"], "Different checkpoint seals")
        decoded = from_weights(folder, stage)
        check(decoded == policies, "Archived greedy policy differs from weight decoding")
        policies = decoded
    if destination:
        destination.mkdir(parents=True, exist_ok=True)
    count = {}
    for task in ("schedule", "circuit"):
        check(meta["order"][task] == supports(task), "Incorrect task support")
        for k, length in CELLS:
            name = f"{task}-k{k}l{length}"
            count[name] = verify_cell(folder, task, k, length, policies[name], destination)
            print(name, count[name], "ordered pairs verified", flush=True)
    total = sum(count.values())
    check(set(count) == set(policies) and count == meta["cells"] and total == meta["pairs"], "Grid mismatch")
    if check_hashes:
        verify_files(folder)
    print(f"Recomputed {total:,} raw and {total:,} translated scores. All actions and hits match.")
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", action="store_true")
    parser.add_argument("--write", type=Path, help="Write uncompressed wide matrices under work/")
    parser.add_argument("--study", type=Path, help="Use work/<run> instead of bundled artifacts")
    parser.add_argument("--sealed", action="store_true", help="Replay only the private study panel")
    args = parser.parse_args()
    for path in (args.study, args.write):
        if path:
            check(path.resolve().is_relative_to(ROOT/"work") and path.resolve() != ROOT/"work",
                  "Choose a subdirectory of work/")
    check(not args.sealed or args.study is not None, "A sealed replay needs a private study directory")
    panel = "sealed" if args.sealed else "open"
    folder = args.study/panel/"report" if args.study else ROOT/"artifacts"
    replay(folder, args.weights, args.write, panel)
