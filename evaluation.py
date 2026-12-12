"""Enumerate ordered pairs, export action traces and validate checkpoint seals."""
import argparse
import csv
import gzip
import io
import time
from contextlib import contextmanager
from functools import lru_cache

from campaign import CELLS, verify, work_path, write
from checkpoints import from_weights, key, make_bundle, verify_bundle
from games import TASKS, cases, require
from scoring import evaluate_pair


@contextmanager
def compressed(path):
    """Deterministic gzip headers let identical runs produce identical archives."""
    with path.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0, compresslevel=6) as gz:
            with io.TextIOWrapper(gz, encoding="utf-8", newline="") as text:
                yield csv.writer(text, lineterminator="\n")


def matrix(folder, task, k, length, teams):
    prefix = key(task, k, length)
    names = sorted(teams)
    frozen = {name: tuple(map(tuple, teams[name])) for name in names}

    @lru_cache(None)
    def pair(p, target):
        # The source executor cannot affect this direction.
        return evaluate_pair(task, (p, target[1]), target, k)

    with (compressed(folder/(prefix+"-raw.csv.gz")) as raw,
          compressed(folder/(prefix+"-translated.csv.gz")) as post,
          compressed(folder/(prefix+"-traces.csv.gz")) as traces):
        for writer in (raw, post):
            writer.writerow(["planner / executor", *names])
        traces.writerow(["planner", "executor", "dictionary", "actions", "hits",
                         "translated_actions", "translated_hits"])
        for name in names:
            p = frozen[name][0]
            before, after = [name], [name]
            for other in names:
                a, b, code = pair(p, frozen[other])
                before.append(a[0])
                after.append(b[0])
                traces.writerow([name, other, code, *a[1:], *b[1:]])
            raw.writerow(before)
            post.writerow(after)
    return len(names)**2


def evaluate(root, stage):
    """No path for routing sealed evaluations to a public output directory."""
    start, cpu = time.perf_counter(), time.process_time()
    target = root/stage
    require(stage in ("open", "sealed"), "Unknown panel")
    seals = [verify(root), verify(root, target)]
    out = make_bundle(root, stage)
    tables = from_weights(out, stage)
    folder = work_path(out/"matrices")
    write(out/"policies.json", tables)
    count = {}
    for task in TASKS:
        for k, length in CELLS:
            cell = key(task, k, length)
            count[cell] = matrix(folder, task, k, length, tables[cell])
            print("Scored", cell, count[cell], flush=True)
    require(seals == [verify(root), verify(root, target)] == verify_bundle(out, stage)["seals"],
            "A checkpoint changed during evaluation")
    details = dict(panel=stage, seals=seals, cells=count, pairs=sum(count.values()),
                   order={task: cases(task) for task in TASKS},
                   seconds=time.perf_counter()-start, cpu=time.process_time()-cpu)
    write(out/"evaluation.json", details)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("open", "sealed"))
    parser.add_argument("--folder", default="work/study")
    args = parser.parse_args()
    evaluate(work_path(args.folder), args.stage)
