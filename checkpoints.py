"""Export frozen FP32 tensors only. Live optimizer state and private panels stay in work/."""
import argparse
import csv
import gzip
import itertools
import json
import time
from collections import defaultdict

import numpy as np
import torch as t

from campaign import (CELLS, FAMILIES, GRID, OPEN_SEEDS, PANEL_METHODS, STEPS,
                      jobs, read, sources, specification, verify, work_path, write)
from games import ROOT, TASKS, require
from lm import prompts
from scoring import scripts
from train import ARMS, N, digest, logits


def label(split, family, method, seed, member):
    return f"{split}.{family}.{method}.{seed}.{member}"


def key(task, k, length):
    return f"{task}-k{k}l{length}"


def table_id(task, k, length, split, family, method):
    return f"{key(task, k, length)}-{split}-{family}-{method}"


def load_run(path):
    return t.load(path, weights_only=True, map_location="cpu")


def inventory(root, target):
    """Return full end-of-training weights, not the Adam moments or RNG state."""
    runs = defaultdict(list)
    log = []
    for base, split in ((root, "main"), (target, "panel")):
        for path in sorted((base/"runs").glob("*.pt")):
            ck = load_run(path)
            cfg = ck["config"]
            task, k, length, family, method, seed = [
                cfg[f] for f in ("task", "k", "length", "family", "method", "seed")]
            group = table_id(task, k, length, split, family, method)
            runs[group].append((seed, ck["w"].numpy()))
            p2, e2, cross = (ck["noise"]/ck["step"]).tolist()
            log.append(dict(group=group, split=split, task=task, family=family, method=method,
                            seed=seed, lr=cfg["lr"], k=k, length=length, steps=ck["step"],
                            calls=ck["episodes"], logical_outputs=ck["episodes"]*k*(length+1),
                            seconds=ck["seconds"], cpu=ck["cpu"], p2=p2, e2=e2, cross=cross,
                            curve=ck["log"]))
    return runs, log


def make_bundle(root, stage):
    """Choose the destination from the verified panel type, never a caller-supplied output."""
    require(stage in ("open", "sealed"), "Invalid panel")
    target = root/stage
    seeds = read(target/"seeds.json")
    if stage == "open":
        require(seeds == list(OPEN_SEEDS), "Only predeclared open seeds may be exported")
    else:
        require(len(set(seeds)) == len(seeds) == len(OPEN_SEEDS) and min(seeds) >= 10**7,
                "Unexpected private seed")
    seals = [verify(root), verify(root, target)]
    out = work_path(target/"report")
    models = work_path(out/"models")
    start = time.perf_counter()
    runs, log = inventory(root, target)
    groups = {}
    for name, entries in sorted(runs.items()):
        entries.sort(key=lambda r: r[0])
        ids, weights = zip(*entries, strict=True)
        groups[name] = list(ids)
        np.savez_compressed(models/(name+".npz"), weights=np.stack(weights))
    np.savez_compressed(models/"bases.npz", **{f: load_run(root/(f+".pt")).numpy() for f in FAMILIES})
    write(models/"pilot.json", read(root/"pilot.json"))
    write(models/"tuning.json", read(root/"tuning.json"))
    write(models/"pretraining.json", {f: read(root/(f+".json")) for f in FAMILIES})
    with (models/"runs.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(log[0])[:-1], extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(log)
    # The trajectory is the mean of factual rollouts (all candidates for ES).
    with gzip.GzipFile(filename="", fileobj=(models/"curves.csv.gz").open("wb"),
                       mode="wb", mtime=0) as gz:
        gz.write(("group,seed,"+",".join(str(i+1) for i in range(STEPS))+"\n").encode())
        for r in log:
            gz.write((r["group"]+","+str(r["seed"])+","+",".join(map(str, r["curve"]))+"\n").encode())
    meta = dict(panel=stage, seeds=seeds, seals=seals, design=specification(),
                groups=groups, sources=sources(), torch=str(t.__version__), numpy=np.__version__)
    meta["files"] = {p.name: digest(p) for p in sorted(models.iterdir()) if p.name != "manifest.json"}
    write(models/"manifest.json", meta)
    verify_bundle(out, stage)
    require(seals == [verify(root), verify(root, target)], "Checkpoint changed during export")
    write(target/"export-time.json", dict(seconds=time.perf_counter()-start))
    return out


def verify_bundle(out, stage="open"):
    models = out/"models"
    meta = read(models/"manifest.json")
    require(meta["panel"] == stage and meta["sources"] == sources(), "Wrong panel or scoring code")
    require(meta["design"] == specification(), "Design mismatch")
    seeds = meta["seeds"]
    require((stage == "open" and seeds == list(OPEN_SEEDS)) or
            (stage == "sealed" and len(seeds) == len(set(seeds)) == len(OPEN_SEEDS)
             and min(seeds) >= 10**7), "Panel seeds do not match")
    actual = {p.name: digest(p) for p in sorted(models.iterdir()) if p.name != "manifest.json"}
    require(meta["files"] == actual, "Weight archive digest mismatch")
    choices = read(models/"tuning.json")
    expected = defaultdict(list)
    for split, panel in (("main", ()), ("panel", seeds)):
        for task, seed, method, _, _, k, length, family in jobs(choices, panel):
            expected[table_id(task, k, length, split, family, method)].append(seed)
    require(meta["groups"] == {k: sorted(v) for k, v in expected.items()}, "Incomplete weight grid")
    expected_files = {n+".npz" for n in expected} | {
        "bases.npz", "tuning.json", "pretraining.json", "runs.csv", "curves.csv.gz", "pilot.json"}
    require(set(actual) == expected_files, "Unrecognized archive member")
    return meta


def arrays(out, meta, task, k, length, split, family, method):
    name = table_id(task, k, length, split, family, method)
    ids = meta["groups"][name]
    with np.load(out/"models"/(name+".npz"), allow_pickle=False) as bundle:
        w = bundle["weights"]
    require(w.dtype == np.float32 and w.shape[:3] == (len(ids), 2, N)
            and np.isfinite(w).all(), "Invalid archived tensor")
    return [(label(split, family, method, seed, member), t.from_numpy(w[i, :, member]))
            for i, seed in enumerate(ids) for member in range(N)]


def weights(out, meta, task, k, length):
    main = ARMS if (k, length) == (1, 1) else GRID+(("masked",) if length == 8 else ())
    for method in main:
        yield "gated", arrays(out, meta, task, k, length, "main", "gated", method)
    # Partners trained on single requests are also tested in the longer cells.
    for family in FAMILIES:
        for method in PANEL_METHODS:
            yield family, arrays(out, meta, task, 1, 1, "panel", family, method)


def from_weights(out, stage="open"):
    meta = verify_bundle(out, stage)
    tables = {}
    for task, (k, length) in itertools.product(TASKS, CELLS):
        teams = scripts(task, length)
        inputs = prompts(task)
        for family, runs in weights(out, meta, task, k, length):
            for name, w in runs:
                p, e = logits(w[:, None], inputs, family)
                teams[name] = [p[0].argmax(-1).tolist(), e[0].argmax(-1).tolist()]
        tables[key(task, k, length)] = dict(sorted(teams.items()))
    # Normalize script tuples and integer scalars to the public JSON representation.
    return json.loads(json.dumps(tables))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("open", "sealed"))
    parser.add_argument("--folder", default="work/study")
    args = parser.parse_args()
    folder = make_bundle(work_path(args.folder), args.stage)
    print("Verified export in", folder.relative_to(ROOT))
