"""From an empty work directory to a verified open or private research report."""
import argparse
import csv
import os
import time
from pathlib import Path

from analysis import analyze
from campaign import EPISODES, ROOT, read, run, verify, work_path, write
from countdown import run as countdown
from evaluation import evaluate
from games import validate, require
from probes import run as probes
from replay import replay
from train import digest

MEASURES = ("analysis.py", "checkpoints.py", "evaluation.py", "horizon.py", "probes.py",
            "replay.py", "scoring.py", "uncertainty.py", "DESIGN.md")


def seal_analysis(folder):
    paths = {name: digest(ROOT/name) for name in MEASURES}
    seal = folder/"measures.json"
    if seal.exists():
        require(read(seal) == paths, "Analysis code changed since lock")
    else:
        require(not any((folder/s/"seeds.json").exists() for s in ("open", "sealed")),
                "Analysis lock must precede panel generation. Use a fresh folder.")
        write(seal, paths)
    return paths


def costs(out):
    info, rows = {}, []
    with (out/"models"/"runs.csv").open(newline="") as fp:
        for row in csv.DictReader(fp):
            rows.append((row["split"], int(row["calls"]), int(row["logical_outputs"]),
                         float(row["seconds"]), float(row["cpu"])))
    for name in ("pilot", "tuning"):
        inputs = read(out/"models"/(name+".json")).values()
        if name == "tuning":
            inputs = [trial for trialset in inputs for trial in trialset["trials"]]
        for r in inputs:
            rows.append((name, r["episodes"], 2*r["episodes"], r["seconds"], r["cpu"]))
    for group in ("pilot", "tuning", "main", "panel", "total"):
        items = [r for r in rows if group == "total" or r[0] == group]
        info[group] = dict(runs=len(items), terminal_calls=sum(r[1] for r in items),
                           logical_outputs=sum(r[2] for r in items),
                           elapsed_s=sum(r[3] for r in items), cpu_s=sum(r[4] for r in items))
    require(info["total"]["runs"] == 358 and info["total"]["terminal_calls"] == 358*EPISODES,
            "Training cost mismatch")
    info["pretraining"] = {k: {m: r[m] for m in ("windows", "seconds", "cpu")}
                           for k, r in read(out/"models"/"pretraining.json").items()}
    info["evaluation_including_export"] = {k: read(out/"evaluation.json")[k]
                                            for k in ("pairs", "seconds", "cpu")}
    for label in ("analysis", "probe"):
        info[label] = read(out.parent/(label+"-time.json"))
    return info


def checksums(out):
    """Only the sealed evaluator and the explicit public-packaging step call this."""
    hashes = {p.relative_to(out).as_posix(): digest(p) for p in sorted(out.rglob("*"))
              if p.is_file() and p.name != ".DS_Store" and p != out/"sha256.json"}
    write(out/"sha256.json", hashes)


def finish(root, stage):
    plan = seal_analysis(root)
    verify(root)
    run(root, stage)
    out = evaluate(root, stage)
    write(out/"measures.json", plan)
    start, cpu = time.perf_counter(), time.process_time()
    analyze(out)
    write(out.parent/"analysis-time.json", dict(seconds=time.perf_counter()-start,
                                               cpu=time.process_time()-cpu))
    probes(out, stage)
    write(out/"cost.json", costs(out))
    require(seal_analysis(root) == plan, "Analysis changed during evaluation")
    require(read(out/"evaluation.json")["seals"] == [verify(root), verify(root, root/stage)],
            "Training or evaluation changed")
    checksums(out)
    replay(out, weights=True, stage=stage)
    print("Verified", stage, "report", out.relative_to(ROOT), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("work/study"))
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--sealed", action="store_true", help="Use a fresh private panel instead of open seeds")
    args = parser.parse_args()
    os.umask(0o077)
    root = work_path(args.folder)
    validate()
    if args.pilot_only:
        run(root, "pilot")
        return
    seal_analysis(root)
    countdown(work_path(root/"countdown"))
    run(root, "train")
    finish(root, "sealed" if args.sealed else "open")


if __name__ == "__main__":
    main()
