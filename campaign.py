"""Gated, resumable CPU study. A new panel can only be built after a valid freeze."""
import argparse
import json
import secrets
import time
from itertools import permutations
from pathlib import Path
from statistics import mean

import torch as t

from games import ROOT, TASKS, require, validate
from lm import FAMILIES, pretrain
from scoring import evaluate_pair
from train import ARMS, B, CONTROL, ES, N, POP, digest, greedy, save, self_test, train

STEPS = 120
PILOT = 110
TUNE = (111, 112)
SEEDS = tuple(range(301, 309))
OPEN_SEEDS = tuple(range(501, 506))
PANEL_METHODS = ("credit", "ind-fixed", "anchor")
GRID = ("ind-fixed", "shared-fixed", "credit", "terminal")
CELLS = ((1, 1), (1, 8), (2, 1), (2, 8))
SOURCES = ("games.py", "coding_agent.py", "scoring.py", "lm.py", "train.py", "campaign.py")
EPISODES = STEPS * N * POP * B


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def work_path(folder):
    directory = Path(folder).resolve()
    require(directory.is_relative_to(ROOT/"work") and directory != ROOT/"work",
            "Keep training and private panels in a subdirectory of work/")
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    return directory


def sources():
    return {name: digest(ROOT/name) for name in SOURCES}


def bases(root):
    for family in FAMILIES:
        path = root/(family+".pt")
        meta = path.with_suffix(".json")
        if not meta.exists():
            start, cpu = time.perf_counter(), time.process_time()
            w, info = pretrain(family)
            save(path, w)
            write(meta, dict(**info, seconds=time.perf_counter()-start, cpu=time.process_time()-cpu,
                             sha256=digest(path), lm=digest(ROOT/"lm.py")))
        info = read(meta)
        require(info["sha256"] == digest(path) and info["lm"] == digest(ROOT/"lm.py"),
                "Pretraining cache mismatch")


def pilot(root):
    fixture = validate()
    bases(root)
    result = {}
    for task in TASKS:
        ck = train(root/"pilot", root/"gated.pt", task, PILOT, "credit", STEPS, .012)
        teams = greedy(ck)
        rates = self_test(ck)
        swaps = []
        for i, j in permutations(range(N), 2):
            if rates[i] != 1 or rates[j] != 1 or teams[i][0] == teams[j][0]:
                continue
            raw, calibrated, code = evaluate_pair(task, teams[i], teams[j])
            if raw[0] <= .5 and calibrated[0] == 1:
                swaps.append(dict(planner=i, executor=j, raw=raw[0], translated=calibrated[0],
                                  dictionary=code))
        result[task] = dict(fixture=fixture[task]["matrix"], teams=teams, self_play=rates,
                            witnesses=swaps, episodes=ck["episodes"], seconds=ck["seconds"],
                            cpu=ck["cpu"])
        print("Pilot", task, rates, swaps, flush=True)
    write(root/"pilot.json", result)
    require(all(result[task]["witnesses"] for task in TASKS), "Pilot failed. Do not scale.")


def tune(root):
    choices = {}
    for task in TASKS:
        for method in ("terminal", "credit"):
            trials = []
            for lr in (.006, .012, .024):
                for seed in TUNE:
                    ck = train(root/"tune"/str(lr), root/"gated.pt", task, seed, method, STEPS, lr)
                    trials.append(dict(lr=lr, seed=seed, self_play=self_test(ck), seconds=ck["seconds"],
                                       episodes=ck["episodes"], cpu=ck["cpu"]))
            best = max((.006, .012, .024), key=lambda r: mean(
                v for x in trials if x["lr"] == r for v in x["self_play"]))
            choices[task+"."+method] = dict(lr=best, trials=trials)
            print("Tuned", task, method, best, flush=True)
    write(root/"tuning.json", choices)
    return choices


def jobs(choices, panel=()):
    def job(task, seed, method, k=1, length=1, family="gated"):
        key = "terminal" if method in ("terminal", "masked") else "credit"
        lr = .026 if method in ES+(CONTROL,) else choices[task+"."+key]["lr"]
        return task, seed, method, STEPS, lr, k, length, family

    for task in TASKS:
        if panel:
            for seed in panel:
                for family in FAMILIES:
                    for method in PANEL_METHODS:
                        yield job(task, seed, method, family=family)
        else:
            for seed in SEEDS:
                for method in ARMS:
                    yield job(task, seed, method)
                if seed in SEEDS[:4]:
                    for k, length in CELLS[1:]:
                        for method in GRID:
                            yield job(task, seed, method, k, length)
                        if length == 8:
                            yield job(task, seed, "masked", k, length)


def specification():
    return dict(pilot=PILOT, tuning=list(TUNE), seeds=list(SEEDS), steps=STEPS,
                arms=list(ARMS), panel_methods=list(PANEL_METHODS), panel_families=list(FAMILIES),
                open_seeds=list(OPEN_SEEDS), cells=[list(c) for c in CELLS], grid=list(GRID),
                score_calls_per_run=EPISODES)


def manifest(root, target):
    paths = [*root.glob("*.pt"), root/"pilot.json", root/"tuning.json",
             *(root/(family+".json") for family in FAMILIES)]
    files = {p.name: digest(p) for p in sorted(paths)}
    runs = {p.name: digest(p) for p in sorted((target/"runs").glob("*.pt"))}
    doc = dict(sources=sources(), inputs=files, runs=runs, design=specification())
    if target != root:
        doc.update(parent=digest(root/"freeze.json"), panel=digest(target/"seeds.json"))
    return doc


def verify(root, target=None):
    target = target or root
    seal = target/"freeze.json"
    require(read(seal) == manifest(root, target), "Freeze mismatch")
    panel = read(target/"seeds.json") if target != root else []
    actual = []
    for f in sorted((target/"runs").glob("*.pt")):
        ck = t.load(f, weights_only=True)
        cfg = ck["config"]
        require(ck["episodes"] == EPISODES and len(ck["log"]) == STEPS, "Wrong run budget")
        actual.append((cfg["task"], cfg["seed"], cfg["method"], ck["step"], cfg["lr"],
                       cfg["k"], cfg["length"], cfg["family"]))
    require(sorted(actual) == sorted(jobs(read(root/"tuning.json"), panel)), "Wrong run grid")
    return digest(seal)


def execute(root, target, choices, seeds=()):
    schedule = list(jobs(choices, seeds))
    require(len(schedule) * EPISODES <= (9_000_000 if seeds else 38_000_000), "Score budget")
    for i, spec in enumerate(schedule, 1):
        train(target/"runs", root/(spec[-1]+".pt"), *spec)
        if i == 1 or i % 5 == 0 or i == len(schedule):
            print(i, "of", len(schedule), spec[0], spec[2], flush=True)
    if seeds:
        verify(root)
    write(target/"freeze.json", manifest(root, target))
    print("Frozen", len(schedule), "runs", verify(root, target), flush=True)


def run(root, stage):
    if stage in ("pilot", "tune", "train"):
        if (root/"freeze.json").exists():
            print("Already frozen", verify(root))
            return
        pilot(root)
        if stage == "pilot":
            return
        choices = tune(root)
        if stage == "train":
            execute(root, root, choices)
        return
    verify(root)
    require(stage in ("open", "sealed"), "Unknown stage")
    target = work_path(root/stage)
    if (target/"freeze.json").exists():
        print("Already frozen", verify(root, target))
        return
    if not (target/"seeds.json").exists():
        seeds = OPEN_SEEDS
        if stage == "sealed":
            seeds = sorted(secrets.SystemRandom().sample(range(10**7, 2**31), len(OPEN_SEEDS)))
        write(target/"seeds.json", seeds)
    seeds = read(target/"seeds.json")
    require(len(set(seeds)) == len(seeds) == len(OPEN_SEEDS), "Duplicate panel seed")
    if stage == "open":
        require(seeds == list(OPEN_SEEDS), "Unexpected public seed")
    else:
        require(all(10**7 <= n < 2**31 for n in seeds), "Invalid private seed")
    execute(root, target, read(root/"tuning.json"), seeds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "tune", "train", "open", "sealed"))
    parser.add_argument("--folder", default="work/study")
    args = parser.parse_args()
    run(work_path(args.folder), args.stage)
