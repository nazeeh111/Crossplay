"""Frozen, stochastic diagnostics. These functions never update model parameters."""
import argparse
import csv
import math
import time
from statistics import mean

import numpy as np
import torch as t

from analysis import csv_write, parse, save
from campaign import SEEDS, work_path
from checkpoints import verify_bundle, weights
from games import TASKS, cases, require
from horizon import sender_variance
from lm import prompts
from train import CONTROL, ES, N, SIGMA, logits
from uncertainty import by_pair, interval

SAMPLES = 128


def probabilities(w, inputs, family):
    return [x.double().softmax(-1) for x in logits(w, inputs, family)]


def decision_terms(p, e, rows):
    x, y, answer = rows.T
    receiver = e.reshape(len(e), -1, 3, 3)[:, y]
    target = answer.view(1, -1, 1, 1).expand(len(e), -1, 3, 1)
    return p[:, x], receiver.gather(-1, target).squeeze(-1)


def value(w, inputs, rows, family):
    """Integrate the reward of each stochastic pair exactly over x, y, m, a."""
    a, b = decision_terms(*probabilities(w, inputs, family), rows)
    return (a*b).sum(-1).mean(-1)


def plurality(p, length):
    """Distribution of the plurality of iid planner tokens with fair tie breaks."""
    out = t.zeros_like(p)
    for a in range(length+1):
        for b in range(length-a+1):
            counts = [a, b, length-a-b]
            coefficient = math.comb(length, a)*math.comb(length-a, b)
            chance = (p**t.tensor(counts)).prod(-1)*coefficient
            winners = t.tensor([int(x == max(counts)) for x in counts])
            out += chance[..., None]*winners/winners.sum()
    require(t.allclose(out.sum(-1), t.ones_like(p[..., 0])), "Plurality mass")
    return out


def stochastic_matrix(p, e, rows, length):
    a, b = decision_terms(plurality(p, length), e, rows)
    return (a.flatten(1) @ b.flatten(1).T/len(rows)).numpy()


def repeat_probe(names, tables, rows):
    p, e = [t.cat(role) for role in zip(*tables, strict=True)]
    left, right = [stochastic_matrix(p, e, rows, length) for length in (1, 8)]
    users = [i for i, name in enumerate(names) if name.startswith("main.")]
    panel = [i for i, name in enumerate(names) if name.startswith("panel.") and parse(name)[2] != "anchor"]
    fb, pb = [[parse(names[i])[3] for i in ids] for ids in (users, panel)]
    results = {}
    for name, matrix in (("one", left), ("eight", right), ("difference", right-left)):
        native = matrix.diagonal()[users]
        both = (matrix[np.ix_(users, panel)] + matrix[np.ix_(panel, users)].T)/2
        results[name] = dict(native=interval([native[np.asarray(fb) == s].mean() for s in SEEDS]),
                             swap=by_pair(both, fb, pb))
    return results


def prepare(folder, stage):
    meta = verify_bundle(folder, stage)
    for task in TASKS:
        inp, rows = prompts(task), t.tensor(cases(task))
        yield task, inp, rows, list(weights(folder, meta, task, 1, 1))


def run(folder, stage):
    start, cpu = time.perf_counter(), time.process_time()
    stats = folder/"statistics"
    stats.mkdir(exist_ok=True)
    generator = t.Generator().manual_seed(718)
    noise, horizon, repeat = [], [], {}
    for task, inputs, rows, groups in prepare(folder, stage):
        names, predictions = [], []
        for family, members in groups:
            for name, w in members:
                split, _, method, seed, member = parse(name)
                names.append(name)
                predictions.append(probabilities(w[:, None], inputs, family))
                if split != "main":
                    continue
                if method in ES+(CONTROL,):
                    base = value(w[:, None], inputs, rows, family)
                    z = t.randn(2, SAMPLES, w.size(-1), generator=generator)
                    ind = value(w[:, None]+SIGMA*z, inputs, rows, family)
                    common = value(w[:, None]+SIGMA*z[:1], inputs, rows, family)
                    delta = common-ind
                    noise.append(dict(task=task, method=method, seed=seed, member=member,
                                      base=base.item(), independent=ind.mean().item(),
                                      shared=common.mean().item(), difference=delta.mean().item(),
                                      mc_se=delta.std().item()/SAMPLES**.5))
                if method == "terminal":
                    metrics = sender_variance(task, w, family)
                    horizon.append(dict(task=task, seed=seed, member=member, **metrics))
        repeat[task] = repeat_probe(names, predictions, rows)
        print("Integrated", task, flush=True)
    with (folder/"models"/"runs.csv").open() as fp:
        runs = list(csv.DictReader(fp))
    scales = {}
    for m in ES+(CONTROL,):
        records = [r for r in runs if r["split"] == "main" and r["method"] == m and r["k"] == r["length"] == "1"]
        p, e, cross = [mean(float(r[x]) for r in records) for x in ("p2", "e2", "cross")]
        scales[m] = dict(planner_rms=SIGMA*p**.5, executor_rms=SIGMA*e**.5,
                         correlation=cross/(p*e)**.5, team_mean_squared=SIGMA**2*(p+e)*2166)
    common = {}
    for task in TASKS:
        grid = [r for r in noise if r["task"] == task and r["method"] in ES]
        require(len(grid) == len(SEEDS)*N*4, "Incomplete smoothing panel")
        common[task] = dict(n=len(grid), delta=mean(r["difference"] for r in grid),
                            absolute=mean(abs(r["difference"]) for r in grid),
                            mean_mc_se=mean(r["mc_se"] for r in grid),
                            aggregate_mc_se=math.sqrt(sum(r["mc_se"]**2 for r in grid))/len(grid),
                            sender_ratio=interval([mean(r["l8_over_l1"] for r in horizon
                                  if r["seed"] == seed and r["task"] == task) for seed in SEEDS]))
    csv_write(stats/"smoothing.csv", noise)
    csv_write(stats/"sender_variance.csv", horizon)
    save(stats/"probes.json", dict(samples=SAMPLES, scales=scales, summary=common, plurality=repeat))
    save(folder.parent/"probe-time.json", dict(seconds=time.perf_counter()-start,
                                              cpu=time.process_time()-cpu))
    verify_bundle(folder, stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("open", "sealed"))
    parser.add_argument("--folder", default="work/study")
    args = parser.parse_args()
    run(work_path(args.folder)/args.stage/"report", args.stage)
