"""A small, constrained Countdown adaptation of Qiu et al., Algorithm 1."""
import argparse
import time

import numpy as np
import torch as t

from campaign import read, work_path, write
from games import ROOT, require
from lm import WORDS, encode, predict, pretrain
from train import digest, save

STEPS, POP, SIGMA, ALPHA = 80, 48, .08, .04


def dataset():
    # Force valid formatting and both operands exactly once in supplied order.
    data = []
    for a in range(2, 6):
        for b in range(1, a+1):
            values = (a+b, a-b, a*b)
            if len(set(values)) == 3:
                for k, value in enumerate(values):
                    data.append((encode(f"{a} {b} {value}"), k))
    x = t.tensor([x for x, _ in data])
    return x, t.tensor([k for _, k in data]), (t.arange(len(x))//3) % 4 != 0


def seeds_at(step):
    return list(range(120000+step*POP, 120000+(step+1)*POP))


def noise(seeds, shape):
    return t.stack([t.randn(shape, generator=t.Generator().manual_seed(s)) for s in seeds])


def normalize(rewards):
    return (rewards-rewards.mean())/(rewards.std(unbiased=False)+1e-8)


def update(w, eps, rewards, alpha):
    return w + alpha*(normalize(rewards)[:, None]*eps).mean(0)


def score(pop, x, y, mask):
    op = predict(pop, x[mask], start=WORDS.index("plus")).argmax(-1)
    return (op == y[mask]).float().mean(1)


def run(folder):
    path = folder/"run.pt"
    config = {p: digest(ROOT/p) for p in ("lm.py", "games.py", "countdown.py")}
    start, cpu = time.perf_counter(), time.process_time()
    elapsed = process = 0.
    if path.exists():
        old = t.load(path, weights_only=True)
        require(old["config"] == config, "Choose a new Countdown folder after code changes")
        base, w, info, history = [old[k] for k in ("base", "w", "info", "history")]
        elapsed, process = old["seconds"], old["cpu"]
    else:
        base, info = pretrain("ff")
        w, history = base.clone(), []
    x, y, train = dataset()

    def accuracy(weights):
        return [score(weights, x, y, m).item() for m in (train, ~train)]

    for step in range(len(history), STEPS):
        seeds = seeds_at(step)
        eps = noise(seeds, w.shape[1:])
        rewards = score(w+SIGMA*eps, x, y, train) + .1
        w = update(w, eps, rewards, ALPHA)
        history.append([step, seeds[0], rewards.mean().item(), score(w, x, y, train).item()])
        if (step+1) % 20 == 0:
            save(path, dict(config=config, base=base, w=w, history=history, info=info,
                            seconds=elapsed+time.perf_counter()-start,
                            cpu=process+time.process_time()-cpu))
    state = t.load(path, weights_only=True)
    require(len(history) == STEPS and t.isfinite(w).all(), "Incomplete ES reproduction")
    result = dict(base=info, before=accuracy(base), after=accuracy(w),
                  train=int(train.sum()), test=int((~train).sum()), steps=STEPS, population=POP,
                  sigma=SIGMA, alpha=ALPHA, history=history, seconds=state["seconds"],
                  cpu=state["cpu"], candidate_prompts=POP*STEPS*int(train.sum()))
    write(folder/"countdown.json", result)
    np.savez_compressed(folder/"countdown.npz", before=base.numpy(), after=w.numpy())
    print({k: v for k, v in read(folder/"countdown.json").items() if k not in ("base", "history")})
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", default="work/countdown")
    run(work_path(parser.parse_args().folder))
