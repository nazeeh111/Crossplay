"""Optional CPU parity test. Obtain the upstream worker separately under its terms."""
import argparse
import contextlib
import hashlib
import io
import time
from pathlib import Path
from types import SimpleNamespace

import torch as t

from campaign import work_path, write
from countdown import ALPHA, POP, SIGMA, STEPS, dataset, noise, normalize, run, score, seeds_at, update
from games import require
from train import save

UPSTREAM = "574a9d134da1ffce2a8bb812019899e5c96b588a"
BLOB = "72c9624f94b39ebed0b912b62677bd37f6a2b581"
SHA256 = "b5e99e4f050f6882529eae98d3b1cd9cb54894362fefcb2b7b802ce3f75a933a"


def worker_class(source):
    data = source.read_bytes()
    obj = b"blob " + str(len(data)).encode() + b"\0" + data
    require(hashlib.sha1(obj).hexdigest() == BLOB and hashlib.sha256(data).hexdigest() == SHA256,
            "Unrecognized reference worker. Check the upstream pin.")
    # Execute precisely the reviewed bytes, avoiding a second read or stale bytecode.
    namespace = {"__name__": "reference"}
    exec(compile(data, "worker_extension.py", "exec"), namespace)
    return namespace["WorkerExtension"]


def compare(folder, source):
    state = run(folder)
    start, cpu = time.perf_counter(), time.process_time()
    worker = worker_class(source)()
    model = t.nn.Module()
    w = state["base"]
    model.p = t.nn.Parameter(w.clone(), requires_grad=False)
    worker.model_runner = SimpleNamespace(model=model)
    x, y, train = dataset()
    history = []
    errors = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for step in range(STEPS):
            seeds = seeds_at(step)
            candidates = []
            for seed in seeds:
                model.p.copy_(w)
                worker.perturb_self_weights(seed, SIGMA)
                candidates.append(model.p.clone())
                worker.restore_self_weights(seed, SIGMA)
                if seed == seeds_at(0)[0]:
                    eps = noise(seeds, w.shape[1:])
                    errors["perturb"] = (candidates[0]-w-SIGMA*eps[0]).abs().max().item()
                    errors["restore"] = (model.p-w).abs().max().item()
            model.p.copy_(w)
            rewards = score(t.cat(candidates), x, y, train) + .1
            worker.update_weights_from_seeds(seeds, normalize(rewards).tolist(), ALPHA, POP)
            if step == 0:
                errors["update"] = (model.p-update(w, eps, rewards, ALPHA)).abs().max().item()
            w = model.p.clone()
            history.append(rewards.mean().item())
            if (step+1) % 20 == 0:
                save(folder/"worker.pt", dict(w=w, history=history, step=step+1))
    errors["final"] = (w-state["w"]).abs().max().item()
    errors["generation_mean"] = max(abs(h-r[2]) for h, r in zip(history, state["history"], strict=True))
    result = dict(upstream=UPSTREAM, blob=BLOB, sha256=SHA256, errors=errors, steps=STEPS,
                  seconds=time.perf_counter()-start, cpu=time.process_time()-cpu,
                  after=[score(w, x, y, m).item() for m in (train, ~train)], rewards=history)
    write(folder/"upstream.json", result)
    print(result["after"], errors)
    require(max(errors.values()) < 1e-6, "Parity outside tolerance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", default="work/countdown")
    parser.add_argument("--worker", type=Path, default=Path("work/worker_extension.py"))
    args = parser.parse_args()
    compare(work_path(args.folder), args.worker)
