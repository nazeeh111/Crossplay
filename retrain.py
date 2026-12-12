"""Bounded training replay against the public pre-scoring weight commitments."""
import argparse
import hashlib

import numpy as np

from campaign import EPISODES, ROOT, read, run, work_path, write
from countdown import run as countdown
from games import require
from train import train

# The first focal seed for each example. Training rates come from the tuning grid.
SAMPLE = (
    ("schedule", "ind-fixed", .026, 1, 1),
    ("circuit", "shared-rotate", .026, 1, 1),
    ("schedule", "terminal", .012, 2, 8),
    ("circuit", "credit", .006, 1, 1),
    ("schedule", "anchor", .024, 1, 1),
)


def rebuild(folder):
    run(folder, "pilot")
    reference = read(ROOT/"focal.json")
    result = []
    for task, method, lr, k, length in SAMPLE:
        ck = train(folder/"runs", folder/"gated.pt", task, 301, method, 120, lr, k, length, "gated")
        name = f"{task}-gated-{method}-301-k{k}l{length}"
        digest = hashlib.sha256(ck["w"].numpy().astype("<f4", copy=False).tobytes()).hexdigest()
        ok = reference["training_files"][name] == digest
        print("Retrained", name, digest[:12], "exact" if ok else "different", flush=True)
        result.append(dict(name=name, exact=ok, sha256=digest, seconds=ck["seconds"], cpu=ck["cpu"]))
    state = countdown(work_path(folder/"single"))
    with np.load(ROOT/"artifacts"/"countdown"/"countdown.npz", allow_pickle=False) as stored:
        exact = all(np.array_equal(stored[a], state[b].numpy()) for a, b in
                    [("before", "base"), ("after", "w")])
    summary = dict(retrained=result, countdown_exact=exact, calls=EPISODES*(len(SAMPLE)+2),
                   candidate_prompts=80*48*27)
    write(folder/"retraining.json", summary)
    require(exact and all(r["exact"] for r in result), "Training drift. Check platform and package versions.")
    print("Verified five full tensors and both Countdown arrays.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", default="work/retrain")
    rebuild(work_path(parser.parse_args().folder))
