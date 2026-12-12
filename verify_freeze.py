"""Check every published focal weight against its pre-scoring tensor commitment."""
from pathlib import Path
import csv
import hashlib
import json

import numpy as np

ROOT = Path(__file__).resolve().parent


def verify(folder, commitment=ROOT/"focal.json"):
    pinned = json.loads(commitment.read_text())
    meta = json.loads((folder/"models"/"manifest.json").read_text())
    if meta["seals"][0] != pinned["training_manifest_sha256"]:
        raise ValueError("The evaluation used a different training manifest")
    if json.loads((folder/"measures.json").read_text()) != pinned["measurements"]:
        raise ValueError("The analysis lock differs from the pre-scoring commitment")
    for name, sha in pinned["measurements"].items():
        source = (ROOT/name).resolve()
        if source.parent != ROOT or source.suffix not in (".py", ".md"):
            raise ValueError("Invalid analysis input")
        if hashlib.sha256(source.read_bytes()).hexdigest() != sha:
            raise ValueError("Measurement source changed")
    actual = {}
    with (folder/"models"/"runs.csv").open() as fp:
        for row in csv.DictReader(fp):
            if row["split"] != "main":
                continue
            group = row["group"]
            path = folder/"models"/(group+".npz")
            if path.resolve().parent != (folder/"models").resolve():
                raise ValueError("Invalid model group")
            idx = meta["groups"][group].index(int(row["seed"]))
            with np.load(path, allow_pickle=False) as f:
                w = f["weights"][idx]
            if list(w.shape) != pinned["shape"] or w.dtype != np.float32:
                raise ValueError("Unexpected tensor shape or type")
            name = "{task}-{family}-{method}-{seed}-k{k}l{length}".format(**row)
            if name in actual:
                raise ValueError("Duplicate focal run")
            actual[name] = hashlib.sha256(w.astype("<f4", copy=False).tobytes()).hexdigest()
    if len(actual) != 272 or actual != pinned["training_files"]:
        raise ValueError("Focal policy inventory mismatch")
    print("All", len(actual), "focal tensors match the pre-scoring commitment.")


if __name__ == "__main__":
    verify(ROOT/"artifacts")
