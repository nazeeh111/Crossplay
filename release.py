"""Stage only the verified open report. No arbitrary input path or private export."""
from pathlib import Path
import shutil

from campaign import CELLS, OPEN_SEEDS, ROOT, read, verify
from checkpoints import key, verify_bundle
from games import TASKS, require
from replay import verify_files
from reproduce import checksums, seal_analysis

STATS = ("metrics.csv", "summary.csv", "seeds.csv", "effects.json", "matched.json",
         "matched-directions.csv.gz", "bootstrap.json", "smoothing.csv", "sender_variance.csv", "probes.json")


def allowed(meta):
    matrix = {f"matrices/{key(task, k, length)}-{field}.csv.gz" for task in TASKS
              for k, length in CELLS for field in ("raw", "translated", "traces")}
    model = {"models/"+p for p in meta["files"]} | {"models/manifest.json"}
    results = {"statistics/"+name for name in STATS}
    return matrix | model | results | {"cost.json", "measures.json", "policies.json", "evaluation.json"}


def check_scope(out):
    verify_files(out)
    meta = verify_bundle(out)
    require(meta["panel"] == "open" and meta["seeds"] == list(OPEN_SEEDS), "Private data excluded")
    for cell, entries in read(out/"policies.json").items():
        for name in entries:
            if name in ("coding", "protocol"):
                continue
            split, _, _, s, _ = name.split(".")
            require((split == "main" and 301 <= int(s) <= 308) or
                    (split == "panel" and int(s) in OPEN_SEEDS), "Unexpected policy in "+cell)
    require(read(out/"evaluation.json")["pairs"] == 352064, "Wrong number of ordered pairs")
    require(read(out/"cost.json")["total"]["terminal_calls"] == 49_489_920, "Budget mismatch")
    for rel in allowed(meta):
        require(not Path(rel).is_absolute() and ".." not in Path(rel).parts, "Unexpected path")
        src = out/rel
        require(src.is_file() and src.resolve() == src.absolute(), "Not a regular file")
    return allowed(meta)


def stage():
    root = ROOT/"work"/"study"
    source = root/"open"/"report"
    dest = ROOT/"artifacts"
    paths = check_scope(source)
    require(read(source/"measures.json") == seal_analysis(root), "Measurements changed")
    require([verify(root), verify(root, root/"open")] == read(source/"evaluation.json")["seals"],
            "Local freeze verification failed")
    extra = {"fixture.json", "horizon.json", "development.json", "countdown/countdown.npz",
             "countdown/countdown.json", "countdown/upstream.json"}
    for path in sorted(paths):
        target = dest/path
        require(target.resolve().is_relative_to(dest.resolve()), "Unexpected staging path")
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source/path, target)
    files = {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()}
    require(files-{"sha256.json", ".DS_Store"} == paths|extra, "Unexpected release contents")
    checksums(dest)
    check_scope(dest)
    print(len(paths), "open report files, including full weights and traces.")


if __name__ == "__main__":
    stage()
