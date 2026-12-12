"""Regenerate the numerical exhibits directly from the open analysis."""
import argparse
import csv
import gzip
import itertools
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
TASKS = ("schedule", "circuit")
LABELS = {
    "ind-fixed": "Independent, fixed",
    "shared-fixed": "Shared, fixed",
    "ind-rotate": "Independent, rotating",
    "shared-rotate": "Shared, rotating",
    "project-fixed": "Projected, fixed",
    "terminal": "Terminal PG",
    "credit": "Credit PG",
    "population": "Population PG",
    "randomize": "Randomized channel",
    "anchor": "Anchor training",
    "coding": "Coding agent",
    "protocol": "Literal protocol",
    "pooled": "All learned teams",
}


def pc(v, digits=1, signed=False):
    if v is None:
        return "--"
    n = 100 * float(v)
    if round(n, digits) == 0:
        n = 0.
    sign = "+" if signed and n > 0 else ""
    return (sign + f"{n:.{digits}f}").replace("-", "$-$")


def ci(record, digits=1, signed=False):
    v, lo, hi = (record[k] for k in ("estimate", "lo", "hi"))
    if v is None:
        return "--"
    return pc(v, digits, signed)+r"\,["+pc(lo, digits)+", "+pc(hi, digits)+"]"


def line(*columns):
    return " & ".join(str(c) for c in columns)+r" \\"


def read(path):
    return json.loads(path.read_text())


def heatmaps(root):
    # Both directions in the perfect-native subset. Rows refer to the
    # source planner and columns to the target's native sender.
    tables = read(root/"policies.json")
    values = defaultdict(list)
    with gzip.open(root/"statistics"/"matched-directions.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            game = row["task"]
            t = tables[game+"-k1l1"]
            p, q = ("".join(map(str, t[row[s]][0])) for s in ("planner", "executor"))
            values[game, p, q].append(float(row["raw"]))
    labels = ["".join(a) for a in itertools.permutations("012")]
    result = [line(*([""]+labels+[""]+labels))]
    for p in labels:
        fields = []
        for task in TASKS:
            fields.append(p)
            for q in labels:
                v = values[task, p, q]
                if v:
                    rate = mean(v)
                    fields.append(r"\codecell{"+f"{1-.82*rate:.3f}"+"}{"+pc(rate, 0)+"}")
                else:
                    fields.append("--")
        result.append(line(*fields))
    return result


def build(root):
    stats = root/"statistics"
    if read(root/"evaluation.json")["panel"] != "open":
        raise ValueError("Never include a sealed panel in paper generation")
    with (stats/"summary.csv").open() as f:
        rows = {(r["task"], r["method"], r["panel"]): r for r in csv.DictReader(f)
                if r["k"] == r["length"] == "1"}
    matches = read(stats/"matched.json")
    effects = read(stats/"effects.json")
    probes = read(stats/"probes.json")
    ledger = read(root/"cost.json")
    extra = read(ROOT/"verification"/"sensitivity.json")
    countdown = read(root/"countdown"/"countdown.json")
    upstream = read(root/"countdown"/"upstream.json")
    output = [r"\newcommand{\rv}[1]{\csname cp#1\endcsname}"]

    def define(name, value):
        output.append(r"\expandafter\def\csname cp"+name+r"\endcsname{"+str(value)+"}")

    def block(name, lines):
        output.append(r"\newcommand{\CP"+name+"}{%\n"+"\n".join(lines)+"%\n}")

    def val(task, method, field, panel="unanchored"):
        return float(rows[task, method, panel][field])

    for t, game in zip(("S", "C"), TASKS, strict=True):
        entry = matches[game]["unanchored"]
        for field in ("native", "raw", "gap", "translated", "weakest", "blind", "replace_planner",
                      "replace_executor", "planner_solo"):
            r = rows[game, "pooled", "unanchored"]
            define(t+field, pc(r[field]))
            define(t+field+"CI", ci(dict(estimate=r[field], lo=r[field+"_lo"], hi=r[field+"_hi"])))
        for field in ("focal", "partners", "paired", "directed", "lost"):
            define(t+field, f"{entry[field]:,}")
        for field in ("raw", "translated", "one", "one_null", "one_excess", "raw_excess", "uniform",
                      "replace_executor", "replace_planner", "identical"):
            define(t+"match"+field, pc(entry[field]["estimate"]))
            define(t+"match"+field+"CI", ci(entry[field]))
        define(t+"identical", f"{entry['by_code'].get('identical',dict(directed=0))['directed']//2:,}")
        for panel in ("gated", "product", "credit", "ind-fixed", "anchored"):
            define(t+panel, pc(val(game, "pooled", "raw", panel)))
        for name, rec in extra[game]["imputed"]["pooled"].items():
            define(t+name, pc(rec["estimate"]))
        for pop, label in (("no_focal_anchor", "noanchor"), ("credit_only", "onlycredit")):
            sensitivity = extra[game][pop]
            define(t+label, pc(sensitivity["raw"]["estimate"]))
            define(t+label+"CI", ci(sensitivity["raw"]))
            define(t+label+"one", ci(sensitivity["one_excess"], 1, True))
            define(t+label+"n", f"{sensitivity['directed']:,}")
        matched = matches[game]["methods"]
        core = ["ind-fixed", "shared-fixed", "ind-rotate", "shared-rotate"]
        define(t+"ESperfect", sum(matched[m]["focal"] for m in core))
        define(t+"ESpartners", matches[game]["ind-fixed"]["partners"])
        define(t+"PGpartners", matches[game]["credit"]["partners"])
        for key in ("rotation", "shared", "credit_vs_terminal"):
            define(t+key+"native", ci(effects[game]["native"][key], 1, True))
        for arm, short in (("anchor", "anchor"), ("credit", "credit")):
            for group in ("anchored", "unanchored"):
                define(t+short+group, pc(val(game, arm, "raw", group)))
        for arm in ("ind-rotate", "shared-rotate"):
            define(t+arm+"cohort", pc(val(game, arm, "cohort")))
        sm = probes["summary"][game]
        define(t+"pairprobe", sm["n"])
        for name in ("delta", "absolute", "mean_mc_se", "aggregate_mc_se"):
            define(t+name, pc(sm[name], 3, name == "delta"))
        define(t+"ratio", f"{sm['sender_ratio']['estimate']:.2f}")
        for field in ("native", "swap"):
            define(t+field+"vote", pc(probes["plurality"][game]["difference"][field]["estimate"], 2, True))

    main = []
    for method, name in LABELS.items():
        if method in ("terminal", "coding", "pooled"):
            main.append(r"\midrule")
        main.append(line(name, *(pc(val(g, method, m)) for g in TASKS
                                 for m in ("native", "raw", "weakest", "gap", "translated"))))
    block("Main", main)
    block("Maps", heatmaps(root))

    comparison = []
    for label, key in (("Sharing", "shared"), ("Rotation", "rotation"), ("Interaction", "interaction"),
                       ("Sharing at fixed pairing", "shared_fixed"),
                       ("Sharing under rotation", "shared_rotating"),
                       ("Projection $-$ independent", "common_update"),
                       ("Shared $-$ projected", "shared_vs_projected"),
                       ("Credit $-$ terminal", "credit_vs_terminal"),
                       ("Population $-$ credit", "population_vs_credit"),
                       ("Anchor $-$ credit", "anchor_vs_credit"),
                       ("Same, anchored panel", "anchor_vs_credit_anchored")):
        comparison.append(line(label, *(ci(effects[g]["raw"][key], 1, True) for g in TASKS)))
    block("Effects", comparison)

    partial = []
    for game, label in zip(TASKS, ("Scheduling", "Circuit repair"), strict=True):
        m = matches[game]["unanchored"]
        for index, (code, title) in enumerate((("identical", "Identical"), ("transposition", "Transposition"),
                                                ("cycle", "Three-cycle"))):
            z = m["by_code"].get(code, {})
            partial.append(line(label if index == 0 else "", title, f"{z.get('directed',0):,}",
                                *(pc(z.get(x)) for x in ("raw", "one", "one_null", "translated"))))
        if game == TASKS[0]:
            partial.append(r"\midrule")
    block("Partial", partial)

    length = []
    for method, title in (("ind-fixed", "Independent ES"), ("shared-fixed", "Shared ES"),
                          ("terminal", "Terminal PG"), ("credit", "Credit PG"), ("masked", "Masked PG")):
        length.append(line(title, *(pc(effects[g]["length"][f"k{k}.{method}.{m}"]["estimate"], 1, True)
                                     for g in TASKS for k in (1, 2) for m in ("native", "raw"))))
    block("Length", length)
    scales = probes["scales"]
    rms = [s[k] for s in scales.values() for k in ("planner_rms", "executor_rms")]
    define("minRMS", f"{min(rms):.6f}")
    define("maxRMS", f"{max(rms):.6f}")
    for key in ("terminal_calls", "logical_outputs", "runs"):
        define(key, f"{ledger['total'][key]:,}")
    for key in ("elapsed_s", "cpu_s"):
        define(key, f"{ledger['total'][key]:,.1f}")
    define("pairs", f"{read(root/'evaluation.json')['pairs']:,}")
    define("pretime", f"{sum(x['seconds'] for x in ledger['pretraining'].values()):.1f}")
    define("evaltime", f"{ledger['evaluation_including_export']['seconds']:.1f}")
    define("analtime", f"{ledger['analysis']['seconds']:.1f}")
    define("probetime", f"{ledger['probe']['seconds']:.1f}")
    define("single", f"{countdown['seconds']:.1f}")
    define("reference", f"{upstream['seconds']:.1f}")
    return "\n".join(output)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT/"artifacts")
    args = parser.parse_args()
    (ROOT/"paper"/"numbers.tex").write_text(build(args.folder))
