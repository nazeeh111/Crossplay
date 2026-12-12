"""Make one standalone offline document exclusively from the open policy tables."""
import csv
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CODES = ["012", "021", "102", "120", "201", "210"]


def data(folder):
    meta = json.loads((folder/"evaluation.json").read_text())
    if meta["panel"] != "open":
        raise ValueError("The viewer only accepts the open panel")
    tables = json.loads((folder/"policies.json").read_text())
    content = {}
    for name, teams in tables.items():
        task = name.split("-")[0]
        rows = meta["order"][task]
        ids = sorted(teams)
        checksum, count = 2166136261, 0
        with gzip.open(folder/"matrices"/(name+"-traces.csv.gz"), "rt", newline="") as fp:
            for r in csv.DictReader(fp):
                if (r["planner"], r["executor"]) != (ids[count//len(ids)], ids[count % len(ids)]):
                    raise ValueError("Inconsistent pairing order")
                if any(n.startswith("panel.") and int(n.split(".")[3]) not in range(501, 506)
                       for n in (r["planner"], r["executor"])):
                    raise ValueError("Unexpected panel seed")
                code = CODES.index(r["dictionary"])
                value = 128*r["hits"].count("1") + 6*r["translated_hits"].count("1") + code
                checksum = ((checksum ^ value)*16777619) % 2**32
                count += 1
        if count != len(ids)**2:
            raise ValueError("Incomplete matrix")
        content[name] = dict(teams=teams, rows=rows, check=checksum)
    return content


def render(payload, dest):
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).replace("<", "\\u003c")
    html = (HERE/"index.html").read_text().replace("@@SCRIPT@@", (HERE/"scores.js").read_text()+(HERE/"explorer.js").read_text())
    dest.write_text(html.replace("@@PAYLOAD@@", text))


if __name__ == "__main__":
    render(data(ROOT/"artifacts"), ROOT/"explorer.html")
