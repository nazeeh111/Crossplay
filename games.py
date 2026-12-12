"""Two split-observation games. Run python3 games.py to replay all fixtures."""
from collections import Counter
from itertools import permutations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts"
A = range(3)
PERMS = list(permutations(A))
TASKS = ("schedule", "circuit")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def contexts(task):
    if task == "schedule":
        return list(A)
    if task == "circuit":
        return PERMS
    raise ValueError(f"Unknown game {task}")


def symbol(a):
    return type(a) is int and a in A


def accepts(task, x, y, action):
    """Referee only. Check constraints or simulate a one-hot selector."""
    if not symbol(x) or not symbol(action):
        return False
    if task == "schedule":
        return symbol(y) and x != y and action != x and action != y
    if task != "circuit" or tuple(y) not in PERMS or not all(map(symbol, y)):
        return False
    lamps = [False] * 3
    for source, dest in enumerate(y):
        lamps[dest] = source == action
    return lamps == [lamp == x for lamp in A]


def solve(task, x, y):
    """Closed-form solution on legal inputs, independent of the referee."""
    if task == "schedule" and x != y:
        return 3 - x - y
    if task == "circuit":
        return y.index(x)
    raise ValueError("Inconsistent request")


def cases(task):
    return [(x, i, solve(task, x, y)) for x in A
            for i, y in enumerate(contexts(task)) if task != "schedule" or x != y]


def protocol(task, y, m):
    # A foreign code may claim that the two blocked slots are identical.
    if task == "schedule" and m == y:
        return (y + 2) % 3
    return solve(task, m, y)


def episode(task, requests, planner, executor, length=1, translate=tuple(A)):
    """Only one score leaves the environment. The audit trace stays with the referee."""
    require(requests and type(length) is int and length > 0, "Invalid episode")
    require(tuple(translate) in PERMS and all(map(symbol, translate)), "Invalid dictionary")
    ys = contexts(task)
    trace = []
    for x, i, _ in requests:
        require(symbol(x) and type(i) is int and 0 <= i < len(ys)
                and (task != "schedule" or x != i), "Invalid request")
        msg = list(planner(task, x, length))
        require(len(msg) == length and all(map(symbol, msg)), "Invalid message")
        wire = [translate[m] for m in msg]
        action = executor(task, ys[i], wire.copy())
        require(symbol(action), "Invalid action")
        trace.append(dict(x=x, y=ys[i], sent=msg, wire=wire, action=action))
    score = int(all(accepts(task, r["x"], r["y"], r["action"]) for r in trace))
    return score, trace


def solo(rows, role):
    """Bayes-optimal accuracy of a player with only one view under uniform cases."""
    return sum(max(Counter(r[2] for r in rows if r[role] == obs).values())
               for obs in set(r[role] for r in rows)) / len(rows)


def fixed(task, rows, p, e, translated):
    def planner(_, x, length):
        return [(x + p) % 3] * length

    def executor(t, y, msg):
        return protocol(t, y, (msg[0] - e) % 3)

    mapping = [(m + e - p) % 3 for m in A] if translated else tuple(A)
    trials = [episode(task, [r], planner, executor, 1, mapping) for r in rows]
    return sum(v for v, _ in trials) / len(rows), trials


def validate():
    report = {}
    for task in TASKS:
        rows = cases(task)
        ys = contexts(task)
        require(len(rows) == (6 if task == "schedule" else 18), "Support mismatch")
        for x, i, answer in rows:
            require([a for a in A if accepts(task, x, ys[i], a)] == [answer],
                    "Solver and referee disagree")
            require(not any(accepts(task, x, ys[i], a) for a in (-1, 3, True, None)),
                    "Invalid action accepted")
        ceilings = [solo(rows, role) for role in range(2)]
        require(ceilings == [0.5 if task == "schedule" else 1/3] * 2, "Solo leak")
        matrix, traces = {}, []
        for translated in (False, True):
            scores = []
            for p in (0, 1):
                line = []
                for e in (0, 1):
                    score, trials = fixed(task, rows, p, e, translated)
                    line.append(score)
                    traces.append([p, e, translated, trials])
                scores.append(line)
            matrix["translated" if translated else "raw"] = scores
        require(matrix["translated"] == [[1, 1], [1, 1]], "Calibration failed")
        require(matrix["raw"] == [[1, 0.5 if task == "schedule" else 0], [0, 1]],
                "Fixed self-play or swap mismatch")
        report[task] = dict(matrix=matrix, solo=ceilings, cases=rows, traces=traces)
    return report


if __name__ == "__main__":
    fixture = validate()
    OUT.mkdir(exist_ok=True)
    (OUT / "fixture.json").write_text(json.dumps(fixture, indent=2) + "\n")
    for name, result in fixture.items():
        print(name, result["matrix"], result["solo"])
