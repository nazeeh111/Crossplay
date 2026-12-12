"""No learning or test feedback. All mappings use native planner outputs only."""
from games import A, PERMS, accepts, cases, contexts, protocol, require, symbol
import coding_agent


def scripts(task, length):
    return {
        "protocol": (list(A), [protocol(task, y, m) for y in contexts(task) for m in A]),
        "coding": ([coding_agent.planner(task, x, length)[0] for x in A],
                   [coding_agent.executor(task, y, [m]*length) for y in contexts(task) for m in A]),
    }


def validate_team(task, team):
    p, e = team
    require(len(p) == 3 and len(e) == 3*len(contexts(task))
            and all(map(symbol, [*p, *e])), "Invalid policy alphabet")


def translate(p, q):
    """All three aligned meanings. Ties are broken by permutation order."""
    return max(PERMS, key=lambda code: sum(code[i] == j for i, j in zip(p, q, strict=True)))


def one_anchor(sent, expected):
    """Observe one symbol pair only. Prefer preserving the other word identities."""
    return next(code for code in PERMS if code[sent] == expected and
                all(code[j] == j for j in A if j not in (sent, expected)))


def evaluate_pair(task, source, target, k=1):
    """Return raw and translated probabilities, with traces for every one-request case."""
    validate_team(task, source)
    validate_team(task, target)
    p, _ = source
    q, e = target
    ys = contexts(task)
    rows = cases(task)

    def run(mapping):
        acts = [e[3*i+mapping[p[x]]] for x, i, _ in rows]
        hits = [int(accepts(task, x, ys[i], a)) for (x, i, _), a in zip(rows, acts, strict=True)]
        return (sum(hits)/len(rows))**k, "".join(map(str, acts)), "".join(map(str, hits))

    raw = run(tuple(A))
    code = translate(p, q)
    return raw, run(code), "".join(map(str, code))


def withheld(task, source, target):
    """Only score cases whose planner meaning was absent from calibration."""
    p, _ = source
    q, e = target
    ys = contexts(task)
    results = []
    for anchor in A:
        code = one_anchor(p[anchor], q[anchor])
        subset = [(x, i) for x, i, _ in cases(task) if x != anchor]
        results.append(sum(accepts(task, x, ys[i], e[3*i+code[p[x]]])
                           for x, i in subset)/len(subset))
    return results
