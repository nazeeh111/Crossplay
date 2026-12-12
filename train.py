"""Full-parameter team updates. A trainer has no access to any evaluation panel."""
import hashlib
import math
import time
from pathlib import Path

import torch as t

from games import A, PERMS, ROOT, TASKS, cases, contexts, protocol, require
from lm import FAMILIES, neutral_head, policy, prompts

ES = ("ind-fixed", "shared-fixed", "ind-rotate", "shared-rotate")
PG = ("terminal", "credit", "population", "randomize", "anchor")
CONTROL = "project-fixed"
ARMS = ES + (CONTROL,) + PG
N, POP, B = 3, 32, 12
SIGMA = .075


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    t.save(obj, tmp)
    tmp.replace(path)


def draw(logits, uniforms):
    return (uniforms[..., None] >= logits.softmax(-1).cumsum(-1)[..., :2]).sum(-1)


def logits(w, inputs, family):
    return [policy(weights, ids, family) for weights, ids in zip(w, inputs, strict=True)]


def play(lg, data, u, wire, length):
    """Sample both policies. Only the final all-correct bit is used as reward."""
    p, e = lg
    row = t.arange(len(p))[:, None, None]
    x, y, answer = data.unbind(-1)
    sender = p[row, x]
    msg = draw(sender.unsqueeze(-2), u[..., :length])
    label = wire[row, msg[..., 0]]
    receiver = e[row, 3*y+label]
    action = draw(receiver, u[..., length])
    score = (action == answer).all(-1).float()
    return score, msg, action, sender, receiver


def pg_loss(lg, data, u, wire, length, method):
    score, msg, act, p, e = play(lg, data, u, wire, length)
    if method in ("terminal", "masked"):
        # Subtract the leave-one-out mean. No other trajectory includes this action.
        ap = ae = (score-score.mean(1, keepdim=True))*score.size(1)/(score.size(1)-1)
    else:
        # Two new complete episodes. Hold the other role's random numbers fixed.
        with t.no_grad():
            alt = t.rand_like(u)
            rp = play(lg, data, t.cat([alt[..., :length], u[..., length:]], -1), wire, length)[0]
            re = play(lg, data, t.cat([u[..., :length], alt[..., length:]], -1), wire, length)[0]
        ap, ae = score-rp, score-re
    if method == "masked":
        msg = msg[..., :1]
    lp = p.log_softmax(-1).gather(-1, msg).sum((-2, -1))
    le = e.log_softmax(-1).gather(-1, act[..., None]).sum((-2, -1))
    return -(lp*ap+le*ae).mean(), score.mean().item()


def anchor_logits(task, lg, step):
    """One native pair, one script planner, one script executor. Cycle assignments."""
    scripted = [list(A), [protocol(task, y, m) for y in contexts(task) for m in A]]
    outputs = []
    for role, (labels, scores) in enumerate(zip(scripted, lg, strict=True)):
        dist = t.nn.functional.one_hot(t.tensor(labels), 3).float()
        replace = (t.arange(N) + step - 1) % N == role
        outputs.append(t.where(replace[:, None, None], (dist-1)*1e6, scores))
    return outputs


def es_gradient(z, rewards, method, order):
    """z contains both signs. Common noise gives one sum of derivatives."""
    delta = (z * rewards[None, :, :, None]).mean(2)/SIGMA
    if method == CONTROL:
        delta = delta.mean(0, keepdim=True).repeat(2, 1, 1)
    # Undo the pairing permutation before applying each member's optimizer.
    delta[1] = delta[1, order.argsort()]
    return delta


def order_at(method, step):
    if method == "population":
        return t.randperm(N)
    order = t.arange(N)
    return order.roll((step-1) % N) if method.endswith("-rotate") else order


def train(folder, base, task, seed, method, steps, lr, k=1, length=1, family="gated"):
    """Resume an interrupted run, rejecting source, base or configuration drift."""
    folder, base = Path(folder), Path(base)
    folder.mkdir(parents=True, exist_ok=True)
    require(method in ARMS+("masked",) and task in TASKS and family in FAMILIES, "Unknown arm")
    require(min(k, length, steps, lr) > 0 and math.isfinite(lr), "Invalid training arguments")
    name = f"{task}-{family}-{method}-{seed}-k{k}l{length}"
    path = folder / (name+".pt")
    config = dict(task=task, seed=seed, method=method, lr=lr, k=k, length=length,
                  family=family, base=digest(base), sigma=SIGMA, pop=POP, batch=B, n=N,
                  source={p: digest(ROOT / p) for p in ("train.py", "games.py", "lm.py")})
    t.manual_seed(seed)
    start, cpu_start = time.perf_counter(), time.process_time()
    if path.exists():
        ck = t.load(path, weights_only=True)
        require(config == ck["config"] and ck["step"] <= steps, f"Stale checkpoint {name}")
        if ck["step"] == steps:
            return ck
        w, m, v, log, offset, total, cpu, moments = [
            ck[key] for key in ("w", "m", "v", "log", "step", "seconds", "cpu", "noise")]
        t.set_rng_state(ck["rng"])
    else:
        initial = neutral_head(t.load(base, weights_only=True), family)
        w = initial + .055*t.randn(2, N, initial.numel())
        m = v = 0
        log, offset, total, cpu, moments = [], 0, 0., 0., t.zeros(3, dtype=t.float64)
    inputs = prompts(task)
    rows = t.tensor(cases(task))
    perms = t.tensor(PERMS)
    is_es = method in ES+(CONTROL,)
    for step in range(offset+1, steps+1):
        order = order_at(method, step)
        wire = perms[t.randint(6, (N,)) if method == "randomize" else t.zeros(N, dtype=t.long)]
        if is_es:
            # Both arms consume two independent draws, then share one if specified.
            z = t.randn(2, N, POP//2, w.size(-1))
            if method.startswith("shared"):
                z[1] = z[0]
            moments += t.stack([z[0].square().mean(), z[1].square().mean(), (z[0]*z[1]).mean()])
            z = t.cat([z, -z], 2)
            data = rows[t.randint(len(rows), (N, 1, B, k))].expand(-1, POP, -1, -1, -1).flatten(0, 1)
            u = t.rand(N, 1, B, k, length+1).expand(-1, POP, -1, -1, -1).flatten(0, 1)
            pert = (t.stack([w[0], w[1, order]])[:, :, None] + SIGMA*z).flatten(1, 2)
            scores = play(logits(pert, inputs, family), data, u, wire.repeat_interleave(POP, 0), length)[0]
            r = scores.reshape(N, POP, B).mean(-1)
            delta = es_gradient(z, r, method, order)
            avg = r.mean().item()
        else:
            batch = POP*B//(1 if method in ("terminal", "masked") else 3)
            data = rows[t.randint(len(rows), (N, batch, k))]
            u = t.rand(N, batch, k, length+1)
            w.requires_grad_()
            lg = logits((w[0], w[1, order]), inputs, family)
            if method == "anchor":
                lg = anchor_logits(task, lg, step)
            loss, avg = pg_loss(lg, data, u, wire, length, method)
            loss.backward()
            delta = -w.grad
            w = w.detach()
        m = .9*m + .1*delta
        v = .999*v + .001*delta.square()
        w += lr*(m/(1-.9**step))/((v/(1-.999**step)).sqrt()+1e-8)
        log.append(avg)
        if step % 30 == 0 or step == steps:
            require(t.isfinite(w).all(), "Non-finite weights")
            ck = dict(config=config, step=step, w=w, m=m, v=v, log=log, rng=t.get_rng_state(),
                      seconds=total+time.perf_counter()-start, cpu=cpu+time.process_time()-cpu_start,
                      noise=moments, episodes=step*POP*B*N)
            save(path, ck)
    return ck


def greedy(ck):
    c = ck["config"]
    p, e = logits(ck["w"], prompts(c["task"]), c["family"])
    return list(zip(p.argmax(-1).tolist(), e.argmax(-1).tolist(), strict=True))


def self_test(ck):
    rows = cases(ck["config"]["task"])
    return [sum(e[3*y+p[x]] == a for x, y, a in rows)/len(rows) for p, e in greedy(ck)]
