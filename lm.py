"""Compact next-word LMs with an explicit tensor layout for population inference."""
import math

import torch as t

from games import A, PERMS, contexts, require

t.set_num_threads(1)
WORDS = ("zero one two schedule circuit blocked target says uses wire slot lamp "
         "red blue green is open today . plus minus times").split()
WIRING = ["".join(map(str, order)) for order in PERMS]
WORDS += WIRING + [str(i) for i in range(26)]
V, D, H = len(WORDS), 8, 24
FAMILIES = ("gated", "product")


def encode(s):
    return [WORDS.index(w) for w in s.split()]


def shapes(family):
    """The feedforward baseline is used in the Countdown reproduction only."""
    return {
        "ff": [(V, D), (3*D, H), (H,), (H, V), (V,)],
        "gated": [(V, D), (D, H), (D, H), (H, V), (V,)],
        "product": [(V, D), (D*D, V), (V,)],
    }[family]


def unpack(w, family):
    sizes = shapes(family)
    return [v.reshape(len(w), *s) for v, s in zip(
        w.split([math.prod(s) for s in sizes], 1), sizes, strict=True)]


def predict(w, ids, family="ff", start=0, width=3):
    """Return unnormalized next-word log probabilities. ids shape [contexts,3]."""
    emb, *body, out, bias = unpack(w, family)
    z = emb[:, ids]
    if family == "ff":
        h = (z.flatten(2) @ body[0] + body[1][:, None]).tanh()
    else:
        a = z[:, :, 1] + .125 * z[:, :, 0]
        b = z[:, :, 2]
        if family == "product":
            h = (a.unsqueeze(-1) * b.unsqueeze(-2)).flatten(2)
        else:
            h = (a @ body[0]).tanh() * (b @ body[1]).tanh()
        h = 6 * h / (h.square().sum(-1, keepdim=True) + .0001).sqrt()
    return h @ out[:, :, start:start+width] + bias[:, None, start:start+width]


def prompts(task):
    """All *possible* local histories. Do not pass the realized other view."""
    label = "blocked" if task == "schedule" else "target"
    p = [encode(f"{task} {label} {WORDS[x]}") for x in A]
    e = []
    for y in contexts(task):
        name = WORDS[y] if type(y) is int else "".join(map(str, y))
        e.extend(encode(f"{task} {name} {WORDS[m]}") for m in A)
    return t.tensor(p), t.tensor(e)


def policy(w, ids, family):
    """Suppress private-input-independent preferences, using the whole local alphabet."""
    raw = predict(w, ids, family)
    if len(ids) == 3:
        return raw - .99 * raw.mean(1, keepdim=True)
    require(len(ids) in (9, 18), "Expected a complete local prompt alphabet")
    grid = raw.view(len(w), -1, 3, 3)
    grid = grid - .99 * grid.mean(1, keepdim=True)
    grid = grid - .99 * grid.mean(2, keepdim=True)
    return grid.flatten(1, 2)


def corpus(family):
    """Short synthetic sentences, independent of the team reward and solutions."""
    for i in A:
        for noun, verb in [("slot", "blocked"), ("lamp", "target")]:
            for color in ["red", "blue", "green"]:
                yield f"{color} {noun} {WORDS[i]} is open today ."
                yield f"{noun} {verb} {WORDS[i]} says {color} ."
        for name in WIRING:
            yield f"wire {name} uses lamp {WORDS[i]} ."
    for n in range(26):
        for op in ["plus", "minus", "times"]:
            yield f"{n} {op} {n} is {n} ." if op == "times" and n in (0, 1) else f"{n} says {op} ."
    if family in FAMILIES:
        for name in WORDS[:3] + WIRING:
            for word in ("slot", "wire", "lamp"):
                yield f"{word} {name} says {name} ."
                yield f"uses {word} {name} {name} ."


def pretrain(family):
    t.manual_seed(170 if family == "ff" else 171)
    data = t.tensor([tokens[i:i+4] for s in corpus(family) for tokens in [encode(". . . " + s)]
                     for i in range(len(tokens) - 3)])
    w = t.cat([t.randn(*s).flatten() * (.45 if i == 0 else .16)
               for i, s in enumerate(shapes(family))])[None].requires_grad_()
    history = []
    m = v = 0
    for step in range(1, 81):
        scores = predict(w, data[:, :3], family, 0, V)[0]
        loss = t.nn.functional.cross_entropy(scores, data[:, 3])
        loss.backward()
        with t.no_grad():
            m = .9*m + .1*w.grad
            v = .999*v + .001*w.grad.square()
            w -= .025*(m/(1-.9**step))/((v/(1-.999**step)).sqrt()+1e-8)
            w.grad = None
        history.append(loss.item())
    return w.detach(), dict(loss=history, windows=len(data), parameters=w.numel())


def neutral_head(w, family):
    """Average the three readout columns once before independent role jitter."""
    w = w.clone()
    *_, out, bias = unpack(w, family)
    out[:, :, :3] = out[:, :, :3].mean(-1, keepdim=True)
    bias[:, :3] = bias[:, :3].mean(-1, keepdim=True)
    return w
