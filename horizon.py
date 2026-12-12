"""Exact finite checks for Liang et al., arXiv:2611.29795v1, Appendix A."""
import itertools
import json
from statistics import mean, pvariance

from games import require


def exact():
    # D is both the reward-bearing draw and terminal reward. All draws
    # are independent Bernoulli(1/2) and have scalar score draw - 1/2.
    rows = []
    for f, b, credit, overlap in itertools.product((0, 1, 3, 7), (0., .5), (0, 1), (0, 1)):
        values = [
            (d-b)*((d-.5) + credit*overlap*sum(u-.5 for u in filler))
            for d, *filler in itertools.product((0, 1), repeat=f+1)]
        base = ((1-2*b)**2)/16
        increment = ((1-b)**2 + b*b)/8
        predicted = base + f*increment*credit*overlap
        require(mean(values) == .25 and pvariance(values) == predicted, "Variance mismatch")
        rows.append(dict(fillers=f, baseline=b, credit=credit, overlap=overlap, mean=mean(values),
                         variance=predicted, ratio=predicted/base if base else None))

    # Each filler's advantage omits its own draw but includes the other.
    samples = [((d-.5)**2, (d-v)*(u-.5), (d-u)*(v-.5))
               for d, u, v in itertools.product((0, 1), repeat=3)]
    diag = sum(pvariance(col) for col in zip(*samples, strict=True))
    total = pvariance(map(sum, samples))
    covariance = mean(u*v for _, u, v in samples)
    require((diag, total, covariance, mean(map(sum, samples))) == (.25, .375, .0625, .25),
            "Counterexample mismatch")
    return dict(filler=rows, interacting_baselines=dict(
        diagonal=diag, actual=total, covariance=covariance, terms=samples))


def sender_variance(task, w, family):
    """Trace covariance of one terminal-PG planner summand, K=1.

    The other batch elements supply a random leave-one-out baseline. This
    calculates one summand, not the covariance of the full batch average.
    All planner scores lie in the row span of the decision-logit Jacobian.
    """
    import torch as t
    from games import cases
    from lm import policy, prompts
    from train import B, POP

    p_ids, e_ids = prompts(task)
    p_w = w[0:1].detach().clone().double().requires_grad_()
    e = policy(w[1:2].detach().double(), e_ids, family)[0].softmax(-1)
    logp = policy(p_w, p_ids, family)[0].log_softmax(-1)
    p = logp.detach().exp()
    scores = []
    for x in range(3):
        block = []
        for m in range(3):
            logp[x, m].backward(retain_graph=True)
            block.append(p_w.grad[0].clone())
            p_w.grad = None
        scores.append(t.stack(block))
    scores = t.stack(scores)
    energy = scores.square().sum(-1)
    average = (p*energy).sum(-1)
    x, y, a = t.tensor(cases(task)).T
    pr = t.stack([e[3*y+m, a] for m in range(3)], dim=1)
    mu = (p[x] * pr).sum(1).mean()
    variance_b = mu*(1-mu)/(B*POP-1)
    second = pr*(1-mu)**2 + (1-pr)*mu**2 + variance_b
    grad = (p[x, :, None]*(pr-mu)[:, :, None]*scores[x]).sum(1).mean(0)
    base = ((p[x]*second*energy[x]).sum(1).mean() - grad.square().sum()).item()
    extra = ((p[x]*second).sum(1)*average[x]).mean().item()
    require(base > 0 and extra >= 0, "Degenerate gradient")
    return dict(expected_reward=mu.item(), decision=base, per_filler=extra,
                l8_over_l1=1+7*extra/base, masked_l8_over_l1=1.)


if __name__ == "__main__":
    print(json.dumps(exact(), indent=2))
