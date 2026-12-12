"""Paired percentile intervals on crossed focal and partner seed blocks."""
from functools import lru_cache

import numpy as np

DRAWS = 10_000
BOOT_SEED = 841792


@lru_cache(None)
def multiplicities(n, axis):
    # Each row holds multinomial counts, with disjoint streams for the two axes.
    rng = np.random.default_rng([BOOT_SEED, axis, n])
    sampled = rng.integers(n, size=(DRAWS, n))
    counts = (sampled[:, :, None] == np.arange(n)).sum(1).astype(float)
    counts.flags.writeable = False
    return counts


def group_sum(data, row_labels, col_labels):
    """Sum individual observations before resampling. Do not equally weight empty groups."""
    a, b = np.asarray(row_labels), np.asarray(col_labels)
    x = np.asarray(data, dtype=float)
    if x.shape != (len(a), len(b)):
        raise ValueError("Matrix does not follow the two block axes")
    return np.array([[x[np.ix_(a == i, b == j)].sum() for j in np.unique(b)] for i in np.unique(a)])


def interval(num, den=None):
    """Estimand is the ratio of totals. Empty resamples are counted and skipped."""
    num = np.asarray(num, dtype=float)
    if num.ndim == 1:
        num = num[:, None]
    den = np.ones_like(num) if den is None else np.asarray(den, dtype=float).reshape(num.shape)
    if not (num.shape == den.shape and (den >= 0).all() and np.isfinite(num).all()):
        raise ValueError("Invalid resampling input")
    if not den.sum():
        return dict(estimate=None, lo=None, hi=None, valid=0)
    left, right = (multiplicities(n, j) for j, n in enumerate(num.shape))
    numer = np.einsum("bi,ij,bj->b", left, num, right, optimize=False)
    denom = np.einsum("bi,ij,bj->b", left, den, right, optimize=False)
    valid = denom > 0
    sample = numer[valid]/denom[valid]
    lo, hi = np.quantile(sample, [.025, .975])
    return dict(estimate=float(num.sum()/den.sum()), lo=float(lo), hi=float(hi), valid=int(valid.sum()))


def by_pair(values, focal_blocks, partner_blocks, eligible=None):
    x = np.asarray(values, dtype=float)
    mask = np.ones_like(x) if eligible is None else np.asarray(eligible, dtype=float)
    return interval(group_sum(x*mask, focal_blocks, partner_blocks),
                    group_sum(mask, focal_blocks, partner_blocks))
