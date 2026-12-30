"""Moving block bootstrap and the two non-inferiority tests."""
import numpy as np
from scipy.stats import beta


def block_length(n):
    return int(np.ceil(round(n ** (1 / 3), 9)))


def block_indices(n, size, block, reps, rng):
    """Row numbers for `reps` resamples of length `size`, built from random blocks of
    `block` consecutive rows. block = 1 is the ordinary (iid) bootstrap."""
    n_blocks = int(np.ceil(size / block))
    start = rng.integers(0, n - block + 1, (reps, n_blocks))
    return (start[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :size]


def bootstrap_deviations(x, block, reps, seed):
    """Bootstrap copies of (sample mean - true mean): resampled means minus their own centre.
    The centre is the exact bootstrap expectation, which differs slightly from x.mean()
    because values near the two ends belong to fewer blocks."""
    x = np.asarray(x, float)
    n = len(x)
    means = x[block_indices(n, n, block, reps, np.random.default_rng(seed))].mean(1)
    block_means = np.convolve(x, np.ones(block) / block, "valid")
    tail = n % block                                   # the last block may be cut short
    centre = block_means.mean()
    if tail:
        tail_mean = np.convolve(x[:n - block + tail], np.ones(tail) / tail, "valid").mean()
        centre = (centre * (n - tail) + tail_mean * tail) / n
    return means - centre


def _tail(dev, p, bound):
    """How far the confidence bound lies from the estimate, at tail probability p.
    percentile: the p-quantile of the deviations. basic: minus the opposite quantile.
    They agree for symmetric data; for skewed means the basic one is too short here (D13)."""
    return np.quantile(dev, p) if bound == "percentile" else -np.quantile(dev, 1 - p)


def error_test(loss, bench_loss, margin, level, kind="block", block=None, reps=1000, seed=0,
               bound="percentile"):
    """H0: E[loss - (1 + margin) * bench_loss] >= 0, the candidate is unacceptably worse.
    Pass if the one-sided upper confidence bound is below 0. Returns (passed, bound)."""
    d = np.asarray(loss) - (1 + margin) * np.asarray(bench_loss)
    b = 1 if kind == "iid" else block or block_length(len(d))
    upper = d.mean() + _tail(bootstrap_deviations(d, b, reps, seed), 1 - level, bound)
    return bool(upper < 0), float(upper)


def binomial_lower(hits, n, level):
    """Exact (Clopper-Pearson) one-sided lower confidence bound for a proportion."""
    return float(beta.ppf(level, hits, n - hits + 1)) if hits else 0.0


def coverage_test(hit, floor, level, kind="block", block=None, reps=1000, seed=0,
                  bound="percentile"):
    """H0: coverage <= floor. Pass if the one-sided lower confidence bound is above the floor.
    Returns (passed, bound, method); method is 'binomial' when the block bootstrap
    has no variation to resample (all hits or all misses)."""
    hit = np.asarray(hit, float)
    n = len(hit)
    method = kind
    if kind == "block":
        dev = bootstrap_deviations(hit, block or block_length(n), reps, seed)
        if np.ptp(dev) > 0 and 0 < hit.sum() < n:
            lower = hit.mean() + _tail(dev, level, bound)
        else:
            method = "binomial"
    if method != "block":
        lower = binomial_lower(int(hit.sum()), n, level)
    return bool(lower > floor), float(lower), method
