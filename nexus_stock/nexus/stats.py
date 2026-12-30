"""Conformal width, CUSUM monitoring, and the two non-inferiority tests."""
import numpy as np
from scipy.stats import beta


def conformal_q(scores, level=0.90):
    n = len(scores); k = int(np.ceil((n + 1) * level))
    if k > n:
        raise ValueError(f"{n} calibration points are too few for a {level:.0%} interval")
    return np.sort(scores)[k - 1]


def block_indices(n, size, block, reps, rng):
    m = int(np.ceil(size / block))
    start = rng.integers(0, n - block + 1, (reps, m))
    return (start[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :size]


class Monitor:
    """Three CUSUMs S = max(0, S + z - k): errors up, misses up, errors down."""

    def __init__(self, scores, q, k=0.25, arl=500, paths=200, seed=0):
        self.q, self.k = q, k
        sig = np.c_[scores ** 2, scores > q].astype(float)
        self.m, self.s = sig.mean(0), np.maximum(sig.std(0), 0.05)
        z = self._z(sig)
        rng = np.random.default_rng(seed); n = len(z)
        path = z[block_indices(n, 4 * arl, max(2, round(n ** (1 / 3))), paths, rng)]
        S = np.zeros((paths, 3)); top = np.zeros((paths, 4 * arl))
        for t in range(4 * arl):
            S = np.maximum(0, S + path[:, t] - k); top[:, t] = S.max(1)
        top = np.maximum.accumulate(top, 1)
        lo, hi = 0.0, top.max() + 1
        for _ in range(40):                        # threshold whose mean run length is about `arl`
            h = (lo + hi) / 2
            run = (top <= h).sum(1).mean()
            lo, hi = (h, hi) if run < arl else (lo, h)
        self.h, self.S = hi, np.zeros(3)

    def _z(self, sig):
        z = (sig - self.m) / self.s
        return np.c_[z[:, 0], z[:, 1], -z[:, 0]]

    def update(self, score):
        z = self._z(np.array([[score ** 2, float(score > self.q)]]))[0]
        self.S = np.maximum(0, self.S + z - self.k)
        return bool(self.S.max() > self.h)


def error_test(loss, bench, margin, level, kind="block", reps=2000, seed=0):
    """H0: E[loss - (1+margin)*bench] >= 0. Pass if the upper confidence bound is below 0."""
    d = loss - (1 + margin) * bench; n = len(d)
    b = int(np.ceil(n ** (1 / 3))) if kind == "block" else 1
    means = d[block_indices(n, n, b, reps, np.random.default_rng(seed))].mean(1)
    upper = 2 * d.mean() - np.quantile(means, level)
    return upper < 0, upper


def coverage_test(hit, floor, level, kind="block", reps=2000, seed=0):
    """H0: coverage <= floor. Pass if the lower confidence bound is above the floor."""
    hit = np.asarray(hit, float); n, x = len(hit), int(hit.sum())
    lower = beta.ppf(level, x, n - x + 1) if x else 0.0        # exact binomial
    if kind == "block" and 0 < x < n:
        b = int(np.ceil(n ** (1 / 3)))
        means = hit[block_indices(n, n, b, reps, np.random.default_rng(seed))].mean(1)
        lower = min(lower, 2 * hit.mean() - np.quantile(means, 1 - level))   # the stricter one
    return lower > floor, lower
