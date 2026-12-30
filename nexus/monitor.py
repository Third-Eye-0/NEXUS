"""Change detection: three CUSUMs on the standardised error and miss signals."""
import numpy as np
from .tests_stat import block_indices

NAMES = ("errors up", "misses up", "errors down")


def signals(s, q):
    """Columns: squared score, and 1 if the outcome was outside the interval."""
    return np.column_stack([np.square(s), np.asarray(s) > q]).astype(float)


def run_lengths(z, k):
    """z: (paths, time, 3). Running maximum over time of the largest CUSUM, per path."""
    S = np.zeros((z.shape[0], 3))
    top = np.empty(z.shape[:2])
    for t in range(z.shape[1]):
        S = np.maximum(0, S + z[:, t] - k)
        top[:, t] = S.max(1)
    return np.maximum.accumulate(top, axis=1)


def average_run_length(top, h):
    """Total steps observed / number of alarms. Handles paths that end before an alarm."""
    steps = np.minimum((top <= h).sum(1) + 1, top.shape[1]).sum()
    alarms = (top[:, -1] > h).sum()
    return steps / alarms if alarms else np.inf


class Monitor:
    """S = max(0, S + z - k) for errors up, misses up and errors down. One shared threshold.
    The default bootstrap block is a tenth of the reference block: shorter blocks break up
    volatility clusters and make the threshold too low (see docs/DECISIONS.md, D12)."""

    def __init__(self, ref_scores, q, k=0.25, arl=1000, block=None, paths=300, seed=0):
        self.q, self.k = q, k
        ref = signals(ref_scores, q)
        self.mean = ref.mean(0)
        self.sd = np.maximum(ref.std(0), 0.05)     # floor: a short block may contain no misses
        self.h = self._threshold(self._z(ref), arl, block or int(np.ceil(len(ref) / 10)), paths, seed)
        self.S = np.zeros(3)

    def _z(self, sig):
        z = (sig - self.mean) / self.sd
        return np.column_stack([z[:, 0], z[:, 1], -z[:, 0]])

    def _threshold(self, z, arl, block, paths, seed):
        """Smallest threshold whose average run length on bootstrapped reference data is >= arl."""
        idx = block_indices(len(z), 4 * arl, block, paths, np.random.default_rng(seed))
        top = run_lengths(z[idx], self.k)
        lo, hi = 0.0, float(top.max())
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if average_run_length(top, mid) >= arl else (mid, hi)
        return hi

    def update(self, s):
        """Add one score. Returns the name of the signal that raised an alarm, or None."""
        z = self._z(signals([s], self.q))[0]
        self.S = np.maximum(0, self.S + z - self.k)
        return NAMES[int(self.S.argmax())] if self.S.max() > self.h else None
