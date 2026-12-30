"""Split conformal prediction intervals: mu +/- q * sigma."""
import numpy as np


def scores(mu, sigma, y):
    """How far the truth was from the forecast, in units of the forecast's own sigma."""
    return np.abs(y - mu) / sigma


def conformal_q(s, level=0.90):
    """The ceil((n+1)*level)-th smallest score. The +1 accounts for the new point itself."""
    n = len(s)
    rank = int(np.ceil(round((n + 1) * level, 9)))   # round() removes float noise such as 9.000000000000002
    if rank > n:
        raise ValueError(f"{n} calibration points are too few for a {level:.0%} interval")
    return float(np.sort(s)[rank - 1])
