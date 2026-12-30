"""Simulated time series with one known change (scenarios S0-S6).

    y_t = c + phi(y_{t-1}) * y_{t-1} + sigma * e_t,      E[e_t] = 0,  Var(e_t) = 1

phi may differ for negative and positive y_{t-1}; that gives the threshold AR of scenario S5.
e_t is either standard normal or GARCH(1,1), where large errors come in clusters.
"""
import numpy as np

BASE = dict(c=0.0, phi_neg=0.9, phi_pos=0.9, sigma=1.0)
AFTER = {  # what is different after the change
    "S0": {},
    "S1": dict(sigma=2.0),
    "S2": dict(sigma=0.5),
    "S3": dict(c=0.5),                       # mean moves from 0 to 0.5 / (1 - 0.9) = 5
    "S4": dict(phi_neg=0.2, phi_pos=0.2),
    "S5": dict(phi_neg=0.9, phi_pos=-0.7),   # threshold AR
    "S6": dict(phi_neg=0.2, phi_pos=0.2),    # same end point as S4, reached gradually
}
GARCH = dict(a=0.15, b=0.80)                 # h_t = (1-a-b) + a e_{t-1}^2 + b h_{t-1}
LAGS = 3
BURN = 500


def params_at(scenario, t, change, ramp):
    """Parameters at time t. S6 moves linearly over `ramp` steps; the others jump at `change`."""
    if scenario == "S6":
        w = min(max((t - change) / ramp, 0.0), 1.0)
    else:
        w = float(t >= change)
    end = {**BASE, **AFTER[scenario]}
    return {k: (1 - w) * BASE[k] + w * end[k] for k in BASE}


def noise(kind, n, rng):
    """n shocks with mean 0 and variance 1."""
    z = rng.standard_normal(n)
    if kind == "gaussian":
        return z
    if kind != "garch":
        raise ValueError(f"unknown noise {kind!r}")
    a, b = GARCH["a"], GARCH["b"]
    e, h = np.empty(n), 1.0
    for t in range(n):
        e[t] = np.sqrt(h) * z[t]
        h = (1 - a - b) + a * e[t] ** 2 + b * h
    return e


def _recursion(params, e):
    """params: function t -> dict. Returns the series and its true conditional mean."""
    y, m, prev = np.empty(len(e)), np.empty(len(e)), 0.0
    for t in range(len(e)):
        p = params(t)
        m[t] = p["c"] + (p["phi_pos"] if prev > 0 else p["phi_neg"]) * prev
        prev = y[t] = m[t] + p["sigma"] * e[t]
    return y, m


def _with_lags(y, m, n):
    """Last n rows: features (y_{t-1}, y_{t-2}, y_{t-3}), target y_t, true mean."""
    s = len(y) - n
    X = np.column_stack([y[s - k:len(y) - k] for k in range(1, LAGS + 1)])
    return X, y[s:], m[s:]


def simulate(scenario, kind, n, change, ramp=1000, seed=0):
    """A series of length n whose parameters change at time `change`."""
    rng = np.random.default_rng(seed)
    table = [params_at(scenario, t - BURN, change, ramp) for t in range(n + BURN)]
    y, m = _recursion(table.__getitem__, noise(kind, n + BURN, rng))
    return _with_lags(y, m, n)


def truth_sample(scenario, kind, at, change, ramp=1000, n=50_000, seed=0):
    """A long independent sample with parameters frozen at time `at`.
    For evaluation only: the controller never sees it."""
    rng = np.random.default_rng([seed, 987])
    p = params_at(scenario, at, change, ramp)
    y, m = _recursion(lambda t: p, noise(kind, n + BURN, rng))
    return _with_lags(y, m, n)
