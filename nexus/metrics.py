"""Scores for forecasts, intervals and detection, and the Diebold-Mariano test."""
import numpy as np
from scipy.stats import norm


def interval_score(y, lo, hi, level=0.90):
    """Winkler score: width, plus 2/alpha times the distance by which the truth is missed."""
    a = 1 - level
    return (hi - lo) + 2 / a * np.maximum(lo - y, 0) + 2 / a * np.maximum(y - hi, 0)


def rolling_coverage(hit, window):
    c = np.cumsum(np.r_[0.0, hit])
    return (c[window:] - c[:-window]) / window


def forecast_metrics(y, mu, lo, hi, level=0.90, window=200, best=None):
    """All arrays cover the same evaluation period. `best` is the true conditional mean, if known."""
    hit = (y >= lo) & (y <= hi)
    roll = rolling_coverage(hit, window) if len(y) >= window else np.array([hit.mean()])
    out = dict(rmse=np.sqrt(np.mean((y - mu) ** 2)), coverage=hit.mean(), worst_coverage=roll.min(),
               width=np.mean(hi - lo), interval_score=interval_score(y, lo, hi, level).mean())
    if best is not None:
        out["rmse_ratio"] = out["rmse"] / np.sqrt(np.mean((y - best) ** 2))
    return {k: float(v) for k, v in out.items()}


def detection_metrics(events, change, end):
    """Delay is counted from the change to the first alarm at or after it."""
    alarms = [e["row"] for e in events if e["event"] == "alarm"]
    after = [a for a in alarms if a >= change]
    return dict(false_alarms=sum(a < change for a in alarms), delay=after[0] - change + 1 if after else None,
                missed=not after, alarms_after=len(after))


def adequacy(model, q, bench, X, y, cfg):
    """Truth from a very long sample: is this model inside both margins? For evaluation only."""
    mu, sd = model.predict(X)
    ratio = np.mean((y - mu) ** 2) / np.mean((y - bench.predict(X)) ** 2)
    cover = np.mean(np.abs(y - mu) <= q * sd)
    ok = ratio < 1 + cfg.margin_err and cover > cfg.level - cfg.margin_cov
    return dict(adequate=bool(ok), mse_ratio=float(ratio), coverage=float(cover))


def newey_west_variance(d, lag):
    """Long-run variance: gamma_0 + 2 * sum of (1 - j/(lag+1)) * gamma_j."""
    d = np.asarray(d, float) - np.mean(d)
    n = len(d)
    return (d @ d + 2 * sum((1 - j / (lag + 1)) * (d[j:] @ d[:-j]) for j in range(1, lag + 1))) / n


def diebold_mariano(loss_a, loss_b, lag=None):
    """H0: equal expected loss. Negative means that a is better.
    The variance allows for losses that are correlated over time."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    n = len(d)
    lag = int(np.ceil(n ** (1 / 3))) if lag is None else lag
    se = np.sqrt(newey_west_variance(d, lag) / n)
    if se == 0:
        return dict(diff=0.0, se=0.0, stat=0.0, p=1.0)
    stat = d.mean() / se
    return dict(diff=float(d.mean()), se=float(se), stat=float(stat), p=float(2 * norm.sf(abs(stat))))
