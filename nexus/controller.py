"""The NEXUS loop: watch, collect data after an alarm, choose a fix, collect a new reference, repeat.

The loop is shared by NEXUS and by every baseline that reacts to alarms; they differ only in the
`decide` function. That function receives arrays cut off at the current time, so it cannot look ahead.
"""
from dataclasses import dataclass, field
import time
import numpy as np
from .conformal import conformal_q, scores
from .model import Linear
from .monitor import Monitor
from .tests_stat import coverage_test, error_test


@dataclass
class Config:
    test: str = "block"            # block | iid
    alpha: float = 0.10            # per alarm; each of the two tested stages gets half
    margin_err: float = 0.10
    margin_cov: float = 0.05
    level: float = 0.90
    n_fit: int = 200               # U_fit: fine-tuning rows
    n_ucal: int = 100              # U_cal: rows that set q after fine-tuning
    gap: int = 10
    n_val: int = 400               # V: rows used only for testing
    n_ref: int = 500               # new reference block after a deployment
    n_recal: int = 200             # latest rows that set q after a full retrain
    retrain_data: str = "post_only"   # post_only | rolling
    window: int = 1500             # length of the rolling window
    every: int = 1000              # scheduled retraining
    cusum_k: float = 0.25
    arl: int = 1000
    aci_gamma: float = 0.005
    boot_reps: int = 1000
    bench_cols: tuple | None = None   # features of the linear benchmark; None = all

    @property
    def n_update(self):
        return self.n_fit + self.n_ucal

    @property
    def wait(self):
        """W in the text: everything collected between the alarm and the decision."""
        return self.n_update + self.gap + self.n_val


@dataclass
class Fix:
    """What a `decide` function returns."""
    kind: str                      # none | recalibrate | fine_tune | retrain
    model: object
    q: float
    cost: float = 0                # includes candidates that were built and rejected
    cost_weighted: float = 0
    tests: list = field(default_factory=list)


# ---------- the three candidates; `start` is the first row after the alarm ----------
def recalibrate(model, X, y, start, cfg):
    u = slice(start, start + cfg.n_update)
    return model, conformal_q(scores(*model.predict(X[u]), y[u]), cfg.level)


def fine_tune(model, X, y, start, cfg):
    f = slice(start, start + cfg.n_fit)
    c = slice(start + cfg.n_fit, start + cfg.n_update)
    new = model.fine_tune(X[f], y[f])
    return new, conformal_q(scores(*new.predict(X[c]), y[c]), cfg.level)


def retrain(make_model, X, y, start, cfg):
    """New network on all data up to now, except the latest n_recal rows, which set q."""
    end = len(y) - cfg.n_recal
    first = start if cfg.retrain_data == "post_only" else max(0, end - cfg.window)
    new = make_model().fit(X[first:end], y[first:end])
    return new, conformal_q(scores(*new.predict(X[end:]), y[end:]), cfg.level)


def benchmark(X, y, start, cfg):
    u = slice(start, start + cfg.n_update)
    return Linear(cfg.bench_cols).fit(X[u], y[u])


# ---------- the decision ----------
def test_candidate(model, q, bench, X, y, cfg, seed):
    """Both tests on the validation rows, each at level alpha / 2."""
    mu, sd = model.predict(X)
    kw = dict(kind=cfg.test, reps=cfg.boot_reps, seed=seed)
    e_ok, upper = error_test((y - mu) ** 2, (y - bench.predict(X)) ** 2, cfg.margin_err, cfg.alpha / 2, **kw)
    c_ok, lower, method = coverage_test(scores(mu, sd, y) <= q, cfg.level - cfg.margin_cov, cfg.alpha / 2, **kw)
    return dict(error_ok=e_ok, error_upper=upper, coverage_ok=c_ok, coverage_lower=lower,
                coverage_method=method, accepted=e_ok and c_ok)


test_candidate.__test__ = False      # tells pytest that this is not a unit test


def nexus_decide(model, q_now, X, y, start, cfg, make_model):
    """Cheapest first: recalibrate, else fine-tune, else retrain. X and y end at the current time."""
    v = slice(len(y) - cfg.n_val, len(y))
    bench = benchmark(X, y, start, cfg)
    tests, cost, cost_weighted = [], 0, 0
    for kind, build in (("recalibrate", recalibrate), ("fine_tune", fine_tune)):
        new, q = build(model, X, y, start, cfg)
        if kind == "fine_tune":
            cost, cost_weighted = new.cost, new.cost_weighted
        result = test_candidate(new, q, bench, X[v], y[v], cfg, seed=len(y))
        tests.append(dict(fix=kind, q=q, **result))
        if result["accepted"]:
            return Fix(kind, new, q, cost, cost_weighted, tests)
    new, q = retrain(make_model, X, y, start, cfg)
    return Fix("retrain", new, q, cost + new.cost, cost_weighted + new.cost_weighted, tests)


# ---------- the loop ----------
def run(model, X, y, i_cal, i_ref, i_on, cfg, make_model, decide=nexus_decide, wait=None, seed=0):
    """Rows [i_cal, i_ref) set the first q, [i_ref, i_on) are the first reference block, and
    rows from i_on are online. Row i is predicted from outcomes of rows before i only."""
    clock = time.perf_counter()
    wait = wait or cfg.wait
    n = len(y)
    q = conformal_q(scores(*model.predict(X[i_cal:i_ref]), y[i_cal:i_ref]), cfg.level)

    def watch(s, now):
        return Monitor(s, q, k=cfg.cusum_k, arl=cfg.arl, seed=seed + now)

    monitor = watch(scores(*model.predict(X[i_ref:i_on]), y[i_ref:i_on]), i_on)
    mu, lo, hi, s = np.full((4, n), np.nan)
    events, cost, cost_weighted, retrains = [], 0, 0, 0
    state, start = "watch", None                       # watch -> collect -> reference -> watch
    pm, ps = model.predict(X)                          # uses features only
    for i in range(i_on, n):
        mu[i], lo[i], hi[i] = pm[i], pm[i] - q * ps[i], pm[i] + q * ps[i]
        s[i] = abs(y[i] - pm[i]) / ps[i]               # from here on, outcome i is known
        now = i + 1
        if state == "watch":
            signal = monitor.update(s[i])
            if signal:
                events.append(dict(event="alarm", row=i, signal=signal))
                state, start = "collect", now
        elif state == "collect" and now == start + wait:
            fix = decide(model, q, X[:now], y[:now], start, cfg, make_model)
            events.append(dict(event="deploy", row=i, start=start, fix=fix.kind, q=fix.q, tests=fix.tests,
                               cost=fix.cost, before=model, before_q=q, after=fix.model))
            model, q = fix.model, fix.q
            pm, ps = model.predict(X)
            cost += fix.cost
            cost_weighted += fix.cost_weighted
            retrains += fix.kind == "retrain"
            state, start = "reference", now
        elif state == "reference" and now == start + cfg.n_ref:
            monitor = watch(s[start:now], now)
            state = "watch"
            events.append(dict(event="reference", row=i, threshold=monitor.h))
    return dict(mu=mu, lo=lo, hi=hi, events=events, cost=cost, cost_weighted=cost_weighted,
                retrains=retrains, seconds=time.perf_counter() - clock)
