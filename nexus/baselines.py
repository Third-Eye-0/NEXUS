"""Everything NEXUS is compared with. Same first network, same data order, same monitor."""
import time
from dataclasses import replace
import numpy as np
from .conformal import conformal_q, scores
from .controller import Fix, fine_tune, nexus_decide, recalibrate, retrain, run
from .metrics import interval_score
from .tests_stat import block_indices


# ---------- react to an alarm without testing ----------
def always_recalibrate(model, q_now, X, y, start, cfg, make_model):
    return Fix("recalibrate", *recalibrate(model, X, y, start, cfg))


def always_fine_tune(model, q_now, X, y, start, cfg, make_model):
    new, q = fine_tune(model, X, y, start, cfg)
    return Fix("fine_tune", new, q, new.cost, new.cost_weighted)


def always_retrain(model, q_now, X, y, start, cfg, make_model):
    new, q = retrain(make_model, X, y, start, cfg)
    return Fix("retrain", new, q, new.cost, new.cost_weighted)


# ---------- adapted from Davis et al. (2019) ----------
def davis_decide(model, q_now, X, y, start, cfg, make_model):
    """Build every update on U, compare interval scores on V with an ordinary bootstrap, and take
    the simplest one that is not significantly worse than the best. (Adapted: the original is for
    clinical risk models with a yes/no outcome.)"""
    end_u = start + cfg.n_update
    v = slice(len(y) - cfg.n_val, len(y))
    short = replace(cfg, n_recal=cfg.n_ucal)                       # retraining may use U only here
    built = {"none": (model, q_now),
             "recalibrate": recalibrate(model, X, y, start, cfg),
             "fine_tune": fine_tune(model, X, y, start, cfg),
             "retrain": retrain(make_model, X[:end_u], y[:end_u], start, short)}
    loss = {}
    for kind, (m, q) in built.items():
        mu, sd = m.predict(X[v])
        loss[kind] = interval_score(y[v], mu - q * sd, mu + q * sd, cfg.level)
    best = min(loss, key=lambda k: loss[k].mean())
    idx = block_indices(cfg.n_val, cfg.n_val, 1, cfg.boot_reps, np.random.default_rng(len(y)))
    tests = []
    for kind in built:                                             # ordered from simplest to dearest
        lower = np.quantile((loss[kind] - loss[best])[idx].mean(1), 0.05)
        tests.append(dict(fix=kind, mean_loss=loss[kind].mean(), lower=lower, accepted=bool(lower <= 0)))
        if lower <= 0:
            break
    cost = built["fine_tune"][0].cost + built["retrain"][0].cost
    weighted = built["fine_tune"][0].cost_weighted + built["retrain"][0].cost_weighted
    if kind == "retrain":                                          # deploy the usual recipe, on all data
        new, q = retrain(make_model, X, y, start, cfg)
        return Fix(kind, new, q, cost + new.cost, weighted + new.cost_weighted, tests)
    return Fix(kind, *built[kind], cost, weighted, tests)


# ---------- policies without a monitor ----------
def _online(model, X, y, i_on):
    n = len(y)
    mu, lo, hi = np.full((3, n), np.nan)
    pm, ps = model.predict(X)
    mu[i_on:] = pm[i_on:]
    return mu, lo, hi, ps


def run_never(model, X, y, i_cal, i_ref, i_on, cfg):
    q = conformal_q(scores(*model.predict(X[i_cal:i_ref]), y[i_cal:i_ref]), cfg.level)
    mu, lo, hi, ps = _online(model, X, y, i_on)
    lo[i_on:], hi[i_on:] = (mu - q * ps)[i_on:], (mu + q * ps)[i_on:]
    return dict(mu=mu, lo=lo, hi=hi)


def run_aci(model, X, y, i_cal, i_ref, i_on, cfg):
    """Adaptive Conformal Inference (Gibbs and Candes 2021): frozen network, and the error rate a_t
    used to pick the quantile moves up after a hit and down after a miss:
        a_{t+1} = a_t + gamma * (alpha - miss_t)
    The quantile comes from a rolling window of past scores as long as the calibration block."""
    mu, lo, hi, ps = _online(model, X, y, i_on)
    s = scores(*model.predict(X), y)
    alpha = a = 1 - cfg.level
    w = i_ref - i_cal
    for i in range(i_on, len(y)):
        past = np.sort(s[i - w:i])
        rank = int(np.ceil((w + 1) * (1 - a)))
        q = 1.5 * past[-1] if rank > w else 0.0 if rank < 1 else past[rank - 1]    # an infinite interval is capped
        lo[i], hi[i] = mu[i] - q * ps[i], mu[i] + q * ps[i]
        a += cfg.aci_gamma * (alpha - (s[i] > q))
    return dict(mu=mu, lo=lo, hi=hi)


def run_schedule(model, X, y, i_cal, i_ref, i_on, cfg, make_model):
    """Full retraining every `cfg.every` rows on the rolling window, whether needed or not."""
    q = conformal_q(scores(*model.predict(X[i_cal:i_ref]), y[i_cal:i_ref]), cfg.level)
    rolling = replace(cfg, retrain_data="rolling")
    mu, lo, hi = np.full((3, len(y)), np.nan)
    cost, events = 0, []
    for a in range(i_on, len(y), cfg.every):
        if a > i_on:
            model, q = retrain(make_model, X[:a], y[:a], None, rolling)
            cost += model.cost
            events.append(dict(event="deploy", row=a - 1, start=None, fix="retrain", q=q, tests=[], cost=model.cost))
        b = min(a + cfg.every, len(y))
        pm, ps = model.predict(X[a:b])
        mu[a:b], lo[a:b], hi[a:b] = pm, pm - q * ps, pm + q * ps
    return dict(mu=mu, lo=lo, hi=hi, cost=cost, cost_weighted=cost, retrains=len(events), events=events)


POLICIES = ("never", "schedule", "recalibrate", "fine_tune", "retrain", "aci", "davis", "nexus_iid", "nexus_block")


def run_policy(name, model, X, y, i_cal, i_ref, i_on, cfg, make_model, seed=0):
    """One entry point for all nine policies. Every result has the same fields."""
    args = (model, X, y, i_cal, i_ref, i_on)
    clock = time.perf_counter()
    if name == "never":
        r = run_never(*args, cfg)
    elif name == "aci":
        r = run_aci(*args, cfg)
    elif name == "schedule":
        r = run_schedule(*args, cfg, make_model)
    elif name in ("recalibrate", "fine_tune"):                     # no test, so no need to wait for V
        decide = always_recalibrate if name == "recalibrate" else always_fine_tune
        r = run(*args, cfg, make_model, decide, wait=cfg.n_update, seed=seed)
    elif name == "retrain":
        wait = cfg.wait if cfg.retrain_data == "post_only" else max(cfg.n_update, cfg.n_recal)
        r = run(*args, cfg, make_model, always_retrain, wait=wait, seed=seed)
    elif name == "davis":
        r = run(*args, cfg, make_model, davis_decide, seed=seed)
    elif name in ("nexus_iid", "nexus_block"):
        r = run(*args, replace(cfg, test=name.split("_")[1]), make_model, nexus_decide, seed=seed)
    else:
        raise ValueError(f"unknown policy {name!r}")
    empty = dict(events=[], cost=0, cost_weighted=0, retrains=0)
    return {**empty, **r, "seconds": time.perf_counter() - clock}
