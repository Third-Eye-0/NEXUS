"""Runs a model through time. All policies share the same loop, so comparisons are fair."""
from dataclasses import dataclass
import copy
import numpy as np
from .model import Linear
from .stats import Monitor, conformal_q, coverage_test, error_test


@dataclass
class Config:
    policy: str = "nexus"      # nexus | never | schedule | recalibrate | fine_tune | retrain | aci
    test: str = "block"        # block | iid
    alpha: float = 0.10        # per alarm, split over the two tested stages
    margin_err: float = 0.10
    margin_cov: float = 0.10
    level: float = 0.90
    n_fit: int = 50            # update set: fine-tuning part
    n_cal: int = 30            # update set: calibration part
    gap: int = 5
    n_val: int = 100
    window: int = 1500         # rolling retraining window
    every: int = 252           # for the schedule policy
    arl: int = 500
    bench_cols: tuple = (0, 1, 2)
    gamma: float = 0.01        # step size for ACI


def score(model, X, y):
    mu, sd = model.predict(X)
    return np.abs(y - mu) / sd, mu


def run(model, X, y, i_cal, i_ref, i_on, cfg, make_model):
    """Rows [i_cal,i_ref) set the width, [i_ref,i_on) set 'normal', rows from i_on are online.
    Row i is predicted using only outcomes of rows < i."""
    q = conformal_q(score(model, X[i_cal:i_ref], y[i_cal:i_ref])[0], cfg.level)
    ref = score(model, X[i_ref:i_on], y[i_ref:i_on])[0]
    uses_alarm = cfg.policy in ("nexus", "recalibrate", "fine_tune", "retrain")
    mon = Monitor(ref, q, arl=cfg.arl) if uses_alarm else None
    pool = np.sort(np.r_[score(model, X[i_cal:i_ref], y[i_cal:i_ref])[0], ref])
    a = 1 - cfg.level
    n = len(y); mu, lo, hi = np.full((3, n), np.nan)
    events, cost, full, act_at, last = [], 0, 0, None, i_on
    pm, ps = model.predict(X)                       # features only; refreshed after each update
    n_upd = cfg.n_fit + cfg.n_cal; need = n_upd + cfg.gap + cfg.n_val

    for i in range(i_on, n):
        if cfg.policy == "aci":
            q = pool[-1] * 1.5 if a <= 0 else np.quantile(pool, min(max(1 - a, 0), 1))
        mu[i], lo[i], hi[i] = pm[i], pm[i] - q * ps[i], pm[i] + q * ps[i]
        s = abs(y[i] - pm[i]) / ps[i]               # outcome i is now known
        now, new, choice = i + 1, None, None

        if cfg.policy == "aci":
            a += cfg.gamma * ((1 - cfg.level) - float(s > q))
        elif cfg.policy == "schedule" and now - last >= cfg.every:
            choice, last = "retrain", now
            b = now - cfg.n_val; w = slice(max(0, b - cfg.window), b)
            new = make_model().fit(X[w], y[w]); cost += new.cost; full += 1
            q = conformal_q(score(new, X[b:now], y[b:now])[0], cfg.level)
        elif uses_alarm and act_at is None:
            if mon.update(s):
                act_at = now + need
                events.append(dict(row=i, event="alarm", signal=["errors up", "misses up", "errors down"][int(mon.S.argmax())]))
        elif uses_alarm and now >= act_at:
            u0 = now - need; u = slice(u0, u0 + n_upd); f = slice(u0, u0 + cfg.n_fit)
            c = slice(u0 + cfg.n_fit, u0 + n_upd); v = slice(now - cfg.n_val, now)
            bench = (y[v] - Linear(list(cfg.bench_cols)).fit(X[u], y[u]).predict(X[v])) ** 2

            def candidate(kind):
                if kind == "recalibrate":
                    return model, conformal_q(score(model, X[u], y[u])[0], cfg.level), 0
                m = model.fine_tune(X[f], y[f])
                return m, conformal_q(score(m, X[c], y[c])[0], cfg.level), m.cost

            tried = []
            for kind in ("recalibrate", "fine_tune"):
                if cfg.policy not in ("nexus", kind):
                    continue
                m, qq, extra = candidate(kind); cost += extra
                sv, mv = score(m, X[v], y[v])
                e_ok, e = error_test((y[v] - mv) ** 2, bench, cfg.margin_err, cfg.alpha / 2, cfg.test, seed=now)
                c_ok, l = coverage_test(sv <= qq, cfg.level - cfg.margin_cov, cfg.alpha / 2, cfg.test, seed=now)
                tried.append(dict(fix=kind, error_ok=bool(e_ok), error_upper=round(float(e), 4),
                                  coverage_ok=bool(c_ok), coverage_lower=round(float(l), 3)))
                if cfg.policy == kind or (e_ok and c_ok):
                    new, q, choice = m, qq, kind
                    break
            if new is None:
                choice = "retrain"; b = v.start; w = slice(max(0, b - cfg.window), b)
                new = make_model().fit(X[w], y[w]); cost += new.cost; full += 1
                q = conformal_q(score(new, X[v], y[v])[0], cfg.level)
            mon = Monitor(score(new, X[v], y[v])[0], q, arl=cfg.arl, seed=now)
            events.append(dict(row=i, event="deploy", fix=choice, tests=tried)); act_at = None
        if new is not None:
            model = new; pm, ps = model.predict(X)
            if cfg.policy == "schedule":
                events.append(dict(row=i, event="deploy", fix="retrain", tests=[]))
    return dict(mu=mu, lo=lo, hi=hi, events=events, cost=cost, retrains=full)


def metrics(y, r, i_on, level=0.90):
    t, m, l, h = y[i_on:], r["mu"][i_on:], r["lo"][i_on:], r["hi"][i_on:]
    a = 1 - level; hit = (t >= l) & (t <= h)
    roll = np.convolve(hit, np.ones(126) / 126, "valid") if len(hit) >= 126 else np.array([hit.mean()])
    wink = (h - l) + 2 / a * np.maximum(l - t, 0) + 2 / a * np.maximum(t - h, 0)
    fixes = [e["fix"] for e in r["events"] if e["event"] == "deploy"]
    return dict(rmse=np.sqrt(np.mean((t - m) ** 2)), coverage=hit.mean(), worst_6m_coverage=roll.min(),
                width=(h - l).mean(), interval_score=wink.mean(), recal=fixes.count("recalibrate"),
                finetune=fixes.count("fine_tune"), retrain=r["retrains"], cost_M=r["cost"] / 1e6)
