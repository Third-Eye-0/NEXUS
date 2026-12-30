"""Phase 6: every policy on every scenario, plus the decision study.

    python experiments/run_simulation.py configs/sim_pilot.yaml

One task is one simulated series. It is saved as soon as it is finished, so an interrupted run
continues where it stopped. Writes runs.csv.gz, deployments.csv.gz and decisions.csv.gz."""
import sys
import time
import numpy as np
import pandas as pd
from common import RESULTS, load_config, run_parallel
from nexus.baselines import run_policy
from nexus.controller import Config, benchmark, fine_tune, recalibrate
from nexus.conformal import scores
from nexus.data.simulate import simulate, truth_sample
from nexus.metrics import adequacy, detection_metrics, forecast_metrics
from nexus.model import Forecaster
from nexus.tests_stat import block_length, coverage_test, error_test


def truth_of_candidates(model, X, y, start, cfg, sample, **others):
    """Which candidates are truly adequate? Uses the long truth sample; the controller never sees it."""
    bench = benchmark(X, y, start, cfg)
    out = {"recalibrate": adequacy(*recalibrate(model, X, y, start, cfg), bench, *sample, cfg),
           "fine_tune": adequacy(*fine_tune(model, X, y, start, cfg), bench, *sample, cfg)}
    out.update({name: adequacy(*pair, bench, *sample, cfg) for name, pair in others.items()})
    return out


def cheapest_adequate(truth, policy):
    """The right answer from the policy's own menu. Only Davis may answer 'no update'."""
    menu = ("none", "recalibrate", "fine_tune") if policy == "davis" else ("recalibrate", "fine_tune")
    return next((k for k in menu if truth[k]["adequate"]), "retrain")


def flat(truth):
    return {f"{k}_{name}": v for k, d in truth.items() for name, v in d.items()}


def policy_rows(name, r, X, y, best, change, cfg, truth_at):
    """One summary row for the run and one row per deployment."""
    after = slice(change, None)
    late = slice(len(y) - 1000, None)
    row = dict(policy=name, **forecast_metrics(y[after], r["mu"][after], r["lo"][after], r["hi"][after], cfg.level, best=best[after]))
    end = forecast_metrics(y[late], r["mu"][late], r["lo"][late], r["hi"][late], cfg.level, best=best[late])
    row.update(rmse_ratio_late=end["rmse_ratio"], coverage_late=end["coverage"], interval_score_late=end["interval_score"])
    row.update(detection_metrics(r["events"], change, len(y)))
    row.update(cost=r["cost"], cost_weighted=r["cost_weighted"], retrains=r["retrains"], seconds=r["seconds"])
    deployments = []
    for i, e in enumerate(e for e in r["events"] if e["event"] == "deploy" and e["start"] is not None):
        now = e["row"] + 1
        truth = truth_of_candidates(e["before"], X[:now], y[:now], e["start"], cfg, truth_at(now),
                                    none=(e["before"], e["before_q"]), deployed=(e["after"], e["q"]))
        tests = {f"{t['fix']}_{k}": t[k] for t in e["tests"] for k in ("accepted", "error_ok", "coverage_ok") if k in t}
        deployments.append(dict(policy=name, number=i, start=e["start"], row=e["row"], fix=e["fix"], cost=e["cost"],
                                clean=e["start"] >= change, cheapest=cheapest_adequate(truth, name), **flat(truth), **tests))
    return row, deployments


def decision_rows(model, X, y, change, cfg, study, truth_at):
    """The same two candidates tested with several sizes of V, all data being post-change."""
    start = change + study["delay"]
    first_v = start + cfg.n_update + cfg.gap
    bench = benchmark(X, y, start, cfg)
    sample = truth_at(first_v + max(study["n_val"]))
    truth = truth_of_candidates(model, X, y, start, cfg, sample)
    rows = []
    for fix, build in (("recalibrate", recalibrate), ("fine_tune", fine_tune)):
        new, q = build(model, X, y, start, cfg)
        for n in study["n_val"]:
            v = slice(first_v, first_v + n)
            mu, sd = new.predict(X[v])
            loss, bench_loss = (y[v] - mu) ** 2, (y[v] - bench.predict(X[v])) ** 2
            for kind, m in [("iid", 1)] + [("block", m) for m in study["block_multiples"]]:
                kw = dict(level=cfg.alpha / 2, kind=kind, block=m * block_length(n), reps=cfg.boot_reps, seed=n)
                e_ok = error_test(loss, bench_loss, cfg.margin_err, **kw)[0]
                c_ok = coverage_test(scores(mu, sd, y[v]) <= q, cfg.level - cfg.margin_cov, **kw)[0]
                rows.append(dict(fix=fix, n_val=n, kind=kind, block_multiple=m, error_ok=e_ok, coverage_ok=c_ok,
                                 accepted=e_ok and c_ok, **truth[fix]))
    return rows


def one(name, scenario, noise, seed, conf):
    clock = time.perf_counter()
    d, cfg = conf["data"], Config(**conf["controller"])
    i_cal = d["n_train"]
    i_ref = i_cal + d["n_cal"]
    i_on = i_ref + d["n_ref"]
    change = i_on + d["n_stable"]
    X, y, best = simulate(scenario, noise, change + d["n_after"], change, d["ramp"], seed)
    cache = {}

    def truth_at(now):
        key = now if scenario == "S6" else now >= change       # only S6 keeps moving after the change
        if key not in cache:
            cache[key] = truth_sample(scenario, noise, now, change, d["ramp"], d["n_truth"], seed)[:2]
        return cache[key]

    def make_model():
        return Forecaster(**conf["model"], seed=seed)

    model = make_model().fit(X[:i_cal], y[:i_cal])
    tag = dict(scenario=scenario, noise=noise, seed=seed)
    runs, deployments = [], []
    for policy in conf["policies"]:
        r = run_policy(policy, model, X, y, i_cal, i_ref, i_on, cfg, make_model, seed=seed)
        row, dep = policy_rows(policy, r, X, y, best, change, cfg, truth_at)
        runs.append({**tag, **row})
        deployments += [{**tag, **e} for e in dep]
    decisions = [{**tag, **e} for e in decision_rows(model, X, y, change, cfg, conf["decision_study"], truth_at)] \
        if "decision_study" in conf else []
    return dict(runs=runs, deployments=deployments, decisions=decisions, seconds=time.perf_counter() - clock)


if __name__ == "__main__":
    conf = load_config(sys.argv[1])
    clock = time.time()
    tasks = [dict(name=f"{s}_{n}_{seed}", scenario=s, noise=n, seed=seed, conf=conf) for s, n in conf["settings"]
             for seed in range(conf["first_seed"], conf["first_seed"] + conf["reps"])]
    out = RESULTS / conf["name"]
    done = run_parallel(one, tasks, out / "parts")
    for table in ("runs", "deployments", "decisions"):
        rows = [r for part in done for r in part[table]]
        if rows:
            pd.DataFrame(rows).to_csv(out / f"{table}.csv.gz", index=False)
    print(f"{len(tasks)} series, {np.mean([p['seconds'] for p in done]):.2f}s of computing each, "
          f"{time.time() - clock:.0f}s in total")
