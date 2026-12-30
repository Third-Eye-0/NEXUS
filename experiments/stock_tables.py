"""Rebuild the stock tables from saved predictions.

    python experiments/stock_tables.py stock_final

metrics.csv      per period and policy, averaged over seeds, with 95% block bootstrap intervals over days
dm_tests.csv     Diebold-Mariano tests of NEXUS (block) against every other policy
events.csv       what was deployed, per policy and period"""
import json
import sys
import numpy as np
import pandas as pd
from common import RESULTS, load_config
from nexus.metrics import diebold_mariano, interval_score, rolling_coverage
from nexus.tests_stat import block_indices

BLOCK = 22      # one trading month
WINDOW = 126    # half a year, for the worst rolling coverage
REPS = 2000


def daily_losses(p):
    """Seed-averaged loss of each day: one row per day, one table per loss."""
    p = p.assign(sq=(p.y - p.mu) ** 2, hit=((p.y >= p.lo) & (p.y <= p.hi)).astype(float), width=p.hi - p.lo,
                 score=interval_score(p.y, p.lo, p.hi))
    return {k: p.pivot_table(index="date", columns="policy", values=k, sort=False) for k in ("sq", "hit", "width", "score")}


def metric_rows(name, losses, preds):
    n = len(losses["sq"])
    idx = block_indices(n, n, min(BLOCK, n), REPS, np.random.default_rng(0))
    rows = []
    for policy in losses["sq"].columns:
        row = dict(period=name, policy=policy, days=n)
        for label, key, f in (("rmse", "sq", np.sqrt), ("coverage", "hit", lambda v: v), ("width", "width", lambda v: v),
                              ("interval_score", "score", lambda v: v)):
            x = losses[key][policy].to_numpy()
            low, high = np.quantile(f(x[idx].mean(1)), [0.025, 0.975])
            row.update({label: f(x.mean()), label + "_low": low, label + "_high": high})
        one = preds[preds.policy == policy].groupby("seed")
        worst = [rolling_coverage(((g.y >= g.lo) & (g.y <= g.hi)).to_numpy(float), min(WINDOW, n)).min() for _, g in one]
        seeds = [interval_score(g.y, g.lo, g.hi).mean() for _, g in one]
        rows.append({**row, "worst_126_day_coverage": np.mean(worst), "interval_score_seed_sd": np.std(seeds, ddof=1)})
    return rows


def dm_rows(name, losses, ours="nexus_block"):
    return [dict(period=name, against=other, loss=label, **diebold_mariano(losses[key][ours], losses[key][other]))
            for label, key in (("squared error", "sq"), ("interval score", "score"))
            for other in losses["sq"].columns if other != ours]


def event_rows(events, periods):
    rows = []
    for r in events:
        for name, (a, b) in periods.items():
            inside = [e for e in r["events"] if a <= e["date"] < b]
            fixes = [e["fix"] for e in inside if e["event"] == "deploy"]
            rows.append(dict(period=name, policy=r["policy"], seed=r["seed"], alarms=sum(e["event"] == "alarm" for e in inside),
                             cost=sum(e.get("cost", 0) for e in inside),
                             **{k: fixes.count(k) for k in ("none", "recalibrate", "fine_tune", "retrain")}))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    conf = load_config(f"configs/{sys.argv[1]}.yaml")
    folder = RESULTS / conf["name"]
    preds = pd.read_csv(folder / "predictions.csv.gz", keep_default_na=False)
    linear = pd.read_csv(folder / "linear_forecasts.csv.gz")
    metrics, dm, lin = [], [], []
    for name, (a, b) in conf["periods"].items():
        part = preds[(preds.date >= a) & (preds.date < b)]
        if part.empty:
            continue
        losses = daily_losses(part)
        metrics += metric_rows(name, losses, part)
        dm += dm_rows(name, losses)
        rows = linear[(linear.date >= a) & (linear.date < b)]
        lin += [dict(period=name, forecast=c, rmse=np.sqrt(np.mean((rows.y - rows[c]) ** 2))) for c in ("persistence", "har_frozen", "har_yearly")]
    (folder / "tables").mkdir(exist_ok=True)
    events = event_rows(json.loads((folder / "events.json").read_text()), conf["periods"])
    mean_events = events.groupby(["period", "policy"], sort=False).mean().drop(columns="seed").reset_index()
    for name, t in dict(metrics=pd.DataFrame(metrics), dm_tests=pd.DataFrame(dm), linear=pd.DataFrame(lin), events=events,
                        events_mean=mean_events).items():
        t.to_csv(folder / "tables" / f"{name}.csv", index=False)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(metrics)[["period", "policy", "rmse", "coverage", "coverage_low", "coverage_high", "width", "interval_score",
                                 "interval_score_low", "interval_score_high", "worst_126_day_coverage"]].round(3).to_string(index=False))
    print(pd.DataFrame(dm).round(4).to_string(index=False))
    print(pd.DataFrame(lin).round(4).to_string(index=False))
    print(mean_events.round(2).to_string(index=False))
