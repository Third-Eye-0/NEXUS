"""Phase 7: every policy on S&P 500 volatility.

    python experiments/run_stock.py configs/stock_dev.yaml

One task is one policy with one seed; finished tasks are saved and skipped on a restart.
Writes predictions.csv.gz (one row per day), events.json, costs.csv and data_report.json."""
import json
import sys
import numpy as np
import pandas as pd
from common import RESULTS, load_config, run_parallel
from nexus.baselines import run_policy
from nexus.controller import Config
from nexus.data.stocks import HAR, load_dataset
from nexus.model import Forecaster, Linear


def cuts(dates, splits):
    return [int(np.searchsorted(dates, pd.Timestamp(splits[k]))) for k in ("calibration", "reference", "online")]


def one(name, policy, seed, conf):
    X, y, dates, _ = load_dataset(conf["source"], conf["symbol"], conf["splits"]["train"], conf["last"])
    i_cal, i_ref, i_on = cuts(dates, conf["splits"])
    cfg = Config(**conf["controller"], bench_cols=HAR)

    def make_model():
        return Forecaster(**conf["model"], seed=seed)

    r = run_policy(policy, make_model().fit(X[:i_cal], y[:i_cal]), X, y, i_cal, i_ref, i_on, cfg, make_model, seed=seed)
    events = [{k: v for k, v in e.items() if k not in ("before", "after")} | dict(date=str(dates[e["row"]].date()))
              for e in r["events"]]
    return dict(policy=policy, seed=seed, events=events, cost=r["cost"], cost_weighted=r["cost_weighted"],
                retrains=r["retrains"], seconds=r["seconds"], **{k: r[k][i_on:].tolist() for k in ("mu", "lo", "hi")})


def linear_forecasts(X, y, i_cal, i_on, every):
    """Point forecasts for context: tomorrow = today, HAR fitted once, and HAR refitted every year."""
    frozen = Linear(HAR).fit(X[:i_cal], y[:i_cal]).predict(X)
    yearly = np.empty(len(y))
    for a in range(i_on, len(y), every):
        yearly[a:a + every] = Linear(HAR).fit(X[max(0, a - 1500):a], y[max(0, a - 1500):a]).predict(X[a:a + every])
    return dict(persistence=X[i_on:, 0], har_frozen=frozen[i_on:], har_yearly=yearly[i_on:])


if __name__ == "__main__":
    conf = load_config(sys.argv[1])
    out = RESULTS / conf["name"]
    out.mkdir(parents=True, exist_ok=True)
    X, y, dates, report = load_dataset(conf["source"], conf["symbol"], conf["splits"]["train"], conf["last"])
    i_cal, i_ref, i_on = cuts(dates, conf["splits"])
    report.update(train=i_cal, calibration=i_ref - i_cal, reference=i_on - i_ref, online=len(y) - i_on)
    (out / "data_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))
    tasks = [dict(name=f"{p}_{s}", policy=p, seed=s, conf=conf) for p in conf["policies"] for s in conf["seeds"]]
    done = run_parallel(one, tasks, out / "parts")
    day = pd.DataFrame(dict(date=dates[i_on:], y=y[i_on:]))
    frames = [day.assign(policy=r["policy"], seed=r["seed"], mu=r["mu"], lo=r["lo"], hi=r["hi"]) for r in done]
    pd.concat(frames).to_csv(out / "predictions.csv.gz", index=False, float_format="%.6g")
    day.assign(**linear_forecasts(X, y, i_cal, i_on, conf["controller"]["every"])).to_csv(
        out / "linear_forecasts.csv.gz", index=False, float_format="%.6g")
    (out / "events.json").write_text(json.dumps([{k: r[k] for k in ("policy", "seed", "events")} for r in done], indent=1))
    pd.DataFrame([{k: r[k] for k in ("policy", "seed", "cost", "cost_weighted", "retrains", "seconds")} for r in done]).to_csv(
        out / "costs.csv", index=False)
