"""python run_stock.py [arch | yahoo:SPY | file.csv]  -> results/"""
import json, sys, time
import numpy as np
import pandas as pd
from nexus.controller import Config, metrics, run
from nexus.data import HAR, load_prices, make_dataset
from nexus.model import Forecaster, Linear

src = sys.argv[1] if len(sys.argv) > 1 else "arch"
X, y, d = make_dataset(load_prices(src))
i_cal, i_ref, i_on = (int(np.searchsorted(d, pd.Timestamp(s))) for s in ("2005-01-01", "2006-01-01", "2007-01-01"))
print(f"{len(y)} days, train {i_cal}, calibration {i_ref-i_cal}, reference {i_on-i_ref}, online {len(y)-i_on} to {d[-1].date()}")
POL = {"Never update": Config("never"), "Interval feedback only (ACI)": Config("aci"),
       "Retrain every year": Config("schedule"), "Alarm: always recalibrate": Config("recalibrate"),
       "Alarm: always fine-tune": Config("fine_tune"), "Alarm: always retrain": Config("retrain"),
       "NEXUS (ordinary tests)": Config(test="iid"), "NEXUS (block tests)": Config()}
rows, keep = [], {}
for seed in range(3):
    make = lambda: Forecaster(seed=seed)
    base = make().fit(X[:i_cal], y[:i_cal])
    for name, cfg in POL.items():
        t0 = time.time(); r = run(base, X, y, i_cal, i_ref, i_on, cfg, make)
        rows.append(dict(policy=name, seed=seed, **metrics(y, r, i_on), sec=time.time() - t0))
        if seed == 0:
            keep[name] = r
df = pd.DataFrame(rows); df.to_csv("results/stock_runs.csv", index=False)
t = df.drop(columns="seed").groupby("policy", sort=False).mean().round(3); t.to_csv("results/stock_summary.csv")
print(t.to_string())
on = slice(i_on, None); rm = lambda p: np.sqrt(np.mean((y[on] - p) ** 2))
print("reference RMSE: tomorrow=today %.4f | HAR frozen %.4f" % (rm(X[on, 0]), rm(Linear(HAR).fit(X[:i_cal], y[:i_cal]).predict(X[on]))))
ev = [dict(e, date=str(d[e["row"]].date())) for e in keep["NEXUS (block tests)"]["events"]]
json.dump(ev, open("results/nexus_decisions.json", "w"), indent=1)
for e in ev: print({k: v for k, v in e.items() if k != "row"})
np.savez("results/plot_data.npz", y=y[on], dates=d[on].values.astype("datetime64[D]"),
         **{f"{k}_{a}": keep[n][a][on] for k, n in (("nexus", "NEXUS (block tests)"), ("never", "Never update")) for a in ("mu", "lo", "hi")})
