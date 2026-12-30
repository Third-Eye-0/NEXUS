"""Choose the stock network on data before 2005: lowest average NLL on 2004.
Writes results/stock_network/comparison.csv."""
import sys
import numpy as np
import pandas as pd
from common import RESULTS, load_config
from nexus.data.stocks import HAR, load_dataset
from nexus.model import Forecaster, Linear

conf = load_config(sys.argv[1])
X, y, dates, _ = load_dataset(last="2004-12-31")
a, b = [(dates >= p[0]) & (dates < p[1]) for p in (conf["train"], conf["compare"])]
rmse = lambda mu: np.sqrt(np.mean((y[b] - mu) ** 2))
har = Linear(HAR).fit(X[a], y[a])
sd = np.std(y[a] - har.predict(X[a]))
rows = [dict(design="tomorrow = today", rmse=rmse(X[b, 0])),
        dict(design="HAR regression", rmse=rmse(har.predict(X[b])),
             nll=np.mean(np.log(sd) + 0.5 * ((y[b] - har.predict(X[b])) / sd) ** 2))]
for name, kw in conf["designs"].items():
    r, n = [], []
    for seed in range(conf["seeds"]):
        mu, sd = Forecaster(**kw, seed=seed).fit(X[a], y[a]).predict(X[b])
        r.append(rmse(mu))
        n.append(np.mean(np.log(sd) + 0.5 * ((y[b] - mu) / sd) ** 2))
    rows.append(dict(design=name, rmse=np.mean(r), rmse_seed_sd=np.std(r, ddof=1), nll=np.mean(n), nll_seed_sd=np.std(n, ddof=1)))
t = pd.DataFrame(rows).round(4)
(RESULTS / conf["name"]).mkdir(exist_ok=True)
t.to_csv(RESULTS / conf["name"] / "comparison.csv", index=False)
print(f"{a.sum()} training days, {b.sum()} comparison days\n", t.to_string(index=False))
