"""Choose the network using data up to the end of 2005 only: train to 2003, compare on 2004-2005."""
import time
import numpy as np
from nexus.data import HAR, load_prices, make_dataset
from nexus.model import Forecaster, Linear

X, y, d = make_dataset(load_prices())
tr, va = d < "2004-01-01", (d >= "2004-01-01") & (d < "2006-01-01")
print("train", tr.sum(), "compare", va.sum())
print("tomorrow = today    ", round(np.sqrt(np.mean((y[va] - X[va, 0]) ** 2)), 4))
print("HAR (linear)        ", round(np.sqrt(np.mean((y[va] - Linear(HAR).fit(X[tr], y[tr]).predict(X[va])) ** 2)), 4))
print("linear, all features", round(np.sqrt(np.mean((y[va] - Linear().fit(X[tr], y[tr]).predict(X[va])) ** 2)), 4))
DESIGNS = {
    "A first design": dict(hidden=32, lr=2e-3, wd=1e-2, skip_lr=1.0),
    "B slow linear part": dict(hidden=16, lr=2e-3, wd=1e-2, skip_lr=0.1),
    "C B + strong decay": dict(hidden=16, lr=2e-3, wd=1.0, skip_lr=0.1),
    "D C + fixed line": dict(hidden=16, lr=2e-3, wd=1.0, skip_lr=0.0),
    "E D + slower": dict(hidden=16, lr=5e-4, wd=1.0, skip_lr=0.0),
    "F E, 32 wide": dict(hidden=32, lr=5e-4, wd=1.0, skip_lr=0.0)}
for name, kw in DESIGNS.items():
    r, n = [], []; t0 = time.time()
    for s in range(3):
        mu, sd = Forecaster(seed=s, **kw).fit(X[tr], y[tr]).predict(X[va])
        r.append(np.sqrt(np.mean((y[va] - mu) ** 2))); n.append(np.mean(np.log(sd) + .5 * ((y[va] - mu) / sd) ** 2))
    print(f"{name:20s} rmse {np.mean(r):.4f} (seeds {min(r):.4f}-{max(r):.4f})  nll {np.mean(n):.4f}  {(time.time()-t0)/3:.1f}s")
