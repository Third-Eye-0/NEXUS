"""Phase 4: false acceptance at the edge of H0, and power, for iid and block versions.

Error test: truth y_t = 0.9 y_{t-1} + e_t, benchmark = truth, candidate = truth + a * y_{t-1}.
Its MSE ratio is exactly 1 + a^2 Var(y), because e_t is uncorrelated with y_{t-1}.
The sign of a matters under dependence: 'high' means the slope is too large, 'low' too small.
Coverage test: a hit is |e_t| <= the chosen quantile of |e|, so true coverage is known."""
import sys
import numpy as np
import pandas as pd
from common import RESULTS, load_config, run_parallel
from nexus.data.simulate import noise
from nexus.tests_stat import block_length, coverage_test, error_test

BURN = 300


def draw(dependence, n, rng):
    """Shocks e and the regressor x that the bad candidate misuses."""
    if dependence == "independent":
        return rng.standard_normal(n), rng.standard_normal(n)
    e = noise("garch" if dependence == "garch" else "gaussian", n + BURN, rng)
    y = np.zeros(n + BURN)
    for t in range(1, n + BURN):
        y[t] = 0.9 * y[t - 1] + e[t]
    return e[BURN:], y[BURN - 1:-1] * np.sqrt(1 - 0.9 ** 2)      # scaled to variance 1


def one(name, dependence, n, seed, quantiles, cfg):
    rng = np.random.default_rng([seed, n])
    kinds = [("iid", 1)] + [("block", m) for m in cfg["block_multiples"]]
    count = {}

    def add(*key, ok):
        count[key] = count.get(key, 0) + ok

    for i in range(cfg["chunk_size"]):
        e, x = draw(dependence, n, rng)
        for bound in cfg["bounds"]:
            for kind, m in kinds:
                kw = dict(level=cfg["level"], reps=cfg["boot_reps"], seed=seed * 1000 + i, kind=kind,
                          block=m * block_length(n), bound=bound)
                for r in cfg["mse_ratio"]:
                    for slope, sign in (("high", 1), ("low", -1)):
                        ok = error_test((e - sign * np.sqrt(r - 1) * x) ** 2, e ** 2, 0.10, **kw)[0]
                        add("error_" + slope, r, bound, kind, m, ok=ok)
                for c, q in zip(cfg["coverage"], quantiles):
                    add("coverage", c, bound, kind, m, ok=coverage_test(np.abs(e) <= q, 0.85, **kw)[0])
    return [dict(dependence=dependence, n=n, seed=seed, test=k[0], truth=k[1], bound=k[2], kind=k[3],
                 block_multiple=k[4],
                 accepted=int(v), reps=cfg["chunk_size"]) for k, v in count.items()]


if __name__ == "__main__":
    cfg = load_config(sys.argv[1])
    big = {d: np.abs(noise("garch" if d == "garch" else "gaussian", 4_000_000, np.random.default_rng(1)))
           for d in cfg["dependence"]}
    q = {d: [float(np.quantile(v, c)) for c in cfg["coverage"]] for d, v in big.items()}
    tasks = [dict(name=f"{d}_{n}_{s}", dependence=d, n=n, seed=s, quantiles=q[d], cfg=cfg) for d in cfg["dependence"]
             for n in cfg["n_val"] for s in range(cfg["first_seed"], cfg["first_seed"] + cfg["chunks"])]
    out = RESULTS / cfg["name"]
    df = pd.DataFrame([r for part in run_parallel(one, tasks, out / "parts") for r in part])
    df.to_csv(out / "runs.csv", index=False)
    keys = ["bound", "test", "truth", "dependence", "n", "kind", "block_multiple"]
    t = df.groupby(keys)[["accepted", "reps"]].sum().reset_index()
    t["rate"] = t.accepted / t.reps
    t["mc_se"] = np.sqrt(t.rate * (1 - t.rate) / t.reps)
    t.to_csv(out / "summary.csv", index=False)
    t["version"] = t.kind + t.block_multiple.astype(str)
    t = t[t.truth.isin([1.10, 0.85])]                       # print only the edge of H0; the target is 0.05
    print(t.pivot_table(index=["test", "dependence", "n"], columns=["bound", "version"], values="rate").round(3).to_string())
