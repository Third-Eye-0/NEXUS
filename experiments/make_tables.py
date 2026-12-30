"""Rebuild every simulation table from saved raw results.

    python experiments/make_tables.py sim_final        -> results/sim_final/tables/*.csv

Every mean has a Monte Carlo standard error in the column ending in _se."""
import sys
import numpy as np
import pandas as pd
from common import RESULTS

SETTING = ["scenario", "noise"]


def mean_se(g, columns):
    out = {}
    for c in columns:
        v = g[c].dropna().astype(float)
        out[c] = v.mean()
        out[c + "_se"] = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
    return pd.Series(out)


def cluster_rate(hit, weight, seed):
    """Rate = sum(hit) / sum(weight) with a standard error that treats each series as one unit,
    because one series can contribute several alarms."""
    t = pd.DataFrame(dict(h=(hit * weight).astype(float), w=weight.astype(float), s=seed)).groupby("s").sum()
    if t.w.sum() == 0:
        return dict(rate=np.nan, se=np.nan, n=0)
    rate = t.h.sum() / t.w.sum()
    return dict(rate=rate, se=np.sqrt(((t.h - rate * t.w) ** 2).sum()) / t.w.sum(), n=int(t.w.sum()))


def policy_table(runs):
    cols = ["rmse_ratio", "coverage", "worst_coverage", "width", "interval_score", "rmse_ratio_late", "coverage_late",
            "interval_score_late", "false_alarms", "alarms_after", "delay", "missed", "cost", "cost_weighted", "retrains", "seconds"]
    return runs.groupby(SETTING + ["policy"], sort=False).apply(mean_se, cols, include_groups=False).reset_index()


def decision_quality(dep):
    """Per alarm: how often was an inadequate cheap fix deployed, an adequate one accepted, the right one chosen?"""
    d = dep[dep.policy.isin(["nexus_iid", "nexus_block", "davis", "recalibrate", "fine_tune"])].copy()
    cheap = d.fix.isin(["none", "recalibrate", "fine_tune"])
    d["bad_deploy"] = cheap & ~d.deployed_adequate.astype(bool)
    d["right"] = d.fix == d.cheapest
    rows = []
    for subset, part in (("all alarms", d), ("alarm after change", d[d.clean])):
        for key, g in part.groupby(SETTING + ["policy"], sort=False):
            one = pd.Series(1.0, g.index)
            available = (g.cheapest != "retrain").astype(float)
            row = dict(zip(SETTING + ["policy"], key), subset=subset, alarms=len(g))
            for name, hit, weight in (("inadequate_deployed", g.bad_deploy, one),
                                      ("cheap_fix_used_when_adequate_exists", g.fix.isin(["none", "recalibrate", "fine_tune"]), available),
                                      ("cheapest_adequate_chosen", g.right, one)):
                r = cluster_rate(hit, weight, g.seed)
                row[name], row[name + "_se"] = r["rate"], r["se"]
            for k in ("recalibrate", "fine_tune", "retrain", "none"):
                row["share_" + k] = (g.fix == k).mean()
            rows.append(row)
    return pd.DataFrame(rows)


def acceptance(dec):
    """Decision study: acceptance rate of truly adequate and truly inadequate candidates."""
    keys = SETTING + ["fix", "adequate", "n_val", "kind", "block_multiple"]
    t = dec.groupby(keys)[["error_ok", "coverage_ok", "accepted"]].agg(["mean", "count"])
    out = pd.DataFrame({c: t[c]["mean"] for c in ("error_ok", "coverage_ok", "accepted")})
    out["n"] = t["accepted"]["count"]
    out["accepted_se"] = np.sqrt(out.accepted * (1 - out.accepted) / out.n)
    return out.reset_index()


if __name__ == "__main__":
    folder = RESULTS / sys.argv[1]
    (folder / "tables").mkdir(exist_ok=True)
    runs, dep = pd.read_csv(folder / "runs.csv.gz"), pd.read_csv(folder / "deployments.csv.gz")
    tables = dict(policies=policy_table(runs), decision_quality=decision_quality(dep))
    if (folder / "decisions.csv.gz").exists():
        tables["acceptance"] = acceptance(pd.read_csv(folder / "decisions.csv.gz"))
    for name, t in tables.items():
        t.to_csv(folder / "tables" / f"{name}.csv", index=False)
        print(folder / "tables" / f"{name}.csv", len(t), "rows")
