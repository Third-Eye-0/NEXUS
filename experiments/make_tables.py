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


def overall(dep):
    """Decision quality pooled over all scenarios with the same noise (settings weighted by alarms)."""
    parts = []
    for noise, g in [("gaussian", dep[dep.noise == "gaussian"]), ("garch", dep[dep.noise == "garch"]), ("all", dep)]:
        pooled = g.assign(seed=g.scenario + g.noise + g.seed.astype(str), scenario="all", noise=noise)
        parts.append(decision_quality(pooled))
    return pd.concat(parts).drop(columns="scenario")


def paired(runs, ours="nexus_block"):
    """NEXUS minus each other policy on the same series. Negative: NEXUS is better."""
    rows = []
    for key, g in runs.groupby(SETTING, sort=False):
        for m in ("interval_score", "rmse_ratio", "cost"):
            wide = g.pivot(index="seed", columns="policy", values=m)
            for other in wide.columns.drop(ours):
                d = wide[ours] - wide[other]
                rows.append(dict(zip(SETTING, key), metric=m, against=other, diff=d.mean(), se=d.std(ddof=1) / np.sqrt(len(d)),
                                 ratio=wide[ours].mean() / wide[other].mean() if wide[other].mean() else np.nan))
    return pd.DataFrame(rows)


def detection(runs):
    """First alarm after the change, separately for runs without and with an earlier false alarm:
    after a false alarm the monitor is still busy collecting data when the change happens."""
    r = runs[runs.policy == "nexus_block"].copy()
    r["group"] = np.where(r.false_alarms == 0, "clean", "after false alarm")
    out = r.groupby(SETTING + ["group"], sort=False).agg(runs=("delay", "size"), mean_delay=("delay", "mean"), median_delay=("delay", "median"),
                                                         delay_se=("delay", "sem"), missed=("missed", "mean"))
    out["share"] = out.runs / out.groupby(level=[0, 1]).runs.transform("sum")
    return out.reset_index()


def stages(dep):
    """Inside the loop (NEXUS block): how often was a candidate inadequate, and how often was it then accepted?
    Stage 2 (fine-tuning) is only reached when recalibration was rejected."""
    rows = []
    d = dep[dep.policy == "nexus_block"]
    for noise, g in d.groupby("noise", sort=False):
        unit = g.scenario + g.seed.astype(str)
        yes = lambda c: g[c].astype(str).isin(["True", "1.0", "1"])
        for stage, reached in (("recalibrate", pd.Series(True, g.index)), ("fine_tune", ~yes("recalibrate_accepted"))):
            bad = reached & ~yes(stage + "_adequate")
            r = cluster_rate(yes(stage + "_accepted"), bad, unit)
            rows.append(dict(noise=noise, stage=stage, reached=int(reached.sum()), inadequate=int(bad.sum()), accepted=r["rate"], accepted_se=r["se"]))
        bad_any = ~yes("recalibrate_adequate") | ~yes("fine_tune_adequate")
        rows.append(dict(noise=noise, stage="any", reached=len(g), inadequate=int(bad_any.sum()), accepted=np.nan, accepted_se=np.nan))
    out = pd.DataFrame(rows)
    out["inadequate_share"] = out.inadequate / out.reached
    return out


def acceptance_overall(dec):
    """Acceptance pooled over scenarios. 'near' = inadequate, but by a small amount: MSE ratio below 1.25
    and coverage above 0.80. Those are the hard cases; far-off candidates are easy to reject."""
    near = ~dec.adequate & (dec.mse_ratio < 1.25) & (dec.coverage > 0.80)
    groups = {"adequate": dec.adequate, "inadequate": ~dec.adequate, "inadequate near": near}
    rows = []
    for noise in ("gaussian", "garch"):
        for name, mask in groups.items():
            d = dec[mask & (dec.noise == noise)]
            d = d.assign(version=d.kind + d.block_multiple.astype(str), one=1.0, unit=d.scenario + d.seed.astype(str))
            for (n, version), g in d.groupby(["n_val", "version"]):
                rows.append(dict(noise=noise, group=name, n_val=n, version=version, **cluster_rate(g.accepted, g.one, g.unit)))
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
    tables = dict(policies=policy_table(runs), decision_quality=decision_quality(dep), overall=overall(dep), detection=detection(runs), paired=paired(runs), stages=stages(dep))
    if (folder / "decisions.csv.gz").exists():
        dec = pd.read_csv(folder / "decisions.csv.gz")
        tables.update(acceptance=acceptance(dec), acceptance_overall=acceptance_overall(dec))
    for name, t in tables.items():
        t.to_csv(folder / "tables" / f"{name}.csv", index=False)
        print(folder / "tables" / f"{name}.csv", len(t), "rows")
