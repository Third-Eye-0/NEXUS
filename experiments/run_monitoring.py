"""Phase 3: does the monitor keep its false alarm rate, and how fast does it detect each change?
The change happens right after the reference block, so the first alarm time is the delay."""
import sys
import numpy as np
import pandas as pd
from common import RESULTS, load_config, run_parallel
from nexus.conformal import conformal_q, scores
from nexus.data.simulate import simulate
from nexus.model import Forecaster
from nexus.monitor import Monitor


def one(name, scenario, noise, seed, n_ref, block, cfg):
    a, b = cfg["n_train"], cfg["n_train"] + cfg["n_cal"]
    c = b + n_ref
    X, y, _ = simulate(scenario, noise, c + cfg["horizon"], change=c, ramp=cfg["ramp"], seed=seed)
    model = Forecaster(seed=seed).fit(X[:a], y[:a])
    s = scores(*model.predict(X), y)
    q = conformal_q(s[a:b])
    mon = Monitor(s[b:c], q, k=cfg["cusum_k"], arl=cfg["arl"], block=block, seed=seed)
    alarm = next((i for i, v in enumerate(s[c:], 1) if mon.update(v)), None)
    return dict(scenario=scenario, noise=noise, seed=seed, n_ref=n_ref, block=block, threshold=mon.h, alarm=alarm)


def summarise(df, horizon):
    rows = []
    for (s, n, r, b), g in df.groupby(["scenario", "noise", "n_ref", "block"]):
        t = g.alarm.fillna(horizon)
        alarms = g.alarm.notna().sum()
        rate = alarms / t.sum()
        se = np.sqrt(((g.alarm.notna() - rate * t) ** 2).sum()) / t.sum() / rate ** 2      # delta method for a ratio
        rows.append(dict(scenario=s, noise=n, n_ref=r, block=b, reps=len(g), mean_run_length=round(1 / rate),
                         run_length_se=round(se), median=t.median(),
                         q90=t.quantile(.9), alarm_within_1000=round((g.alarm <= 1000).mean(), 3), no_alarm=round(1 - alarms / len(g), 3)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cfg = load_config(sys.argv[1])
    tasks = [dict(name=f"{s}_{n}_{r}_{b}_{seed}", scenario=s, noise=n, seed=seed, n_ref=r, block=b, cfg=cfg)
             for s, n in cfg["settings"] for r in cfg["n_ref"] for b in cfg["block"]
             for seed in range(cfg["first_seed"], cfg["first_seed"] + cfg["reps"])]
    out = RESULTS / cfg["name"]
    df = pd.DataFrame(run_parallel(one, tasks, out / "parts"))
    df.to_csv(out / "runs.csv", index=False)
    table = summarise(df, cfg["horizon"])
    table.to_csv(out / "summary.csv", index=False)
    print(table.to_string(index=False))
