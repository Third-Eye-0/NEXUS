"""Phase 5: one annotated NEXUS run -> results/example_run/{log.json, example_run.png}.
The seed is the first development seed whose first alarm comes after the change; it is an illustration."""
import json
import numpy as np
from common import AQUA, BLUE, GREY, INK, ORANGE, RESULTS, load_config, new_figure, save_figure
from nexus.baselines import run_policy
from nexus.controller import Config
from nexus.data.simulate import simulate
from nexus.metrics import rolling_coverage
from nexus.model import Forecaster

conf = load_config("configs/sim_pilot.yaml")
cfg, cut, change = Config(**conf["controller"]), (1500, 2000, 2500), 2800
for seed in range(20):
    X, y, _ = simulate("S4", "gaussian", 5800, change, seed=seed)
    make = lambda: Forecaster(**conf["model"], seed=seed)
    base = make().fit(X[:cut[0]], y[:cut[0]])
    r = run_policy("nexus_block", base, X, y, *cut, cfg, make, seed=seed)
    if r["events"][0]["row"] >= change:
        break
never = run_policy("never", base, X, y, *cut, cfg, make)
(RESULTS / "example_run").mkdir(parents=True, exist_ok=True)
log = [{k: v for k, v in e.items() if k not in ("before", "after")} for e in r["events"]]
(RESULTS / "example_run" / "log.json").write_text(json.dumps(dict(scenario="S4", seed=seed, change=change, events=log), indent=1))
print(json.dumps(log, indent=1))

on = np.arange(cut[2], len(y))
fig, (a, b, c) = new_figure(3, 1, (10, 7.5), sharex=True, height_ratios=[1.3, 1, 1])
a.fill_between(on, r["lo"][on], r["hi"][on], color="#b6d5f8", lw=0, label="NEXUS 90% interval")
a.plot(on, y[on], ".", ms=2, c=INK, label="observed")
a.set_title(f"S4 (phi 0.9 to 0.2 at time {change}), seed {seed}: data and interval")
a.legend(loc="lower right", ncols=2, markerscale=4)
W = 200
for res, col, ls, name in ((never, ORANGE, "--", "never update"), (r, BLUE, "-", "NEXUS")):
    err = np.convolve((y - res["mu"])[on] ** 2, np.ones(W) / W, "valid")
    b.plot(on[W - 1:], np.sqrt(err), c=col, ls=ls, label=name)
    hit = (y[on] >= res["lo"][on]) & (y[on] <= res["hi"][on])
    c.plot(on[W - 1:], 100 * rolling_coverage(hit.astype(float), W), c=col, ls=ls, label=name)
b.set_title(f"RMSE over the last {W} steps (1.0 is the best possible)")
c.set_title(f"Coverage over the last {W} steps, %")
c.axhline(90, c=GREY, lw=1)
b.legend(loc="upper right", ncols=2)
c.set_xlabel("time")
top = a.get_ylim()[1]
for ax in (a, b, c):
    ax.axvline(change, c=GREY, ls=":", lw=1.2)
    for e in r["events"]:
        if e["event"] != "reference":
            ax.axvline(e["row"], c=ORANGE if e["event"] == "alarm" else AQUA, lw=1.2)
        if ax is a and e["event"] != "reference":
            text = f"alarm\n({e['signal']})" if e["event"] == "alarm" else f"deployed:\n{e['fix'].replace('_', '-')}"
            ax.annotate(text, (e["row"], top), xytext=(4, -2), textcoords="offset points", va="top", fontsize=8.5)
a.annotate("change", (change, a.get_ylim()[0]), xytext=(-4, 4), textcoords="offset points", ha="right", fontsize=8.5)
save_figure(fig, "example_run")
