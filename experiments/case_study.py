"""One real alarm followed from start to finish (NEXUS block, seed 0, alarm of August 2019).
Writes results/stock_final/tables/case_study.csv (item, value, note)."""
import json
import numpy as np
import pandas as pd
from common import RESULTS, load_config

folder = RESULTS / "stock_final"
conf = load_config("configs/stock_final.yaml")
c = conf["controller"]
report = json.loads((folder / "data_report.json").read_text())
i_on = report["train"] + report["calibration"] + report["reference"]
p = pd.read_csv(folder / "predictions.csv.gz")
p = p[(p.policy == "nexus_block") & (p.seed == 0)].reset_index(drop=True)
p["hit"], p["sq"] = (p.y >= p.lo) & (p.y <= p.hi), (p.y - p.mu) ** 2
events = next(e["events"] for e in json.loads((folder / "events.json").read_text()) if e["policy"] == "nexus_block" and e["seed"] == 0)
k = next(i for i, e in enumerate(events) if e["event"] == "alarm" and e["date"].startswith("2019"))
before, alarm, deploy, after = events[k - 1:k + 3]

rows = []


def add(item, value, note=""):
    rows.append(dict(item=item, value=value, note=note))


def block(name, first, length):
    a = p.iloc[first - i_on:first - i_on + length]
    add(name + "_days", length, f"{a.date.iloc[0]} to {a.date.iloc[-1]}")
    add(name + "_coverage", a.hit.mean(), "coverage of the model in use")
    add(name + "_rmse", np.sqrt(a.sq.mean()))
    add(name + "_vol", 100 * np.sqrt(252 * np.exp(a.y.mean())), "typical annualised volatility, %")


s = deploy["start"]
add("threshold", before["threshold"], "reference ready on " + before["date"])
add("steps_to_alarm", alarm["row"] - before["row"], f"alarm on {alarm['date']}, signal: {alarm['signal']}")
block("watch", before["row"] + 1, alarm["row"] - before["row"])
block("fit", s, c["n_fit"])
block("ucal", s + c["n_fit"], c["n_ucal"])
block("val", s + c["n_fit"] + c["n_ucal"] + c["gap"], c["n_val"])
block("newref", deploy["row"] + 1, c["n_ref"])
add("wait", deploy["row"] - alarm["row"], "deployed on " + deploy["date"] + ": " + deploy["fix"])
add("q_before", deploy["before_q"])
add("q_after", deploy["q"])
for t in deploy["tests"]:
    for name in ("q", "error_upper", "coverage_lower"):
        add(f"{t['fix']}_{name}", t[name], f"error_ok={t['error_ok']}, coverage_ok={t['coverage_ok']}, method={t['coverage_method']}")
add("cost", deploy["cost"])
add("cost_finetune", c["n_fit"] * conf["model"]["ft_epochs"] * conf["model"]["members"])
add("new_threshold", after["threshold"], "monitoring resumes after " + after["date"])
t = pd.DataFrame(rows)
t.to_csv(folder / "tables" / "case_study.csv", index=False)
print(t.to_string(index=False))
