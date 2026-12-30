import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
z = np.load("results/plot_data.npz"); d = pd.DatetimeIndex(z["dates"]); y = z["y"]
ev = json.load(open("results/nexus_decisions.json"))
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
f, (a, b) = plt.subplots(2, 1, figsize=(11, 7.2), sharex=True, layout="constrained")
vol = lambda v: 100 * np.sqrt(252 * np.exp(v))
a.fill_between(d, vol(z["nexus_lo"]), vol(z["nexus_hi"]), color="#9DBFE3", label="NEXUS 90% interval")
a.plot(d, vol(y), ".", ms=2, color="#333333", label="Actual")
a.set_yscale("log"); a.set_yticks([2, 5, 10, 20, 50, 100], ["2", "5", "10", "20", "50", "100"]); a.minorticks_off()
a.set_ylabel("Daily volatility, annualised (%)"); a.set_title("Next-day S&P 500 volatility forecasts", loc="left")
a.legend(loc="lower center", bbox_to_anchor=(.75, 1), ncols=2, frameon=False, markerscale=5)
for k, c, l, s in (("never", "#B5651D", "Never update", "--"), ("nexus", "#1F5FA8", "NEXUS", "-")):
    h = pd.Series((y >= z[k + "_lo"]) & (y <= z[k + "_hi"]), d).astype(float).rolling(126).mean() * 100
    b.plot(h, c=c, ls=s, lw=2, label=l)
b.axhline(90, c="#666666", lw=1, label="Target (90%)")
for e, mk, l in (("alarm", "v", "Alarm"), ("deploy", "o", "Fix deployed")):
    b.plot(pd.to_datetime([q["date"] for q in ev if q["event"] == e]), [67 if e == "alarm" else 64] * sum(q["event"] == e for q in ev), mk, c="#333333", mfc="#333333" if e == "alarm" else "white", ms=7, ls="", label=l)
b.set_ylim(62, 101); b.set_ylabel("Coverage, last 126 days (%)"); b.set_title("How often the interval contained the truth", loc="left")
b.legend(loc="upper center", bbox_to_anchor=(.5, -.1), ncols=5, frameon=False)
f.savefig("results/nexus_stock_results.png", dpi=170)
