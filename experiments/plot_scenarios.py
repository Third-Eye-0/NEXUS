"""One example path per scenario -> results/figures/scenarios.png"""
from common import BLUE, GREY, new_figure, save_figure
from nexus.data.simulate import simulate

PANELS = [("S0", "gaussian", "no change"), ("S1", "gaussian", "sigma doubles"), ("S2", "gaussian", "sigma halves"),
          ("S3", "gaussian", "mean 0 to 5"), ("S4", "gaussian", "phi 0.9 to 0.2"), ("S5", "gaussian", "threshold AR"),
          ("S6", "gaussian", "phi changes slowly"), ("S0", "garch", "no change, GARCH"),
          ("S1", "garch", "sigma doubles, GARCH"), ("S4", "garch", "phi 0.9 to 0.2, GARCH")]
fig, axes = new_figure(5, 2, (10, 9), sharex=True)
for ax, (s, kind, text) in zip(axes.flat, PANELS):
    ax.plot(simulate(s, kind, 1200, change=600, ramp=400, seed=4)[1], c=BLUE, lw=.8)
    ax.axvline(600, c=GREY, ls="--", lw=1)
    ax.set_title(f"{s}: {text}")
for ax in axes[-1]:
    ax.set_xlabel("time (change at 600)")
save_figure(fig, "scenarios")
