"""Rebuild every results figure from saved tables.

    python experiments/make_figures.py sim_final stock_final"""
import json
import sys
import numpy as np
import pandas as pd
from common import AQUA, BLUE, GREY, INK, LIGHT, ORANGE, RESULTS, new_figure, save_figure
from nexus.metrics import rolling_coverage

LABEL = {"never": "Never update", "schedule": "Retrain on schedule", "recalibrate": "Always recalibrate",
         "fine_tune": "Always fine-tune", "retrain": "Always retrain", "aci": "ACI", "davis": "Davis-style",
         "nexus_iid": "NEXUS iid", "nexus_block": "NEXUS block"}
SETTINGS = [("S0", "gaussian"), ("S1", "gaussian"), ("S2", "gaussian"), ("S3", "gaussian"), ("S4", "gaussian"),
            ("S5", "gaussian"), ("S6", "gaussian"), ("S0", "garch"), ("S1", "garch"), ("S4", "garch")]


def title(s, n):
    return s + (" GARCH" if n == "garch" else "")


def test_level():
    """Phase 4: false acceptance at the edge of H0."""
    t = pd.read_csv(RESULTS / "tests_study" / "summary.csv")
    t = t[(t.bound == "percentile") & t.truth.isin([1.10, 0.85]) & (t.block_multiple == 1)]
    rows = [("coverage", "Coverage test"), ("error_low", "Error test, slope too low"), ("error_high", "Error test, slope too high")]
    cols = [("independent", "independent data"), ("ar1", "AR(1)"), ("garch", "AR(1) with GARCH noise")]
    fig, axes = new_figure(3, 3, (9.5, 7), sharex=True, sharey="row")
    for r, (test, name) in enumerate(rows):
        for c, (dep, dep_name) in enumerate(cols):
            ax = axes[r, c]
            for kind, col, mark in (("iid", ORANGE, "o"), ("block", BLUE, "s")):
                g = t[(t.test == test) & (t.dependence == dep) & (t.kind == kind)]
                ax.errorbar(g.n, g.rate, 2 * g.mc_se, c=col, marker=mark, ms=5, lw=1.8, label=kind)
            ax.axhline(0.05, c=GREY, ls="--", lw=1)
            ax.set_xscale("log")
            ax.set_xticks([100, 200, 400, 800], ["100", "200", "400", "800"])
            ax.minorticks_off()
            ax.set_ylim(-0.01, 0.33 if r == 0 else 0.25)
            if r == 0:
                ax.set_title(dep_name)
        axes[r, 0].set_ylabel(name + "\nfalse acceptance")
        axes[r, 0].text(800, 0.085, "dashed: nominal 5%", fontsize=8, color=GREY, ha="right", va="bottom")
    for ax in axes[-1]:
        ax.set_xlabel("validation size |V|")
    axes[0, 0].legend(loc="upper right")
    save_figure(fig, "test_level")


def monitoring():
    """Phase 3: achieved average run length for several bootstrap blocks."""
    t = pd.read_csv(RESULTS / "monitoring" / "summary.csv")
    t = t[t.scenario == "S0"]
    fig, axes = new_figure(1, 2, (9, 3.3), sharey=True)
    for ax, n_ref in zip(axes, (500, 1000)):
        for noise, col, mark in (("gaussian", BLUE, "o"), ("garch", ORANGE, "s")):
            g = t[(t.noise == noise) & (t.n_ref == n_ref)]
            ax.errorbar(g.block, g.mean_run_length, 2 * g.run_length_se, c=col, marker=mark, ms=6, label=noise.replace("garch", "GARCH").replace("gaussian", "Gaussian"))
        ax.axhline(1000, c=GREY, ls="--", lw=1)
        ax.set_title(f"reference block of {n_ref} steps")
        ax.set_xlabel("bootstrap block length")
        ax.set_ylim(0, 1700)
    axes[0].set_ylabel("steps to a false alarm\n(target 1,000)")
    axes[0].legend(loc="lower right")
    save_figure(fig, "monitoring")


def policy_dots(folder, metric, name, xlabel, reference=None):
    t = pd.read_csv(RESULTS / folder / "tables" / "policies.csv")
    fig, axes = new_figure(2, 5, (12.5, 6), sharey=True)
    order = list(LABEL)[::-1]
    for ax, (s, n) in zip(axes.flat, SETTINGS):
        g = t[(t.scenario == s) & (t.noise == n)].set_index("policy").loc[order]
        colours = [BLUE if p == "nexus_block" else ORANGE if p == "nexus_iid" else INK for p in order]
        ax.hlines(range(len(order)), g[metric] - 2 * g[metric + "_se"], g[metric] + 2 * g[metric + "_se"], color=colours, lw=1.5)
        ax.scatter(g[metric], range(len(order)), c=colours, s=28, zorder=3)
        if reference is not None:
            ax.axvline(reference, c=GREY, ls="--", lw=1)
        ax.set_title(title(s, n))
        ax.set_yticks(range(len(order)), [LABEL[p] for p in order])
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    save_figure(fig, name)


def acceptance(folder):
    """How often truly adequate and truly inadequate candidates pass, by |V|."""
    d = pd.read_csv(RESULTS / folder / "decisions.csv.gz")
    d = d[d.block_multiple == 1]
    fig, axes = new_figure(2, 2, (9, 6), sharex=True, sharey="row")
    for c, noise in enumerate(("gaussian", "garch")):
        for r, adequate in enumerate((True, False)):
            ax = axes[r, c]
            for kind, col, mark in (("iid", ORANGE, "o"), ("block", BLUE, "s")):
                g = d[(d.noise == noise) & (d.adequate == adequate) & (d.kind == kind)].groupby("n_val").accepted.agg(["mean", "count"])
                ax.errorbar(g.index, g["mean"], 2 * np.sqrt(g["mean"] * (1 - g["mean"]) / g["count"]), c=col, marker=mark, ms=5, label=kind)
            ax.set_xscale("log")
            ax.set_xticks([100, 200, 400, 800], ["100", "200", "400", "800"])
            ax.minorticks_off()
            ax.set_ylim(0, 1 if adequate else 0.2)
            ax.set_title(f"{'Adequate' if adequate else 'Inadequate'} candidates, {'GARCH' if noise == 'garch' else 'Gaussian'} noise")
            if not adequate:
                ax.axhline(0.05, c=GREY, ls="--", lw=1)
                ax.set_xlabel("validation size |V|")
        axes[0, 0].set_ylabel("accepted (higher is better)")
        axes[1, 0].set_ylabel("accepted (should be below 0.05)")
    axes[0, 0].legend(loc="lower right")
    save_figure(fig, "acceptance")


def stock(folder):
    p = pd.read_csv(RESULTS / folder / "predictions.csv.gz", parse_dates=["date"])
    p = p[p.seed == 0]
    events = next(e["events"] for e in json.loads((RESULTS / folder / "events.json").read_text())
                  if e["policy"] == "nexus_block" and e["seed"] == 0)
    vol = lambda v: 100 * np.sqrt(252 * np.exp(v))
    fig, (a, b) = new_figure(2, 1, (11, 7), sharex=True)
    n = p[p.policy == "nexus_block"]
    a.fill_between(n.date, vol(n.lo), vol(n.hi), color="#b6d5f8", lw=0, label="NEXUS 90% interval")
    a.plot(n.date, vol(n.y), ".", ms=1.5, c=INK, label="actual")
    a.set_yscale("log")
    a.set_yticks([2, 5, 10, 20, 50, 100], ["2", "5", "10", "20", "50", "100"])
    a.minorticks_off()
    a.set_title("Daily S&P 500 volatility, annualised % (NEXUS block, seed 0)")
    a.legend(loc="upper left", ncols=2, markerscale=6)
    for policy, col, ls in (("never", ORANGE, "--"), ("aci", AQUA, "-"), ("nexus_block", BLUE, "-")):
        g = p[p.policy == policy]
        hit = ((g.y >= g.lo) & (g.y <= g.hi)).to_numpy(float)
        b.plot(g.date.iloc[251:], 100 * rolling_coverage(hit, 252), c=col, ls=ls, lw=1.8, label=LABEL[policy])
    b.axhline(90, c=GREY, lw=1)
    b.set_title("Coverage over the last 252 trading days, %")
    b.set_ylim(70, 101)
    for kind, y0, mark, face, label in (("alarm", 73.5, "v", INK, "alarm"), ("deploy", 71.5, "o", "white", "fix deployed")):
        days = pd.to_datetime([e["date"] for e in events if e["event"] == kind])
        b.plot(days, [y0] * len(days), mark, c=INK, mfc=face, ms=6, ls="", label=label)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=5)
    for ax in (a, b):
        ax.axvspan(pd.Timestamp("2019-01-01"), n.date.iloc[-1], color=LIGHT, alpha=0.35, lw=0)
        for d in ("2008-09-15", "2020-03-15"):
            ax.axvline(pd.Timestamp(d), c=GREY, ls=":", lw=1)
    a.text(pd.Timestamp("2019-02-15"), a.get_ylim()[0] * 1.1, "shaded: final test period", fontsize=8.5, color=GREY)
    for d, text in (("2008-09-15", "Sep 2008"), ("2020-03-15", "Mar 2020")):
        b.text(pd.Timestamp(d), 100.8, " " + text, fontsize=8.5, color=GREY, va="top")
    save_figure(fig, "stock")


def stock_metrics(folder):
    t = pd.read_csv(RESULTS / folder / "tables" / "metrics.csv")
    fig, axes = new_figure(1, 3, (12, 3.8), sharey=True)
    order = list(LABEL)[::-1]
    for ax, (m, text) in zip(axes, (("rmse", "RMSE of log variance"), ("coverage", "coverage"), ("interval_score", "interval score (lower is better)"))):
        for period, shift, col, mark in (("2007-2018", 0.15, ORANGE, "o"), ("2019 onwards", -0.15, BLUE, "s")):
            g = t[t.period == period].set_index("policy").loc[order]
            pos = np.arange(len(order)) + shift
            ax.hlines(pos, g[m + "_low"], g[m + "_high"], color=col, lw=1.5)
            ax.scatter(g[m], pos, c=col, marker=mark, s=24, zorder=3, label=period)
        ax.set_xlabel(text)
        ax.set_yticks(range(len(order)), [LABEL[p] for p in order])
    axes[1].axvline(0.9, c=GREY, ls="--", lw=1)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncols=2)
    save_figure(fig, "stock_metrics")


if __name__ == "__main__":
    sim, stocks = sys.argv[1:3]
    test_level()
    monitoring()
    policy_dots(sim, "interval_score", "sim_interval_score", "interval score")
    policy_dots(sim, "rmse_ratio", "sim_rmse", "RMSE / best possible", 1.0)
    policy_dots(sim, "coverage", "sim_coverage", "coverage", 0.9)
    acceptance(sim)
    stock(stocks)
    stock_metrics(stocks)
