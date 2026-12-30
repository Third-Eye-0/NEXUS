"""Check that every tagged number in the documents equals the saved result it claims to be.

A tag names a table, a row and a column:   sim/S4/gaussian/nexus_block/interval_score
LaTeX:     \\res{tag}{4.57}            Markdown:  4.57<!--tag-->
Add |pct, |k or |M to a tag when the text shows a percentage, thousands or millions, |abs for size only.

    python experiments/check_numbers.py            checks README, reports, the paper and the private PDF source"""
import re
import sys
from functools import lru_cache
import pandas as pd
from common import RESULTS, ROOT

TABLES = {   # name: (file, columns that identify a row)
    "sim": ("sim_final/tables/policies.csv", ["scenario", "noise", "policy"]),
    "rolling": ("sim_rolling/tables/policies.csv", ["scenario", "noise", "policy"]),
    "quality": ("sim_final/tables/decision_quality.csv", ["subset", "scenario", "noise", "policy"]),
    "overall": ("sim_final/tables/overall.csv", ["subset", "noise", "policy"]),
    "paired": ("sim_final/tables/paired.csv", ["scenario", "noise", "metric", "against"]),
    "rollpaired": ("sim_rolling/tables/paired.csv", ["scenario", "noise", "metric", "against"]),
    "detect": ("sim_final/tables/detection.csv", ["scenario", "noise", "group"]),
    "stages": ("sim_final/tables/stages.csv", ["noise", "stage"]),
    "accfix": ("sim_final/tables/acceptance.csv", ["scenario", "noise", "fix", "adequate", "n_val", "kind", "block_multiple"]),
    "accept": ("sim_final/tables/acceptance_overall.csv", ["noise", "group", "n_val", "version"]),
    "level": ("tests_study/summary.csv", ["bound", "test", "truth", "dependence", "n", "kind", "block_multiple"]),
    "monitor": ("monitoring/summary.csv", ["scenario", "noise", "n_ref", "block"]),
    "stock": ("stock_final/tables/metrics.csv", ["period", "policy"]),
    "stockevents": ("stock_final/tables/events_mean.csv", ["period", "policy"]),
    "case": ("stock_final/tables/case_study.csv", ["item"]),
    "dm": ("stock_final/tables/dm_tests.csv", ["period", "against", "loss"]),
    "linear": ("stock_final/tables/linear.csv", ["period", "forecast"]),
    "network": ("stock_network/comparison.csv", ["design"]),
    "sens_post": ("stock_sens_post_only/tables/metrics.csv", ["period", "policy"]),
    "sens_margin": ("stock_sens_margin/tables/metrics.csv", ["period", "policy"]),
    "sens_margin_dm": ("stock_sens_margin/tables/dm_tests.csv", ["period", "against", "loss"]),
}
SCALE = {"pct": 100, "k": 1e-3, "M": 1e-6}
DOCUMENTS = ["README.md", "docs/FINAL_REPORT.md", "docs/DECISIONS.md", "docs/paper/paper.tex", "private/NEXUS_explained.tex",
             *[str(p.relative_to(ROOT)) for p in sorted((ROOT / "private").glob("ch*.tex"))]]


@lru_cache(None)
def table(name):
    file, keys = TABLES[name]
    t = pd.read_csv(RESULTS / file)
    return {tuple(str(v) for v in row[keys]): row for _, row in t.iterrows()}


def lookup(tag):
    tag, *changes = tag.split("|")
    name, *key, column = tag.split("/")
    value = float(table(name)[tuple(key)][column])
    for c in changes:
        value = abs(value) if c == "abs" else value * SCALE[c]
    return value


def matches(value, text):
    """True if `text` is `value` correctly rounded to the number of decimals shown."""
    shown = text.replace(",", "").replace("{", "").replace("}", "").replace("$", "").replace("\u2212", "-")
    decimals = len(shown.split(".")[1]) if "." in shown else 0
    return abs(value - float(shown)) <= 0.5 * 10 ** -decimals + 1e-9


def tagged(text):
    yield from ((t, v) for t, v in re.findall(r"\\res\{([^{}]+)\}\{([^{}]+)\}", text))
    yield from ((t, v) for v, t in re.findall(r"([-\u2212]?[\d.,]*\d)%?\**<!--([a-z_]+/[^>]+?)-->", text))


def check(path):
    good, bad = 0, []
    for tag, shown in tagged(path.read_text()):
        try:
            value = lookup(tag)
            ok = matches(value, shown)
        except KeyError as e:
            value, ok = f"not found: {e}", False
        good += ok
        if not ok:
            bad.append(f"{path.name}: {tag} shows {shown}, saved value {value}")
    return good, bad


if __name__ == "__main__":
    failures = []
    for d in DOCUMENTS:
        if (ROOT / d).exists():
            good, bad = check(ROOT / d)
            print(f"{d}: {good} numbers correct, {len(bad)} wrong")
            failures += bad
    print("\n".join(failures))
    sys.exit(bool(failures))
