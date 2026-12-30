"""Shared by every experiment script: project paths, config loading, figure style."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, GREY, LIGHT = "#191919", "#666666", "#d9d9d9"


def load_config(path):
    import yaml
    return yaml.safe_load(Path(path).read_text())


def new_figure(rows=1, cols=1, size=(8, 4), **kw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GREY,
        "xtick.color": GREY, "ytick.color": GREY, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#ececec", "axes.axisbelow": True, "legend.frameon": False,
        "axes.titlelocation": "left", "axes.titlesize": 10.5, "lines.linewidth": 2})
    return plt.subplots(rows, cols, figsize=size, layout="constrained", **kw)


def save_figure(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=170)
    print("saved", FIGURES / f"{name}.png")
