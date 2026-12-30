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


def run_parallel(function, tasks, parts, workers=None):
    """Run function(**task) for every task and save each result as parts/<name>.json.
    Tasks whose file already exists are skipped, so an interrupted run can be restarted."""
    import json
    import os
    import time
    from concurrent.futures import ProcessPoolExecutor, as_completed
    parts = Path(parts)
    parts.mkdir(parents=True, exist_ok=True)
    todo = [t for t in tasks if not (parts / f"{t['name']}.json").exists()]
    print(f"{len(tasks)} tasks, {len(tasks) - len(todo)} already done", flush=True)
    start = time.time()
    with ProcessPoolExecutor(workers or max(1, os.cpu_count() - 1)) as pool:
        jobs = {pool.submit(function, **t): t["name"] for t in todo}
        for i, job in enumerate(as_completed(jobs), 1):
            out = parts / f"{jobs[job]}.json"
            out.with_suffix(".tmp").write_text(json.dumps(job.result(), default=lambda v: v.item()))
            out.with_suffix(".tmp").rename(out)          # rename is atomic: no half-written files
            if i % max(1, len(todo) // 20) == 0:
                took = time.time() - start
                print(f"{i}/{len(todo)}  {took:.0f}s, about {took / i * (len(todo) - i):.0f}s left", flush=True)
    return [json.loads((parts / f"{t['name']}.json").read_text()) for t in tasks]
