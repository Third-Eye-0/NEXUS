# Guide: how to run NEXUS

Run every command from the main project folder. Runtimes were measured on an Apple M5 Pro laptop (15 cores, 48 GB). With 4 cores expect the parallel studies to take about four times as long.

**Tested on macOS only.** The Windows and Linux commands below are the usual equivalents but are **untested**.

## 1. Install

You need Python 3.12 (3.11 or newer should work; only 3.12 was tested), about 1.5 GB of disk space, and internet access for the installation and the stock download.

macOS and Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell (untested):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

All later commands assume that the environment is active, so `python` is the one in `.venv`. On Windows the commands are the same.

For the PDFs only: [Tectonic](https://tectonic-typesetting.github.io), a small LaTeX program (macOS: `brew install tectonic`). It downloads LaTeX packages the first time.

## 2. Quick check (about 1 minute)

```bash
python -m pytest -q
python experiments/example_run.py
```

Correct: all tests pass (`66 passed`), and the second command prints a decision log and writes `results/figures/example_run.png`. In the log, an alarm comes shortly after time 2800, recalibration is rejected (`"error_ok": false`) and `fine_tune` is deployed.

## 3. Running the studies

| What | Command | Time | Output |
|---|---|---|---|
| Tests | `python -m pytest -q` | 30 s | `66 passed` |
| One simulated run | `python experiments/example_run.py` | 5 s | `results/example_run/`, `results/figures/example_run.png` |
| Monitoring study | `python experiments/run_monitoring.py configs/monitoring.yaml` | 12 min | `results/monitoring/` |
| Study of the tests | `python experiments/run_tests_study.py configs/tests_study.yaml` | 4 min | `results/tests_study/` |
| Simulation pilot | `python experiments/run_simulation.py configs/sim_pilot.yaml` | 80 s | `results/sim_pilot/` |
| **Full simulation** | `python experiments/run_simulation.py configs/sim_final.yaml` | 35 min | `results/sim_final/` |
| Rolling-window check | `python experiments/run_simulation.py configs/sim_rolling.yaml` | 8 min | `results/sim_rolling/` |
| Choice of the stock network | `python experiments/choose_network.py configs/stock_network.yaml` | 30 s | `results/stock_network/` |
| **Stock study** | `python experiments/run_stock.py configs/stock_final.yaml` | 1 to 2 min | `results/stock_final/` |
| All figures | `python experiments/make_figures.py sim_final stock_final` | 10 s | `results/figures/` |

**The saved results are in the project.** A command whose results already exist starts again if the folder `parts/` is missing, and then *overwrites* the saved files. To try things out, copy a config, change `name:` and run the copy.

What a correct result looks like:

- `results/monitoring/summary.csv`: for `S0, gaussian, 500, 50` a `mean_run_length` near 1,000.
- `results/tests_study/summary.csv`: at `truth` 0.85 or 1.10 with independent data the `rate` is roughly 0.03 to 0.08; with GARCH and `coverage` it is above 0.2.
- `results/sim_final/tables/policies.csv` (after step 5): `rmse_ratio` near 1.01 for `never` in S0 and near 1.23 in S4.
- `results/stock_final/data_report.json`: 1,256 training, 252 calibration and 251 reference days, and no bad rows.

Results on another machine can differ slightly in the last digits. With a later download the stock study also contains more days.

## 4. Another stock, or your own CSV

Copy `configs/stock_final.yaml` to, for example, `configs/my_stock.yaml` and change:

```yaml
name: my_stock
source: yahoo        # download from Yahoo Finance
symbol: MSFT
```

or

```yaml
name: my_stock
source: my_prices.csv
```

The CSV needs the columns `Date, High, Low, Close, Volume`, one row per trading day, with dates such as `2005-01-31`. More columns are ignored. The dates under `splits` must fit your data: at least about 500 training days, and 100 or more days each for calibration and reference.

```bash
python experiments/run_stock.py configs/my_stock.yaml
python experiments/stock_tables.py my_stock
```

`source: arch` uses the S&P 500 data shipped with the `arch` package. It needs no internet but ends in 2018, so the final test period from 2019 cannot be run with it.

## 5. Rebuild tables, figures and PDFs from saved results (about 1 minute)

```bash
python experiments/make_tables.py sim_final
python experiments/make_tables.py sim_rolling
python experiments/stock_tables.py stock_final
python experiments/stock_tables.py stock_sens_post_only
python experiments/stock_tables.py stock_sens_margin
python experiments/case_study.py
python experiments/make_figures.py sim_final stock_final
python experiments/check_numbers.py
python experiments/check_manual.py
tectonic -X compile docs/paper/paper.tex
```

`check_numbers.py` must end with `0 wrong` for every document. For the private PDF (only if you have the folder `private/`):

```bash
python private/make_figs.py
python private/check_examples.py
tectonic -X compile private/NEXUS_explained.tex
```

## 6. Resume an interrupted run

Start the same command again. Every finished task is a file in `results/<name>/parts/` and is skipped. To start from zero, delete that `parts/` folder. After changing a config or the code, always delete it, otherwise old and new results are mixed.

## 7. Common errors

| Message | Cause and fix |
|---|---|
| `ModuleNotFoundError: No module named 'torch'` | The environment is not active. Run `source .venv/bin/activate` (Windows: `.venv\Scripts\Activate.ps1`). |
| `No such file or directory: 'configs/...'` | You are not in the main project folder. |
| `Yahoo returned no data` | No internet, or Yahoo refuses requests for a while. Wait, or use `source: arch` or a CSV. |
| `... calibration points are too few for a 90% interval` | A calibration block has fewer than 9 rows. Check `splits`, `n_ucal`, `n_recal`. |
| PowerShell: running scripts is disabled | Run `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again. |
| The computer becomes slow | The studies use all cores but one. Set `workers` in `run_parallel` in `experiments/common.py`. |
| `check_manual.py` lists files | Describe the new files in `MANUAL.md`. |
| `check_numbers.py` says "not found" | Rebuild the tables (step 5), then check the tag. |
