# Manual: what every file does

```
nexus/                 the method (import this)
  data/simulate.py       simulated series S0-S6
  data/stocks.py         S&P 500 prices -> features and target
  model.py               networks, training, fine-tuning, linear benchmark
  conformal.py           interval width q
  monitor.py             CUSUM alarms
  tests_stat.py          block bootstrap, error test, coverage test
  controller.py          the NEXUS loop
  baselines.py           the other eight policies
  metrics.py             scores, truth labels, Diebold-Mariano test
configs/               one YAML file per experiment
experiments/           scripts that run studies, build tables and figures
tests/                 automatic checks (pytest)
docs/                  theory, notes, decisions, progress, paper, final report
results/               saved raw results, tables and figures
nexus_stock/           version 1, kept unchanged as a record
private/               study PDF, not in git
```

## How data move through the project

1. **Prices.** `nexus/data/stocks.py` downloads or loads daily high, low and close, removes bad rows, and makes one row per day: five features known at the close of day `t`, and the target, the log variance of day `t+1`. In simulations `nexus/data/simulate.py` produces the rows instead.
2. **First model.** `nexus/model.py` trains on the first block. `nexus/conformal.py` finds `q` on the calibration block.
3. **Every step.** `nexus/controller.py` predicts `mu +- q sigma`, then sees the truth and gives the score to `nexus/monitor.py`.
4. **Alarm.** The controller collects `U`, a gap and `V`, builds the candidates and asks `nexus/tests_stat.py` for both tests.
5. **Decision.** The cheapest candidate that passes is deployed, else a new network is trained. Everything is logged in a list of events.
6. **Evaluation.** The scripts in `experiments/` save predictions and events to `results/`; `nexus/metrics.py` scores them; other scripts turn them into tables and figures.

## `nexus/`: the method

### `nexus/__init__.py`, `nexus/data/__init__.py`
Empty. They make the folders importable packages.

### `nexus/data/simulate.py`
- **Purpose:** series with one change at a known time. **Why:** only with a known truth can we say whether a decision was right.
- `simulate(scenario, kind, n, change, ramp, seed)` -> features, target, true conditional mean.
- `truth_sample(...)` -> a long separate sample with parameters frozen at one time; used to label candidates as adequate.
- `noise(kind, n, rng)` -> normal or GARCH shocks. `params_at(...)` -> parameters at time `t`.
- **Used by:** `experiments/run_simulation.py`, `run_monitoring.py`, `run_tests_study.py`, `example_run.py`, `plot_scenarios.py`, tests. **Without it:** no simulation study.

### `nexus/data/stocks.py`
- **Purpose:** clean prices and look-ahead-free features.
- `load_prices(source, symbol)` -> prices and their origin (cached download, `arch` package or CSV). `clean(df)` -> usable rows and a report. `make_dataset(df)` -> `X, y, dates`. `load_dataset(...)` -> all of this in one call.
- **Used by:** `experiments/run_stock.py`, `choose_network.py`, `tests/test_stocks.py`. **Without it:** no stock study.

### `nexus/model.py`
- **Purpose:** the forecasters. `MLP` (simulations) and `Residual` (stocks) are the networks.
- `Forecaster.fit(X, y)` trains with early stopping, then refits on all rows. `.fine_tune(X, y)` returns an updated copy. `.predict(X)` -> mean and standard deviation. `.cost` counts sample-steps.
- `Linear(cols).fit / .predict`: least squares, the benchmark of the error test. `nll`: the training loss.
- **Used by:** controller, baselines, experiments. **Without it:** nothing to monitor or update.

### `nexus/conformal.py`
- `scores(mu, sigma, y)` -> `|y - mu| / sigma`. `conformal_q(s, level)` -> the interval factor, or an error if there are too few points.
- **Used by:** controller, baselines, experiments. **Without it:** no intervals.

### `nexus/monitor.py`
- `Monitor(ref_scores, q, k, arl)` learns normal behaviour and its threshold; `.update(s)` -> name of the alarm signal or `None`.
- `signals`, `run_lengths`, `average_run_length`: helpers for the threshold.
- **Used by:** `nexus/controller.py`, `experiments/run_monitoring.py`. **Without it:** no alarms, so no updates.

### `nexus/tests_stat.py`
- `block_indices(...)` -> row numbers for resamples (block 1 is the ordinary bootstrap). `bootstrap_deviations(...)` -> copies of the error of a mean.
- `error_test(...)` -> passed, upper bound. `coverage_test(...)` -> passed, lower bound, method. `binomial_lower(...)` -> exact bound.
- **Used by:** controller, baselines (Davis), monitor, experiments. **Without it:** no evidence behind a decision.

### `nexus/controller.py`
- `Config`: every setting of the method. `Fix`: what a decision returns.
- `recalibrate`, `fine_tune`, `retrain`, `benchmark`: build the candidates. `test_candidate`: both tests. `nexus_decide`: the decision rule.
- `run(...)`: the loop for all alarm-based policies -> forecasts, events, cost.
- **Used by:** baselines, experiments. **Without it:** there is no NEXUS.

### `nexus/baselines.py`
- `run_policy(name, ...)`: one entry point for all nine policies. `davis_decide`: selection adapted from Davis et al. `run_never`, `run_aci`, `run_schedule`: policies without a monitor. `always_*`: fixed reaction to an alarm.
- **Used by:** `experiments/run_simulation.py`, `run_stock.py`, `example_run.py`. **Without it:** no comparison.

### `nexus/metrics.py`
- `interval_score`, `rolling_coverage`, `forecast_metrics`, `detection_metrics`; `adequacy(...)`: truth label from a long sample; `newey_west_variance`, `diebold_mariano`.
- **Used by:** baselines and all evaluation scripts. **Without it:** no results.

## `configs/`: settings of each experiment

| File | Purpose |
|---|---|
| `configs/monitoring.yaml` | phase 3: false alarm rate and delay |
| `configs/tests_study.yaml` | phase 4: the tests at the edge of H0 |
| `configs/sim_pilot.yaml` | pilot, 20 repetitions |
| `configs/sim_final.yaml` | final simulation, 500 repetitions, frozen |
| `configs/sim_rolling.yaml` | sensitivity: retraining on a rolling window |
| `configs/stock_network.yaml` | choice of the stock network, data before 2005 |
| `configs/stock_dev.yaml` | stock run up to 2018 |
| `configs/stock_final.yaml` | final stock run, frozen |
| `configs/stock_sens_post_only.yaml` | sensitivity: retraining on post-alarm data only |
| `configs/stock_sens_margin.yaml` | sensitivity: coverage margin 0.05 |

## `experiments/`: scripts

| File | What it does | Needs | Writes |
|---|---|---|---|
| `experiments/common.py` | paths, config loading, resumable parallel runs, figure style | | |
| `experiments/plot_scenarios.py` | one example path per scenario | | `results/figures/scenarios.png` |
| `experiments/run_monitoring.py` | alarm times with and without a change | config | `results/monitoring/` |
| `experiments/run_tests_study.py` | false acceptance and power of the tests | config | `results/tests_study/` |
| `experiments/example_run.py` | one annotated run | | `results/example_run/`, figure |
| `experiments/run_simulation.py` | all policies on all scenarios, plus the decision study | config | `runs`, `deployments`, `decisions` |
| `experiments/make_tables.py` | simulation tables with Monte Carlo errors | results of the above | `tables/` |
| `experiments/choose_network.py` | compares network designs on 2004 | config | `results/stock_network/` |
| `experiments/run_stock.py` | all policies on the S&P 500 | config | `predictions`, `events`, `costs` |
| `experiments/stock_tables.py` | stock tables, intervals and Diebold-Mariano tests | results of the above | `tables/` |
| `experiments/case_study.py` | follows the alarm of August 2019 | `stock_final` | `case_study.csv` |
| `experiments/make_figures.py` | all result figures | tables | `results/figures/` |
| `experiments/check_numbers.py` | compares numbers in the documents with saved results | documents, tables | exit code |
| `experiments/check_manual.py` | fails if a tracked file is missing from this manual | git | exit code |

Without `common.py` no script runs. Each other script can be removed without breaking the method; you would lose its study.

## `tests/`: automatic checks

| File | Checks |
|---|---|
| `tests/conftest.py` | lets the tests import `nexus` |
| `tests/test_simulate.py` | mean, variance and autocorrelation against theory; GARCH; the change |
| `tests/test_model.py` | `q` by hand, exact conformal coverage, RMSE near the noise level, fine-tuning touches only the last layers |
| `tests/test_monitor.py` | CUSUM by hand, run length, detection of both directions |
| `tests/test_tests_stat.py` | blocks, exact centre, binomial bound, level under independence, why persistence is a bad benchmark |
| `tests/test_metrics.py` | interval score by hand, long-run variance, Diebold-Mariano, delay |
| `tests/test_controller.py` | **no look-ahead** for all nine policies, timetable, `V` never used to build candidates, cost |
| `tests/test_stocks.py` | Parkinson formula, cleaning, **no look-ahead** from prices to decisions |

## `docs/` and files in the main folder

| File | Contents |
|---|---|
| `README.md` | overview and main results |
| `MANUAL.md` | this file |
| `GUIDE.md` | how to run everything |
| `requirements.txt` | exact package versions |
| `pytest.ini` | tells pytest to use `tests/` only |
| `.gitignore` | what git ignores: environment, raw data, `private/`, partial results |
| `docs/PROGRESS.md` | status of each phase |
| `docs/DECISIONS.md` | every decision and its reason |
| `docs/NOTES.md` | short notes on each statistical module |
| `docs/THEORY.md` | the proof, and why dependence matters |
| `docs/FINAL_REPORT.md` | what was built and found, and what to check first |
| `docs/paper/paper.tex` | source of the paper draft |
| `docs/paper/paper.pdf` | the paper draft |

## `results/`: generated files (do not edit)

| Pattern | Contents |
|---|---|
| `results/*/runs.csv` | raw results of the monitoring and test studies, one row per run or batch |
| `results/*/summary.csv` | their summary with Monte Carlo errors |
| `results/*/runs.csv.gz` | simulation: one row per series and policy |
| `results/*/deployments.csv.gz` | simulation: one row per deployed fix, with truth labels |
| `results/*/decisions.csv.gz` | decision study: one row per candidate, test version and size of `V` |
| `results/*/tables/*.csv` | tables built from the raw files |
| `results/*/predictions.csv.gz` | stocks: forecast and interval per day, policy and seed |
| `results/*/linear_forecasts.csv.gz` | stocks: linear forecasts for comparison |
| `results/*/events.json` | stocks: every alarm, test result and decision |
| `results/*/costs.csv` | stocks: training cost and time |
| `results/*/data_report.json` | stocks: source, dates, bad rows, block sizes |
| `results/stock_network/comparison.csv` | network designs compared on 2004 |
| `results/example_run/log.json` | decision log of the example run |
| `results/figures/*.png` | all figures |

`results/*/parts/` holds one file per finished task so that a run can be resumed. Git ignores it.

## `nexus_stock/`: version 1

Kept as it was, because its 2007-2018 results had been seen before this version was written. Nothing in the new code imports it.

| File | Contents |
|---|---|
| `nexus_stock/README.md` | its own description |
| `nexus_stock/nexus/__init__.py`, `nexus_stock/nexus/data.py`, `nexus_stock/nexus/model.py`, `nexus_stock/nexus/stats.py`, `nexus_stock/nexus/controller.py` | first version of the method |
| `nexus_stock/run_stock.py`, `nexus_stock/choose_model.py`, `nexus_stock/plot.py` | first scripts |
| `nexus_stock/tests/test_nexus.py` | first tests |
| `nexus_stock/results/*` | first results |

## `private/` (not in git)

`NEXUS_explained.pdf` is the study document; `NEXUS_explained.tex` and `ch01.tex` to `ch16.tex` are its source. `check_examples.py` recomputes every worked example and compares it with the text. `make_figs.py` draws its figures.

## Where do I change this?

| I want to change | File and place |
|---|---|
| interval level (90%) | `level` under `controller` in the config; the interval score of the stock tables assumes 0.90 |
| CUSUM sensitivity | `cusum_k` and `arl` in the config |
| error or coverage margin | `margin_err`, `margin_cov` in the config |
| level of the tests | `alpha` in the config |
| amount of data after an alarm | `n_fit`, `n_ucal`, `gap`, `n_val`, `n_ref` in the config |
| block length of the tests | `block_length` in `nexus/tests_stat.py` |
| network size and training | `model` in the config |
| retraining data | `retrain_data: post_only` or `rolling` in the config |
| dataset | `source` and `symbol` in `configs/stock_final.yaml` (copy it first) |
| dates of the splits | `splits` and `periods` in the stock config |
| features | `FEATURES`, `HAR` and `make_dataset` in `nexus/data/stocks.py` |
| a new scenario | `AFTER` in `nexus/data/simulate.py` |
| a new policy | a `decide` function and a line in `run_policy` in `nexus/baselines.py` |
