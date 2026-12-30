# NEXUS: choosing the cheapest model update that is good enough

A forecasting model learns from the past. When the world changes, its forecasts get worse. Then someone has to decide: adjust it a little, or train a new one?

NEXUS makes that decision with statistical tests. It watches a small neural network, raises an alarm when the forecasts go wrong, and uses the **cheapest repair that passes two tests**. This project measures how well that works and **whether the tests can be trusted when each observation depends on the previous ones**, as in most real time series.

**What came out**

- **The tests are often not trustworthy.** They work for independent data. When calm and wild periods alternate, as in stock markets, a test meant to be wrong 5% of the time can be wrong about 25% of the time. The standard remedy, a block bootstrap, hardly helps.
- **As a safety check, NEXUS works in most simulated cases.** It rarely puts a bad cheap repair into use, and it needs less training than always building a new model.
- **It is not the most accurate method.** Simpler alternatives gave better forecasts, and they are reported as winning.

## How it works

```mermaid
flowchart LR
    A[Forecast with a<br/>90% interval] --> B[Watch the errors]
    B -- all normal --> A
    B -- alarm --> C[Collect new data]
    C --> D{Step 1, recalibrate:<br/>passes both tests?}
    D -- yes --> G[Use it]
    D -- no --> E{Step 2, fine-tune:<br/>passes both tests?}
    E -- yes --> G
    E -- no --> F[Step 3, retrain] --> G
    G --> A
```

| Repair | What changes | Cost |
|---|---|---|
| Recalibrate | only the width of the forecast interval | almost none |
| Fine-tune | the last layers of the network | small |
| Retrain | everything: a new network | large |

The two tests ask: *are the errors at most 10% worse than those of a simple linear regression?* and *does the interval contain the truth often enough?* A repair needs evidence for both. "No problem found" is not enough, because with little data one never finds a problem.

If both tests are valid at level α/2, a bad cheap repair is used with probability at most α per alarm. The short proof, and why its assumption fails in practice, is in [docs/THEORY.md](docs/THEORY.md).

### Words used below

| Term | Meaning |
|---|---|
| Coverage | how often the truth falls inside the interval; the target is 90% |
| Interval score | one number for interval quality: width plus a penalty for misses; lower is better |
| GARCH noise | random shocks where calm and wild periods alternate |
| iid / block | bootstrap versions that ignore / try to respect dependence over time |
| Adaptive conformal | a competitor that adjusts the interval width after every step |

## Main results

![Interval score of all policies in the simulations](results/figures/sim_interval_score.png)

*Simulated data, lower is better. S0: no change. S1, S2: noise level changes. S3 to S6: the pattern itself changes.*

**The tests alone** (400 observations, candidate exactly at the edge, nominal 5%, Monte Carlo standard error at most 0.7 points):

| Test | independent, iid | independent, block | GARCH, iid | GARCH, block |
|---|---|---|---|---|
| Coverage | 3.5%<!--level/percentile/coverage/0.85/independent/400/iid/1/rate|pct--> | 6.0%<!--level/percentile/coverage/0.85/independent/400/block/1/rate|pct--> | 26.1%<!--level/percentile/coverage/0.85/garch/400/iid/1/rate|pct--> | 23.1%<!--level/percentile/coverage/0.85/garch/400/block/1/rate|pct--> |
| Error (slope too low) | 5.2%<!--level/percentile/error_low/1.1/independent/400/iid/1/rate|pct--> | 6.0%<!--level/percentile/error_low/1.1/independent/400/block/1/rate|pct--> | 18.8%<!--level/percentile/error_low/1.1/garch/400/iid/1/rate|pct--> | 16.3%<!--level/percentile/error_low/1.1/garch/400/block/1/rate|pct--> |

**The full loop** (10 settings, 500 series each, standard errors in brackets):

- An inadequate cheap model was deployed at 0.5%<!--overall/all alarms/gaussian/nexus_block/inadequate_deployed|pct--> (0.1<!--overall/all alarms/gaussian/nexus_block/inadequate_deployed_se|pct-->) of the alarms with Gaussian noise and 3.6%<!--overall/all alarms/garch/nexus_block/inadequate_deployed|pct--> (0.4<!--overall/all alarms/garch/nexus_block/inadequate_deployed_se|pct-->) with GARCH noise. In the hardest setting it was 8.2%<!--quality/alarm after change/S1/garch/nexus_block/inadequate_deployed|pct--> (1.2<!--quality/alarm after change/S1/garch/nexus_block/inadequate_deployed_se|pct-->).
- NEXUS had the best interval score in **none** of the ten settings. Adaptive conformal inference wins when only the variance changes (Gaussian noise). Always retraining on post-alarm data beats NEXUS in every setting with a change; with a rolling training window the picture is mixed.
- NEXUS used 17%<!--paired/S2/gaussian/cost/retrain/ratio|pct--> to 84%<!--paired/S4/gaussian/cost/retrain/ratio|pct--> of the training cost of always retraining (Gaussian noise).

**S&P 500 volatility, 2019 to 2026** (2,009<!--stock/2019 onwards/never/days--> days, settings frozen before the run, 95% block bootstrap intervals):

| Policy | Interval score (lower is better) | Coverage | Cost (thousand sample-steps) |
|---|---|---|---|
| Always retrain | 3.62<!--stock/2019 onwards/retrain/interval_score--> [3.47<!--stock/2019 onwards/retrain/interval_score_low-->, 3.78<!--stock/2019 onwards/retrain/interval_score_high-->] | 90.4%<!--stock/2019 onwards/retrain/coverage|pct--> | 973<!--stockevents/2019 onwards/retrain/cost|k--> |
| Retrain every year | 3.65<!--stock/2019 onwards/schedule/interval_score--> [3.49<!--stock/2019 onwards/schedule/interval_score_low-->, 3.81<!--stock/2019 onwards/schedule/interval_score_high-->] | 89.9%<!--stock/2019 onwards/schedule/coverage|pct--> | 2,482<!--stockevents/2019 onwards/schedule/cost|k--> |
| NEXUS (block) | 3.75<!--stock/2019 onwards/nexus_block/interval_score--> [3.62<!--stock/2019 onwards/nexus_block/interval_score_low-->, 3.89<!--stock/2019 onwards/nexus_block/interval_score_high-->] | 94.0%<!--stock/2019 onwards/nexus_block/coverage|pct--> | 220<!--stockevents/2019 onwards/nexus_block/cost|k--> |
| Adaptive conformal | 3.75<!--stock/2019 onwards/aci/interval_score--> [3.57<!--stock/2019 onwards/aci/interval_score_low-->, 3.94<!--stock/2019 onwards/aci/interval_score_high-->] | 90.0%<!--stock/2019 onwards/aci/coverage|pct--> | 0 |
| Never update | 3.86<!--stock/2019 onwards/never/interval_score--> [3.62<!--stock/2019 onwards/never/interval_score_low-->, 4.10<!--stock/2019 onwards/never/interval_score_high-->] | 83.5%<!--stock/2019 onwards/never/coverage|pct--> | 0 |

Always retraining is significantly better than NEXUS (Diebold-Mariano p = 0.0001<!--dm/2019 onwards/retrain/interval score/p-->). NEXUS and adaptive conformal inference cannot be distinguished (p = 0.98<!--dm/2019 onwards/aci/interval score/p-->). The years 2007 to 2018 had been seen in an earlier version and are reported separately in the paper. This is a study of model updating, not a trading strategy.

## Start here

You need Python 3.12. On macOS or Linux (Windows: see the guide):

```bash
git clone <address of this repository>
cd <folder name>
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python experiments/example_run.py
```

The first command after the installation runs all checks, the second shows one alarm and its decision step by step. Together they take about a minute. All results are saved in `results/`, so tables and figures can be rebuilt without running the long studies again.

- [GUIDE.md](GUIDE.md): how to run everything, with runtimes
- [MANUAL.md](MANUAL.md): what every file does, and where to change things
- [docs/paper/paper.pdf](docs/paper/paper.pdf): paper draft
- [docs/THEORY.md](docs/THEORY.md): proof and the effect of dependence
- [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md): findings, weak points and the choices behind them

## What is where

| Folder | Contents |
|---|---|
| `nexus/` | the method: network, intervals, monitoring, tests, controller, competitors |
| `experiments/`, `configs/` | scripts and settings of every study |
| `results/` | saved results, tables and figures |
| `tests/` | automatic checks, including that no decision uses future data |
| `docs/` | theory, notes, report, paper |
| `nexus_stock/` | the first version, kept as a record |

## Limitations

- After an alarm on stock data NEXUS waits 185 trading days before it decides, and a second change in that time can mislead it.
- After a false alarm it is busy collecting data and can miss a real change for a long time.
- The networks are small, and the simulations cover one change per series and one type of volatility clustering.
- This is research code, not a trading system or investment advice.

## Credit

Choosing the simplest adequate model update is not a new idea. It follows Vergouwe et al. (2017), [doi:10.1002/sim.7179](https://doi.org/10.1002/sim.7179), and Davis et al. (2019), [doi:10.1093/jamia/ocz127](https://doi.org/10.1093/jamia/ocz127), who developed such procedures for clinical prediction models. Adaptive conformal inference is by [Gibbs and Candès (2021)](https://arxiv.org/abs/2106.00170). What is studied here is the combination with monitoring and non-inferiority tests on error and coverage, and how these tests behave under time dependence.

## Licence

[MIT](LICENSE)
