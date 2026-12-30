# NEXUS: test-based model updating under distribution shift

When a forecasting network goes stale, should you recalibrate it, fine-tune it, or train a new one? NEXUS watches a network, and after an alarm it deploys the **cheapest update that passes two statistical tests**. This project asks whether that works, and whether the tests can be trusted when the data are dependent over time.

**Short answer.** The controller rarely deploys a bad cheap model and trains less, but it is not the most accurate policy. The tests are close to their nominal level for independent data and far from it under volatility clustering. The usual block bootstrap does not repair that.

![Interval score of all policies in the simulations](results/figures/sim_interval_score.png)

## How it works

1. A small network predicts a mean and a spread. Conformal calibration turns them into a 90% interval.
2. Three CUSUM statistics watch the errors and the misses.
3. After an alarm, new data are collected and split in time order: `U` to build updates, `V` to test them.
4. Recalibration is tested first, then fine-tuning. An update must pass a non-inferiority test on error (against a linear regression) **and** one on coverage. If neither passes, the network is retrained.

If each test has level α/2, an inadequate cheap update is deployed with probability at most α per alarm. The proof is in [docs/THEORY.md](docs/THEORY.md), including why its assumption fails in practice.

## Main results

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

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python experiments/example_run.py
```

- [GUIDE.md](GUIDE.md): how to run everything, with runtimes
- [MANUAL.md](MANUAL.md): what every file does, and where to change things
- [docs/paper/paper.pdf](docs/paper/paper.pdf): paper draft
- [docs/THEORY.md](docs/THEORY.md): proof and the effect of dependence
- [docs/DECISIONS.md](docs/DECISIONS.md): every choice and its reason

## Credit

Choosing the simplest adequate model update is not a new idea. It follows Vergouwe et al. (2017), [doi:10.1002/sim.7179](https://doi.org/10.1002/sim.7179), and Davis et al. (2019), [doi:10.1093/jamia/ocz127](https://doi.org/10.1093/jamia/ocz127), who developed such procedures for clinical prediction models. Adaptive conformal inference is by [Gibbs and Candès (2021)](https://arxiv.org/abs/2106.00170). What is studied here is the combination with monitoring and non-inferiority tests on error and coverage, and how these tests behave under time dependence.
