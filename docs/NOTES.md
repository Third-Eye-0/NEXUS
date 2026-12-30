# Notes on the statistical modules

One short section per module: what it does, the formula, the assumptions, and a question people often ask.

## Simulator (`nexus/data/simulate.py`)
**What it does.** Produces a series with one change at a known time.
**Formula.** `y_t = c + phi y_{t-1} + sigma e_t`. If `|phi| < 1`: mean `c/(1-phi)`, variance `sigma^2/(1-phi^2)`, autocorrelation `phi^k`. GARCH(1,1): `e_t = sqrt(h_t) z_t`, `h_t = (1-a-b) + a e_{t-1}^2 + b h_{t-1}`, variance 1 when `a + b < 1`.
**Assumptions.** The start-up part (500 steps) is long enough to forget the starting value.
**Common question.** *GARCH errors are uncorrelated. Why do they matter?* Uncorrelated is not independent. Their squares are correlated, and both our tests are built on squared errors and misses, which are functions of the squares.

## Conformal interval (`nexus/conformal.py`)
**What it does.** Turns a forecast `mu, sigma` into a 90% interval using past scores `s = |y - mu| / sigma`.
**Formula.** `q` = the `ceil((n+1) 0.90)`-th smallest calibration score; interval `mu +- q sigma`.
**Assumptions.** Exact only for exchangeable scores. Not true for time series, so we check coverage empirically.
**Common question.** *Why n+1?* The new point is one of n+1 equally likely positions. Without the +1 coverage would be slightly below 90%.

## CUSUM monitor (`nexus/monitor.py`)
**What it does.** Adds up small deviations until they are too many to be chance.
**Formula.** `z = (signal - reference mean) / reference sd`, `S = max(0, S + z - k)`, alarm if `S > h`. Three versions: errors up, misses up, errors down.
**Assumptions.** The reference block shows normal behaviour. `h` is chosen by moving block bootstrap so that the three together give a false alarm about every 1,000 steps. The reference mean is itself estimated, so the true run length differs from run to run.
**Common question.** *Why not a z-test every day?* Testing daily at 5% gives a false alarm every 20 days. A CUSUM controls how long it takes on average until a false alarm, and it accumulates evidence, so it finds small lasting changes sooner.

## Moving block bootstrap (`nexus/tests_stat.py`)
**What it does.** Estimates how much a mean varies when neighbouring values are related.
**Formula.** Draw `ceil(n/b)` random blocks of `b` consecutive values, join them, cut to length `n`, take the mean, repeat. Default `b = ceil(n^(1/3))`.
**Assumptions.** A stable process whose dependence fades well within one block. With strong clustering and small `n`, variance is underestimated.
**Common question.** *Why is the block length a compromise?* Short blocks destroy dependence; long blocks leave few different blocks, so the variance estimate becomes unstable and too small.

## Error test (`error_test`)
**What it does.** Asks for evidence that the candidate is at most 10% worse than a linear regression fitted on the same new data.
**Formula.** `d = loss_candidate - 1.10 loss_benchmark`, H0: `E[d] >= 0`. Accept if the upper 95% bound of the mean is below 0.
**Assumptions.** Stable process during `V`; the bootstrap bound is approximate.
**Common question.** *Why non-inferiority and not a test for a difference?* With little data a test for a difference finds nothing, and "nothing found" would be read as "good enough". Here the burden of proof is on the candidate: little data means rejection.

## Coverage test (`coverage_test`)
**What it does.** Asks for evidence that true coverage is above 0.85 (0.80 for stocks).
**Formula.** Accept if the lower 95% bound for the share of hits is above the floor. `iid`: exact binomial. `block`: block bootstrap, or binomial if there is nothing to resample.
**Assumptions.** Binomial needs independent hits. Under GARCH, misses cluster and both versions accept too often.
**Common question.** *Is the exact binomial test always safe?* Exact only for independent hits. Clustered misses make a lucky quiet period look like good coverage.

## Adaptive Conformal Inference (`run_aci` in `nexus/baselines.py`)
**What it does.** Keeps the network and widens the interval after a miss, narrows it slightly after a hit.
**Formula.** `a_{t+1} = a_t + gamma (0.10 - miss_t)`, interval from the `1 - a_t` quantile of recent scores, `gamma = 0.005`.
**Assumptions.** None on the distribution for long-run average coverage, which is its strength. It does not repair the forecast itself.
**Common question.** *If ACI always gets coverage right, why NEXUS?* Coverage can be right with needlessly wide intervals. If the mean forecast is wrong, only an update of the network fixes it.

## Diebold-Mariano test (`nexus/metrics.py`)
**What it does.** Tests whether two forecasts have the same expected loss.
**Formula.** `mean(d) / sqrt(LRV / n)` with the Newey-West long-run variance `gamma_0 + 2 sum (1 - j/(L+1)) gamma_j`, `L = ceil(n^(1/3))`.
**Assumptions.** Stationary loss differences. It treats the forecasts as given, so it ignores the randomness of training and of the few update decisions.
**Common question.** *p = 0.001: is A better than B?* On this one period, with these runs. It is one market history with a handful of decisions, and we make many comparisons.
