# Theory

## 1. The probability of deploying an inadequate cheap fix

**Setting.** Fix one alarm. Let `D` be everything observed up to the start of the validation block `V`: the old model, the update set `U`, the gap. From `D` we build two candidates, `C1` (recalibrated) and `C2` (fine-tuned), and the linear benchmark. Given `D`, these are fixed functions, not random.

A candidate `C` is **adequate** if both statements hold for the process that generates `V`:

- error margin: `E[loss_C] < (1 + delta_E) E[loss_benchmark]`
- coverage margin: `coverage(C) > 0.90 - delta_C`

NEXUS tests `C1`. If `C1` passes both tests it is deployed. Otherwise `C2` is tested, and deployed if it passes both. Otherwise the model is retrained.

**Assumption (A).** For each candidate and each of the two tests: if the null hypothesis of that test is true, then `P(test accepts | D) <= alpha/2`.

**Theorem.** Under (A), the probability that NEXUS deploys an inadequate recalibrated or fine-tuned model at this alarm is at most `alpha`.

**Proof.**

*Step 1, one stage.* Suppose `Cj` is inadequate. Then at least one margin is violated, so at least one of the two null hypotheses is true. Call the corresponding test `T`. NEXUS accepts `Cj` only if both tests accept, and "both accept" is contained in "`T` accepts". So

    P(Cj accepted | D) <= P(T accepts | D) <= alpha/2.

This is the intersection-union principle: requiring both tests to pass needs no correction for doing two tests. It holds however the two tests depend on each other.

*Step 2, two stages.* Let `Bj` be the event "`Cj` is inadequate and passes both tests". Whether `Cj` is inadequate is decided by `D`. If it is adequate, `P(Bj | D) = 0`; if not, step 1 gives `P(Bj | D) <= alpha/2`. An inadequate cheap model can be deployed only if `B1` or `B2` happens, whatever the order of testing. By the union bound

    P(inadequate cheap model deployed | D) <= P(B1 | D) + P(B2 | D) <= alpha/2 + alpha/2 = alpha.

*Step 3.* The bound holds for every `D`, so averaging over `D` gives the unconditional statement. QED

**What it does not say.**

- It is **per alarm**. Over many alarms the chance of at least one mistake grows.
- It does not cover the **retrained** model, which is deployed without a test.
- "Adequate" is relative to a linear benchmark and to our margins. It does not mean "good".
- (A) is exact for the binomial test when hits are independent. For the **bootstrap tests it holds only approximately**, in large samples and for weak dependence. Our simulations show it can fail badly: see section 3.
- The process must stay the same during and after `V`. If it moves on, the verdict is about the past.
- (A) is conditional on `D`. With time series, `V` is not independent of `D`; the gap makes the remaining dependence small, not zero.

## 2. What the conformal interval guarantees

If the calibration scores and the new score are **exchangeable**, then `P(new score <= q) >= 0.90` when `q` is the `ceil((n+1) 0.90)`-th smallest of the `n` calibration scores. Reason: the rank of the new score among all `n+1` is uniform on `1..n+1` (without ties), so the probability that it is at most `k` is `k/(n+1)`.

Time series are not exchangeable, and after a change they are not even identically distributed. So here coverage is **checked**, not guaranteed. Also, the statement averages over calibration sets. For one given `q` the true coverage is random; with independent scores it follows a Beta(k, n+1-k) distribution, whose standard deviation is about 0.017 for `n = 300`.

## 3. Why dependence breaks the error test in one direction only

Truth: `y_t = phi y_{t-1} + e_t` with independent `e_t ~ N(0, 1)`. The benchmark is the truth. The candidate uses the slope `phi + b`. Put it exactly on the edge of the margin, so `E[d_t] = 0`:

    d_t = (e_t - b y_{t-1})^2 - (1 + delta) e_t^2 = -2b e_t y_{t-1} + b^2 y_{t-1}^2 - delta e_t^2,
    with b^2 Var(y) = delta, Var(y) = 1 / (1 - phi^2).

**Variance of one term.** The three pieces are uncorrelated (for Gaussian `e`), so

    Var(d_t) = 4 b^2 Var(y) + 2 b^4 Var(y)^2 + 2 delta^2 = 4 delta + 4 delta^2.

**Variance of the sum.** Square the AR recursion: `y_t^2 = phi^2 y_{t-1}^2 + 2 phi y_{t-1} e_t + e_t^2`. Summing over `t` and ignoring the two end terms,

    (1 - phi^2) sum y_{t-1}^2 = 2 phi sum y_{t-1} e_t + sum e_t^2.

Insert this into `sum d_t`. Because `b^2 / (1 - phi^2) = delta`, the `e_t^2` terms cancel exactly:

    sum d_t = (2 phi delta - 2b) * sum y_{t-1} e_t.

The products `y_{t-1} e_t` are uncorrelated over time with variance `Var(y)`, so the long-run variance is

    omega^2 = 4 (phi delta - b)^2 Var(y).

**The sign of `b` matters.** For `phi = 0.9`, `delta = 0.10`: `b = +-0.1378`, `Var(y) = 5.263`, the standard deviation of one term is 0.663, and

| Candidate slope | long-run sd `omega` | level of a nominal 5% test that ignores dependence |
|---|---|---|
| too high (`b > 0`) | 0.220 | about 0.0000003 |
| too low (`b < 0`) | 1.045 | 0.148 |

The last column is `Phi(-1.645 * 0.663 / omega)`. The simulated level at n = 800 for the ordinary bootstrap is 0.000 and 0.163 (`results/tests_study/summary.csv`). So ignoring dependence is harmless in one direction and triples the error rate in the other. A study that tries only one direction would draw the wrong conclusion.

The block bootstrap estimates `omega` instead of the one-term standard deviation, but with blocks of `ceil(n^(1/3))` it only partly succeeds: a block of 10 cannot see dependence that lasts 20 steps.
