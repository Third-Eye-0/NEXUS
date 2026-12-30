import numpy as np
from scipy.stats import binom
from nexus.data.simulate import simulate
from nexus.tests_stat import (binomial_lower, block_indices, block_length, bootstrap_deviations, coverage_test, error_test)


def test_blocks_are_consecutive_and_inside():
    idx = block_indices(20, 11, 4, 500, np.random.default_rng(0))
    assert idx.shape == (500, 11) and idx.min() == 0 and idx.max() == 19
    d = np.diff(idx, axis=1)
    assert all((d[:, j] == 1).all() for j in range(10) if (j + 1) % 4)
    assert [block_length(n) for n in (27, 100, 400, 1000)] == [3, 5, 8, 10]


def test_bootstrap_centre_is_exact():
    x = np.random.default_rng(1).normal(size=50) + np.arange(50) / 10      # a trend makes end effects visible
    for block in (1, 4, 7):
        assert abs(bootstrap_deviations(x, block, 200_000, 0).mean()) < 0.005


def test_block_bootstrap_sees_dependence():
    """AR(1), phi 0.5: the true standard error of the mean is 1/(1-phi)/sqrt(n), 1.73 times the naive one.
    The iid bootstrap finds the naive value, the block bootstrap the true one."""
    r, n = np.random.default_rng(0), 5000
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.5 * x[t - 1] + r.normal()
    truth = 1 / (1 - 0.5) / np.sqrt(n)
    naive = np.sqrt(1 / (1 - 0.25)) / np.sqrt(n)
    assert abs(bootstrap_deviations(x, 1, 4000, 0).std() / naive - 1) < 0.08
    assert abs(bootstrap_deviations(x, 40, 4000, 0).std() / truth - 1) < 0.12


def test_binomial_bound_definition():
    lower = binomial_lower(93, 100, 0.05)               # P(X >= 93 | p = lower) must equal 0.05
    assert abs(binom.sf(92, 100, lower) - 0.05) < 1e-9


def test_degenerate_coverage_falls_back_to_binomial():
    ok, lower, method = coverage_test(np.ones(100), 0.85, 0.05)
    assert method == "binomial" and abs(lower - 0.05 ** (1 / 100)) < 1e-9 and ok
    assert coverage_test(np.r_[np.ones(95), np.zeros(5)], 0.85, 0.05)[2] == "block"


def test_iid_versions_hold_their_level_at_the_boundary():
    r = np.random.default_rng(5); reps = 2000
    cov = np.mean([coverage_test(r.random(400) < 0.85, 0.85, 0.05, "iid")[0] for _ in range(reps)])
    err = np.mean([error_test(r.normal(1.1, 1, 400), np.ones(400), 0.10, 0.05, "iid", reps=400, seed=i)[0]
                   for i in range(reps)])
    se = np.sqrt(0.05 * 0.95 / reps)
    assert cov < 0.05 + 3 * se and abs(err - 0.05) < 4 * se


def test_persistence_benchmark_hides_an_outdated_model():
    """phi drops 0.9 -> 0.2. Against 'tomorrow = today' the old model looks better than before;
    against a fitted autoregression it is about 51% too bad and the test rejects it."""
    def ratios(scenario):
        X, y, m = simulate(scenario, "gaussian", 200_000, change=-500, seed=3)
        old = np.mean((y - 0.9 * X[:, 0]) ** 2)
        return old / np.mean((y - X[:, 0]) ** 2), old / np.mean((y - m) ** 2)
    before, after = ratios("S0"), ratios("S4")
    assert abs(before[0] - 0.95) < 0.01 and abs(after[0] - 0.91) < 0.01
    assert abs(after[1] - 1.51) < 0.02
    X, y, m = simulate("S4", "gaussian", 400, change=-500, seed=3)
    assert not error_test((y - 0.9 * X[:, 0]) ** 2, (y - m) ** 2, 0.10, 0.05)[0]
