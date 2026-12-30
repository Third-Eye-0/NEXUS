"""Simulated moments against theory. N is large, so tolerances are a few standard errors."""
import numpy as np
import pytest
from nexus.data.simulate import GARCH, noise, params_at, simulate, truth_sample

N = 200_000


def acf(x, k):
    x = x - x.mean()
    return np.mean(x[k:] * x[:-k]) / np.mean(x ** 2)


@pytest.mark.parametrize("scenario,c,phi,sigma", [("S0", 0, .9, 1), ("S1", 0, .9, 2), ("S2", 0, .9, .5), ("S3", .5, .9, 1), ("S4", 0, .2, 1)])
def test_ar1_moments_after_change(scenario, c, phi, sigma):
    _, y, _ = simulate(scenario, "gaussian", N, change=-500, seed=1)
    sd = sigma / np.sqrt(1 - phi ** 2)
    se_mean = sigma / (1 - phi) / np.sqrt(N)
    assert abs(y.mean() - c / (1 - phi)) < 4 * se_mean
    assert abs(y.std() / sd - 1) < 0.02
    for k in (1, 2, 5):
        assert abs(acf(y, k) - phi ** k) < 0.02


def test_before_change_is_the_same_in_all_scenarios():
    base = simulate("S0", "garch", 1000, change=600, seed=3)[1]
    for s in ("S1", "S2", "S3", "S4", "S5", "S6"):
        y = simulate(s, "garch", 1000, change=600, seed=3)[1]
        assert np.array_equal(y[:600], base[:600]) and not np.allclose(y[600:], base[600:])


def test_garch_noise():
    e = noise("garch", 1_000_000, np.random.default_rng(0))
    a, b = GARCH["a"], GARCH["b"]
    rho1 = a * (1 - a * b - b ** 2) / (1 - 2 * a * b - b ** 2)      # theory: acf of squares at lag 1
    assert abs(e.mean()) < 0.005 and abs(e.var() - 1) < 0.03
    assert abs(acf(e, 1)) < 0.01                                      # not correlated ...
    assert abs(acf(e ** 2, 1) - rho1) < 0.04                          # ... but squares are
    kurt = 3 * (1 - (a + b) ** 2) / (1 - (a + b) ** 2 - 2 * a ** 2)
    assert abs(np.mean(e ** 4) / kurt - 1) < 0.15


def test_gradual_change():
    phi = [params_at("S6", t, 100, 1000)["phi_pos"] for t in (0, 100, 600, 1100, 5000)]
    assert np.allclose(phi, [0.9, 0.9, 0.55, 0.2, 0.2])


def test_threshold_ar_mean_function():
    X, y, m = simulate("S5", "gaussian", 5000, change=-500, seed=2)
    expected = np.where(X[:, 0] > 0, -0.7, 0.9) * X[:, 0]
    assert np.allclose(m, expected) and abs(np.std(y - m) - 1) < 0.04


def test_lags_are_past_values():
    X, y, _ = simulate("S0", "gaussian", 300, change=100, seed=0)
    for k in (1, 2, 3):
        assert np.array_equal(X[k:, k - 1], y[:-k])


def test_truth_sample_is_independent_of_the_run():
    y = simulate("S0", "gaussian", 3000, change=0, seed=5)[1]
    t = truth_sample("S0", "gaussian", 0, 0, n=3000, seed=5)[1]
    assert abs(np.corrcoef(y, t)[0, 1]) < 0.2 and not np.allclose(y, t)
