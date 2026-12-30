import numpy as np
from nexus.metrics import detection_metrics, diebold_mariano, interval_score, newey_west_variance, rolling_coverage


def test_interval_score_by_hand():
    y = np.array([0.0, 3.0, -2.0]); lo, hi = np.full(3, -1.0), np.full(3, 1.0)
    assert np.allclose(interval_score(y, lo, hi, 0.90), [2, 2 + 20 * 2, 2 + 20 * 1])


def test_rolling_coverage():
    assert np.allclose(rolling_coverage(np.array([1, 1, 0, 1]), 2), [1, .5, .5])


def test_newey_west_recovers_long_run_variance():
    r, n = np.random.default_rng(0), 200_000
    e = r.normal(size=n + 1); d = e[1:] + 0.5 * e[:-1]              # MA(1): long-run variance 1.5^2
    assert abs(newey_west_variance(d, 60) / 2.25 - 1) < 0.05
    assert abs(newey_west_variance(d, 0) / 1.25 - 1) < 0.02


def test_diebold_mariano_level_and_sign():
    r = np.random.default_rng(1)
    p = [diebold_mariano(r.normal(size=400), r.normal(size=400))["p"] for _ in range(1000)]
    assert abs(np.mean(np.array(p) < 0.05) - 0.05) < 0.03
    assert diebold_mariano(np.zeros(50) + r.normal(size=50), 5 + r.normal(size=50))["stat"] < -5


def test_detection():
    ev = [dict(event="alarm", row=r) for r in (50, 120, 300)]
    d = detection_metrics(ev, 100, 400)
    assert d == dict(false_alarms=1, delay=21, missed=False, alarms_after=2)
