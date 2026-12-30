import sys
from pathlib import Path
import numpy as np
import pandas as pd
from nexus.baselines import run_policy
from nexus.controller import Config
from nexus.data.stocks import HAR, clean, load_prices, make_dataset
from nexus.model import Forecaster


def test_parkinson_and_features_by_hand():
    d = pd.date_range("2020-01-01", periods=30)
    df = pd.DataFrame(dict(High=102.0, Low=100.0, Close=101.0, Volume=1.0), d)
    df.iloc[-1] = [110, 100, 105, 1]
    X, y, dates = make_dataset(df)
    v = np.log(np.log(1.02) ** 2 / (4 * np.log(2)))
    assert np.allclose(X[-1], [v, v, v, 0, 0]) and np.isclose(y[-1], np.log(np.log(1.1) ** 2 / (4 * np.log(2))))
    assert dates[-1] == d[-1] and len(y) == 30 - 22


def test_parkinson_is_unbiased_for_a_random_walk():
    r = np.random.default_rng(0)
    path = np.cumsum(r.normal(0, 0.01 / np.sqrt(2000), (3000, 2000)), axis=1)
    path = np.column_stack([np.zeros(3000), path])
    v = (path.max(1) - path.min(1)) ** 2 / (4 * np.log(2))
    assert abs(v.mean() / 0.01 ** 2 - 1) < 0.06


def test_clean_reports_bad_rows():
    d = pd.date_range("2020-01-01", periods=5)
    df = pd.DataFrame(dict(High=[2, 1, 2, np.nan, 2.0], Low=[1, 1, 3, 1, 1.0], Close=[1.5] * 5, Volume=1.0), d)
    good, report = clean(df)
    assert len(good) == 2 and report["high_equals_low"] == ["2020-01-02"]
    assert report["missing"] == 1 and report["impossible"] == 1


def test_no_look_ahead_from_prices_to_decisions():
    """Scramble all prices after day t: features, targets, forecasts and decisions up to t stay the same."""
    df = clean(load_prices("arch")[0].iloc[:1800].astype(float))[0]
    df2, k = df.copy(), 1500
    r = np.random.default_rng(1)
    f = np.exp(np.cumsum(r.normal(0, .02, len(df) - k)))
    df2.iloc[k:, 0] *= f * r.uniform(1, 1.05, len(f))
    df2.iloc[k:, 1] *= f
    df2.iloc[k:, 2] *= f
    (X, y, dates), (X2, y2, _) = make_dataset(df), make_dataset(df2)
    known = int((dates < df.index[k]).sum())                      # rows whose target day is before the scrambling
    assert np.array_equal(X[:known + 1], X2[:known + 1]) and np.array_equal(y[:known], y2[:known])
    assert not np.allclose(y[known:], y2[known:])
    cfg = Config(n_fit=50, n_ucal=30, gap=5, n_val=60, n_ref=80, n_recal=50, retrain_data="rolling", window=400,
                 every=200, arl=100, bench_cols=HAR, boot_reps=200, margin_cov=0.10)
    make = lambda: Forecaster(kind="residual", members=2, epochs=15)
    alarms = 0
    for policy in ("nexus_block", "schedule", "davis", "aci"):
        a, b = (run_policy(policy, make().fit(u[:400], v[:400]), u, v, 400, 500, 600, cfg, make) for u, v in ((X, y), (X2, y2)))
        assert np.array_equal(a["lo"][:known + 1], b["lo"][:known + 1], equal_nan=True)
        past = [[(e["event"], e["row"], e.get("fix"), str(e.get("tests"))) for e in q["events"] if e["row"] < known] for q in (a, b)]
        assert past[0] == past[1]
        alarms += sum(e[0] == "alarm" for e in past[0])
    assert alarms > 0


def test_tables_work_for_a_period_shorter_than_the_rolling_window():
    """With fewer than 126 days (or fewer than one 22-day block) the tables must not crash."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    from stock_tables import daily_losses, metric_rows
    for days in (60, 15):
        p = pd.DataFrame(dict(date=[f"2020-{i:03d}" for i in range(days)], y=0.0, mu=0.5, lo=-1.0, hi=1.0, policy="never", seed=0))
        p = pd.concat([p, p.assign(seed=1)])
        row = metric_rows("short", daily_losses(p), p)[0]
        assert row["days"] == days and row["coverage"] == 1 and row["worst_126_day_coverage"] == 1 and np.isclose(row["rmse"], 0.5)
