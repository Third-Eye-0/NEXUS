import numpy as np
from nexus.controller import Config, run
from nexus.data import make_dataset, load_prices
from nexus.model import Forecaster, Linear
from nexus.stats import Monitor, conformal_q, coverage_test, error_test


def ar(n, change=None, phi=(0.9, 0.9), sig=(1, 1), seed=0):
    rng = np.random.default_rng(seed); z = np.zeros(n + 3)
    for t in range(1, n + 3):
        j = int(change is not None and t >= change)
        z[t] = phi[j] * z[t - 1] + sig[j] * rng.normal()
    return np.c_[z[2:-1], z[1:-2], z[:-3]], z[3:]


SMALL = lambda: Forecaster(members=2, hidden=16, epochs=40, patience=5)
CFG = dict(n_fit=150, n_cal=50, n_val=300, window=800, bench_cols=(0, 1, 2), arl=1000, margin_cov=0.07)


def play(policy="nexus", n=3200, **kw):
    X, y = ar(n, **kw); m = SMALL().fit(X[:1000], y[:1000])
    return run(m, X, y, 1000, 1300, 1700, Config(policy=policy, **CFG), SMALL), y


def test_conformal_covers():
    r = np.random.default_rng(0)
    c = [np.mean(np.abs(r.normal(size=500)) <= conformal_q(np.abs(r.normal(size=99)))) for _ in range(400)]
    assert abs(np.mean(c) - 0.90) < 0.01


def test_no_lookahead():
    """Scrambling the future must not change the past, on real features built from prices."""
    df = load_prices().iloc[:1500].astype(float); df2 = df.copy()
    rng = np.random.default_rng(1); f = rng.uniform(1.0, 1.1, 300)
    df2.iloc[-300:, 0] *= f; df2.iloc[-300:, 3] *= rng.uniform(.5, 2, 300)
    (X, y, _), (X2, y2, _) = make_dataset(df), make_dataset(df2)
    k = len(y) - 300                                   # row k-1 has a target inside the scrambled part
    assert np.allclose(X[:k], X2[:k]) and not np.allclose(y[k:], y2[k:])
    out = []
    for a, b in ((X, y), (X2, y2)):
        m = SMALL().fit(a[:400], b[:400])
        out.append(run(m, a, b, 400, 500, 600, Config(policy="schedule", every=150, window=400), SMALL))
    assert np.allclose(out[0]["lo"][600:k], out[1]["lo"][600:k])
    X, y = ar(3200, 1900, (0.9, 0.2)); y2 = y.copy(); y2[2900:] += 50   # same check through NEXUS decisions
    m = SMALL().fit(X[:1000], y[:1000]); c = Config(**CFG)
    p, q = (run(m, X, v, 1000, 1300, 1700, c, SMALL) for v in (y, y2))
    assert np.allclose(p["lo"][1700:2901], q["lo"][1700:2901])


def test_outdated_model_fails_only_with_the_right_benchmark():
    X, y = ar(60000, 0, (0.2, 0.2), seed=3); old = (y - 0.9 * X[:, 0]) ** 2
    assert old.mean() / np.mean((y - X[:, 0]) ** 2) < 0.95          # looks fine against persistence
    assert not error_test(old[:400], ((y - 0.2 * X[:, 0]) ** 2)[:400], 0.10, 0.05)[0]


def test_iid_tests_hold_their_level():
    r = np.random.default_rng(5)
    acc = np.mean([coverage_test(r.random(200) < 0.80, 0.80, 0.05, k, 500)[0] for k in ("iid", "block") for _ in range(300)])
    assert acc < 0.08


def test_monitor_catches_wider_noise():
    r = np.random.default_rng(0); s = np.abs(r.normal(size=400)); m = Monitor(s, conformal_q(s))
    assert any(m.update(v) for v in np.abs(r.normal(size=60)) * 2)


def test_noise_change_only_needs_recalibration():
    r, _ = play(change=1900, sig=(1, 2)); fixes = [e["fix"] for e in r["events"] if e["event"] == "deploy"]
    assert fixes and fixes[0] == "recalibrate"


def test_pattern_change_rejects_recalibration():
    r, y = play(change=1900, phi=(0.9, 0.2)); d = [e for e in r["events"] if e["event"] == "deploy"]
    assert d and d[0]["fix"] in ("fine_tune", "retrain") and not d[0]["tests"][0]["error_ok"]
    old, _ = play("never", change=1900, phi=(0.9, 0.2))
    assert np.mean((y[2700:] - r["mu"][2700:]) ** 2) < 0.85 * np.mean((y[2700:] - old["mu"][2700:]) ** 2)
