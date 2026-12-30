import numpy as np
import pytest
from nexus.baselines import POLICIES, davis_decide, run_policy
from nexus.controller import Config, nexus_decide
from nexus.data.simulate import simulate
from nexus.model import Forecaster

CUT = (900, 1200, 1500)                      # calibration, reference and online start
CFG = Config(n_fit=150, n_ucal=60, gap=10, n_val=300, n_ref=300, n_recal=100, window=900, every=700, boot_reps=300)


def make_model():
    return Forecaster(epochs=40, patience=6)


def play(name, scenario="S4", n=4000, change=1700, seed=0, edit=None, cfg=CFG):
    X, y, _ = simulate(scenario, "gaussian", n, change, seed=seed)
    if edit is not None:                     # change everything after row `edit`
        r = np.random.default_rng(9)
        X, y = X.copy(), y.copy()
        X[edit + 1:] += r.normal(0, 5, X[edit + 1:].shape)
        y[edit + 1:] += r.normal(0, 5, len(y) - edit - 1)
    m = make_model().fit(X[:CUT[0]], y[:CUT[0]])
    return run_policy(name, m, X, y, *CUT, cfg, make_model), y


def plain(events, last):
    keep = ("event", "row", "fix", "q", "signal", "tests")
    return [{k: e.get(k) for k in keep} for e in events if e["row"] <= last]


@pytest.mark.parametrize("name", POLICIES)
@pytest.mark.parametrize("cut", [2300, 3300])
def test_no_look_ahead(name, cut):
    """Changing all data after day `cut` leaves every earlier forecast and decision untouched."""
    a, _ = play(name)
    b, _ = play(name, edit=cut)
    for k in ("mu", "lo", "hi"):
        assert np.array_equal(a[k][:cut + 1], b[k][:cut + 1], equal_nan=True)
        assert not np.allclose(a[k][cut + 2:], b[k][cut + 2:])
    assert plain(a["events"], cut) == plain(b["events"], cut)


def test_events_follow_the_timetable():
    r, _ = play("nexus_block")
    alarm, deploy, reference = r["events"][:3]
    assert [e["event"] for e in r["events"][:3]] == ["alarm", "deploy", "reference"]
    assert deploy["start"] == alarm["row"] + 1 and deploy["row"] == alarm["row"] + CFG.wait
    assert reference["row"] == deploy["row"] + CFG.n_ref


def test_model_changes_only_after_the_decision():
    r, _ = play("nexus_block")
    old, _ = play("never")
    d = next(e["row"] for e in r["events"] if e["event"] == "deploy")
    assert np.array_equal(r["mu"][1500:d + 1], old["mu"][1500:d + 1]) and r["mu"][d + 1] != old["mu"][d + 1]


def test_wider_noise_needs_only_recalibration():
    """Consistency: after sigma doubles, recalibration is adequate, so with plenty of data it must be
    accepted. (With the study's 400 validation rows power is limited; the study measures that.)
    The change comes right at the online start, so no false alarm can precede it."""
    cfg = Config(n_fit=700, n_ucal=300, n_val=2000)
    first = []
    for seed in range(10):
        X, y, _ = simulate("S1", "gaussian", 6000, change=2500, seed=seed)
        m = Forecaster(seed=seed).fit(X[:1500], y[:1500])
        r = run_policy("nexus_block", m, X, y, 1500, 2000, 2500, cfg, Forecaster)
        first.append(next(e["fix"] for e in r["events"] if e["event"] == "deploy"))
    assert first.count("recalibrate") >= 9


def test_stale_update_data_are_rejected():
    """If the alarm was false and sigma doubles only after U was collected, q is far too small."""
    for seed in range(5):
        start = 2500
        cfg = Config()
        X, y, _ = simulate("S1", "gaussian", start + cfg.wait, change=start + cfg.n_update, seed=seed)
        m = Forecaster(seed=seed).fit(X[:1500], y[:1500])
        t = nexus_decide(m, 1.6, X, y, start, cfg, Forecaster).tests[0]
        assert not t["coverage_ok"] and not t["accepted"]


def test_changed_dynamics_reject_recalibration_and_improve_forecasts():
    r, y = play("nexus_block")
    d = next(e for e in r["events"] if e["event"] == "deploy")
    assert d["fix"] != "recalibrate" and not d["tests"][0]["error_ok"]
    old, _ = play("never")
    late = slice(d["row"] + 1, None)
    assert np.mean((y[late] - r["mu"][late]) ** 2) < 0.8 * np.mean((y[late] - old["mu"][late]) ** 2)


def test_candidates_never_touch_the_validation_rows():
    """Changing V may change the verdict, but not the recalibrated or fine-tuned candidate."""
    X, y, _ = simulate("S4", "gaussian", 2000, 0, seed=1)
    m = make_model().fit(X[:900], y[:900])
    y2 = y.copy(); y2[-CFG.n_val:] += 3
    cfg = CFG
    start = 2000 - cfg.wait
    a, b = (nexus_decide(m, 1.6, X, v, start, cfg, make_model).tests for v in (y, y2))
    assert a[0]["q"] == b[0]["q"] and a[0]["error_upper"] != b[0]["error_upper"]


def test_davis_keeps_the_model_when_nothing_changed():
    X, y, _ = simulate("S0", "gaussian", 2000, 0, seed=1)
    m = make_model().fit(X[:900], y[:900])
    fix = davis_decide(m, 1.645, X, y, 2000 - CFG.wait, CFG, make_model)
    assert fix.kind == "none" and fix.cost > 0


def test_cost_counts_rejected_candidates():
    r, _ = play("nexus_block")
    d = next(e for e in r["events"] if e["event"] == "deploy")
    fine_tuning = 60 * CFG.n_fit
    assert d["cost"] >= fine_tuning and (d["fix"] == "fine_tune" or d["cost"] > fine_tuning)
