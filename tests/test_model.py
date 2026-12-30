import numpy as np
import pytest
import torch
from nexus.conformal import conformal_q, scores
from nexus.data.simulate import simulate, truth_sample
from nexus.model import Forecaster, Linear, Residual, nll


def test_q_by_hand():
    s = np.array([5, 1, 3, 2, 4, 9, 7, 6, 8]) / 10          # n = 9, rank ceil(10 * 0.9) = 9
    assert conformal_q(s) == 0.9
    assert conformal_q(np.arange(1, 20)) == 18                # n = 19, rank 18
    with pytest.raises(ValueError):
        conformal_q(s[:8])                                    # rank ceil(8.1) = 9 > 8


def test_conformal_coverage_matches_exact_theory():
    """For exchangeable scores the average coverage is exactly rank / (n+1)."""
    r = np.random.default_rng(0)
    cover = [np.mean(np.abs(r.normal(size=2000)) <= conformal_q(np.abs(r.normal(size=99)))) for _ in range(2000)]
    assert abs(np.mean(cover) - 0.90) < 4 * np.std(cover) / np.sqrt(2000)


def test_nll_value():
    v = nll(torch.tensor([1.0]), torch.tensor([np.log(2.0)]), torch.tensor([4.0])).item()
    assert abs(v - (np.log(2) + 0.5 * (3 / 2) ** 2)) < 1e-6


def test_rmse_near_noise_level_and_average_coverage():
    """Stable AR(1), noise sd 1: RMSE near 1 and coverage near 0.90 on average over runs."""
    rmse, cover = [], []
    Xt, yt, _ = truth_sample("S0", "gaussian", 0, 0, n=20_000, seed=1)
    for seed in range(20):
        X, y, _ = simulate("S0", "gaussian", 2000, change=0, seed=seed)
        m = Forecaster(seed=seed).fit(X[:1500], y[:1500])
        q = conformal_q(scores(*m.predict(X[1500:]), y[1500:]))
        mu, sd = m.predict(Xt)
        rmse.append(np.sqrt(np.mean((yt - mu) ** 2)))
        cover.append(np.mean(scores(mu, sd, yt) <= q))
    assert np.mean(rmse) < 1.04
    assert abs(np.mean(cover) - 0.90) < 0.012


def test_scaling_uses_training_rows_only():
    X, y, _ = simulate("S0", "gaussian", 600, change=0, seed=0)
    m = Forecaster(epochs=3).fit(X[:400], y[:400])
    assert np.allclose(m.mx, X[:400].mean(0)) and np.isclose(m.my, y[:400].mean())


@pytest.mark.parametrize("kind", ["mlp", "residual"])
def test_fine_tune_changes_only_the_last_layers_of_a_copy(kind):
    X, y, _ = simulate("S4", "gaussian", 900, change=600, seed=0)
    m = Forecaster(kind=kind, epochs=20, members=2).fit(X[:600], y[:600])
    before = m.predict(X)[0]
    new = m.fine_tune(X[600:], y[600:])
    assert np.array_equal(before, m.predict(X)[0]) and not np.allclose(before, new.predict(X)[0])
    frozen = "hidden1.weight" if kind == "mlp" else "inp.weight"
    moved = "hidden2.weight" if kind == "mlp" else "block.4.weight"
    for a, b in zip(m.nets, new.nets):
        a, b = a.state_dict(), b.state_dict()
        assert torch.equal(a[frozen], b[frozen]) and not torch.equal(a[moved], b[moved])
    assert new.cost == 60 * 300 * 2 and new.cost_weighted < new.cost


def test_ensemble_variance_formula():
    X, y, _ = simulate("S0", "gaussian", 300, change=0, seed=0)
    m = Forecaster(members=3, epochs=5).fit(X, y)
    with torch.no_grad():
        out = [n(m._inputs(X)) for n in m.nets]
    mu = np.array([o[0].numpy() for o in out], float); sd = np.exp(np.array([o[1].numpy() for o in out], float))
    second_moment = (sd ** 2 + mu ** 2).mean(0)
    assert np.allclose(m.predict(X)[1], m.sy * np.sqrt(second_moment - mu.mean(0) ** 2), rtol=1e-4)


def test_residual_net_starts_at_least_squares():
    X, y, _ = simulate("S0", "gaussian", 500, change=0, seed=0)
    m = Forecaster(kind="residual", epochs=1); m.mx, m.sx, m.my, m.sy = X.mean(0), X.std(0), y.mean(), y.std()
    net = m._new_net(m._inputs(X), m._targets(y)).eval()
    with torch.no_grad():
        mu = net(m._inputs(X))[0].numpy() * m.sy + m.my
    assert isinstance(net, Residual) and np.allclose(mu, Linear().fit(X, y).predict(X), atol=1e-2)
