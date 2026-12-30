import numpy as np
from nexus.monitor import Monitor, average_run_length, run_lengths


def fake_monitor(h=2.0, k=0.25):
    m = Monitor.__new__(Monitor)
    m.q, m.k, m.h, m.S = 1.6, k, h, np.zeros(3)
    m.mean, m.sd = np.array([1.0, 0.1]), np.array([1.0, 0.3])
    return m


def test_cusum_by_hand():
    m = fake_monitor()
    assert m.update(np.sqrt(2.0)) is None                      # z = (1, -1/3, -1)
    assert np.allclose(m.S, [0.75, 0, 0])
    assert m.update(0.0) is None                               # z = (-1, -1/3, 1)
    assert np.allclose(m.S, [0, 0, 0.75])
    assert m.update(2.1) == "errors up"                        # z = (3.41, 3, -3.41): errors win, 3.16 > 2
    assert np.allclose(m.S, [3.16, 2.75, 0])


def test_average_run_length_of_a_geometric_time():
    r = np.random.default_rng(0)
    top = np.maximum.accumulate((r.random((4000, 300)) < 0.01).astype(float), 1)   # alarm chance 1% a step
    assert abs(average_run_length(top, 0.5) - 100) < 6         # truth 100, although paths stop at 300


def test_achieved_run_length_with_a_large_reference_block():
    """With plenty of independent reference data the target must be met on fresh data."""
    r = np.random.default_rng(1)
    m = Monitor(np.abs(r.normal(size=20_000)), 1.645, arl=300, paths=1000)
    s = np.abs(r.normal(size=(1000, 1200)))
    sig = np.stack([s ** 2, s > 1.645], -1)
    z = (sig - m.mean) / m.sd
    z = np.stack([z[..., 0], z[..., 1], -z[..., 0]], -1)
    assert 250 < average_run_length(run_lengths(z, m.k), m.h) < 350


def test_detects_wider_and_narrower_noise():
    r = np.random.default_rng(0)
    for scale, name in ((2.0, ("errors up", "misses up")), (0.5, ("errors down",))):
        m = Monitor(np.abs(r.normal(size=500)), 1.645)
        first = next(a for a in map(m.update, scale * np.abs(r.normal(size=500))) if a)
        assert first in name
