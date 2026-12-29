"""Run with: pytest"""
import numpy as np
import pytest
import torch

from irsfault import estimate, fading, learn, methods, panel, patterns


@pytest.fixture
def g():
    return panel.weights(16)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def observe(g, health, reflection, tests, rng, sigma=0.003, loss=0.5):
    flips = patterns.random_flips(tests, patterns.flip_rates(g, loss), rng)
    power = np.abs(panel.field(flips, g, health, reflection)) ** 2
    return np.log(power) + rng.normal(0, sigma, tests), flips


def test_weights_sum_to_one_and_peak_in_the_middle(g):
    m = g.reshape(16, 16)
    assert g.sum() == pytest.approx(1)
    assert m[7, 7] == m.max() and m[0, 0] == m.min()
    assert np.allclose(m, m.T) and np.allclose(m, m[::-1])


@pytest.mark.parametrize("kind", panel.KINDS)
def test_faults_have_the_right_shape(kind, rng):
    for _ in range(20):
        h, r = panel.break_elements(16, kind, rng)
        broken = h == 0
        assert np.all(r[~broken] == 0)
        assert np.all(np.isclose(abs(r[broken]), 0) | np.isclose(abs(r[broken]), 1))
        if kind == "line":
            m = broken.reshape(16, 16)
            assert m.all(0).any() or m.all(1).any()
            assert len(set(np.round(r[broken], 9))) == 1


def test_field_of_a_healthy_panel_is_one(g):
    none = np.zeros((1, 256), int)
    assert panel.field(none, g, np.ones(256), np.zeros(256))[0] == pytest.approx(1)


@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("loss", [0.1, 0.5, 1.0])
def test_flips_cost_the_allowed_power(g, rng, loss, weighted):
    flips = patterns.random_flips(20000, patterns.flip_rates(g, loss, weighted), rng)
    assert patterns.loss_db(flips, g) == pytest.approx(loss, rel=0.03)


def test_weighted_flips_give_equal_information(g):
    r = patterns.flip_rates(g, 0.1)
    assert np.ptp(g ** 2 * r) < 1e-9
    equal = patterns.flip_rates(g, 0.1, False)
    assert (g ** 2 * r).min() > 5 * (g ** 2 * equal).min()


def test_no_pattern_beats_the_information_limit(g, rng):
    for theta in (rng.normal(0, 0.3, (3000, 256)), np.pi * (rng.random((3000, 256)) < 0.05),
                  np.pi * (rng.random((3000, 256)) < patterns.flip_rates(g, 0.5))):
        s = np.exp(1j * theta)
        y = s @ g
        u = (s * (y.conj() / abs(y) ** 2)[:, None]).real
        assert np.allclose(u @ g, 1)                                      # the identity behind the proof
        assert (g * u.var(0)).sum() <= np.mean(abs(y) ** -2.0) - 1 + 1e-12


def test_one_detector_cannot_separate_equal_broken_fields(g, rng):
    flips = patterns.random_flips(100, patterns.flip_rates(g, 0.5), rng)
    h = np.ones(256)
    h[[3, 200]] = 0
    a, b = np.zeros(256, complex), np.zeros(256, complex)
    a[3] = 0.8j
    b[200] = a[3] * g[3] / g[200]
    assert np.allclose(panel.field(flips, g, h, a), panel.field(flips, g, h, b))


def test_whitening_filter_removes_level_and_correlation(rng):
    x = np.zeros(20000)
    for k in range(1, len(x)):
        x[k] = 0.95 * x[k - 1] + rng.normal()
    taps = estimate.whitening_filter(x)
    e = np.convolve(x, taps, "valid")
    assert taps.sum() == pytest.approx(0, abs=1e-9)
    assert abs(np.corrcoef(e[1:], e[:-1])[0, 1]) < 0.03
    assert e.std() < 1.1


@pytest.mark.parametrize("kind", panel.KINDS)
def test_estimator_finds_every_fault_in_calm_air(g, rng, kind):
    h, r = panel.break_elements(16, kind, rng)
    seen, flips = observe(g, h, r, 4000, rng)
    est, _ = estimate.fit(seen, flips, g)
    assert np.array_equal(est < 0.5, h == 0)


def test_reported_uncertainty_is_right(g):
    z = []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        h, r = panel.break_elements(16, panel.KINDS[seed % 3], rng)
        seen, flips = observe(g, h, r, 6000, rng, sigma=0.02)
        llr, info = estimate.evidence(*estimate.fit(seen, flips, g), trust=1)
        z.append((llr / info + 0.5 - h) * np.sqrt(info))
    assert 0.85 < np.std(z) < 1.25


def test_estimator_ignores_the_average_power_level(g, rng):
    h, r = panel.break_elements(16, "block", rng)
    seen, flips = observe(g, h, r, 3000, rng)
    a, b = estimate.fit(seen, flips, g)[0], estimate.fit(seen + 5, flips, g)[0]
    assert np.allclose(a, b, atol=1e-2)


def test_boundary_case_with_only_dead_elements(g):
    """With no stuck elements the broken field is zero, which once made the solver drift."""
    rng = np.random.default_rng([1, 3])
    record = fading.load("chamber fan")
    h = np.ones(256)
    h[32:48] = 0
    flips = patterns.random_flips(8000, patterns.flip_rates(g, 0.5), rng)
    x = fading.cut(record, 8000, rng, "tune")
    est, C = estimate.fit(x + np.log(abs(panel.field(flips, g, h, np.zeros(256))) ** 2), flips, g)
    assert np.abs(est - h).max() < 0.05 and np.sqrt(np.diag(C)).max() < 0.02


def test_baselines_work_when_conditions_are_easy(g, rng):
    h, r = panel.break_elements(16, "scattered", rng)
    flips = patterns.random_flips(8000, patterns.flip_rates(g, 0.5, False), rng)
    seen = np.log(abs(panel.field(flips, g, h, r)) ** 2) + rng.normal(0, 0.002, 8000)
    assert np.array_equal(estimate.lasso(seen, flips, g, 0.3) > 0.5, h == 0)
    flips = patterns.one_by_one(16000, 256)
    seen = np.log(abs(panel.field(flips, g, h, r)) ** 2) + rng.normal(0, 0.0005, 16000)
    llr, _ = estimate.one_by_one_evidence(seen, 256, g)
    assert np.array_equal(llr < 0, h == 0)


def test_tuning_and_test_data_do_not_overlap(rng):
    x = np.arange(1000.0)
    for _ in range(200):
        assert fading.cut(x, 100, rng, "tune").max() < 550 <= fading.cut(x, 100, rng, "test").min()


def test_phase_screens_follow_kolmogorov():
    rng, r0 = np.random.default_rng(1), 20
    d = [np.mean((s[:, 16:] - s[:, :-16]) ** 2) for s in (fading.phase_screen(128, 1, r0, rng) for _ in range(120))]
    assert np.mean(d) == pytest.approx(6.88 * (16 / r0) ** (5 / 3), rel=0.2)   # the finite grid loses about 10%


def test_network_follows_strong_evidence_and_accepts_any_panel_size(rng):
    net = learn.load()
    for side in (8, 16, 24):
        h, _ = panel.break_elements(side, "block", rng)
        info = np.full(side ** 2, 400.0)
        p = learn.broken_probability(net, info * (h - 0.5), info)
        assert np.array_equal(p > 0.5, h == 0)


def test_network_uses_shape_when_evidence_is_weak():
    """A faint full row is a likely driver fault. The same evidence scattered is not."""
    net, info = learn.load(), np.full((16, 16), 8.0)
    row = np.full((16, 16), 4.0)
    row[5] = 0.0                       # no evidence for or against, along one full row
    spread = np.full((16, 16), 4.0)
    spread[np.arange(16), (np.arange(16) * 7) % 16] = 0.0
    p = lambda m: learn.broken_probability(net, m.ravel(), info.ravel()).reshape(16, 16)
    assert p(row)[5].mean() > 2 * p(spread)[np.arange(16), (np.arange(16) * 7) % 16].mean()


def test_training_maps_are_valid(rng):
    llr, info, broken = learn.draw(64, 16, rng)
    assert llr.shape == info.shape == broken.shape == (64, 16, 16)
    assert set(torch.unique(broken).tolist()) <= {0.0, 1.0}
    assert broken.mean() < 0.12


def test_full_run_reports_every_method(g, rng):
    h, r = panel.break_elements(16, "line", rng)
    rows = list(methods.run(rng.normal(0, 0.005, 2000), h, r, g, 0.5, rng, learn.load(), list(methods.NAMES), (500, 2000)))
    assert len(rows) == 2 * len(methods.NAMES)
    last = {x["method"]: x for x in rows if x["tests"] == 2000}
    assert last["network"]["missed"] == last["network"]["false"] == 0
    assert all(x["found"] + x["missed"] == (h == 0).sum() for x in rows)
