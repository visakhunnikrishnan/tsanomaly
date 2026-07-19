import numpy as np

from tsanomaly.calibrate.conformal import ACICalibrator
from tsanomaly.calibrate.evt import TailModel
from tsanomaly.core.determinism import rng_for
from tsanomaly.models.guard import GuardModel
from tsanomaly.models.robust_baseline import RobustBaseline
from tsanomaly.season.indices import seasonal_indices

from conftest import FIVE_MIN_NS, make_seasonal_series

DAY_LEN = 288


def _fitted_baseline():
    ts, values = make_seasonal_series(days=14, seed_key="model")
    idx = seasonal_indices(ts, values - values.mean(), FIVE_MIN_NS, DAY_LEN)
    m = RobustBaseline(FIVE_MIN_NS, [DAY_LEN], [idx])
    m.fit(ts, values)
    return ts, values, m


def test_robust_baseline_beats_flat_prediction():
    ts, values, m = _fitted_baseline()
    ts2, values2 = make_seasonal_series(days=2, seed_key="model", start_ns=int(ts[-1] + FIVE_MIN_NS))
    errs, flat_errs = [], []
    for t, v in zip(ts2, values2):
        pf = m.predict_at(int(t))
        errs.append(abs(pf.expected - v))
        flat_errs.append(abs(values.mean() - v))
        m.update(int(t), float(v))
    assert np.mean(errs) < 0.4 * np.mean(flat_errs)


def test_robust_baseline_state_roundtrip():
    ts, _, m = _fitted_baseline()
    m2 = RobustBaseline.from_state(m.state_dict())
    t_next = int(ts[-1] + FIVE_MIN_NS)
    a, b = m.predict_at(t_next), m2.predict_at(t_next)
    assert abs(a.expected - b.expected) < 1e-6
    assert abs(a.scale - b.scale) < 1e-6


def test_robust_baseline_huber_resists_wild_update():
    ts, _, m = _fitted_baseline()
    t = int(ts[-1] + FIVE_MIN_NS)
    before = m.predict_at(t).expected
    m.update(t, before + 1000.0)  # wild point
    after = m.predict_at(t + FIVE_MIN_NS).expected
    assert abs(after - before) < 20.0  # clipped influence


def test_guard_model_basics():
    rng = rng_for("test", "guard")
    ts = np.arange(300, dtype=np.int64) * FIVE_MIN_NS
    v = rng.normal(10, 1, 300)
    g = GuardModel(FIVE_MIN_NS)
    g.fit(ts, v)
    pf = g.predict_at(int(ts[-1] + FIVE_MIN_NS))
    assert abs(pf.expected - 10) < 0.5
    g2 = GuardModel.from_state(g.state_dict())
    assert g2.predict_at(0).expected == pf.expected


def test_aci_coverage_tracks_target():
    rng = rng_for("test", "aci")
    cal = ACICalibrator(target_coverage=0.99, gamma=0.02)
    cal.warm(np.abs(rng.normal(0, 1, 500)))
    outside = 0
    n = 4000
    for _ in range(n):
        s = abs(rng.normal(0, 1))
        out = s > cal.halfwidth(1.0)
        outside += out
        cal.observe(s, out)
    realized = 1 - outside / n
    assert abs(realized - 0.99) < 0.006  # within 0.6pp of target


def test_aci_adapts_to_misspecified_scale():
    # model claims scale=1 but truth is 2x wider; ACI must still hit coverage
    rng = rng_for("test", "aci2")
    cal = ACICalibrator(target_coverage=0.99, gamma=0.02)
    cal.warm(np.abs(rng.normal(0, 2, 500)))
    outside = 0
    n = 4000
    for _ in range(n):
        s = abs(rng.normal(0, 2))
        out = s > cal.halfwidth(1.0)
        outside += out
        cal.observe(s, out)
    assert abs((1 - outside / n) - 0.99) < 0.008


def test_aci_freeze_holds_state():
    cal = ACICalibrator()
    cal.warm(np.abs(rng_for("t", "f").normal(0, 1, 200)))
    before = cal.state_dict()
    cal.frozen = True
    for s in (5.0, 6.0, 7.0):
        cal.observe(s, True)
    assert cal.state_dict() == before


def test_tail_model_heavy_tail_calibration():
    rng = rng_for("test", "evt")
    t = TailModel()
    sample = np.abs(rng.standard_t(3, 20_000))  # heavy-tailed
    t.warm(sample)
    q999 = np.quantile(sample, 0.999)
    p = t.tail_p(float(q999))
    assert 1e-4 < p < 1e-2  # near true 1e-3, order of magnitude honest
    big = t.tail_p(float(q999 * 3))
    assert big < p / 5  # monotone decreasing, far tail far rarer
