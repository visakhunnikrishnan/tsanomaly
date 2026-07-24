import numpy as np
import pytest

import tsanomaly as tsa
from conftest import FIVE_MIN_NS, make_seasonal_series, to_frame


def _fitted():
    ts, v = make_seasonal_series(days=10, seed_key="expected")
    det = tsa.Detector.auto()
    det.fit(to_frame("m", ts, v))
    return det, ts, v


def test_expected_returns_one_envelope_per_interval():
    det, ts, _ = _fitted()
    env = det.expected("m", horizon=288)
    assert len(env) == 288
    assert all(isinstance(e, tsa.Envelope) for e in env)
    deltas = {env[i + 1].ts - env[i].ts for i in range(len(env) - 1)}
    assert deltas == {FIVE_MIN_NS}
    assert 0 < env[0].ts - int(ts[-1]) <= FIVE_MIN_NS  # starts right after the fitted data


def test_expected_band_is_ordered_and_sane():
    det, _, v = _fitted()
    for e in det.expected("m", horizon=288):
        assert e.lo < e.expected < e.hi
    day = det.expected("m", horizon=288)
    swing = max(e.expected for e in day) - min(e.expected for e in day)
    assert swing > 0.3 * (np.max(v) - np.min(v))  # rhythm carried forward


def test_expected_matches_detection_envelope():
    det, _, _ = _fitted()
    p = det.expected("m", horizon=1)[0]
    res = det.detect(
        to_frame("m", np.array([p.ts]), np.array([p.expected])), collect_envelopes=True
    )
    observed = res.envelopes["m"][0]
    assert observed["ts"] == p.ts
    assert observed["expected"] == pytest.approx(p.expected)
    assert observed["lo"] == pytest.approx(p.lo)
    assert observed["hi"] == pytest.approx(p.hi)


def test_expected_rejects_unknown_metric_and_bad_horizon():
    det, _, _ = _fitted()
    with pytest.raises(KeyError):
        det.expected("nope")
    with pytest.raises(ValueError):
        det.expected("m", horizon=0)
