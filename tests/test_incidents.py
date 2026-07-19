"""Incident formation."""

import pandas as pd

import tsanomaly as oa
from conftest import FIVE_MIN_NS, make_seasonal_series, to_frame

DAY_NS = 86_400 * 10**9


def _correlated_outage():
    """Two metrics; metric 'leader' breaks 10 min before 'follower'. A third
    independent metric stays clean."""
    frames_fit, frames_det = [], []
    plant = {}
    for name, seed, offset_min in (("leader", "l", 0), ("follower", "f", 10), ("bystander", "b", None)):
        ts, v = make_seasonal_series(days=16, seed_key=seed)
        split = len(ts) - int(2 * DAY_NS // FIVE_MIN_NS)
        v_det = v[split:].copy()
        if offset_min is not None:
            i0 = 150 + offset_min // 5
            v_det[i0 : i0 + 10] += 200.0
            plant[name] = int(ts[split + i0])
        frames_fit.append(to_frame(name, ts[:split], v[:split]))
        frames_det.append(to_frame(name, ts[split:], v_det))
    return pd.concat(frames_fit), pd.concat(frames_det), plant


def test_concurrent_episodes_form_one_incident_with_leader():
    fit_df, det_df, plant = _correlated_outage()
    det = oa.Detector.auto()
    det.fit(fit_df)
    res = det.detect(det_df)

    assert len(res.incidents) == 1
    inc = res.incidents[0]
    keys = [m["metric"] for m in inc.narration["members"]]
    assert set(keys) == {"leader", "follower"}
    assert inc.narration["leader"] == "leader"
    lag = [m for m in inc.narration["members"] if m["metric"] == "follower"][0]["lag_ns"]
    assert abs(lag - 10 * 60e9) <= 2 * FIVE_MIN_NS  # ~10 min, sample tolerance
    assert 1.0 <= inc.narration["m_eff"] <= 2.0
    assert "moved first" in inc.narration["text"]
    # members carry the incident id; the bystander never joins
    for a in res.anomalies:
        if a.metric.key() in ("leader", "follower") and a.score >= 70:
            assert a.incident_id == inc.id
        if a.metric.key() == "bystander":
            assert a.incident_id is None


def test_disjoint_episodes_do_not_merge():
    frames_fit, frames_det = [], []
    for name, seed, i0 in (("a", "x", 50), ("b", "y", 400)):  # ~29 h apart
        ts, v = make_seasonal_series(days=16, seed_key=seed)
        split = len(ts) - int(2 * DAY_NS // FIVE_MIN_NS)
        v_det = v[split:].copy()
        v_det[i0 : i0 + 8] += 200.0
        frames_fit.append(to_frame(name, ts[:split], v[:split]))
        frames_det.append(to_frame(name, ts[split:], v_det))
    det = oa.Detector.auto()
    det.fit(pd.concat(frames_fit))
    res = det.detect(pd.concat(frames_det))
    assert res.incidents == []


def test_same_metric_episodes_never_pair():
    ts, v = make_seasonal_series(days=16, seed_key="solo")
    split = len(ts) - int(2 * DAY_NS // FIVE_MIN_NS)
    v_det = v[split:].copy()
    v_det[100:108] += 200.0
    v_det[110:118] -= 150.0  # overlapping-ish second episode, same metric
    det = oa.Detector.auto()
    det.fit(to_frame("m", ts[:split], v[:split]))
    res = det.detect(to_frame("m", ts[split:], v_det))
    assert res.incidents == []
