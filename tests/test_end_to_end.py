"""End-to-end acceptance:

- planted spike and dip on a seasonal metric are detected, scored, explained
- a clean detect window raises no high-score alerts (false-positive control)
- stream (one-by-one update) == batch detect for closed episodes
- checkpoint/restore preserves behavior
"""

from __future__ import annotations

import pandas as pd

import tsanomaly as oa
from conftest import FIVE_MIN_NS, make_seasonal_series, to_frame

DAY_NS = 86_400 * 10**9


def _train_detect_frames(anomaly: str | None):
    ts, values = make_seasonal_series(days=23, seed_key="e2e")
    n_detect = 2 * DAY_NS // FIVE_MIN_NS  # last 2 days scored
    split = len(ts) - int(n_detect)
    ts_fit, v_fit = ts[:split], values[:split]
    ts_det, v_det = ts[split:], values[split:].copy()

    planted = {}
    if anomaly in ("spike", "both"):
        i0 = 100
        v_det[i0 : i0 + 8] += 150.0  # ~15 sigma for 40 minutes
        planted["spike"] = (int(ts_det[i0]), int(ts_det[i0 + 7]))
    if anomaly in ("dip", "both"):
        j0 = 400
        v_det[j0 : j0 + 12] -= 120.0
        planted["dip"] = (int(ts_det[j0]), int(ts_det[j0 + 11]))
    return to_frame("m", ts_fit, v_fit), to_frame("m", ts_det, v_det), planted


def _overlaps(anomaly, window) -> bool:
    ep = anomaly.episode
    end = ep.end_ts or ep.points[-1][0]
    return ep.start_ts <= window[1] and end >= window[0]


def test_planted_anomalies_detected_and_explained():
    fit_df, det_df, planted = _train_detect_frames("both")
    det = oa.Detector.auto()
    det.fit(fit_df)
    res = det.detect(det_df)

    spikes = [a for a in res.alerts(70) if _overlaps(a, planted["spike"])]
    dips = [a for a in res.alerts(70) if _overlaps(a, planted["dip"])]
    assert spikes, "planted spike not detected"
    assert dips, "planted dip not detected"
    assert spikes[0].episode.direction == "up"
    assert dips[0].episode.direction == "down"

    exp = spikes[0].explain()
    assert "`m`" in exp.headline and "score" in exp.headline
    assert exp.expectation["observed"] > exp.expectation["hi"]
    assert "expected" in exp.counterfactual or "No alert" in exp.counterfactual
    assert exp.seasonality and exp.seasonality[0]["calendar_unit"] == "day"
    assert 0 < spikes[0].breakdown.p_mag < 0.05
    assert spikes[0].breakdown.p_combined <= spikes[0].breakdown.p_mag * 3


def test_clean_window_false_positive_control():
    fit_df, det_df, _ = _train_detect_frames(None)
    det = oa.Detector.auto()
    det.fit(fit_df)
    res = det.detect(det_df)
    assert res.alerts(70) == [], f"false alarms: {[a.explain().headline for a in res.alerts(70)]}"


def test_stream_equals_batch():
    fit_df, det_df, planted = _train_detect_frames("spike")
    det_a = oa.Detector.auto()
    det_a.fit(fit_df)
    batch = det_a.detect(det_df)

    det_b = oa.Detector.auto()
    det_b.fit(fit_df)
    streamed = []
    for _, row in det_df.iterrows():
        out = det_b.update([("m", int(row["ts"].value), float(row["value"]))])
        streamed.extend(out.anomalies)
    streamed.extend(det_b.flush().anomalies)  # release the grace-window buffer

    batch_closed = sorted(
        (a.episode.start_ts, a.episode.end_ts, round(a.score, 2))
        for a in batch.anomalies
        if a.episode.end_ts is not None
    )
    stream_closed = sorted(
        (a.episode.start_ts, a.episode.end_ts, round(a.score, 2)) for a in streamed
    )
    assert batch_closed == stream_closed
    assert any(_overlaps(a, planted["spike"]) for a in streamed)


def test_checkpoint_restore_preserves_detection():
    fit_df, det_df, planted = _train_detect_frames("spike")
    det = oa.Detector.auto()
    det.fit(fit_df)
    det.checkpoint()

    det2 = oa.Detector(det.config, det.store)  # fresh facade, restored state
    res = det2.detect(det_df)
    assert any(_overlaps(a, planted["spike"]) for a in res.alerts(70))


def test_model_card():
    fit_df, _, _ = _train_detect_frames(None)
    det = oa.Detector.auto()
    det.fit(fit_df)
    card = det.model_card("m")
    assert card["model"] == "RobustBaseline"
    assert card["seasonality"] and card["seasonality"][0]["calendar_unit"] == "day"
    assert "noise_rate_per_week" in card


def test_deterministic_results():
    fit_df, det_df, _ = _train_detect_frames("spike")
    outs = []
    for _ in range(2):
        det = oa.Detector.auto()
        det.fit(fit_df)
        outs.append(det.detect(det_df).to_json())
    assert outs[0] == outs[1]


def test_wide_frame_and_multi_metric():
    ts, v1 = make_seasonal_series(days=10, seed_key="w1")
    _, v2 = make_seasonal_series(days=10, seed_key="w2", level=50.0, daily_amp=5.0, noise=1.0)
    idx = pd.to_datetime(ts, unit="ns", utc=True)
    df = pd.DataFrame({"a": v1, "b": v2}, index=idx)
    det = oa.Detector.auto()
    det.fit(df)
    n = len(ts) // 10
    det_df = pd.DataFrame({"a": v1[-n:] + 200.0, "b": v2[-n:]}, index=idx[-n:])
    res = det.detect(det_df)
    assert any(a.metric.key() == "a" for a in res.anomalies)


def test_envelope_coverage_holds_in_detect_window():
    """Regression: ACI must see its own misses even though they open episodes.

    With the coverage feedback frozen during episodes, alpha_t drifts up on
    pure successes and realized coverage collapsed to ~95%; fixed by updating
    alpha_t on every sample."""
    fit_df, det_df, _ = _train_detect_frames(None)
    det = oa.Detector.auto()
    det.fit(fit_df)
    res = det.detect(det_df, collect_envelopes=True)
    for key, env in res.envelopes.items():
        outside_rate = sum(e["outside"] for e in env) / len(env)
        assert outside_rate < 0.02, f"{key}: {outside_rate:.2%} outside vs 0.5% promise"


def test_report_floor_suppresses_expected_noise():
    fit_df, det_df, _ = _train_detect_frames(None)
    det = oa.Detector.auto()
    det.fit(fit_df)
    res = det.detect(det_df)
    for a in res.anomalies:
        assert a.score >= det.config.score.report_floor
    diag = res.diagnostics["metrics"]["m"]
    assert "suppressed_noise_episodes" in diag
