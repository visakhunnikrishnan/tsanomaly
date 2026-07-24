"""Regime change, alert lifecycle, stalls, grace-window reordering, SQLite
state store, seasonal-naive model, feedback priority, and event causes."""

import numpy as np

import tsanomaly as oa
from tsanomaly.core.types import EpisodeKind
from tsanomaly.models.guard import GuardModel
from tsanomaly.models.seasonal_naive import SeasonalNaive
from tsanomaly.sinks import CallbackSink
from tsanomaly.storage.sqlite import SQLiteStateStore
from conftest import FIVE_MIN_NS, make_seasonal_series, to_frame

DAY_NS = 86_400 * 10**9


def _fit_and_window(days=16, det_days=1.5, seed="ops"):
    ts, v = make_seasonal_series(days=days, seed_key=seed)
    split = len(ts) - int(det_days * DAY_NS // FIVE_MIN_NS)
    return ts, v, split


def test_level_shift_resolves_to_regime_change():
    # regime resolution applies to non-seasonal metrics; use a flat series
    ts, v = make_seasonal_series(days=16, seed_key="regime", daily_amp=0.0)
    split = len(ts) - int(1.5 * DAY_NS // FIVE_MIN_NS)
    v_det = v[split:].copy()
    v_det[120:] += 80.0  # permanent +8 sigma level shift
    det = oa.Detector.auto()
    det.fit(to_frame("m", ts[:split], v[:split]))
    res = det.detect(to_frame("m", ts[split:], v_det))

    regimes = [a for a in res.anomalies if a.episode.kind is EpisodeKind.REGIME_CHANGE]
    assert len(regimes) == 1, [a.episode.kind for a in res.anomalies]
    # regime resolved promptly: closed soon after the min_samples patience
    assert regimes[0].episode.duration_ns() <= 30 * FIVE_MIN_NS
    assert any("new normal" in n for n in regimes[0].provenance.context["notes"])
    # after re-anchoring, the new level is normal: no flood of anomalies after
    after = [
        a for a in res.anomalies
        if a.episode.kind is EpisodeKind.ANOMALY
        and a.episode.start_ts > regimes[0].episode.end_ts
    ]
    assert len(after) <= 3


def test_short_spike_stays_anomaly():
    ts, v, split = _fit_and_window(seed="spikekind")
    v_det = v[split:].copy()
    v_det[100:106] += 100.0  # 30 minutes, returns to normal
    det = oa.Detector.auto()
    det.fit(to_frame("m", ts[:split], v[:split]))
    res = det.detect(to_frame("m", ts[split:], v_det))
    assert all(a.episode.kind is EpisodeKind.ANOMALY for a in res.anomalies)


def test_alert_lifecycle_opened_escalated_closed():
    ts, v, split = _fit_and_window(seed="lifecycle")
    v_det = v[split:].copy()
    v_det[100:108] += 120.0
    det = oa.Detector.auto()
    det.fit(to_frame("m", ts[:split], v[:split]))
    events = []
    det.add_sink(CallbackSink(lambda e: events.append(e)))
    for t, val in zip(ts[split:], v_det):
        det.update([("m", int(t), float(val))])
    det.flush()
    kinds = [e.kind for e in events]
    assert "opened" in kinds and "escalated" in kinds and "closed" in kinds
    assert kinds.index("opened") < kinds.index("escalated") < kinds.index("closed")
    esc = events[kinds.index("escalated")]
    assert esc.anomaly.score >= det.config.score.min_alert_score
    assert esc.anomaly.episode.is_open  # escalated while still happening


def test_stall_detection_fires_once_and_clears():
    ts, v, split = _fit_and_window(seed="stall")
    det = oa.Detector.auto()
    det.fit(to_frame("m", ts[:split], v[:split]))
    t0 = int(ts[split])
    det.update([("m", t0, float(v[split]))])
    det.flush()
    now = t0 + 60 * FIVE_MIN_NS  # 5 hours of silence
    found = det.check_stalls(now)
    assert len(found) == 1
    assert found[0].episode.kind is EpisodeKind.DATA_QUALITY
    assert "silent" in found[0].provenance.context["notes"][0]
    assert det.check_stalls(now + FIVE_MIN_NS) == []  # fires once
    det.update([("m", now, float(v[split]))])  # data resumes -> clears
    det.flush()
    assert det.check_stalls(now + 61 * FIVE_MIN_NS) != []


def test_out_of_order_within_grace_equals_ordered():
    ts, v, split = _fit_and_window(seed="reorder")
    v_det = v[split:].copy()
    v_det[100:108] += 120.0
    samples = [("m", int(t), float(x)) for t, x in zip(ts[split:], v_det)]

    def run(stream):
        det = oa.Detector.auto()
        det.fit(to_frame("m", ts[:split], v[:split]))
        got = []
        for s in stream:
            got.extend(det.update([s]).anomalies)
        got.extend(det.flush().anomalies)
        return sorted((a.episode.start_ts, a.episode.end_ts, round(a.score, 2)) for a in got)

    shuffled = list(samples)
    for i in range(0, len(shuffled) - 1, 2):  # swap adjacent pairs: 1-interval lateness
        shuffled[i], shuffled[i + 1] = shuffled[i + 1], shuffled[i]
    assert run(samples) == run(shuffled)


def test_sqlite_store_roundtrip(tmp_path):
    ts, v, split = _fit_and_window(days=10, seed="sqlite")
    v_det = v[split:].copy()
    v_det[80:88] += 120.0
    with SQLiteStateStore(tmp_path / "state.db") as store:
        det = oa.Detector.auto(state=store)
        det.fit(to_frame("m", ts[:split], v[:split]))
        det.checkpoint()
        store.snapshot("t0")

    with SQLiteStateStore(tmp_path / "state.db") as store2:
        det2 = oa.Detector(det.config, store2)
        res = det2.detect(to_frame("m", ts[split:], v_det))
        assert res.alerts(70), "restored-from-sqlite detector missed the planted spike"


def test_state_store_close_releases_file(tmp_path):
    path = tmp_path / "state.db"
    with SQLiteStateStore(path) as store:
        store.snapshot("t0")
    path.unlink()
    for sidecar in (tmp_path / "state.db-wal", tmp_path / "state.db-shm"):
        if sidecar.exists():
            sidecar.unlink()

    with oa.MemoryStateStore() as mem:
        mem.snapshot("t0")


def test_seasonal_naive_beats_guard_on_seasonal_data():
    ts, v = make_seasonal_series(days=10, seed_key="sn")
    sn = SeasonalNaive(FIVE_MIN_NS, 288)
    g = GuardModel(FIVE_MIN_NS)
    split = len(ts) - 288
    sn.fit(ts[:split], v[:split])
    g.fit(ts[:split], v[:split])
    e_sn, e_g = [], []
    for t, x in zip(ts[split:], v[split:]):
        e_sn.append(abs(sn.predict_at(int(t)).expected - x))
        e_g.append(abs(g.predict_at(int(t)).expected - x))
        sn.update(int(t), float(x))
        g.update(int(t), float(x))
    assert np.mean(e_sn) < 0.5 * np.mean(e_g)
    sn2 = SeasonalNaive.from_state(sn.state_dict())
    t_next = int(ts[-1]) + FIVE_MIN_NS
    assert abs(sn2.predict_at(t_next).expected - sn.predict_at(t_next).expected) < 1e-4


def test_feedback_priority_never_touches_score():
    ts, v, split = _fit_and_window(days=10, seed="fb")
    v_det = v[split:].copy()
    v_det[100:108] += 120.0
    det = oa.Detector.auto()
    det.fit(to_frame("m", ts[:split], v[:split]))
    res = det.detect(to_frame("m", ts[split:], v_det))
    a = res.alerts(70)[0]
    before = a.breakdown
    for _ in range(6):
        det.feedback.label("m", a.episode.start_ts, useful=False)
    prio, reason = det.priority(a)
    assert prio < a.score and prio >= 0.3 * a.score  # demoted, guardrailed
    assert "not useful" in reason
    assert a.breakdown == before  # statistical layer untouched


def test_event_annotated_as_suspected_cause():
    ts, v, split = _fit_and_window(days=10, seed="deploy")
    v_det = v[split:].copy()
    v_det[100:108] += 120.0
    det = oa.Detector.auto()
    det.fit(to_frame("m", ts[:split], v[:split]))
    deploy_ts = int(ts[split + 95])  # 25 min before the episode
    det.events.ingest([{"attr": "deploy checkout-svc v2.14", "start": deploy_ts}])
    res = det.detect(to_frame("m", ts[split:], v_det))
    a = res.alerts(70)[0]
    assert any("deploy checkout-svc" in n and "suspected cause" in n
               for n in a.provenance.context["notes"])


def test_seasonal_metric_shift_stays_anomaly():
    """On a SEASONAL metric a persistent shift is reported as anomalies,
    never a regime change (indistinguishable from a calendar effect)."""
    ts, v, split = _fit_and_window(seed="seasonshift")
    v_det = v[split:].copy()
    v_det[120:] += 80.0
    det = oa.Detector.auto()
    det.fit(to_frame("m", ts[:split], v[:split]))
    res = det.detect(to_frame("m", ts[split:], v_det))
    assert all(a.episode.kind is not EpisodeKind.REGIME_CHANGE for a in res.anomalies)


def test_long_decaying_spike_is_not_a_regime_change():
    """Regression: a slowly-recovering transient (14 samples, decaying) must
    stay an ANOMALY. Without the stationarity gate BOCPD regime-anchored the
    baseline mid-spike and the recovery flagged as a fresh opposite-direction
    anomaly (caught on the demo dashboard)."""
    ts, v, split = _fit_and_window(seed="decay")
    v_det = v[split:].copy()
    import numpy as np
    v_det[100:114] += 150.0 * np.linspace(1.0, 0.35, 14)
    det = oa.Detector.auto()
    det.fit(to_frame("m", ts[:split], v[:split]))
    res = det.detect(to_frame("m", ts[split:], v_det))
    assert all(a.episode.kind is EpisodeKind.ANOMALY for a in res.anomalies)
    downs = [a for a in res.alerts(70) if a.episode.direction == "down"]
    assert not downs, "recovery misread as a drop after wrongful regime anchor"
