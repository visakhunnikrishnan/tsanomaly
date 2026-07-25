import numpy as np
import pandas as pd
import pytest

import tsanomaly as tsa
from tsanomaly.core.errors import IngestionError
from conftest import FIVE_MIN_NS, make_seasonal_series, to_frame


def test_nan_samples_do_not_poison_the_stream():
    ts, v = make_seasonal_series(days=14, seed_key="nanpoison")
    split = int(len(ts) * 0.7)
    v_det = v[split:].copy()
    v_det[::50] = np.nan
    v_det[900:905] += 120.0
    det = tsa.Detector.auto()
    det.fit(to_frame("m", ts[:split], v[:split]))
    res = det.detect(to_frame("m", ts[split:], v_det), collect_envelopes=True)

    assert all(np.isfinite(e["expected"]) for e in res.envelopes["m"])
    assert res.alerts(70), "spike after NaN samples must still alert"
    assert res.diagnostics["metrics"]["m"]["nonfinite_dropped"] > 0


def test_obvious_spike_alerts_despite_replay_noise_estimate():
    rng = np.random.default_rng(1)
    n = 4032
    t0 = int(pd.Timestamp("2026-05-01", tz="UTC").value)
    ts = t0 + np.arange(n, dtype=np.int64) * FIVE_MIN_NS
    v = 100 + 20 * np.sin(2 * np.pi * np.arange(n) / 288) + rng.normal(0, 2, n)
    v[3400:3410] += 90.0
    det = tsa.Detector.auto()
    cut = int(n * 0.7)
    det.fit(to_frame("m", ts[:cut], v[:cut]))
    res = det.detect(to_frame("m", ts[cut:], v[cut:]))
    assert res.alerts(70), "a 45-sigma spike must alert on a clean metric"


def test_restored_detector_scores_identically(tmp_path):
    from tsanomaly.storage import SQLiteStateStore

    ts, v = make_seasonal_series(days=14, seed_key="restorefidelity")
    split = int(len(ts) * 0.7)
    v_det = v[split:].copy()
    v_det[400:410] += 100.0
    with SQLiteStateStore(tmp_path / "s.db") as store:
        det = tsa.Detector.auto(state=store)
        det.fit(to_frame("m", ts[:split], v[:split]))
        det.checkpoint()
        direct = det.detect(to_frame("m", ts[split:], v_det))
    with SQLiteStateStore(tmp_path / "s.db") as store2:
        restored = tsa.Detector(det.config, store2).detect(to_frame("m", ts[split:], v_det))
    assert direct.to_json() == restored.to_json()


def test_update_rejects_non_nanosecond_timestamps():
    ts, v = make_seasonal_series(days=10, seed_key="units")
    det = tsa.Detector.auto()
    det.fit(to_frame("m", ts, v))
    with pytest.raises(IngestionError, match="nanoseconds"):
        det.update([("m", int(ts[-1]) // 1000, 1.0)])  # microseconds


def test_non_numeric_value_column_raises_clear_error():
    df = pd.DataFrame({
        "metric": "m",
        "ts": pd.date_range("2026-06-01", periods=100, freq="5min", tz="UTC"),
        "value": ["high"] * 100,
    })
    det = tsa.Detector.auto()
    with pytest.raises(IngestionError, match="not numeric"):
        det.fit(df)
