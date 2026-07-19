import numpy as np

from tsanomaly.core.config import SeasonConfig
from tsanomaly.core.determinism import rng_for
from tsanomaly.season.detector import detect_seasons

from conftest import FIVE_MIN_NS, make_seasonal_series

DAY_LEN = 288  # 5-min samples per day


def test_detects_daily_period(seasonal_series):
    ts, values = seasonal_series
    comps, idxs = detect_seasons(ts, values, FIVE_MIN_NS, SeasonConfig(), "t1")
    assert len(comps) >= 1
    assert comps[0].season_len == DAY_LEN
    assert comps[0].calendar_unit == "day"
    assert comps[0].strength > 0.5
    assert len(idxs[0]) == DAY_LEN


def test_no_seasonality_on_noise():
    rng = rng_for("test", "no-season")
    n = 3000
    ts = np.arange(n, dtype=np.int64) * FIVE_MIN_NS
    values = rng.normal(0, 1, n)
    comps, _ = detect_seasons(ts, values, FIVE_MIN_NS, SeasonConfig(), "t2")
    assert comps == []


def test_survives_missing_data(seasonal_series):
    ts, values = seasonal_series
    rng = rng_for("test", "missing")
    values = values.copy()
    values[rng.choice(len(values), len(values) // 5, replace=False)] = np.nan
    comps, _ = detect_seasons(ts, values, FIVE_MIN_NS, SeasonConfig(), "t3")
    assert comps and comps[0].season_len == DAY_LEN


def test_trace_records_verdicts(seasonal_series):
    ts, values = seasonal_series
    comps, _ = detect_seasons(ts, values, FIVE_MIN_NS, SeasonConfig(), "t4")
    verdict = comps[0].trace["verdict"]
    assert {"acf_1p", "null_threshold", "accepted"} <= set(verdict)


def test_deterministic(seasonal_series):
    ts, values = seasonal_series
    a, _ = detect_seasons(ts, values, FIVE_MIN_NS, SeasonConfig(), "same")
    b, _ = detect_seasons(ts, values, FIVE_MIN_NS, SeasonConfig(), "same")
    assert [c.to_dict() for c in a] == [c.to_dict() for c in b]


def test_daily_plus_weekly():
    ts, values = make_seasonal_series(days=35, seed_key="dw")
    week_pos = (ts % (7 * 86_400 * 10**9)) / (7 * 86_400 * 10**9)
    values = values + 60.0 * np.sin(2 * np.pi * week_pos)
    cfg = SeasonConfig(max_components=2)
    comps, _ = detect_seasons(ts, values, FIVE_MIN_NS, cfg, "t5")
    lens = {c.season_len for c in comps}
    assert DAY_LEN in lens
    assert len(comps) == 2  # weekly picked up as the second component
