import numpy as np
import pandas as pd
import pytest

from tsanomaly.core.errors import IngestionError
from tsanomaly.core.types import MetricId
from tsanomaly.io.frames import to_series_map


def test_long_frame_with_dimension_column():
    df = pd.DataFrame(
        {
            "metric": ["m", "m", "m"],
            "ts": pd.to_datetime([1, 2, 3], unit="s", utc=True),
            "value": [1.0, 2.0, 3.0],
            "country": ["DE", "DE", "DE"],
        }
    )
    out = to_series_map(df)
    mid = MetricId("m", (("country", "DE"),))
    assert mid in out
    ts, vals = out[mid]
    assert list(vals) == [1.0, 2.0, 3.0]
    assert ts.dtype == np.int64


def test_string_encoded_dimensions():
    df = pd.DataFrame(
        {
            "metric": ["m{country=DE}"] * 2,
            "ts": pd.to_datetime([1, 2], unit="s", utc=True),
            "value": [1.0, 2.0],
        }
    )
    out = to_series_map(df)
    assert MetricId("m", (("country", "DE"),)) in out


def test_wide_frame():
    idx = pd.to_datetime([1, 2, 3], unit="s", utc=True)
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]}, index=idx)
    out = to_series_map(df)
    assert set(out) == {MetricId("a"), MetricId("b")}


def test_wide_frame_with_ts_column():
    df = pd.DataFrame(
        {
            "ts": pd.to_datetime([1, 2, 3], unit="s", utc=True),
            "a": [1.0, 2.0, 3.0],
            "b": [4.0, 5.0, 6.0],
        }
    )
    out = to_series_map(df)
    assert set(out) == {MetricId("a"), MetricId("b")}
    _, vals = out[MetricId("a")]
    assert list(vals) == [1.0, 2.0, 3.0]


def test_naive_timestamps_rejected():
    df = pd.DataFrame(
        {"metric": ["m"], "ts": [pd.Timestamp("2026-01-01")], "value": [1.0]}
    )
    with pytest.raises(IngestionError, match="timezone-naive"):
        to_series_map(df)


def test_duplicate_last_wins():
    diag: dict = {}
    df = pd.DataFrame(
        {
            "metric": ["m", "m"],
            "ts": pd.to_datetime([5, 5], unit="s", utc=True),
            "value": [1.0, 9.0],
        }
    )
    out = to_series_map(df, diagnostics=diag)
    _, vals = out[MetricId("m")]
    assert list(vals) == [9.0]
    assert diag["duplicate_samples_dropped"] == 1
