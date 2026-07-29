"""Frame ingestion.

Accepts long frames (metric/ts/value plus optional dimension columns), wide
frames (datetime index or a timestamp column, one column per metric), and
``name{k=v}`` string keys. Emits per-metric, ts-sorted numpy arrays in UTC
epoch nanoseconds.

Policy: duplicate (metric, ts) -> last wins, counted in diagnostics. Naive
timestamps are rejected unless ``assume_tz`` is given.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from tsanomaly.core.errors import IngestionError
from tsanomaly.core.types import MetricId
from tsanomaly.io.dimensions import parse_metric_key

_TS_CANDIDATES = ("ts", "timestamp", "time", "date", "datetime")
_METRIC_CANDIDATES = ("metric", "name", "series")
_VALUE_CANDIDATES = ("value", "y", "val")

SeriesMap = dict[MetricId, tuple[np.ndarray, np.ndarray]]  # (ts_ns int64, values float64)


def to_series_map(
    df: pd.DataFrame,
    *,
    assume_tz: str | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> SeriesMap:
    """Sniff the frame shape and return per-metric sorted arrays."""
    if not _find_col(df, _METRIC_CANDIDATES):
        if isinstance(df.index, pd.DatetimeIndex):
            return _from_wide(df, assume_tz, diagnostics)
        ts_col = _find_col(df, _TS_CANDIDATES)
        if ts_col is not None and len(df.columns) > 1:
            wide = df.drop(columns=[ts_col])
            wide.index = pd.DatetimeIndex(pd.to_datetime(df[ts_col], errors="raise"))
            return _from_wide(wide, assume_tz, diagnostics)
    return _from_long(df, assume_tz, diagnostics)


def _find_col(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    lower = {str(c).lower(): c for c in df.columns}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    return None


def _to_utc_ns(ts: pd.Series | pd.Index, assume_tz: str | None) -> np.ndarray:
    converted = pd.to_datetime(ts, errors="raise")
    tz = converted.dt.tz if isinstance(converted, pd.Series) else converted.tz
    if tz is None:
        if assume_tz is None:
            raise IngestionError(
                "timestamps are timezone-naive; pass assume_tz='UTC' (or the true zone) "
                "to interpret them"
            )
        converted = (
            converted.dt.tz_localize(assume_tz)
            if isinstance(converted, pd.Series)
            else converted.tz_localize(assume_tz)
        )
    if isinstance(converted, pd.Series):
        converted = converted.dt.tz_convert("UTC").dt.tz_localize(None)
    else:
        converted = converted.tz_convert("UTC").tz_localize(None)
    return converted.to_numpy().astype("datetime64[ns]").astype(np.int64)


def _from_long(
    df: pd.DataFrame, assume_tz: str | None, diagnostics: dict[str, Any] | None
) -> SeriesMap:
    metric_col = _find_col(df, _METRIC_CANDIDATES)
    ts_col = _find_col(df, _TS_CANDIDATES)
    value_col = _find_col(df, _VALUE_CANDIDATES)
    if metric_col is None or ts_col is None or value_col is None:
        raise IngestionError(
            "could not sniff long frame: need metric/ts/value columns "
            f"(got {list(df.columns)!r})"
        )
    dim_cols = [c for c in df.columns if c not in (metric_col, ts_col, value_col)]

    ts_ns = _to_utc_ns(df[ts_col], assume_tz)
    values = pd.to_numeric(df[value_col], errors="coerce").to_numpy(dtype=np.float64)
    if len(values) and np.isnan(values).all() and df[value_col].notna().any():
        raise IngestionError(
            f"value column {value_col!r} is not numeric "
            f"(e.g. {df[value_col].iloc[0]!r})"
        )

    keys: list[MetricId] = []
    for i, raw in enumerate(df[metric_col].astype(str).to_numpy()):
        mid = parse_metric_key(raw)
        if dim_cols:
            extra = tuple(
                (str(c), str(df[c].iloc[i]))
                for c in dim_cols
                if not pd.isna(df[c].iloc[i])
            )
            mid = MetricId(mid.name, mid.dimensions + extra)
        keys.append(mid)

    out: SeriesMap = {}
    dupes = 0
    order = np.argsort(ts_ns, kind="stable")
    by_metric: dict[MetricId, list[int]] = {}
    for idx in order:
        by_metric.setdefault(keys[idx], []).append(idx)
    for mid, idxs in by_metric.items():
        t = ts_ns[idxs]
        v = values[idxs]
        # last-wins dedup on equal timestamps
        keep = np.ones(len(t), dtype=bool)
        keep[:-1] = t[:-1] != t[1:]
        dupes += int((~keep).sum())
        out[mid] = (t[keep], v[keep])
    if diagnostics is not None:
        diagnostics["duplicate_samples_dropped"] = dupes
    return out


def _from_wide(
    df: pd.DataFrame, assume_tz: str | None, diagnostics: dict[str, Any] | None
) -> SeriesMap:
    ts_ns = _to_utc_ns(df.index, assume_tz)
    order = np.argsort(ts_ns, kind="stable")
    ts_sorted = ts_ns[order]
    keep = np.ones(len(ts_sorted), dtype=bool)
    keep[:-1] = ts_sorted[:-1] != ts_sorted[1:]
    dupes = int((~keep).sum())

    out: SeriesMap = {}
    for col in df.columns:
        v = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)[order][keep]
        t = ts_sorted[keep]
        finite = ~np.isnan(v)
        out[parse_metric_key(str(col))] = (t[finite], v[finite])
    if diagnostics is not None:
        diagnostics["duplicate_samples_dropped"] = dupes
    return out
