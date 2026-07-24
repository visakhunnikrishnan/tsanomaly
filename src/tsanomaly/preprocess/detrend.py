"""Robust detrending via Theil-Sen.

Tolerates ~29% contamination; anomalies in the training window cannot tilt the
trend the way OLS lets them.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def theil_sen(ts_ns: np.ndarray, values: np.ndarray, max_n: int = 2000) -> tuple[float, float]:
    """Return (slope_per_second, intercept) on finite points, subsampled above max_n."""
    t_s = (ts_ns - ts_ns[0]) / 1e9
    finite = np.isfinite(values)
    t_s, v = t_s[finite], values[finite]
    if len(v) < 3:
        return 0.0, float(np.nanmedian(values) if len(values) else 0.0)
    if len(v) > max_n:
        idx = np.linspace(0, len(v) - 1, max_n).astype(np.int64)
        t_s, v = t_s[idx], v[idx]
    slope, intercept, _, _ = stats.theilslopes(v, t_s)
    return float(slope), float(intercept)


def trend_values(ts_ns: np.ndarray, slope_per_s: float, intercept: float, t0_ns: int) -> np.ndarray:
    return intercept + slope_per_s * (ts_ns - t0_ns) / 1e9


def remove_trend(ts_ns: np.ndarray, values: np.ndarray, max_n: int = 2000) -> tuple[np.ndarray, float, float]:
    slope, intercept = theil_sen(ts_ns, values, max_n)
    return values - trend_values(ts_ns, slope, intercept, int(ts_ns[0])), slope, intercept
