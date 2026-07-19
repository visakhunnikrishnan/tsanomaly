"""Robust seasonal index extraction.

Per-phase medians over the detrended series: robust to anomalies in the
training window, cheap (O(N)), and stored as the model's seasonal component.
A full iterative MSTL decomposition is a planned refinement.
"""

from __future__ import annotations

import numpy as np

from tsanomaly.season.calendar import phases


def seasonal_indices(
    ts_ns: np.ndarray, values: np.ndarray, interval_ns: int, season_len: int
) -> np.ndarray:
    ph = phases(ts_ns, interval_ns, season_len)
    idx = np.zeros(season_len, dtype=np.float64)
    for p in range(season_len):
        sel = values[ph == p]
        sel = sel[np.isfinite(sel)]
        idx[p] = np.median(sel) if len(sel) else 0.0
    # fill never-observed phases by interpolation around the cycle
    observed = np.array([len(values[ph == p]) > 0 for p in range(season_len)])
    if not observed.all() and observed.any():
        xp = np.where(observed)[0]
        idx[~observed] = np.interp(np.where(~observed)[0], xp, idx[xp], period=season_len)
    idx -= idx.mean()  # center: level lives in the trend model
    return idx


def remove_seasonal(
    ts_ns: np.ndarray, values: np.ndarray, interval_ns: int, idx: np.ndarray
) -> np.ndarray:
    ph = phases(ts_ns, interval_ns, len(idx))
    return values - idx[ph]


def seasonal_strength(values: np.ndarray, deseasonalized: np.ndarray) -> float:
    """Hyndman F_s = max(0, 1 - Var(remainder)/Var(seasonal+remainder))."""
    v = values[np.isfinite(values)]
    r = deseasonalized[np.isfinite(deseasonalized)]
    if len(v) < 4 or v.var() == 0:
        return 0.0
    return float(max(0.0, 1.0 - r.var() / v.var()))
