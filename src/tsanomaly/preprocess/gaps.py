"""Gap handling and regularization.

Flags travel with samples: FLAG_OBSERVED (0) vs FLAG_INTERP (1). Interpolated
points are excluded from training statistics and never alerted on.
"""

from __future__ import annotations

import numpy as np

from tsanomaly.core.errors import IngestionError

FLAG_OBSERVED = 0
FLAG_INTERP = 1


def infer_interval_ns(ts_ns: np.ndarray) -> int:
    """Native sampling interval: median of consecutive deltas (robust to jitter)."""
    if len(ts_ns) < 3:
        raise IngestionError("need at least 3 samples to infer a sampling interval")
    diffs = np.diff(ts_ns)
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        raise IngestionError("all timestamps identical; cannot infer interval")
    return int(np.median(diffs))


def split_segments(ts_ns: np.ndarray, interval_ns: int, large_gap_intervals: int) -> list[slice]:
    """Split on gaps larger than ``large_gap_intervals * interval``."""
    if len(ts_ns) == 0:
        return []
    gaps = np.diff(ts_ns)
    breaks = np.where(gaps > large_gap_intervals * interval_ns)[0]
    slices: list[slice] = []
    start = 0
    for b in breaks:
        slices.append(slice(start, int(b) + 1))
        start = int(b) + 1
    slices.append(slice(start, len(ts_ns)))
    return slices


def regularize(
    ts_ns: np.ndarray,
    values: np.ndarray,
    interval_ns: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Snap one contiguous segment onto a uniform grid; linearly interpolate holes.

    Returns (grid_ts, grid_values, flags). Grid slots are anchored at
    ``ts // interval`` so phase computation is stable across fits (UTC-anchored).
    """
    if len(ts_ns) == 0:
        empty = np.array([], dtype=np.int64)
        return empty, np.array([], dtype=np.float64), np.array([], dtype=np.uint8)

    slots = np.round(ts_ns / interval_ns).astype(np.int64)
    first, last = slots[0], slots[-1]
    n = int(last - first) + 1
    grid_ts = (np.arange(first, last + 1, dtype=np.int64)) * interval_ns
    grid_vals = np.full(n, np.nan, dtype=np.float64)
    flags = np.full(n, FLAG_INTERP, dtype=np.uint8)

    idx = (slots - first).astype(np.int64)
    grid_vals[idx] = values  # duplicates within a slot: last wins (upstream deduped)
    flags[idx] = FLAG_OBSERVED

    holes = np.isnan(grid_vals)
    if holes.any():
        observed_idx = np.where(~holes)[0]
        grid_vals[holes] = np.interp(np.where(holes)[0], observed_idx, grid_vals[observed_idx])
    return grid_ts, grid_vals, flags
