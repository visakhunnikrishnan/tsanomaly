"""Lomb-Scargle candidate generation.

Works on raw timestamps -- no interpolation bias from missing data -- and
produces *candidates only*; nothing is believed until the ACF verification
stage confirms it.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lombscargle


def candidate_periods(
    ts_ns: np.ndarray,
    values: np.ndarray,
    min_period_ns: int,
    max_period_ns: int,
    n_grid: int = 240,
    top_k: int = 8,
) -> list[tuple[int, float]]:
    """Top-K periodogram peaks as (period_ns, normalized_power), power desc."""
    finite = np.isfinite(values)
    t = (ts_ns[finite] - ts_ns[0]) / 1e9
    v = values[finite]
    if len(v) < 16 or max_period_ns <= min_period_ns:
        return []
    v = v - v.mean()
    if np.allclose(v, 0):
        return []

    periods_s = np.geomspace(min_period_ns / 1e9, max_period_ns / 1e9, n_grid)
    ang_freqs = 2 * np.pi / periods_s
    power = lombscargle(t, v, ang_freqs, normalize=True)

    # local maxima on the period grid
    peaks = []
    for i in range(1, len(power) - 1):
        if power[i] >= power[i - 1] and power[i] >= power[i + 1]:
            peaks.append((int(periods_s[i] * 1e9), float(power[i])))
    peaks.sort(key=lambda p: -p[1])
    return peaks[:top_k]
