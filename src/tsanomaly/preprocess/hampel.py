"""Hampel outlier scrubber.

Rolling median +/- k*MAD, scale-free and robust. Flags, never deletes: flagged
points are excluded from training but remain visible to detection and
explanations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_MAD_TO_SIGMA = 1.4826


def hampel_flags(values: np.ndarray, window: int = 25, k: float = 6.0) -> np.ndarray:
    """Boolean mask of gross outliers."""
    n = len(values)
    if n < 5:
        return np.zeros(n, dtype=bool)
    s = pd.Series(values)
    med = s.rolling(window, center=True, min_periods=max(3, window // 4)).median()
    abs_dev = (s - med).abs()
    mad = abs_dev.rolling(window, center=True, min_periods=max(3, window // 4)).median()
    sigma = _MAD_TO_SIGMA * mad
    # Scale floor: locally-constant stretches must not flag ordinary jitter.
    finite = values[np.isfinite(values)]
    global_scale = _MAD_TO_SIGMA * np.nanmedian(np.abs(finite - np.nanmedian(finite))) if len(finite) else 0.0
    floor = max(1e-12, 1e-3 * global_scale)
    flags = np.array((abs_dev > k * np.maximum(sigma, floor)).to_numpy(), dtype=bool, copy=True)
    flags[np.isnan(values)] = False
    return flags
