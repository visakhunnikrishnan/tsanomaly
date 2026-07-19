"""Variance-stabilizing transforms.

One transform is chosen at profiling time from measured skewness and applied
at the pipeline boundary; all
internal math runs on the transformed scale.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

SKEW_THRESHOLD = 2.0


def choose(values: np.ndarray) -> str:
    v = values[np.isfinite(values)]
    if len(v) < 20 or np.ptp(v) == 0:
        return "identity"
    skew = float(stats.skew(v))
    if skew > SKEW_THRESHOLD and v.min() >= 0:
        return "log1p"
    if abs(skew) > SKEW_THRESHOLD:
        return "asinh"
    return "identity"


def apply(name: str, values: np.ndarray | float):
    if name == "identity":
        return values
    if name == "log1p":
        return np.log1p(np.maximum(values, -0.999999))
    if name == "asinh":
        return np.arcsinh(values)
    raise ValueError(f"unknown transform {name!r}")


def invert(name: str, values: np.ndarray | float):
    if name == "identity":
        return values
    if name == "log1p":
        return np.expm1(values)
    if name == "asinh":
        return np.sinh(values)
    raise ValueError(f"unknown transform {name!r}")
