"""Metric profiler.

A documented feature-based rule table - every classification carries its
decision trace ("classified count because cardinality=214, zero_frac=0.31,
all_integer=true").
"""

from __future__ import annotations

from typing import Any

import numpy as np

from tsanomaly.core.types import MetricType, Profile
from tsanomaly.preprocess import transform as vtransform


def profile_series(values: np.ndarray, interval_ns: int) -> Profile:
    v = values[np.isfinite(values)]
    n = len(v)
    features: dict[str, Any] = {"n": n}
    if n == 0:
        return Profile(
            metric_type=MetricType.CONSTANT,
            confidence=0.3,
            interval_ns=interval_ns,
            transform="identity",
            value_range=(0.0, 0.0),
            noise_rate=0.0,
            decision_trace={"features": features, "rule": "empty->constant"},
        )

    uniques = np.unique(v)
    n_unique = len(uniques)
    ptp = float(np.ptp(v))
    scale = max(1.0, float(np.median(np.abs(v))) if n else 1.0)
    zero_frac = float(np.mean(np.isclose(v, 0.0, atol=1e-12)))
    int_frac = float(np.mean(np.isclose(v, np.round(v), atol=1e-9)))
    features.update(
        {
            "n_unique": n_unique,
            "unique_ratio": n_unique / n,
            "ptp": ptp,
            "zero_frac": round(zero_frac, 4),
            "int_frac": round(int_frac, 4),
        }
    )

    rule: str
    mtype: MetricType
    confidence = 0.9
    if n_unique == 1 or ptp < 1e-12 * scale:
        mtype, rule = MetricType.CONSTANT, "single value -> constant"
    elif n_unique <= 2:
        mtype, rule = MetricType.BINARY, "n_unique<=2 -> binary"
    elif zero_frac > 0.6:
        # Before enum: mostly-zero with few distinct values is sparse activity.
        mtype, rule = MetricType.SPARSE, "zero_frac>0.6 -> sparse"
    elif n_unique <= 12 and int_frac > 0.99 and n >= 50:
        mtype, rule = MetricType.ENUM, "n_unique<=12 & integer -> enum"
    elif int_frac > 0.99:
        mtype, rule = MetricType.COUNT, "all-integer -> count"
    else:
        mtype, rule = MetricType.CONTINUOUS, "default -> continuous"
        confidence = 0.8

    tname = (
        vtransform.choose(v) if mtype in (MetricType.CONTINUOUS, MetricType.COUNT) else "identity"
    )
    lo, hi = float(np.min(v)), float(np.max(v))
    return Profile(
        metric_type=mtype,
        confidence=confidence,
        interval_ns=interval_ns,
        transform=tname,
        value_range=(lo, hi),
        noise_rate=0.0,  # filled after baseline replay
        decision_trace={"features": features, "rule": rule, "transform": tname},
    )
