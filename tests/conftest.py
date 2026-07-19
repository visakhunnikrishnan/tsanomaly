"""Shared synthetic fixtures (deterministic; eval-harness seed discipline)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tsanomaly.core.determinism import rng_for

FIVE_MIN_NS = 300 * 10**9
DAY_NS = 86_400 * 10**9


def make_seasonal_series(
    days: int = 21,
    interval_ns: int = FIVE_MIN_NS,
    daily_amp: float = 100.0,
    level: float = 1000.0,
    noise: float = 10.0,
    seed_key: str = "fixture",
    start_ns: int = 1_750_000_000 * 10**9,
) -> tuple[np.ndarray, np.ndarray]:
    """Daily-seasonal series: level + sinusoidal day shape + Gaussian noise."""
    rng = rng_for("test", seed_key)
    n = days * DAY_NS // interval_ns
    ts = start_ns + np.arange(n, dtype=np.int64) * interval_ns
    day_pos = (ts % DAY_NS) / DAY_NS
    seasonal = daily_amp * np.sin(2 * np.pi * day_pos)
    values = level + seasonal + rng.normal(0, noise, int(n))
    return ts, values


def to_frame(metric: str, ts: np.ndarray, values: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "metric": metric,
            "ts": pd.to_datetime(ts, unit="ns", utc=True),
            "value": values,
        }
    )


@pytest.fixture
def seasonal_series():
    return make_seasonal_series()
