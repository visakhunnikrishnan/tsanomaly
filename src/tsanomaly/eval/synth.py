"""Synthetic benchmark generator.

Deterministic per seed key; every anomaly-taxonomy element is generatable in
isolation or combination, with machine-readable ground-truth ranges.
"""

from __future__ import annotations

from dataclasses import field
from tsanomaly.core.compat import dataclass
from typing import Literal

import numpy as np

from tsanomaly.core.determinism import rng_for

AnomalyKind = Literal["spike", "dip", "level_shift", "variance_burst", "silence"]


@dataclass(frozen=True, slots=True)
class PlantedAnomaly:
    kind: AnomalyKind
    start_idx: int
    length: int
    magnitude: float = 8.0  # in noise sigmas


@dataclass(frozen=True, slots=True)
class SynthSpec:
    days: int = 14
    interval_ns: int = 300 * 10**9
    level: float = 1000.0
    seasonalities: tuple[tuple[int, float], ...] = ((86_400 * 10**9, 100.0),)  # (period, amp)
    noise: float = 10.0
    trend_per_day: float = 0.0
    heavy_tail_df: float | None = None  # Student-t noise when set
    anomalies: tuple[PlantedAnomaly, ...] = ()


@dataclass(frozen=True, slots=True)
class SynthResult:
    ts: np.ndarray
    values: np.ndarray
    labels: list[tuple[int, int, str]] = field(default_factory=list)  # (start_ts, end_ts, kind)


def generate(spec: SynthSpec, seed_key: str) -> SynthResult:
    rng = rng_for("eval-synth", seed_key)
    n = int(spec.days * 86_400 * 10**9 // spec.interval_ns)
    start = 1_750_000_000 * 10**9
    ts = start + np.arange(n, dtype=np.int64) * spec.interval_ns
    v = np.full(n, spec.level, dtype=np.float64)
    for period_ns, amp in spec.seasonalities:
        pos = (ts % period_ns) / period_ns
        v += amp * np.sin(2 * np.pi * pos)
    v += spec.trend_per_day * (ts - start) / (86_400 * 10**9)
    if spec.heavy_tail_df:
        v += spec.noise * rng.standard_t(spec.heavy_tail_df, n)
    else:
        v += rng.normal(0, spec.noise, n)

    labels: list[tuple[int, int, str]] = []
    for a in spec.anomalies:
        i0, i1 = a.start_idx, min(n, a.start_idx + a.length)
        mag = a.magnitude * spec.noise
        if a.kind == "spike":
            v[i0:i1] += mag
        elif a.kind == "dip":
            v[i0:i1] -= mag
        elif a.kind == "level_shift":
            v[i0:] += mag
            i1 = n
        elif a.kind == "variance_burst":
            v[i0:i1] += rng.normal(0, 4 * spec.noise, i1 - i0)
        elif a.kind == "silence":
            v[i0:i1] = np.nan
        labels.append((int(ts[i0]), int(ts[min(i1, n) - 1]), a.kind))
    return SynthResult(ts=ts, values=v, labels=labels)
