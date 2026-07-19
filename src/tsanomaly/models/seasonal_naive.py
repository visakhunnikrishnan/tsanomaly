"""Seasonal-naive baseline: value at the same phase last period.

The reference implementation and the skill benchmark every other model must
beat, and a candidate in model selection.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from tsanomaly.models.base import PointForecast
from tsanomaly.registry import register
from tsanomaly.season.calendar import phases

_MAD_TO_SIGMA = 1.4826


@register("baseline_model", "seasonal_naive")
class SeasonalNaive:
    def __init__(self, interval_ns: int, season_len: int = 0) -> None:
        self.interval_ns = int(interval_ns)
        self.season_len = int(season_len)
        self.buf: np.ndarray | None = (
            np.full(self.season_len, np.nan) if self.season_len else None
        )
        self.level = 0.0  # fallback when no season
        self.sigma = 1.0
        self.last_ts = 0
        self.fit_residuals_: np.ndarray | None = None
        self.fit_scales_: np.ndarray | None = None

    def _phase(self, ts_ns: int) -> int:
        return int(phases(ts_ns, self.interval_ns, self.season_len)) if self.season_len else 0

    def fit(self, ts_ns: np.ndarray, values: np.ndarray, mask: np.ndarray | None = None) -> None:
        v = values.astype(np.float64).copy()
        if mask is not None:
            v[mask] = np.nan
        residuals = np.full(len(v), np.nan)
        errs: list[float] = []
        for i, (t, x) in enumerate(zip(ts_ns, v)):
            self.last_ts = int(t)
            if not np.isfinite(x):
                continue
            pred = self.predict_at(int(t)).expected
            if np.isfinite(pred) and (self.buf is None or np.isfinite(self.buf).any()):
                residuals[i] = x - pred
                errs.append(abs(x - pred))
            self._absorb(int(t), float(x))
        if errs:
            self.sigma = max(1e-9, _MAD_TO_SIGMA * float(np.median(errs)))
        self.fit_residuals_ = residuals
        self.fit_scales_ = np.full(len(v), self.sigma)

    def _absorb(self, ts_ns: int, x: float) -> None:
        if self.buf is not None:
            self.buf[self._phase(ts_ns)] = x
        self.level = 0.9 * self.level + 0.1 * x if self.level else x

    def predict_at(self, ts_ns: int) -> PointForecast:
        expected = self.level
        if self.buf is not None:
            b = self.buf[self._phase(ts_ns)]
            if np.isfinite(b):
                expected = float(b)
        return PointForecast(expected=expected, scale=max(self.sigma, 1e-9))

    def update(self, ts_ns: int, value: float) -> None:
        pred = self.predict_at(ts_ns).expected
        e = abs(value - pred)
        self.sigma = max(1e-9, 0.97 * self.sigma + 0.03 * _MAD_TO_SIGMA * e)
        self._absorb(int(ts_ns), float(value))
        self.last_ts = int(ts_ns)

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": "seasonal_naive",
            "interval_ns": self.interval_ns,
            "season_len": self.season_len,
            "buf": None if self.buf is None else [None if not np.isfinite(x) else round(float(x), 6) for x in self.buf],
            "level": self.level,
            "sigma": self.sigma,
            "last_ts": self.last_ts,
        }

    @classmethod
    def from_state(cls, d: dict[str, Any]) -> "SeasonalNaive":
        m = cls(d["interval_ns"], d["season_len"])
        if d["buf"] is not None:
            m.buf = np.array([np.nan if x is None else x for x in d["buf"]])
        m.level = d["level"]
        m.sigma = d["sigma"]
        m.last_ts = d["last_ts"]
        return m
