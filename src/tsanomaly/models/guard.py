"""Guard model: rolling median +/- MAD.

The fallback for constants/warm-up/unmodellable metrics and the walking
skeleton's first baseline.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from tsanomaly.models.base import PointForecast
from tsanomaly.registry import register

_MAD_TO_SIGMA = 1.4826


@register("baseline_model", "guard")
class GuardModel:
    def __init__(self, interval_ns: int, window: int = 101) -> None:
        self.interval_ns = int(interval_ns)
        self.window = window
        self.buf: deque[float] = deque(maxlen=window)
        self.last_ts = 0
        self.fit_residuals_: np.ndarray | None = None
        self.fit_scales_: np.ndarray | None = None

    def fit(self, ts_ns: np.ndarray, values: np.ndarray, mask: np.ndarray | None = None) -> None:
        v = values.astype(np.float64).copy()
        if mask is not None:
            v[mask] = np.nan
        residuals = np.full(len(v), np.nan)
        scales = np.full(len(v), 1.0)
        for i, (t, x) in enumerate(zip(ts_ns, v)):
            if np.isfinite(x):
                if self.buf:
                    arr = np.array(self.buf)
                    med = float(np.median(arr))
                    sigma = _MAD_TO_SIGMA * float(np.median(np.abs(arr - med)))
                    scale = max(1e-9, 1e-6 * max(1.0, abs(med)), sigma)
                    residuals[i] = x - med
                    scales[i] = scale
                self.buf.append(float(x))
            self.last_ts = int(t)
        self.fit_residuals_ = residuals
        self.fit_scales_ = scales

    def predict_at(self, ts_ns: int) -> PointForecast:
        if not self.buf:
            return PointForecast(expected=0.0, scale=1.0)
        arr = np.array(self.buf)
        med = float(np.median(arr))
        sigma = _MAD_TO_SIGMA * float(np.median(np.abs(arr - med)))
        scale = max(1e-9, 1e-6 * max(1.0, abs(med)), sigma)
        return PointForecast(expected=med, scale=scale, components={"level": med})

    def update(self, ts_ns: int, value: float) -> None:
        if np.isfinite(value):
            self.buf.append(float(value))
        self.last_ts = int(ts_ns)

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": "guard",
            "interval_ns": self.interval_ns,
            "window": self.window,
            "buf": list(self.buf),
            "last_ts": self.last_ts,
        }

    @classmethod
    def from_state(cls, d: dict[str, Any]) -> "GuardModel":
        m = cls(d["interval_ns"], d["window"])
        m.buf.extend(d["buf"])
        m.last_ts = d["last_ts"]
        return m
