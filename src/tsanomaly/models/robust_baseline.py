"""Default baseline: seasonal indices + robust Holt +
phase-conditional scale.

- Seasonal shape: per-phase median indices from season detection (frozen
  between refits).
- Level/trend: Holt exponential smoothing with Huberized innovations --
  a single wild point cannot yank the level.
- Scale: exponentially-weighted MAD, with a per-phase multiplier for the
  dominant season (weekday-9am noise can differ from Sunday-3am noise --
  heteroskedasticity a single Gaussian sigma cannot express).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from tsanomaly.models.base import PointForecast
from tsanomaly.preprocess.detrend import theil_sen
from tsanomaly.registry import register
from tsanomaly.season.calendar import phases

_MAD_TO_SIGMA = 1.4826


@register("baseline_model", "robust_baseline")
class RobustBaseline:
    def __init__(
        self,
        interval_ns: int,
        season_lens: list[int] | None = None,
        season_indices: list[np.ndarray] | None = None,
        alpha: float = 0.1,
        beta: float = 0.05,
        huber_c: float = 3.0,
        scale_lambda: float = 0.03,
    ) -> None:
        self.interval_ns = int(interval_ns)
        self.season_lens = [int(s) for s in (season_lens or [])]
        self.season_indices = [np.asarray(ix, dtype=np.float64) for ix in (season_indices or [])]
        self.alpha = alpha
        self.beta = beta
        self.huber_c = huber_c
        self.scale_lambda = scale_lambda

        self.level = 0.0
        self.trend = 0.0
        self.sigma = 1.0
        self.phase_mult: np.ndarray | None = None  # dominant-season scale multipliers
        self.last_ts: int = 0
        self.n_seen: int = 0
        # Causal fit-time residuals/scales, exposed for calibrator warm-up
        #.
        self.fit_residuals_: np.ndarray | None = None
        self.fit_scales_: np.ndarray | None = None

    # -- helpers -------------------------------------------------------------

    def _seasonal_at(self, ts_ns: int) -> tuple[float, dict[str, float]]:
        total = 0.0
        comps: dict[str, float] = {}
        for k, (slen, idx) in enumerate(zip(self.season_lens, self.season_indices)):
            ph = int(phases(ts_ns, self.interval_ns, slen))
            s = float(idx[ph])
            comps[f"seasonal:{slen}"] = s
            total += s
        return total, comps

    def _phase_mult_at(self, ts_ns: int) -> float:
        if self.phase_mult is None or not self.season_lens:
            return 1.0
        ph = int(phases(ts_ns, self.interval_ns, self.season_lens[0]))
        return float(self.phase_mult[ph])

    def _scale_floor(self) -> float:
        return max(1e-9, 1e-6 * max(1.0, abs(self.level)))

    # -- protocol ------------------------------------------------------------

    def fit(self, ts_ns: np.ndarray, values: np.ndarray, mask: np.ndarray | None = None) -> None:
        v = values.astype(np.float64).copy()
        if mask is not None:
            v[mask] = np.nan

        # deseasonalize with the provided (frozen) indices
        r = v.copy()
        for slen, idx in zip(self.season_lens, self.season_indices):
            ph = phases(ts_ns, self.interval_ns, slen)
            r = r - idx[ph]

        finite = np.isfinite(r)
        if finite.sum() < 8:
            self.level = float(np.nanmedian(r)) if finite.any() else 0.0
            self.trend = 0.0
            self.sigma = 1.0
            self.last_ts = int(ts_ns[-1]) if len(ts_ns) else 0
            return

        slope_s, intercept = theil_sen(ts_ns, r)
        self.level = float(intercept)
        self.trend = float(slope_s * (self.interval_ns / 1e9))
        first = r[finite][: max(8, len(r) // 10)]
        self.sigma = max(
            self._scale_floor(), _MAD_TO_SIGMA * float(np.median(np.abs(first - np.median(first))))
        )
        self.last_ts = int(ts_ns[0]) - self.interval_ns

        residuals = np.full(len(r), np.nan)
        for i, (t, x) in enumerate(zip(ts_ns, r)):
            if not np.isfinite(x):
                self.last_ts = int(t)
                continue
            pred = self.level + self.trend
            e = float(x - pred)
            residuals[i] = e
            self._absorb(int(t), e)

        # phase-conditional scale multipliers on the dominant season
        if self.season_lens:
            slen = self.season_lens[0]
            ph = phases(ts_ns, self.interval_ns, slen)
            abs_e = np.abs(residuals)
            global_med = np.nanmedian(abs_e)
            if np.isfinite(global_med) and global_med > 0:
                mult = np.ones(slen)
                for p in range(slen):
                    sel = abs_e[ph == p]
                    sel = sel[np.isfinite(sel)]
                    if len(sel) >= 4:
                        mult[p] = np.clip(np.median(sel) / global_med, 0.5, 3.0)
                # light circular smoothing
                kernel = np.array([0.25, 0.5, 0.25])
                mult = np.convolve(np.r_[mult[-1], mult, mult[0]], kernel, mode="valid")
                self.phase_mult = mult

        self.n_seen = int(finite.sum())
        self.fit_residuals_ = residuals
        scales = np.full(len(r), self.sigma, dtype=np.float64)
        if self.phase_mult is not None and self.season_lens:
            ph = phases(ts_ns, self.interval_ns, self.season_lens[0])
            scales *= self.phase_mult[ph]
        self.fit_scales_ = np.maximum(scales, self._scale_floor())

    def _absorb(self, ts_ns: int, e: float) -> None:
        """Huberized Holt update + EW-MAD scale, then advance last_ts."""
        c = self.huber_c * self.sigma
        e_clip = float(np.clip(e, -c, c))
        pred = self.level + self.trend
        self.level = pred + self.alpha * e_clip
        self.trend = self.trend + self.alpha * self.beta * e_clip
        self.sigma = max(
            self._scale_floor(),
            (1 - self.scale_lambda) * self.sigma + self.scale_lambda * _MAD_TO_SIGMA * abs(e_clip),
        )
        self.last_ts = ts_ns

    def predict_at(self, ts_ns: int) -> PointForecast:
        # the local trend is only trusted a few steps out: during frozen
        # episodes or gaps, extrapolate it briefly and let the seasonal
        # component carry the time-of-day structure
        k = min(4, max(1, round((ts_ns - self.last_ts) / self.interval_ns))) if self.last_ts else 1
        seasonal, comps = self._seasonal_at(ts_ns)
        expected = self.level + self.trend * k + seasonal
        scale = max(self._scale_floor(), self.sigma * self._phase_mult_at(ts_ns))
        comps.update({"level": self.level, "trend": self.trend * k})
        return PointForecast(expected=float(expected), scale=float(scale), components=comps)

    def update(self, ts_ns: int, value: float) -> None:
        seasonal, _ = self._seasonal_at(ts_ns)
        x = value - seasonal
        e = x - (self.level + self.trend)
        self._absorb(int(ts_ns), float(e))
        self.n_seen += 1

    def state_dict(self) -> dict[str, Any]:
        return {
            "kind": "robust_baseline",
            "interval_ns": self.interval_ns,
            "season_lens": self.season_lens,
            "season_indices": [np.round(ix, 6).tolist() for ix in self.season_indices],
            "alpha": self.alpha,
            "beta": self.beta,
            "huber_c": self.huber_c,
            "scale_lambda": self.scale_lambda,
            "level": self.level,
            "trend": self.trend,
            "sigma": self.sigma,
            "phase_mult": self.phase_mult.tolist() if self.phase_mult is not None else None,
            "last_ts": self.last_ts,
            "n_seen": self.n_seen,
        }

    @classmethod
    def from_state(cls, d: dict[str, Any]) -> "RobustBaseline":
        m = cls(
            interval_ns=d["interval_ns"],
            season_lens=d["season_lens"],
            season_indices=[np.array(ix) for ix in d["season_indices"]],
            alpha=d["alpha"],
            beta=d["beta"],
            huber_c=d["huber_c"],
            scale_lambda=d["scale_lambda"],
        )
        m.level = d["level"]
        m.trend = d["trend"]
        m.sigma = d["sigma"]
        m.phase_mult = np.array(d["phase_mult"]) if d["phase_mult"] is not None else None
        m.last_ts = d["last_ts"]
        m.n_seen = d["n_seen"]
        return m
