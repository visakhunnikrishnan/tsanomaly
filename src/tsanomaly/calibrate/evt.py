"""Streaming extreme-value tail model.

Generalized Pareto fit over exceedances of a high quantile of standardized
residual magnitudes -> calibrated tail probabilities for "how far outside the
envelope" (heavy tails honest, unlike Gaussian). Empirical fallback below the
threshold or before enough exceedances accumulate, so p_mag works from the
first episode.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from scipy import stats

_REFIT_EVERY = 100
_MIN_EXCEEDANCES = 30
_THRESHOLD_Q = 0.95


class TailModel:
    def __init__(self, buf_size: int = 2048, exc_size: int = 256) -> None:
        self.all_s: deque[float] = deque(maxlen=buf_size)
        self.exceedances: deque[float] = deque(maxlen=exc_size)
        self.u: float = float("inf")  # POT threshold
        self.n_total = 0
        self.n_exc = 0
        self.gpd: tuple[float, float] | None = None  # (shape c, scale)
        self._since_refit = 0
        self.frozen = False

    def warm(self, magnitudes: np.ndarray) -> None:
        for s in magnitudes[np.isfinite(magnitudes)]:
            self.all_s.append(float(s))
        self.n_total = len(self.all_s)
        self._refit_threshold()
        for s in self.all_s:
            if s > self.u:
                self.exceedances.append(s)
        self.n_exc = len(self.exceedances)
        self._fit_gpd()

    def observe(self, magnitude: float) -> None:
        if self.frozen or not np.isfinite(magnitude):
            return
        self.all_s.append(float(magnitude))
        self.n_total += 1
        if magnitude > self.u:
            self.exceedances.append(float(magnitude))
            self.n_exc += 1
        self._since_refit += 1
        if self._since_refit >= _REFIT_EVERY:
            self._refit_threshold()
            self._fit_gpd()
            self._since_refit = 0

    def _refit_threshold(self) -> None:
        if len(self.all_s) >= 50:
            self.u = float(np.quantile(np.array(self.all_s), _THRESHOLD_Q))

    def _fit_gpd(self) -> None:
        exc = np.array([e - self.u for e in self.exceedances if e > self.u])
        if len(exc) < _MIN_EXCEEDANCES:
            # too few exceedances to estimate a shape: exponential tail (shape 0)
            # still decays beyond the observed record
            if len(exc) >= 5:
                self.gpd = (0.0, float(max(np.mean(exc), 1e-9)))
            else:
                self.gpd = None
            return
        try:
            c, loc, scale = stats.genpareto.fit(exc, floc=0.0)
            # shape capped at 0.5: heavier tails are infinite-variance
            self.gpd = (float(np.clip(c, -0.5, 0.5)), float(max(scale, 1e-9)))
        except Exception:
            self.gpd = None

    def tail_p(self, magnitude: float) -> float:
        """P(|z| >= magnitude) under the learned residual-magnitude distribution."""
        if not np.isfinite(magnitude) or magnitude <= 0:
            return 1.0
        n = max(1, self.n_total)
        p_u = self.n_exc / n if self.n_exc else 1.0 / (n + 1)
        if magnitude <= self.u or not np.isfinite(self.u):
            if len(self.all_s) >= 30:
                arr = np.array(self.all_s)
                return float(
                    min(1.0, (np.sum(arr >= magnitude) + 1) / (len(arr) + 1))
                )
            # cold start: normal tail as a stopgap
            return float(min(1.0, 2 * stats.norm.sf(magnitude)))
        if self.gpd is not None:
            c, scale = self.gpd
            return float(max(1e-12, p_u * stats.genpareto.sf(magnitude - self.u, c, scale=scale)))
        exc = np.array(self.exceedances)
        return float(max(1e-12, p_u * (np.sum(exc >= magnitude) + 1) / (len(exc) + 1)))

    def state_dict(self) -> dict[str, Any]:
        return {
            "all_s": [round(s, 5) for s in self.all_s],
            "exceedances": [round(s, 5) for s in self.exceedances],
            "u": self.u if np.isfinite(self.u) else None,
            "n_total": self.n_total,
            "n_exc": self.n_exc,
            "gpd": list(self.gpd) if self.gpd else None,
        }

    @classmethod
    def from_state(cls, d: dict[str, Any]) -> "TailModel":
        t = cls()
        t.all_s.extend(d["all_s"])
        t.exceedances.extend(d["exceedances"])
        t.u = d["u"] if d["u"] is not None else float("inf")
        t.n_total = d["n_total"]
        t.n_exc = d["n_exc"]
        t.gpd = tuple(d["gpd"]) if d["gpd"] else None
        return t
