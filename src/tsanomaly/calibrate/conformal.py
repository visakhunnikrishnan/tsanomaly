"""Adaptive Conformal Inference calibrator.

Wraps any BaselineModel's (expected, scale) into an interval whose realized
coverage tracks the target regardless of model misspecification:
``alpha_{t+1} = alpha_t + gamma * (alpha - err_t)`` (Gibbs & Candes 2021).
Distribution-free: the interval half-width is a quantile of recent
standardized nonconformity scores, not a Gaussian z-value.

Freezes during open episodes so an ongoing anomaly cannot widen its own envelope.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np


class ACICalibrator:
    def __init__(
        self,
        target_coverage: float = 0.995,
        gamma: float = 0.005,
        reservoir: int = 512,
    ) -> None:
        self.alpha_target = 1.0 - target_coverage
        self.gamma = gamma
        self.alpha_t = self.alpha_target
        self.scores: deque[float] = deque(maxlen=reservoir)
        self.frozen = False
        self.n_observed = 0
        self.n_outside = 0

    def _quantile(self) -> float:
        n = len(self.scores)
        if n < 30:
            return 4.0  # conservative cold-start half-width (in scale units)
        level = min(0.9999, (1.0 - self.alpha_t) * (n + 1) / n)
        return float(np.quantile(np.array(self.scores), level))

    def halfwidth(self, scale: float) -> float:
        return self._quantile() * scale

    def observe(self, nonconformity: float, outside: bool, learn_score: bool = True) -> None:
        """Feed one realized coverage outcome; no-op while frozen.

        The alpha_t coverage-feedback update runs on EVERY sample -- including
        ones inside an open episode. Freezing it there silences the very misses
        ACI must react to (an episode's opening points are exactly its coverage
        errors) and alpha_t drifts upward on pure successes, silently narrowing
        the envelope. Only the nonconformity reservoir is gated by
        ``learn_score`` so anomalous magnitudes never widen future envelopes.
        """
        if self.frozen:
            return
        err = 1.0 if outside else 0.0
        self.alpha_t = float(
            np.clip(
                self.alpha_t + self.gamma * (self.alpha_target - err),
                self.alpha_target / 20,
                0.5,
            )
        )
        if learn_score:
            # Reservoir AND the coverage diagnostic count only non-episode
            # points: the diagnostic answers "is the envelope honest on normal
            # data" -- a true incident's points are anomalies, not calibration
            # misses. (alpha_t above still reacts to every sample.)
            self.scores.append(float(nonconformity))
            self.n_observed += 1
            self.n_outside += int(outside)

    def warm(self, nonconformities: np.ndarray) -> None:
        for s in nonconformities[np.isfinite(nonconformities)]:
            self.scores.append(float(s))
        self.alpha_t = self.alpha_target

    def coverage_error(self) -> float | None:
        """Realized-minus-target coverage over everything observed (diagnostics)."""
        if self.n_observed < 50:
            return None
        realized = 1.0 - self.n_outside / self.n_observed
        return realized - (1.0 - self.alpha_target)

    def state_dict(self) -> dict[str, Any]:
        return {
            "alpha_target": self.alpha_target,
            "gamma": self.gamma,
            "alpha_t": self.alpha_t,
            "scores": [round(s, 6) for s in self.scores],
            "reservoir": self.scores.maxlen,
            "n_observed": self.n_observed,
            "n_outside": self.n_outside,
        }

    @classmethod
    def from_state(cls, d: dict[str, Any]) -> "ACICalibrator":
        c = cls(1.0 - d["alpha_target"], d["gamma"], d["reservoir"])
        c.alpha_t = d["alpha_t"]
        c.scores.extend(d["scores"])
        c.n_observed = d["n_observed"]
        c.n_outside = d["n_outside"]
        return c
