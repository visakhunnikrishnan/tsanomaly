"""Page-Hinkley drift monitor.

Watches one-step forecast errors for a sustained mean shift too gradual for
the envelope or CUSUM horizons; a trigger marks the metric for early refit
(surfaced in diagnostics so callers can schedule retraining).
"""

from __future__ import annotations

from typing import Any


class PageHinkley:
    def __init__(self, delta: float = 0.05, threshold: float = 20.0, alpha: float = 0.999) -> None:
        self.delta = delta
        self.threshold = threshold
        self.alpha = alpha  # forgetting for the running mean
        self.mean = 0.0
        self.n = 0
        self.cum = 0.0
        self.cum_min = 0.0
        self.cum_max = 0.0

    def update(self, err: float) -> None:
        self.n += 1
        self.mean += (err - self.mean) / min(self.n, 500)
        dev = err - self.mean
        self.cum += dev - self.delta if dev > 0 else dev + self.delta
        self.cum_min = min(self.cum_min, self.cum)
        self.cum_max = max(self.cum_max, self.cum)

    @property
    def drifting(self) -> bool:
        return (self.cum - self.cum_min) > self.threshold or (
            self.cum_max - self.cum
        ) > self.threshold

    def reset(self) -> None:
        self.cum = self.cum_min = self.cum_max = 0.0

    def state_dict(self) -> dict[str, Any]:
        return {
            "delta": self.delta, "threshold": self.threshold, "alpha": self.alpha,
            "mean": self.mean, "n": self.n, "cum": self.cum,
            "cum_min": self.cum_min, "cum_max": self.cum_max,
        }

    @classmethod
    def from_state(cls, d: dict[str, Any]) -> "PageHinkley":
        p = cls(d["delta"], d["threshold"], d["alpha"])
        p.mean, p.n, p.cum = d["mean"], d["n"], d["cum"]
        p.cum_min, p.cum_max = d["cum_min"], d["cum_max"]
        return p
