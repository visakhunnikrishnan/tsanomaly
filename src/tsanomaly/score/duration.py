"""Episode-duration survival model.

Empirical survival over the metric's own closed-episode durations. With all
episodes closed (uncensored) the Kaplan-Meier estimator reduces to the
empirical survival function, computed here with add-one smoothing; the
exponential form is only the small-sample fallback.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

_KM_MIN = 20


class DurationModel:
    def __init__(self, maxlen: int = 300, prior_mean_samples: float = 3.0) -> None:
        self.durations: deque[float] = deque(maxlen=maxlen)  # in samples
        self.prior_mean = prior_mean_samples

    def add(self, duration_samples: float) -> None:
        if np.isfinite(duration_samples) and duration_samples >= 0:
            self.durations.append(float(duration_samples))

    def survival(self, duration_samples: float) -> float:
        """P(an episode lasts >= this long) -- falls as the episode grows."""
        d = max(0.0, duration_samples)
        n = len(self.durations)
        if n < _KM_MIN:
            mean = (sum(self.durations) / n) if n else self.prior_mean
            return float(np.exp(-d / max(mean, 1e-9)))
        arr = np.array(self.durations)
        return float((np.sum(arr >= d) + 1) / (n + 2))

    def state_dict(self) -> dict[str, Any]:
        return {"durations": list(self.durations), "prior_mean": self.prior_mean}

    @classmethod
    def from_state(cls, d: dict[str, Any]) -> "DurationModel":
        m = cls(prior_mean_samples=d["prior_mean"])
        m.durations.extend(d["durations"])
        return m
