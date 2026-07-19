"""Two-sided CUSUM on standardized residuals.

Catches sustained sub-envelope drifts that pure envelope tests miss by
construction. The excursion statistic also feeds the persistence evidence
``p_shape`` in scoring; the mapping to a p-value is an exponential heuristic
pending the calibrated reference distribution.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class Cusum:
    def __init__(self, k: float = 0.5, h: float = 8.0) -> None:
        self.k = k
        self.h = h
        self.s_pos = 0.0
        self.s_neg = 0.0

    def update(self, z: float) -> None:
        if not np.isfinite(z):
            return
        self.s_pos = max(0.0, self.s_pos + z - self.k)
        self.s_neg = max(0.0, self.s_neg - z - self.k)

    @property
    def stat(self) -> float:
        return max(self.s_pos, self.s_neg)

    @property
    def drifting(self) -> bool:
        return self.stat > self.h

    def p_shape(self) -> float:
        """Persistence evidence in (0, 1]; smaller = more sustained deviation."""
        return float(np.exp(-self.stat / self.h))

    def reset(self) -> None:
        self.s_pos = 0.0
        self.s_neg = 0.0

    def state_dict(self) -> dict[str, Any]:
        return {"k": self.k, "h": self.h, "s_pos": self.s_pos, "s_neg": self.s_neg}

    @classmethod
    def from_state(cls, d: dict[str, Any]) -> "Cusum":
        c = cls(d["k"], d["h"])
        c.s_pos = d["s_pos"]
        c.s_neg = d["s_neg"]
        return c
