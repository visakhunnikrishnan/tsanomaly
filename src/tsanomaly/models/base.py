"""BaselineModel protocol."""

from __future__ import annotations

from dataclasses import field
from tsanomaly.core.compat import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True, slots=True)
class PointForecast:
    expected: float
    scale: float  # local residual scale (sigma-like, > 0)
    components: dict[str, float] = field(default_factory=dict)


@runtime_checkable
class BaselineModel(Protocol):
    """Point forecast + scale for any timestamp; O(1) streaming updates."""

    def fit(
        self,
        ts_ns: np.ndarray,
        values: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> None: ...

    def predict_at(self, ts_ns: int) -> PointForecast: ...

    def update(self, ts_ns: int, value: float) -> None: ...

    def state_dict(self) -> dict[str, Any]: ...

    @classmethod
    def from_state(cls, d: dict[str, Any]) -> "BaselineModel": ...
