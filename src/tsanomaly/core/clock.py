"""Injectable clock.

Statistical code never reads the wall clock; time comes from data. The clock
exists only for operational concerns (stall detection, schedules) and for
deterministic tests.
"""

from __future__ import annotations

import time
from typing import Protocol


class Clock(Protocol):
    def now_ns(self) -> int: ...


class SystemClock:
    def now_ns(self) -> int:
        return time.time_ns()


class ManualClock:
    """Test clock advanced explicitly."""

    def __init__(self, start_ns: int = 0) -> None:
        self._now = start_ns

    def now_ns(self) -> int:
        return self._now

    def advance(self, delta_ns: int) -> None:
        self._now += delta_ns

    def set(self, ts_ns: int) -> None:
        self._now = ts_ns
