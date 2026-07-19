"""Calendar snapping and phase computation.

Phases are UTC-anchored modular positions
(``(ts // interval) % season_len``). Local-timezone/DST-aware calendar
positions are a documented follow-up.
"""

from __future__ import annotations

import numpy as np

CAL_UNITS_NS: dict[str, int] = {
    "hour": 3_600 * 10**9,
    "day": 86_400 * 10**9,
    "week": 7 * 86_400 * 10**9,
}


def snap_to_calendar(period_ns: int, tol: float = 0.03) -> tuple[int, str | None]:
    """Snap a detected period to a calendar unit when within tolerance."""
    for unit, unit_ns in CAL_UNITS_NS.items():
        if abs(period_ns - unit_ns) / unit_ns <= tol:
            return unit_ns, unit
    return period_ns, None


def phases(ts_ns: np.ndarray | int, interval_ns: int, season_len: int) -> np.ndarray | int:
    """Stable phase index: same absolute timestamp -> same phase, across fits."""
    return (np.asarray(ts_ns) // interval_ns) % season_len if isinstance(ts_ns, np.ndarray) else (
        (ts_ns // interval_ns) % season_len
    )
