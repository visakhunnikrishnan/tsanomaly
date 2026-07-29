"""Score assembly.

p_mag (GPD tail) x p_dur (duration survival) x p_shape (CUSUM persistence)
-> harmonic-mean combination -> noise penalty -> 0-100.

The harmonic mean p-value is valid under arbitrary dependence up to a small
constant (Wilson 2019); the raw harmonic mean is used here. The noise penalty
is subtractive in log-rarity (up to ``lam * 1.5`` decades, lam = rate/halfsat
capped at 2): routine blips on a noisy metric die, extraordinary evidence
survives.
"""

from __future__ import annotations

import numpy as np

from tsanomaly.core.config import ScoreConfig
from tsanomaly.core.types import ScoreBreakdown

_P_FLOOR = 1e-12
_PENALTY_DECADES = 1.5  # per unit of lam; max penalty = 3 decades


def harmonic_mean_p(ps: list[float]) -> float:
    arr = np.clip(np.array([p for p in ps if np.isfinite(p)]), _P_FLOOR, 1.0)
    if len(arr) == 0:
        return 1.0
    return float(len(arr) / np.sum(1.0 / arr))


def score_episode(
    p_mag: float,
    p_dur: float,
    p_shape: float,
    noise_rate_per_week: float,
    cfg: ScoreConfig,
    warmup_damp: float = 1.0,
) -> ScoreBreakdown:
    p_combined = harmonic_mean_p([p_mag, p_dur, p_shape])
    lam = min(2.0, max(0.0, noise_rate_per_week) / cfg.noise_halfsat)
    penalty = _PENALTY_DECADES * lam
    decades = -np.log10(np.clip(p_combined, _P_FLOOR, 1.0))
    raw = max(0.0, decades - penalty) / cfg.log10_full_scale
    score = float(np.clip(raw, 0.0, 1.0) * 100.0 * warmup_damp)
    return ScoreBreakdown(
        p_mag=float(p_mag),
        p_dur=float(p_dur),
        p_shape=float(p_shape),
        p_combined=p_combined,
        noise_penalty=round(penalty, 3),
        score=round(score, 2),
    )
