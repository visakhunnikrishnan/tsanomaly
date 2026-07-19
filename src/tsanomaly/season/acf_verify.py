"""ACF-at-multiples verification with a block-permutation null.

Rather than scanning the full ACF across every lag, candidates arrive
externally (from the periodogram) and the ACF is evaluated only at a handful
of integer multiples of each candidate.
The significance threshold is distribution-free: shuffle same-length blocks
(destroying period alignment while preserving local autocorrelation) and take
a high quantile of the null ACF.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def acf_at(values: np.ndarray, lag: int) -> float:
    if lag <= 0 or lag >= len(values) - 2:
        return 0.0
    a, b = values[:-lag], values[lag:]
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8:
        return 0.0
    a, b = a[ok], b[ok]
    sa, sb = a.std(), b.std()
    if sa == 0 or sb == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def null_threshold(
    values: np.ndarray,
    lag: int,
    rng: np.random.Generator,
    n_shuffles: int = 100,
    q: float = 0.99,
) -> float:
    """Quantile of |ACF(lag)| under block-permuted (period-destroyed) nulls."""
    v = values[np.isfinite(values)]
    n = len(v)
    block = max(4, lag // 2)
    n_blocks = n // block
    if n_blocks < 4:
        return 0.5  # too little data to build a null; be conservative
    trimmed = v[: n_blocks * block].reshape(n_blocks, block)
    stats = np.empty(n_shuffles)
    for i in range(n_shuffles):
        perm = rng.permutation(n_blocks)
        shuffled = trimmed[perm].ravel()
        stats[i] = abs(acf_at(shuffled, lag))
    return float(np.quantile(stats, q))


def verify_period(
    values: np.ndarray,
    season_len: int,
    rng: np.random.Generator,
    n_shuffles: int = 100,
    q: float = 0.99,
) -> dict[str, Any]:
    """Verdict + trace for one candidate (multiples decay + significance)."""
    n = len(values)
    r1 = acf_at(values, season_len)
    r2 = acf_at(values, 2 * season_len) if n >= 3 * season_len else None
    thr = null_threshold(values, season_len, rng, n_shuffles, q)
    ok = r1 > max(thr, 0.1)
    if r2 is not None:
        # A true period also correlates at its multiples (with decay allowed).
        ok = ok and (r2 > 0.5 * thr) and (r2 > 0.25 * r1)
    return {
        "season_len": season_len,
        "acf_1p": round(r1, 4),
        "acf_2p": round(r2, 4) if r2 is not None else None,
        "null_threshold": round(thr, 4),
        "accepted": bool(ok),
    }
