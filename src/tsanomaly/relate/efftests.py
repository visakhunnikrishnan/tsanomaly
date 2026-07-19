"""Effective number of independent signals.

Galwey's estimator on the members' correlation/weight matrix:
``M_eff = (sum sqrt(lambda_i))^2 / sum lambda_i``. Perfectly correlated
members -> 1 (no double
counting); independent members -> k.
"""

from __future__ import annotations

import numpy as np


def effective_tests(corr: np.ndarray) -> float:
    """corr: symmetric matrix with unit diagonal, entries in [0, 1]."""
    k = corr.shape[0]
    if k <= 1:
        return float(k)
    eigvals = np.clip(np.linalg.eigvalsh(corr), 0.0, None)
    total = eigvals.sum()
    if total <= 0:
        return float(k)
    m_eff = float((np.sqrt(eigvals).sum()) ** 2 / total)
    return float(np.clip(m_eff, 1.0, k))
