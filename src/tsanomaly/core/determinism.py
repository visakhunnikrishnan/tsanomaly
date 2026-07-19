"""Deterministic seed derivation.

Same inputs -> same seed across processes and platforms. All stochastic steps
(bootstrap nulls, backtest splits) derive their RNG from here; nothing seeds
from wall clock or global state.
"""

from __future__ import annotations

import hashlib

import numpy as np


def derive_seed(*parts: str | int) -> int:
    """Stable 64-bit seed from string/int parts."""
    h = hashlib.sha256("\x1f".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


def rng_for(*parts: str | int) -> np.random.Generator:
    return np.random.default_rng(derive_seed(*parts))
