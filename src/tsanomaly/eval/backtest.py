"""Rolling-origin backtesting.

Used offline for research and online by model selection. Purged: each
split trains strictly before and scores strictly after the origin.
"""

from __future__ import annotations

from typing import Any, Iterator

import numpy as np


def rolling_origin_splits(
    n: int, n_splits: int = 3, horizon: int = 288, min_train: int = 576
) -> Iterator[tuple[slice, slice]]:
    usable = n - min_train - horizon
    if usable <= 0 or n_splits < 1:
        return
    step = max(1, usable // n_splits)
    for k in range(n_splits):
        origin = min_train + k * step
        if origin + horizon > n:
            break
        yield slice(0, origin), slice(origin, origin + horizon)


def forecast_mae(
    model_factory: Any,
    ts: np.ndarray,
    values: np.ndarray,
    n_splits: int = 3,
    horizon: int = 288,
) -> float:
    """Mean absolute one-step-ahead error across rolling-origin splits.

    ``model_factory()`` must return a fresh BaselineModel each call.
    """
    errs: list[float] = []
    for train, test in rolling_origin_splits(len(values), n_splits, horizon):
        model = model_factory()
        model.fit(ts[train], values[train])
        for t, x in zip(ts[test], values[test]):
            if not np.isfinite(x):
                continue
            errs.append(abs(model.predict_at(int(t)).expected - x))
            model.update(int(t), float(x))
    return float(np.mean(errs)) if errs else float("inf")
