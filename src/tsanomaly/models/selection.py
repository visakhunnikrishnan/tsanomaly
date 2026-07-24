"""Model selection by measured forecast skill.

Under ``budget != "cheap"``, registry candidates compete on rolling-origin
one-step MAE and the winner's margin is retained in the decision trace -- "why
did you pick this model for my metric?" has a numeric answer. The cheap tier
skips the tournament and takes the robust default.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from tsanomaly.eval.backtest import forecast_mae
from tsanomaly.models.guard import GuardModel
from tsanomaly.models.robust_baseline import RobustBaseline
from tsanomaly.models.seasonal_naive import SeasonalNaive


def select_model(
    ts: np.ndarray,
    values: np.ndarray,
    interval_ns: int,
    season_lens: list[int],
    season_indices: list[np.ndarray],
    budget: str,
) -> tuple[Any, dict[str, Any]]:
    """Return (fitted model, decision trace)."""

    def robust() -> RobustBaseline:
        return RobustBaseline(interval_ns, list(season_lens), [ix.copy() for ix in season_indices])

    if budget == "cheap" or len(values) < 1200:
        model = robust()
        model.fit(ts, values)
        return model, {"selected": "robust_baseline", "method": "default (cheap budget)"}

    candidates: dict[str, Any] = {"robust_baseline": robust, "guard": lambda: GuardModel(interval_ns)}
    if season_lens:
        candidates["seasonal_naive"] = lambda: SeasonalNaive(interval_ns, season_lens[0])

    horizon = min(max(season_lens[0] if season_lens else 288, 96), len(values) // 4)
    scores = {
        name: round(forecast_mae(factory, ts, values, n_splits=2, horizon=horizon), 4)
        for name, factory in candidates.items()
    }
    winner = min(scores, key=scores.__getitem__)  # ties break toward the first (robust default)
    model = candidates[winner]()
    model.fit(ts, values)
    return model, {"selected": winner, "method": "rolling-origin MAE", "scores": scores}
