"""Provenance assembly."""

from __future__ import annotations

from typing import Any

from tsanomaly.core.types import Profile, Provenance, SeasonalComponent


def build_provenance(
    metric_key: str,
    model_kind: str,
    model_summary: dict[str, Any],
    profile: Profile,
    components: list[SeasonalComponent],
    coverage_error: float | None,
    config_hash: str,
    training: dict[str, Any],
    notes: list[str],
) -> Provenance:
    return Provenance(
        metric_key=metric_key,
        model={
            "kind": model_kind,
            "config_hash": config_hash,
            **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in model_summary.items()},
        },
        seasonality=[
            {
                "period_ns": c.period_ns,
                "season_len": c.season_len,
                "calendar_unit": c.calendar_unit,
                "strength": round(c.strength, 4),
                "confidence": round(c.confidence, 4),
            }
            for c in components
        ],
        training=training,
        coverage={
            "coverage_error": round(coverage_error, 5) if coverage_error is not None else None
        },
        profile=profile.to_dict(),
        context={"notes": notes},
    )
