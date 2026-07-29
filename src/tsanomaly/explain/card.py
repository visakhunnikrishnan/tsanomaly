"""Explanation building.

Deterministic template headlines: every number comes from the Anomaly's
provenance and score breakdown, so an explanation can always be traced back
to the evidence it describes.
"""

from __future__ import annotations

from dataclasses import field
from tsanomaly.core.compat import dataclass
from datetime import datetime, timezone
from typing import Any

from tsanomaly.core.types import Anomaly, EpisodeKind


@dataclass(frozen=True, slots=True)
class Explanation:
    headline: str
    expectation: dict[str, Any] = field(default_factory=dict)
    evidence: dict[str, Any] = field(default_factory=dict)
    model: dict[str, Any] = field(default_factory=dict)
    seasonality: list[dict[str, Any]] = field(default_factory=list)
    counterfactual: str = ""
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "headline": self.headline,
            "expectation": self.expectation,
            "evidence": self.evidence,
            "model": self.model,
            "seasonality": self.seasonality,
            "counterfactual": self.counterfactual,
            "notes": self.notes,
        }

    def to_text(self) -> str:
        lines = [self.headline, ""]
        ev = self.evidence
        lines.append(
            "Score breakdown: magnitude p={p_mag:.2e}, duration p={p_dur:.2e}, "
            "persistence p={p_shape:.2e} -> combined p={p_combined:.2e} "
            "(noise penalty {noise_penalty:.1f} decades) -> score {score:.0f}".format(**ev)
        )
        if self.seasonality:
            season_txt = ", ".join(
                f"{s.get('calendar_unit') or str(s.get('period_ns', 0) / 3.6e12) + 'h'} "
                f"(strength {s.get('strength', 0):.2f})"
                for s in self.seasonality
            )
            lines.append(f"Learned seasonality: {season_txt}")
        if self.counterfactual:
            lines.append(self.counterfactual)
        for n in self.notes:
            lines.append(f"Note: {n}")
        return "\n".join(lines)


def _iso(ts_ns: int) -> str:
    return datetime.fromtimestamp(ts_ns / 1e9, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _humanize_ns(dur_ns: int) -> str:
    minutes = dur_ns / 60e9
    if minutes < 1:
        return f"{dur_ns / 1e9:.0f} s"
    if minutes < 120:
        return f"{minutes:.0f} min"
    hours = minutes / 60
    if hours < 48:
        return f"{hours:.1f} h"
    return f"{hours / 24:.1f} days"


def build_explanation(anomaly: Anomaly) -> Explanation:
    ep = anomaly.episode
    bd = anomaly.breakdown
    prov = anomaly.provenance

    # the extreme point drives the headline
    if ep.points:
        extreme_ts, extreme_val, extreme_env = max(
            ep.points, key=lambda p: abs(p[1] - p[2].expected)
        )
    else:  # degenerate, but never crash an explanation
        extreme_ts, extreme_val, extreme_env = ep.start_ts, float("nan"), None

    if ep.kind is EpisodeKind.REGIME_CHANGE:
        verb = "moved to a new normal at"  # carries its own preposition
    elif ep.kind is EpisodeKind.DATA_QUALITY:
        verb = "had a data-quality problem around"
    else:
        verb = ("dropped to" if ep.direction == "down"
                else "spiked to" if ep.direction == "up" else "deviated to")

    dur_txt = _humanize_ns(ep.duration_ns(ep.points[-1][0] if ep.points else ep.start_ts))
    ongoing = " (ongoing)" if ep.is_open else ""

    if extreme_env is not None:
        headline = (
            f"`{ep.metric.key()}` {verb} {extreme_val:g} "
            f"(expected {extreme_env.lo:g} to {extreme_env.hi:g}) "
            f"for {dur_txt}{ongoing} starting {_iso(ep.start_ts)} - score {bd.score:.0f}."
        )
        counterfactual = (
            f"No alert would have fired for values between "
            f"{extreme_env.lo:g} and {extreme_env.hi:g} at that time."
        )
        expectation = {
            "at": _iso(extreme_ts),
            "observed": extreme_val,
            "expected": extreme_env.expected,
            "lo": extreme_env.lo,
            "hi": extreme_env.hi,
            "components": extreme_env.components,
        }
    else:
        headline = f"`{ep.metric.key()}` anomalous starting {_iso(ep.start_ts)} - score {bd.score:.0f}."
        counterfactual = ""
        expectation = {}

    notes = list(prov.context.get("notes", []))
    return Explanation(
        headline=headline,
        expectation=expectation,
        evidence=bd.to_dict(),
        model=prov.model,
        seasonality=prov.seasonality,
        counterfactual=counterfactual,
        notes=notes,
    )
