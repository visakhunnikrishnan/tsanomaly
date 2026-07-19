"""Label store + policy priority.

Feedback NEVER mutates the statistical layer: labels adjust a separate
*priority*, always co-reported with the untouched statistical score, with
guardrails (never fully silence, floor at 0.3x).
"""

from __future__ import annotations

from dataclasses import field
from tsanomaly.core.compat import dataclass

from tsanomaly.core.types import Anomaly


@dataclass(frozen=True, slots=True)
class Label:
    metric_key: str
    start_ts: int
    useful: bool
    note: str = ""


@dataclass(slots=True)
class LabelStore:
    labels: list[Label] = field(default_factory=list)

    def label(self, metric_key: str, start_ts: int, useful: bool, note: str = "") -> None:
        self.labels.append(Label(metric_key, int(start_ts), bool(useful), note))

    def counts(self, metric_key: str) -> tuple[int, int]:
        """(not_useful, useful) label counts for a metric."""
        fp = sum(1 for label in self.labels if label.metric_key == metric_key and not label.useful)
        tp = sum(1 for label in self.labels if label.metric_key == metric_key and label.useful)
        return fp, tp

    def priority(self, anomaly: Anomaly) -> tuple[float, str]:
        """(priority, reason). Statistical score is never modified; this is the
        policy layer's ranking with a documented closed form and a floor."""
        fp, tp = self.counts(anomaly.metric.key())
        if fp == 0 and tp == 0:
            return anomaly.score, "no feedback for this metric"
        factor = max(0.3, 0.5 ** (max(0, fp - tp) / 3.0))
        reason = (
            f"{fp} of {fp + tp} labeled episodes on this metric were marked not useful"
            if fp > tp else f"feedback net-positive ({tp} useful vs {fp} not)"
        )
        return round(anomaly.score * factor, 2), reason
