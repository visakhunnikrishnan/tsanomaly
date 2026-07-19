"""DetectionResult container."""

from __future__ import annotations

import json
from dataclasses import field
from tsanomaly.core.compat import dataclass
from typing import Any, Iterable

import pandas as pd

from tsanomaly.core.types import Anomaly, Incident


@dataclass(slots=True)
class DetectionResult:
    anomalies: list[Anomaly] = field(default_factory=list)
    incidents: list[Incident] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    config_hash: str = ""
    # Opt-in per-point envelope series: metric key ->
    # list of {ts, observed, expected, lo, hi, z, outside} dicts.
    envelopes: dict[str, list[dict[str, Any]]] | None = None

    def __post_init__(self) -> None:
        self.anomalies.sort(key=lambda a: (-a.score, a.episode.start_ts, a.metric.key()))

    def alerts(self, min_score: float = 70.0) -> list[Anomaly]:
        return [a for a in self.anomalies if a.score >= min_score]

    def summary(self) -> str:
        n = len(self.anomalies)
        n_alert = len(self.alerts())
        metrics = {a.metric.key() for a in self.anomalies}
        inc = f", {len(self.incidents)} incidents" if self.incidents else ""
        return (
            f"{n} anomalies ({n_alert} above alert threshold) "
            f"across {len(metrics)} metrics{inc}"
        )

    def to_frame(self) -> pd.DataFrame:
        rows = []
        for a in self.anomalies:
            e = a.episode
            rows.append(
                {
                    "metric": e.metric.key(),
                    "start_ts": pd.Timestamp(e.start_ts, unit="ns", tz="UTC"),
                    "end_ts": (
                        pd.Timestamp(e.end_ts, unit="ns", tz="UTC") if e.end_ts else pd.NaT
                    ),
                    "direction": e.direction,
                    "kind": e.kind.value,
                    "score": a.score,
                    "peak_z": e.peak_z,
                    "p_mag": a.breakdown.p_mag,
                    "p_dur": a.breakdown.p_dur,
                    "p_combined": a.breakdown.p_combined,
                }
            )
        return pd.DataFrame(rows)

    def to_json(self) -> str:
        """Deterministic JSON: identical data and config always serialize identically."""
        payload = {
            "config_hash": self.config_hash,
            "anomalies": [a.to_dict() for a in self.anomalies],
            "incidents": [
                {
                    "id": i.id,
                    "narration": i.narration,
                    "started_ts": i.started_ts,
                    "ended_ts": i.ended_ts,
                    "aggregate": i.aggregate.to_dict(),
                }
                for i in self.incidents
            ],
            "diagnostics": self.diagnostics,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_json_default)

    def extend(self, other: Iterable[Anomaly]) -> None:
        self.anomalies.extend(other)
        self.__post_init__()


def _json_default(o: Any) -> Any:
    if hasattr(o, "to_dict"):
        return o.to_dict()
    if hasattr(o, "item"):  # numpy scalars
        return o.item()
    return str(o)
