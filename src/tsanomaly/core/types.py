"""Core value types.

Frozen dataclasses with slots for value types; ``Episode`` is mutable while
open. All types JSON-round-trip via ``to_dict``/``from_dict``.
"""

from __future__ import annotations

from dataclasses import asdict, field
from tsanomaly.core.compat import dataclass
from enum import Enum
from typing import Any, Literal


class MetricType(str, Enum):
    CONTINUOUS = "continuous"
    COUNT = "count"
    SPARSE = "sparse"
    ENUM = "enum"
    BINARY = "binary"
    CONSTANT = "constant"
    STEP = "step"


class EpisodeKind(str, Enum):
    ANOMALY = "anomaly"
    REGIME_CHANGE = "regime_change"
    DATA_QUALITY = "data_quality"


@dataclass(frozen=True, slots=True)
class MetricId:
    """Metric identity: name plus sorted dimension key/value pairs."""

    name: str
    dimensions: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        # Canonicalize: dimension order never matters.
        object.__setattr__(self, "dimensions", tuple(sorted(self.dimensions)))

    def key(self) -> str:
        if not self.dimensions:
            return self.name
        dims = ",".join(f"{k}={v}" for k, v in self.dimensions)
        return f"{self.name}{{{dims}}}"

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "dimensions": [list(d) for d in self.dimensions]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MetricId":
        return cls(d["name"], tuple((k, v) for k, v in d.get("dimensions", [])))


@dataclass(frozen=True, slots=True)
class Sample:
    ts: int  # epoch nanoseconds, UTC
    value: float


@dataclass(frozen=True, slots=True)
class Profile:
    """Learned facts about a metric."""

    metric_type: MetricType
    confidence: float
    interval_ns: int
    transform: str  # "identity" | "log1p" | "asinh"
    value_range: tuple[float, float]
    noise_rate: float  # normal-operation episodes per week
    decision_trace: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["metric_type"] = self.metric_type.value
        d["value_range"] = list(self.value_range)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Profile":
        return cls(
            metric_type=MetricType(d["metric_type"]),
            confidence=d["confidence"],
            interval_ns=d["interval_ns"],
            transform=d["transform"],
            value_range=tuple(d["value_range"]),  # type: ignore[arg-type]
            noise_rate=d["noise_rate"],
            decision_trace=d.get("decision_trace", {}),
        )


@dataclass(frozen=True, slots=True)
class SeasonalComponent:
    """One detected periodic component."""

    period_ns: int
    season_len: int  # samples per period at the metric's native interval
    calendar_unit: str | None  # "hour" | "day" | "week" | None
    strength: float  # Hyndman F_s in [0, 1]
    confidence: float
    trace: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SeasonalComponent":
        return cls(**d)


@dataclass(frozen=True, slots=True)
class Envelope:
    """The envelope at one point in time, in the metric's original scale."""

    ts: int
    expected: float
    lo: float
    hi: float
    event_adjustment: float = 0.0
    components: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Episode:
    """A maximal run of out-of-envelope samples; mutable while open."""

    metric: MetricId
    start_ts: int
    end_ts: int | None = None
    direction: Literal["up", "down", "both"] = "up"
    kind: EpisodeKind = EpisodeKind.ANOMALY
    peak_z: float = 0.0
    integral_z: float = 0.0
    points: list[tuple[int, float, Envelope]] = field(default_factory=list)

    @property
    def is_open(self) -> bool:
        return self.end_ts is None

    def duration_ns(self, now_ts: int | None = None) -> int:
        end = self.end_ts if self.end_ts is not None else (now_ts or self.start_ts)
        return max(0, end - self.start_ts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric.to_dict(),
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
            "direction": self.direction,
            "kind": self.kind.value,
            "peak_z": self.peak_z,
            "integral_z": self.integral_z,
            "points": [(ts, v, env.to_dict()) for ts, v, env in self.points],
        }


@dataclass(frozen=True, slots=True)
class ScoreBreakdown:
    """Decomposable significance score."""

    p_mag: float
    p_dur: float
    p_shape: float
    p_combined: float
    noise_penalty: float  # decades of rarity subtracted for a chronically noisy metric
    score: float  # 0-100

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class Provenance:
    """Machine-readable record behind every explanation."""

    metric_key: str
    model: dict[str, Any] = field(default_factory=dict)
    seasonality: list[dict[str, Any]] = field(default_factory=list)
    training: dict[str, Any] = field(default_factory=dict)
    coverage: dict[str, Any] = field(default_factory=dict)
    profile: dict[str, Any] = field(default_factory=dict)
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class Anomaly:
    """A scored, explained episode. The unit users receive."""

    episode: Episode
    breakdown: ScoreBreakdown
    provenance: Provenance
    incident_id: str | None = None

    @property
    def score(self) -> float:
        return self.breakdown.score

    @property
    def metric(self) -> MetricId:
        return self.episode.metric

    def explain(self):  # noqa: ANN201 - avoids circular import at module load
        from tsanomaly.explain.card import build_explanation

        return build_explanation(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode": self.episode.to_dict(),
            "breakdown": self.breakdown.to_dict(),
            "provenance": self.provenance.to_dict(),
            "incident_id": self.incident_id,
        }


@dataclass(frozen=True, slots=True)
class Incident:
    """A group of related concurrent Anomalies.

    ``narration`` carries the structured root-cause context: the leader (first
    metric to move), per-member lags, shared dimensions, effective number of
    independent signals, and the evidence type that linked them.
    """

    id: str
    members: tuple[Anomaly, ...]
    aggregate: ScoreBreakdown
    narration: dict[str, Any] = field(default_factory=dict)
    started_ts: int = 0
    ended_ts: int | None = None

    @property
    def score(self) -> float:
        return self.aggregate.score
