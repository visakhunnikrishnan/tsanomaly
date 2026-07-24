"""A Python library for autonomous, explainable, real-time anomaly detection on time-series metrics.

Usage guide: docs/usage.md. Architecture: docs/architecture.md.
"""

from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _pkg_version

from tsanomaly.core.config import DetectorConfig
from tsanomaly.core.result import DetectionResult
from tsanomaly.core.types import (
    Anomaly,
    Envelope,
    Episode,
    EpisodeKind,
    Incident,
    MetricId,
    MetricType,
    Profile,
    Provenance,
    Sample,
    ScoreBreakdown,
    SeasonalComponent,
)
from tsanomaly.detector import Detector
from tsanomaly.explain import Explanation
from tsanomaly.sinks import AlertEvent, AlertSink, CallbackSink, LogSink
from tsanomaly.storage import MemoryStateStore, MetricState, SQLiteStateStore, StateStore

try:
    __version__ = _pkg_version("tsanomaly")
except _PackageNotFoundError:
    __version__ = "0.0.0+unknown"

__all__ = [
    "Detector",
    "DetectorConfig",
    "DetectionResult",
    "MetricId",
    "MetricType",
    "Profile",
    "SeasonalComponent",
    "Envelope",
    "Episode",
    "EpisodeKind",
    "ScoreBreakdown",
    "Anomaly",
    "Incident",
    "Sample",
    "Provenance",
    "Explanation",
    "AlertSink",
    "AlertEvent",
    "LogSink",
    "CallbackSink",
    "StateStore",
    "MetricState",
    "MemoryStateStore",
    "SQLiteStateStore",
    "__version__",
]
