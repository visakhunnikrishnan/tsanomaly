"""A Python library for autonomous, explainable, real-time anomaly detection on time-series metrics.

Usage guide: docs/usage.md. Architecture: docs/architecture.md.
"""

from tsanomaly.core.config import DetectorConfig
from tsanomaly.core.result import DetectionResult
from tsanomaly.core.types import (
    Anomaly,
    Envelope,
    Episode,
    EpisodeKind,
    MetricId,
    MetricType,
    Profile,
    ScoreBreakdown,
    SeasonalComponent,
)
from tsanomaly.detector import Detector

__version__ = "0.1.0"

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
    "__version__",
]
