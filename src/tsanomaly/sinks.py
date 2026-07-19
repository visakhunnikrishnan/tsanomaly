"""Alert lifecycle events and sinks.

Lifecycle: ``opened`` -> ``escalated`` (priority crossed the alert threshold)
-> ``closed``; plus ``data_quality`` for stalls. One failing sink never blocks
another or the hot path.
"""

from __future__ import annotations

import logging
from tsanomaly.core.compat import dataclass
from typing import Callable, Literal, Protocol

from tsanomaly.core.types import Anomaly

EventKind = Literal["opened", "escalated", "closed", "data_quality"]
logger = logging.getLogger("tsanomaly.alerts")


@dataclass(frozen=True, slots=True)
class AlertEvent:
    kind: EventKind
    anomaly: Anomaly
    ts: int  # data timestamp of the transition


class AlertSink(Protocol):
    def emit(self, event: AlertEvent) -> None: ...


class CallbackSink:
    def __init__(self, fn: Callable[[AlertEvent], None]) -> None:
        self.fn = fn

    def emit(self, event: AlertEvent) -> None:
        self.fn(event)


class LogSink:
    def emit(self, event: AlertEvent) -> None:
        a = event.anomaly
        logger.info(
            "[%s] %s score=%.0f %s", event.kind, a.metric.key(), a.score, a.episode.kind.value
        )


def dispatch(sinks: list[AlertSink], event: AlertEvent) -> None:
    for sink in sinks:
        try:
            sink.emit(event)
        except Exception:  # sink isolation
            logger.exception("alert sink %r failed", sink)
