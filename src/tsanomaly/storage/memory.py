"""In-memory StateStore with snapshot isolation."""

from __future__ import annotations

import copy
from typing import Iterator

from tsanomaly.core.types import MetricId
from tsanomaly.storage.state import MetricState


class MemoryStateStore:
    def __init__(self) -> None:
        self._states: dict[MetricId, MetricState] = {}
        self._snapshots: dict[str, dict[MetricId, MetricState]] = {}

    def get(self, metric: MetricId) -> MetricState | None:
        state = self._states.get(metric)
        return copy.deepcopy(state) if state is not None else None

    def put(self, metric: MetricId, state: MetricState) -> None:
        self._states[metric] = copy.deepcopy(state)

    def snapshot(self, tag: str) -> None:
        self._snapshots[tag] = copy.deepcopy(self._states)

    def restore(self, tag: str) -> None:
        self._states = copy.deepcopy(self._snapshots[tag])

    def iter_metrics(self) -> Iterator[MetricId]:
        return iter(list(self._states.keys()))

    def close(self) -> None:
        return None

    def __enter__(self) -> "MemoryStateStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
