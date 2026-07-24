"""Versioned per-metric state envelope and store protocol."""

from __future__ import annotations

import json
from dataclasses import field
from tsanomaly.core.compat import dataclass
from typing import Any, Callable, Iterator, Protocol

from tsanomaly.core.errors import StateError
from tsanomaly.core.types import MetricId

SCHEMA_VERSION = 1

# Registered migration chain: version -> migration function to version+1.
_MIGRATIONS: dict[int, Callable[[dict[str, Any]], dict[str, Any]]] = {}


def register_migration(from_version: int) -> Callable:
    def deco(fn: Callable[[dict[str, Any]], dict[str, Any]]):
        _MIGRATIONS[from_version] = fn
        return fn

    return deco


@dataclass(slots=True)
class MetricState:
    schema_version: int = SCHEMA_VERSION
    payload: dict[str, Any] = field(default_factory=dict)
    updated_ts: int = 0

    def serialized_size(self) -> int:
        return len(json.dumps(self.payload, separators=(",", ":"), default=str))

    def migrated(self) -> "MetricState":
        state = self
        while state.schema_version < SCHEMA_VERSION:
            fn = _MIGRATIONS.get(state.schema_version)
            if fn is None:
                raise StateError(
                    f"no migration path from state schema v{state.schema_version} "
                    f"to v{SCHEMA_VERSION}"
                )
            state = MetricState(
                schema_version=state.schema_version + 1,
                payload=fn(state.payload),
                updated_ts=state.updated_ts,
            )
        if state.schema_version > SCHEMA_VERSION:
            raise StateError(
                f"state schema v{state.schema_version} is newer than library "
                f"schema v{SCHEMA_VERSION}; upgrade tsanomaly"
            )
        return state


class StateStore(Protocol):
    def get(self, metric: MetricId) -> MetricState | None: ...

    def put(self, metric: MetricId, state: MetricState) -> None: ...

    def snapshot(self, tag: str) -> None: ...

    def restore(self, tag: str) -> None: ...

    def iter_metrics(self) -> Iterator[MetricId]: ...

    def close(self) -> None: ...
