"""SQLite StateStore: single-file durability, WAL mode."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterator

from tsanomaly.core.types import MetricId
from tsanomaly.io.dimensions import parse_metric_key
from tsanomaly.storage.state import MetricState


class SQLiteStateStore:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._conn = sqlite3.connect(self.path)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS states ("
            "metric_key TEXT PRIMARY KEY, schema_version INTEGER, "
            "payload TEXT NOT NULL, updated_ts INTEGER)"
        )
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS snapshots ("
            "tag TEXT, metric_key TEXT, schema_version INTEGER, "
            "payload TEXT NOT NULL, updated_ts INTEGER, PRIMARY KEY (tag, metric_key))"
        )
        self._conn.commit()

    def get(self, metric: MetricId) -> MetricState | None:
        row = self._conn.execute(
            "SELECT schema_version, payload, updated_ts FROM states WHERE metric_key=?",
            (metric.key(),),
        ).fetchone()
        if row is None:
            return None
        return MetricState(schema_version=row[0], payload=json.loads(row[1]), updated_ts=row[2])

    def put(self, metric: MetricId, state: MetricState) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO states VALUES (?, ?, ?, ?)",
            (metric.key(), state.schema_version,
             json.dumps(state.payload, separators=(",", ":"), default=str), state.updated_ts),
        )
        self._conn.commit()

    def snapshot(self, tag: str) -> None:
        self._conn.execute("DELETE FROM snapshots WHERE tag=?", (tag,))
        self._conn.execute(
            "INSERT INTO snapshots SELECT ?, metric_key, schema_version, payload, updated_ts "
            "FROM states", (tag,),
        )
        self._conn.commit()

    def restore(self, tag: str) -> None:
        self._conn.execute("DELETE FROM states")
        self._conn.execute(
            "INSERT INTO states SELECT metric_key, schema_version, payload, updated_ts "
            "FROM snapshots WHERE tag=?", (tag,),
        )
        self._conn.commit()

    def iter_metrics(self) -> Iterator[MetricId]:
        rows = self._conn.execute("SELECT metric_key FROM states").fetchall()
        return iter([parse_metric_key(r[0]) for r in rows])

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "SQLiteStateStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
