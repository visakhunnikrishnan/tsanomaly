"""Parsing of ``name{k=v,...}`` metric keys."""

from __future__ import annotations

from tsanomaly.core.errors import IngestionError
from tsanomaly.core.types import MetricId


def parse_metric_key(key: str) -> MetricId:
    key = key.strip()
    if "{" not in key:
        return MetricId(key)
    if not key.endswith("}"):
        raise IngestionError(f"malformed metric key {key!r}")
    name, _, dims_raw = key[:-1].partition("{")
    dims: list[tuple[str, str]] = []
    if dims_raw:
        for pair in dims_raw.split(","):
            k, sep, v = pair.partition("=")
            if not sep or not k.strip():
                raise IngestionError(f"malformed dimension {pair!r} in metric key {key!r}")
            dims.append((k.strip(), v.strip()))
    return MetricId(name.strip(), tuple(dims))
