import numpy as np

from tsanomaly.core.determinism import rng_for
from tsanomaly.core.types import MetricType
from tsanomaly.profile.classifier import profile_series

INTERVAL = 300 * 10**9


def _ptype(values) -> MetricType:
    return profile_series(np.asarray(values, dtype=float), INTERVAL).metric_type


def test_constant():
    assert _ptype(np.full(100, 7.0)) == MetricType.CONSTANT


def test_binary():
    rng = rng_for("test", "bin")
    assert _ptype(rng.integers(0, 2, 200)) == MetricType.BINARY


def test_enum():
    rng = rng_for("test", "enum")
    assert _ptype(rng.choice([0, 1, 3, 5], 200)) == MetricType.ENUM


def test_sparse():
    rng = rng_for("test", "sparse")
    v = np.zeros(300)
    v[rng.choice(300, 60, replace=False)] = rng.exponential(5, 60).round()
    assert _ptype(v) == MetricType.SPARSE


def test_count():
    rng = rng_for("test", "count")
    assert _ptype(rng.poisson(100, 500)) == MetricType.COUNT


def test_continuous_and_trace():
    rng = rng_for("test", "cont")
    p = profile_series(rng.normal(50, 5, 500), INTERVAL)
    assert p.metric_type == MetricType.CONTINUOUS
    assert "rule" in p.decision_trace and "features" in p.decision_trace
