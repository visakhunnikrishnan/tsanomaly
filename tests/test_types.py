import json

from tsanomaly.core.types import MetricId, Profile, MetricType


def test_metric_id_dimension_order_insensitive():
    a = MetricId("payments", (("country", "DE"), ("issuer", "visa")))
    b = MetricId("payments", (("issuer", "visa"), ("country", "DE")))
    assert a == b
    assert a.key() == b.key() == "payments{country=DE,issuer=visa}"
    assert hash(a) == hash(b)


def test_metric_id_roundtrip():
    a = MetricId("m", (("k", "v"),))
    assert MetricId.from_dict(json.loads(json.dumps(a.to_dict()))) == a


def test_metric_id_no_dims_key():
    assert MetricId("cpu.total").key() == "cpu.total"


def test_profile_roundtrip():
    p = Profile(
        metric_type=MetricType.COUNT,
        confidence=0.9,
        interval_ns=300 * 10**9,
        transform="log1p",
        value_range=(0.0, 10.0),
        noise_rate=1.5,
        decision_trace={"rule": "test"},
    )
    assert Profile.from_dict(json.loads(json.dumps(p.to_dict()))) == p
