import numpy as np

from tsanomaly.core.determinism import rng_for
from tsanomaly.preprocess import transform as vtransform
from tsanomaly.preprocess.detrend import theil_sen
from tsanomaly.preprocess.gaps import (
    FLAG_INTERP,
    FLAG_OBSERVED,
    infer_interval_ns,
    regularize,
    split_segments,
)
from tsanomaly.preprocess.hampel import hampel_flags


def test_infer_interval_robust_to_jitter():
    rng = rng_for("test", "jitter")
    base = np.arange(1000, dtype=np.int64) * 300_000_000_000
    jitter = rng.integers(-5_000_000_000, 5_000_000_000, 1000)
    assert abs(infer_interval_ns(base + jitter) - 300_000_000_000) < 6_000_000_000


def test_split_segments_on_large_gap():
    interval = 10**9
    ts = np.array([0, 1, 2, 50, 51, 52], dtype=np.int64) * interval
    segs = split_segments(ts, interval, large_gap_intervals=10)
    assert len(segs) == 2
    assert segs[-1] == slice(3, 6)


def test_regularize_interpolates_small_holes():
    interval = 10**9
    ts = np.array([0, 1, 2, 4, 5], dtype=np.int64) * interval
    vals = np.array([0.0, 1.0, 2.0, 4.0, 5.0])
    grid_ts, grid_vals, flags = regularize(ts, vals, interval)
    assert len(grid_ts) == 6
    assert flags[3] == FLAG_INTERP
    assert flags[0] == FLAG_OBSERVED
    assert grid_vals[3] == 3.0  # linear interp


def test_hampel_flags_spike_not_clean_noise():
    rng = rng_for("test", "hampel")
    v = rng.normal(0, 1, 3000)
    v[1500] = 25.0
    flags = hampel_flags(v)
    assert flags[1500]
    # false-flag rate on clean Gaussian well under 0.5%
    assert flags.sum() <= 1 + 0.005 * len(v)


def test_hampel_constant_series_no_flags():
    v = np.full(500, 42.0)
    assert hampel_flags(v).sum() == 0


def test_theil_sen_contamination():
    rng = rng_for("test", "ts")
    ts = np.arange(2000, dtype=np.int64) * 10**9
    v = 5.0 + 0.001 * (ts / 1e9) + rng.normal(0, 0.01, 2000)
    v[:400] += 50.0  # 20% contamination
    slope, _ = theil_sen(ts, v)
    assert abs(slope - 0.001) < 0.0002


def test_transform_roundtrip():
    v = np.array([0.0, 1.0, 10.0, 1000.0])
    for name in ("identity", "log1p", "asinh"):
        out = vtransform.invert(name, vtransform.apply(name, v))
        assert np.allclose(out, v, rtol=1e-9)


def test_transform_choice_skewed_positive():
    rng = rng_for("test", "skew")
    v = rng.lognormal(0, 2, 5000)
    assert vtransform.choose(v) == "log1p"
