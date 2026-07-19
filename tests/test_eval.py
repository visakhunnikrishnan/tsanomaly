"""Evaluation harness, model selection, and HTML report tests."""

import numpy as np

import tsanomaly as oa
from tsanomaly.eval.backtest import rolling_origin_splits
from tsanomaly.eval.metrics import range_prf
from tsanomaly.eval.synth import PlantedAnomaly, SynthSpec, generate
from conftest import to_frame


def test_synth_deterministic_and_taxonomy():
    spec = SynthSpec(
        days=7,
        anomalies=(
            PlantedAnomaly("spike", 500, 8),
            PlantedAnomaly("dip", 700, 8),
            PlantedAnomaly("level_shift", 1500, 1),
            PlantedAnomaly("silence", 1200, 20),
        ),
    )
    a, b = generate(spec, "s1"), generate(spec, "s1")
    assert np.array_equal(a.values, b.values, equal_nan=True)
    assert [lbl[2] for lbl in a.labels] == ["spike", "dip", "level_shift", "silence"]
    assert np.isnan(a.values[1205])
    assert a.values[1600] > a.values[1400]  # level shift persists


def test_range_prf():
    truth = [(100, 200), (500, 600)]
    pred = [(150, 160), (900, 950)]  # catches first, misses second, one FP
    m = range_prf(pred, truth)
    assert m.recall == 0.5 and m.precision == 0.5
    perfect = range_prf(truth, truth)
    assert perfect.f1 == 1.0
    assert range_prf([], []).precision == 1.0


def test_rolling_origin_no_leakage():
    splits = list(rolling_origin_splits(3000, n_splits=3, horizon=200, min_train=1000))
    assert splits
    for train, test in splits:
        assert train.stop == test.start  # scores strictly after the origin
        assert test.stop - test.start == 200


def test_selection_trace_under_balanced_budget():
    spec = SynthSpec(days=14)
    s = generate(spec, "sel")
    det = oa.Detector.auto(budget="balanced")
    det.fit(to_frame("m", s.ts, s.values))
    trace = det.model_card("m")["training"]["model_selection"]
    assert trace["method"] == "rolling-origin MAE"
    assert set(trace["scores"]) >= {"robust_baseline", "guard"}
    # a seasonal metric must not select the flat guard model
    assert trace["selected"] != "guard"


def test_end_to_end_range_f1_on_synth():
    spec = SynthSpec(
        days=16,
        anomalies=(PlantedAnomaly("spike", 4200, 9), PlantedAnomaly("dip", 4400, 10)),
    )
    s = generate(spec, "e2e-f1")
    split = 4000
    det = oa.Detector.auto()
    det.fit(to_frame("m", s.ts[:split], s.values[:split]))
    res = det.detect(to_frame("m", s.ts[split:], s.values[split:]))
    pred = [
        (a.episode.start_ts, a.episode.end_ts or a.episode.start_ts)
        for a in res.alerts(70)
    ]
    truth = [(lbl[0], lbl[1]) for lbl in s.labels]
    assert range_prf(pred, truth).f1 == 1.0