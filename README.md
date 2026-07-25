# tsanomaly

**A Python library for autonomous, explainable, real-time anomaly detection on time-series metrics.**

[![CI](https://github.com/visakhunnikrishnan/tsanomaly/actions/workflows/ci.yml/badge.svg)](https://github.com/visakhunnikrishnan/tsanomaly/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/tsanomaly)](https://pypi.org/project/tsanomaly/)
[![Python versions](https://img.shields.io/pypi/pyversions/tsanomaly)](https://pypi.org/project/tsanomaly/)
[![License](https://img.shields.io/pypi/l/tsanomaly)](LICENSE)

```
pip install tsanomaly
tsanomaly detect metrics.csv     # or straight from the terminal
```

## Why tsanomaly

- **Zero configuration** - seasonality, model choice, and the expected-range "envelope"
  are learned per metric.
- **Calibrated** - envelope coverage is enforced by adaptive conformal inference; tail
  rarity comes from extreme value theory, not Gaussian assumptions.
- **Comparable scores** - magnitude × duration × persistence, judged against the
  metric's own history: a 90 means the same rarity on any metric.
- **Regime-aware** - a permanent level shift becomes one "new normal" finding and a
  re-anchored baseline, not endless alerts.
- **Incidents** - concurrent anomalies group into one finding, ordered by who moved
  first: the root-cause hint.
- **Real-time** - O(1) streaming updates, out-of-order tolerance, alert lifecycle with
  pluggable sinks, stall detection, checkpoint/restore.
- **Explainable** - every anomaly carries its expected range, score breakdown,
  provenance, and a counterfactual.

## Quickstart

```python
import pandas as pd
import tsanomaly as tsa

# any long frame with metric / timestamp / value columns
history = pd.read_csv("payments.csv", parse_dates=["ts"])

det = tsa.Detector.auto()
det.fit(history)                      # learn normal, per metric
result = det.detect(new_data)         # scored, explained anomalies

print(result.summary())
for anomaly in result.alerts(min_score=70):
    print(anomaly.explain().to_text())
```

Output (NYC taxi ridership around the January 2015 blizzard):

```
learned seasonality: day (strength 0.67), week (strength 0.84)

`nyc.taxi.passengers` dropped to 7076 (expected 18060 to 25606)
    for 33.0 h starting 2014-11-27 05:30 UTC - score 100.   # Thanksgiving
`nyc.taxi.passengers` spiked to 23848 (expected 15488 to 19792)
    for 6.0 h starting 2015-01-18 09:30 UTC - score 100.    # MLK weekend
`nyc.taxi.passengers` dropped to 570 (expected 15629 to 22110)
    for 39.0 h starting 2015-01-26 11:30 UTC - score 100.   # blizzard travel ban
```

<img src="examples/images/quickstart.png" alt="quickstart: NYC taxi ridership with detected anomalies" width="820">

## Examples

- [quickstart.py](examples/quickstart.py)
- [cnc_vibration.py](examples/cnc_vibration.py)
- [streaming_alerts.py](examples/streaming_alerts.py)
- [traffic_incident.py](examples/traffic_incident.py)
- [root_cause.py](examples/root_cause.py)
- [gallery.py](examples/gallery.py)
- [adaptive_envelopes.py](examples/adaptive_envelopes.py)

<img src="examples/images/cnc_vibration.png" alt="CNC mill vibration with the two Bosch-labeled bad cycles flagged" width="820">

## Documentation

- **[Usage guide](docs/usage.md)** - data formats, batch & streaming APIs, configuration,
  persistence, incidents, events, feedback, evaluation utilities.
- **[Architecture](docs/architecture.md)** - the full pipeline.
- **[Examples](examples/)**

## How it works

<img src="docs/images/pipeline.png" alt="the tsanomaly pipeline" width="860">

For more details, refer to [docs/architecture.md](docs/architecture.md).

## Acknowledgements

The autonomous per-metric architecture is inspired by ideas in Anodot's published
patents, implemented here with different, modern mechanisms - see the
[acknowledgements in docs/architecture.md](docs/architecture.md#acknowledgements).

## License

Apache-2.0
