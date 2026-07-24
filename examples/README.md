# Examples

Runnable, illustrated examples on **real data**: the [Numenta Anomaly Benchmark
(NAB)](https://github.com/numenta/NAB) corpus - real series with known-cause,
documented anomalies (also mirrored on Kaggle as
[`boltzmannbrain/nab`](https://www.kaggle.com/datasets/boltzmannbrain/nab)).
Each script downloads the series it needs from the NAB GitHub repository on
first run (each under 1 MB, cached in `examples/data/`, never committed),
prints its findings, and writes a chart to `images/`.

```bash
pip install "tsanomaly[plot]"
python examples/quickstart.py
```

| Script | Real dataset | Shows | Image |
|---|---|---|---|
| [`quickstart.py`](quickstart.py) | NYC taxi ridership (30-min) | fit → detect → explain; Thanksgiving, MLK, the 2015 blizzard | [quickstart.png](images/quickstart.png) |
| [`cnc_vibration.py`](cnc_vibration.py) | Bosch CNC mill vibration (2 kHz) | the cycles Bosch labeled "bad" alert, the good ones don't (needs h5py) | [cnc_vibration.png](images/cnc_vibration.png) |
| [`streaming_alerts.py`](streaming_alerts.py) | AWS EC2 CPU (5-min) | per-sample streaming + `opened/escalated/closed` lifecycle | [streaming_alerts.png](images/streaming_alerts.png) |
| [`traffic_incident.py`](traffic_incident.py) | highway occupancy + speed | correlated episodes grouped into one incident, lead/lag | [traffic_incident.png](images/traffic_incident.png) |
| [`root_cause.py`](root_cause.py) | road network - 7 metrics, 4 sensors | one jam cascading through the network; incident members in root-cause order | [root_cause.png](images/root_cause.png) |
| [`gallery.py`](gallery.py) | traffic, ELB requests, RDS CPU, API latency | four characters, zero per-series configuration | [gallery.png](images/gallery.png) |
| [`adaptive_envelopes.py`](adaptive_envelopes.py) | NYC taxi vs. database CPU | the envelope adapts to each metric (±20% vs ±8% of level) | [adaptive_envelopes.png](images/adaptive_envelopes.png) |

[`plotting.py`](plotting.py) is the shared matplotlib helper behind every image -
palette, envelope band, orange anomaly stretches. Copy it into your project as the
starting point for your own dashboards. [`data.py`](data.py) fetches and caches the
NAB series.

Data credits: the NAB corpus (Lavin & Ahmad, 2015) and the Bosch CNC Machining
dataset (Tnani, Feil & Diepold, Procedia CIRP 107, 2022 -
[boschresearch/CNC_Machining](https://github.com/boschresearch/CNC_Machining)),
each distributed under its own license - which is why the files are downloaded at
first run rather than shipped in this repository. The `[plot]` extra installs
matplotlib; the CNC example additionally needs `pip install h5py`.
