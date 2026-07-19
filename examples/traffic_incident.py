"""Incidents on real data: one highway sensor, two correlated metrics
(NAB / Kaggle: realTraffic, station t4013).

Occupancy and speed from the same Twin Cities Metro highway sensor. When a jam
hits, occupancy spikes and speed collapses together - the incident grouper
links the overlapping episodes into one finding and orders the members by who
moved first.

Run:  python examples/traffic_incident.py
                          ->  examples/images/traffic_incident.png
"""

import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from data import load
from plotting import add_legend, finish, plot_detection

import tsanomaly as tsa

OCC = "traffic.occupancy{station=t4013}"
SPEED = "traffic.speed{station=t4013}"

occ, speed = load("traffic_occupancy", OCC), load("traffic_speed", SPEED)

# fit on the first ~70% of the overlapping range, detect the rest
cut = occ["ts"].quantile(0.7)
fit_df = pd.concat([occ[occ["ts"] < cut], speed[speed["ts"] < cut]])
detect_df = pd.concat([occ[occ["ts"] >= cut], speed[speed["ts"] >= cut]])

det = tsa.Detector.auto()
det.fit(fit_df)
result = det.detect(detect_df, collect_envelopes=True)

print(result.summary())
for inc in result.incidents:
    print(f"\nincident {inc.id} - score {inc.score:.0f}")
    print(inc.narration["text"])

fig, axes = plt.subplots(2, 1, figsize=(12, 7.6), sharex=True)
for ax, metric in [(axes[0], OCC), (axes[1], SPEED)]:
    members = [a for a in result.anomalies if a.metric.key() == metric and a.incident_id]
    plot_detection(ax, result.envelopes[metric],
                   anomalies=[a for a in result.alerts(50) if a.metric.key() == metric],
                   title=metric + ("   ·   in incident " + members[0].incident_id
                                   if members else ""))
add_legend(axes[0])
finish(fig, os.path.join(os.path.dirname(__file__), "images", "traffic_incident.png"),
       caption="same sensor station, two metrics, shared time axis - concurrent episodes "
               "group into one incident. data: NAB (occupancy/speed t4013) - "
               "kaggle.com/datasets/boltzmannbrain/nab")
