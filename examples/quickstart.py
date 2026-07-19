"""Quickstart on real data: NYC taxi ridership (NAB / Kaggle).

Half-hourly city-wide taxi passenger counts, July 2014 - January 2015. The
detector learns the daily + weekly rhythm from the first four months, then
scores the holiday season - where the real, documented disruptions live: the
NYC Marathon, Thanksgiving, Christmas, New Year's, and the January 2015 North
American blizzard.

Run:  python examples/quickstart.py   ->  examples/images/quickstart.png
"""

import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from data import load, split_by_time
from plotting import add_legend, finish, plot_detection

import tsanomaly as tsa

METRIC = "nyc.taxi.passengers"

df = load("nyc_taxi", metric=METRIC)
fit_df, detect_df = split_by_time(df, "2014-11-01")

det = tsa.Detector.auto()
det.fit(fit_df)
result = det.detect(detect_df, collect_envelopes=True)

card = det.model_card(METRIC)
seasons = ", ".join(f"{s['calendar_unit']} (strength {s['strength']:.2f})"
                    for s in card["seasonality"])
print(f"learned seasonality: {seasons}")
print(result.summary())
print()
for anomaly in result.alerts(min_score=70)[:10]:
    print(anomaly.explain().headline)

# zoom: the two most eventful weeks
window_start = pd.Timestamp("2015-01-17", tz="UTC").value
env_window = [e for e in result.envelopes[METRIC] if e["ts"] >= window_start]
alerts_window = [a for a in result.alerts(70) if a.episode.start_ts >= window_start]

fig, ax = plt.subplots(figsize=(12, 4.4))
plot_detection(ax, env_window, anomalies=alerts_window, show_minor=False,
               title=f"{METRIC} - MLK weekend surge, then the Jan 26-27 2015 blizzard travel ban")
ax.set_ylim(bottom=0)
add_legend(ax)
os.makedirs(os.path.join(os.path.dirname(__file__), "images"), exist_ok=True)
finish(fig, os.path.join(os.path.dirname(__file__), "images", "quickstart.png"),
       caption="data: Numenta Anomaly Benchmark (nyc_taxi) - kaggle.com/datasets/boltzmannbrain/nab")
