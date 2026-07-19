"""Root cause across a road network: one jam, seven metrics, lag ordering
(NAB / Kaggle: realTraffic).

Seven real metrics from the Twin Cities highway network - occupancy and speed
at three sensor stations, plus travel time on two routes - are monitored
together. When the morning rush of September 17 turns into a jam, the
incident grouper links the episodes that overlap in time into ONE finding
and orders the members by who moved first: occupancy spikes at station
t4013, speeds collapse - at station 6005 within ten minutes, at t4013
itself an hour later - and finally route 451's travel time, which integrates
road beyond the point sensors, blows out and stays high for three hours. The lead/lag
order is the root-cause hint. Only alert-strength anomalies (score >= 70)
can become incident members, so the cascade is built from confident
findings, never sub-alert blips.

Run:  python examples/root_cause.py   ->  examples/images/root_cause.png
"""

import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from data import load
from plotting import PALETTE, add_legend, finish, plot_detection

import tsanomaly as tsa

SERIES = {
    "traffic.occupancy{station=6005}": "occupancy_6005",
    "traffic.occupancy{station=t4013}": "traffic_occupancy",
    "traffic.speed{station=6005}": "speed_6005",
    "traffic.speed{station=7578}": "speed_7578",
    "traffic.speed{station=t4013}": "traffic_speed",
    "traffic.travel_time{route=387}": "travel_time_387",
    "traffic.travel_time{route=451}": "travel_time_451",
}

df = pd.concat([load(name, metric=metric) for metric, name in SERIES.items()])
cut = pd.Timestamp("2015-09-14", tz="UTC")

det = tsa.Detector.auto()
det.fit(df[df["ts"] < cut])
result = det.detect(df[df["ts"] >= cut], collect_envelopes=True)

print(result.summary())

# feature the incident with the most members
incident = max(result.incidents, key=lambda i: len(i.member_keys)
               if hasattr(i, "member_keys") else
               sum(1 for a in result.anomalies if a.incident_id == i.id))
members = sorted((a for a in result.anomalies if a.incident_id == incident.id),
                 key=lambda a: a.episode.start_ts)
print(f"\nincident {incident.id} - score {incident.score:.0f}")
print(incident.narration["text"])
print()
lead_ts = members[0].episode.start_ts
for a in members:
    lag = (a.episode.start_ts - lead_ts) / 60e9
    when = pd.to_datetime(a.episode.start_ts).strftime("%H:%M")
    tag = "moved first" if lag == 0 else f"+{lag:.0f} min"
    print(f"  {when}  {a.metric.key():34s} score {a.score:5.1f}  {tag}")

# chart: the member metrics stacked in cascade order, leader on top
order: list[str] = []
first_move: dict[str, int] = {}
for a in members:
    key = a.metric.key()
    if key not in order:
        order.append(key)
        first_move[key] = a.episode.start_ts

# window: leader minus 2 h to last member plus 2 h
pad = int(2 * 3600e9)
w0 = lead_ts - pad
w1 = max(a.episode.end_ts or a.episode.start_ts for a in members) + pad

fig, axes = plt.subplots(len(order), 1, figsize=(12, 2.1 * len(order)), sharex=True)
for ax, metric in zip(axes, order):
    env = [e for e in result.envelopes[metric] if w0 <= e["ts"] <= w1]
    alerts = [a for a in result.alerts(25) if a.metric.key() == metric
              and w0 <= a.episode.start_ts <= w1]
    lag = (first_move[metric] - lead_ts) / 60e9
    tag = "moved first" if lag == 0 else f"followed +{lag:.0f} min"
    plot_detection(ax, env, anomalies=alerts, title=f"{metric}   ·   {tag}")
add_legend(axes[0])

fig.suptitle("one jam moving through a road network - incident members in cascade order",
             x=0.01, ha="left", fontsize=13, fontweight="bold", color=PALETTE["ink"])
finish(fig, os.path.join(os.path.dirname(__file__), "images", "root_cause.png"),
       caption="episodes overlapping in time group into one incident; members ordered by "
               "who moved first (a root-cause hint, not causal proof). data: NAB "
               "realTraffic - kaggle.com/datasets/boltzmannbrain/nab")
