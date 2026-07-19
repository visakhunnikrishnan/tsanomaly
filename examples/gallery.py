"""A gallery of real metrics with known-cause anomalies (NAB / Kaggle).

Four very different real-world series - highway speeds, a load balancer's
request volume, a database's CPU, and a production API's latency - each fit
on its early history and scored on the rest, with zero per-series
configuration.

Run:  python examples/gallery.py   ->  examples/images/gallery.png
"""

import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from data import load
from plotting import PALETTE, finish, plot_detection

import tsanomaly as tsa

SERIES = [
    ("traffic_speed", "highway.speed", "interstate sensor - congestion drops", 0.6, None),
    ("elb_requests", "elb.request_count", "load balancer - traffic surge", 0.6, None),
    ("rds_cpu", "rds.cpu.utilization", "database CPU utilization", 0.7, None),
    ("ec2_request_latency", "api.request_latency", "production API latency (system failure)", 0.7, None),
]
NON_NEGATIVE = {"elb.request_count"}  # counts: clip the display at zero

fig, axes = plt.subplots(len(SERIES), 1, figsize=(12, 13))

for ax, (name, metric, blurb, q, window) in zip(axes, SERIES):
    df = load(name, metric=metric)
    cut = df["ts"].quantile(q)

    det = tsa.Detector.auto()
    det.fit(df[df["ts"] < cut])
    result = det.detect(df[df["ts"] >= cut], collect_envelopes=True)

    env = result.envelopes[metric]
    alerts = result.alerts(70)
    if window:
        w0 = pd.Timestamp(window[0], tz="UTC").value
        w1 = pd.Timestamp(window[1], tz="UTC").value
        env = [e for e in env if w0 <= e["ts"] <= w1]
        alerts = [a for a in alerts if w0 <= a.episode.start_ts <= w1]

    top = result.anomalies[0].score if result.anomalies else 0
    print(f"{metric:36s} {result.summary()}")
    plot_detection(ax, env, anomalies=alerts,
                   title=f"{metric}   ·   {blurb}   ·   top score {top:.0f}")
    if metric in NON_NEGATIVE:
        ax.set_ylim(bottom=0)

fig.suptitle("tsanomaly on four real-world series, zero per-series configuration",
             x=0.01, ha="left", fontsize=13, fontweight="bold", color=PALETTE["ink"])
finish(fig, os.path.join(os.path.dirname(__file__), "images", "gallery.png"),
       caption="data: Numenta Anomaly Benchmark - kaggle.com/datasets/boltzmannbrain/nab")
