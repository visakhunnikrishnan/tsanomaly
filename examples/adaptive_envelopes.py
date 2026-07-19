"""Per-metric context on real data: the envelope adapts to each series' character.

City-wide taxi demand swings hard hour to hour - rush hours, weekends,
weather. A production database's CPU idles along a narrow range. The same
detector, with the same configuration, learns a wide tolerant envelope for one
and a tight sensitive envelope for the other: "anomalous" is always relative to
the metric's own normal variation, never an absolute threshold.

Run:  python examples/adaptive_envelopes.py
                          ->  examples/images/adaptive_envelopes.png
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from data import load
from plotting import add_legend, finish, plot_detection

import tsanomaly as tsa

CASES = [
    ("nyc_taxi", "nyc.taxi.passengers", "swings by nature"),
    ("rds_cpu", "rds.cpu.utilization", "steady by nature"),
]

fig, axes = plt.subplots(2, 1, figsize=(12, 7.6))

for ax, (name, metric, blurb) in zip(axes, CASES):
    df = load(name, metric=metric)
    cut = df["ts"].quantile(0.75)

    det = tsa.Detector.auto()
    det.fit(df[df["ts"] < cut])
    result = det.detect(df[df["ts"] >= cut], collect_envelopes=True)

    env = result.envelopes[metric]
    level = float(np.median([e["expected"] for e in env]))
    halfwidth = float(np.median([(e["hi"] - e["lo"]) / 2 for e in env]))
    rel = 100 * halfwidth / max(abs(level), 1e-9)
    print(f"{metric:28s} envelope half-width ~{rel:5.1f}% of level   ({blurb})")

    plot_detection(ax, env, anomalies=result.alerts(70),
                   title=f"{metric}   ·   {blurb}   ·   envelope ~±{rel:.0f}% of level")
    ax.set_ylim(bottom=0)

add_legend(axes[0])
finish(fig, os.path.join(os.path.dirname(__file__), "images", "adaptive_envelopes.png"),
       caption="one configuration, two characters - the envelope is learned per metric. "
               "data: NAB - kaggle.com/datasets/boltzmannbrain/nab")
