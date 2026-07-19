"""Real-time streaming on real data: AWS EC2 CPU utilization (NAB / Kaggle).

CloudWatch CPU utilization of a production EC2 instance at 5-minute
resolution. The tail of the series is replayed sample by sample through
``Detector.update``; a sink receives ``opened`` the moment an episode starts,
``escalated`` when its live score crosses the alert threshold (while it is
still happening), and ``closed`` with the final anomaly.

Run:  python examples/streaming_alerts.py
                          ->  examples/images/streaming_alerts.png
"""

import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from data import load, split_by_time
from plotting import add_legend, finish, plot_detection

import tsanomaly as tsa
from tsanomaly.sinks import CallbackSink

METRIC = "ec2.cpu.utilization"

df = load("ec2_cpu", metric=METRIC)
fit_df, stream_df = split_by_time(df, "2014-04-14")

det = tsa.Detector.auto()
det.fit(fit_df)

events = []
det.add_sink(CallbackSink(events.append))

for row in stream_df.itertuples():                 # one sample at a time
    det.update([(METRIC, int(row.ts.value), float(row.value))])
det.flush()

print("alert lifecycle, as it streamed (events scoring >= 25):")
for e in [e for e in events if e.anomaly.score >= 25]:
    when = pd.to_datetime(e.ts).strftime("%b %d %H:%M")
    print(f"  {when}  {e.kind:10s} score={e.anomaly.score:5.1f}")

# batch re-run to collect envelopes for the chart
det2 = tsa.Detector.auto()
det2.fit(fit_df)
result = det2.detect(stream_df, collect_envelopes=True)

# zoom: one eventful day
w0 = pd.Timestamp("2014-04-15 06:00", tz="UTC").value
w1 = pd.Timestamp("2014-04-16 09:00", tz="UTC").value
env_window = [e for e in result.envelopes[METRIC] if w0 <= e["ts"] <= w1]
alerts_window = [a for a in result.alerts(25) if w0 <= a.episode.start_ts <= w1]

fig, ax = plt.subplots(figsize=(12, 4.4))
plot_detection(ax, env_window, anomalies=alerts_window,
               title=f"{METRIC} - one day of the stream")
add_legend(ax)
finish(fig, os.path.join(os.path.dirname(__file__), "images", "streaming_alerts.png"),
       caption="each episode above also emitted opened/escalated/closed events while "
               "streaming (see console output). data: NAB (ec2_cpu_utilization_825cc2) - "
               "kaggle.com/datasets/boltzmannbrain/nab")
