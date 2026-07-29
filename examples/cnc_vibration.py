"""A real CNC mill's vibration, cycle by cycle (Bosch CNC Machining dataset).

Tri-axial accelerometer (2 kHz) mounted inside a production Bosch CNC milling
machine (M01) executing process OP07, recorded in five timeframes between
February 2019 and August 2021 and labeled per machining cycle by Bosch
process experts. Each 20-25 s cycle is reduced to per-second vibration RMS
and the 47 cycles are butted end-to-end on a nominal 1 Hz clock (the corpus
records each cycle's timeframe, not wall-clock time).

The detector fits on the 2019 cycles - a window that itself contains two
mildly anomalous cycles the robust learners absorb - and detects from 2020
on. The cycles that alert are exactly the two August 2021 cycles Bosch
labeled "bad".

Requires h5py:  pip install h5py
Run:  python examples/cnc_vibration.py  ->  examples/images/cnc_vibration.png
Data (~12 MB, downloaded on first run): github.com/boschresearch/CNC_Machining
- Tnani, Feil & Diepold, Procedia CIRP 107 (2022).
"""

import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from data import CNC_METRIC, load_cnc
from plotting import PALETTE, add_legend, finish, plot_detection

import tsanomaly as tsa

df, cycles = load_cnc()

# fit on the 2019 timeframes, detect Feb 2020 -> Aug 2021
cut = next(c["ts_start"] for c in cycles if c["timeframe"] == "Feb 2020")
det = tsa.Detector.auto()
det.fit(df[df["ts"] < cut])
result = det.detect(df[df["ts"] >= cut], collect_envelopes=True)

print(result.summary())
for anomaly in result.alerts(min_score=70):
    print(anomaly.explain().headline)

def overlapping(cycle, min_score):
    s, e = cycle["ts_start"].value, cycle["ts_end"].value
    return [a for a in result.alerts(min_score)
            if a.episode.start_ts < e and (a.episode.end_ts or a.episode.start_ts) >= s]

print("\nground truth check (detect window):")
false_alerts = 0
for c in cycles:
    if c["ts_start"] < cut:
        continue
    if c["label"] == "bad":
        hits = overlapping(c, 0)   # any reported finding, alert or not
        top = max((a.score for a in hits), default=0)
        if top >= 70:
            verdict = f"alerted (score {top:.0f})"
        elif hits:
            verdict = f"reported below alert strength (score {top:.0f})"
        else:
            verdict = "MISSED"
        print(f"  {c['name']}  labeled bad -> {verdict}")
    else:
        false_alerts += len(overlapping(c, 70))
n_good = sum(1 for c in cycles if c["ts_start"] >= cut and c["label"] == "good")
print(f"  {n_good} cycles labeled good -> {false_alerts} false alerts")
trained_bad = [c["name"] for c in cycles if c["ts_start"] < cut and c["label"] == "bad"]
print(f"  (fit window contained {len(trained_bad)} mildly-bad cycles, "
      "absorbed by the robust fit)")

fig, ax = plt.subplots(figsize=(12, 4.4))
plot_detection(ax, result.envelopes[CNC_METRIC], anomalies=result.alerts(70),
               title="cnc.vibration_rms{machine=M01, process=OP07} - 24 machining "
                     "cycles, Feb 2020 to Aug 2021")

# timeframe boundaries + Bosch's own per-cycle labels along the bottom
y0, y1 = ax.get_ylim()
y_bar = y0 + 0.03 * (y1 - y0)
seen = set()
for c in cycles:
    if c["ts_start"] < cut:
        continue
    if c["timeframe"] not in seen:
        seen.add(c["timeframe"])
        ax.axvline(c["ts_start"], color=PALETTE["ink"], linewidth=0.8,
                   linestyle=(0, (2, 3)), alpha=0.45)
    if c["label"] == "bad":
        ax.plot([c["ts_start"], c["ts_end"]], [y_bar, y_bar],
                color=PALETTE["ink"], linewidth=3, solid_capstyle="butt")
add_legend(ax)
finish(fig, os.path.join(os.path.dirname(__file__), "images", "cnc_vibration.png"),
       caption="per-second vibration RMS, cycles butted end-to-end (no wall-clock time in the "
               "corpus); navy bars = cycles Bosch labeled bad. data: Bosch CNC Machining "
               "dataset - github.com/boschresearch/CNC_Machining")
