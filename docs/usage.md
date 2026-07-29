# tsanomaly - Usage Guide

- [Installation](#installation)
- [Command line](#command-line)
- [Core concepts](#core-concepts)
- [Input data](#input-data)
- [Batch detection](#batch-detection)
- [Understanding results](#understanding-results)
- [Expected range](#expected-range)
- [Explanations & model cards](#explanations--model-cards)
- [Streaming & real-time](#streaming--real-time)
- [State persistence](#state-persistence)
- [Incidents](#incidents)
- [Events (deploys, campaigns)](#events-deploys-campaigns)
- [Feedback & alert priority](#feedback--alert-priority)
- [Configuration](#configuration)
- [Evaluation utilities](#evaluation-utilities)
- [Visualization](#visualization)

## Installation

```bash
pip install tsanomaly
```

Python 3.9+ is supported.

## Command line

The CSV can be long (`metric,ts,value`) or wide - the same shapes `fit()`
accepts:

**Long** - one row per observation:

```csv
metric,ts,value
payments.approved,2026-06-01 00:00:00,1042
payments.approved,2026-06-01 00:05:00,1180
api.latency_p99,2026-06-01 00:00:00,231
api.latency_p99,2026-06-01 00:05:00,229
```

**Wide** - a timestamp column plus one column per metric:

```csv
ts,cpu.total,mem.used
2026-06-01 00:00:00,41.5,71.2
2026-06-01 00:05:00,43.1,71.4
```

```bash
tsanomaly detect metrics.csv                # learn on 70%, detect the rest, explain alerts
tsanomaly detect metrics.csv --json         # deterministic JSON for scripts
tsanomaly detect nightly.csv --fail-on-alert   # exit 1 on any alert (cron/CI)
tsanomaly backtest metrics.csv              # alert rate it would have produced on this history
tsanomaly detect --help                     # all flags
```

Both `detect` and `backtest` accept `--min-score`, `--assume-tz`,
`--budget cheap|balanced|thorough`, `--coverage` (envelope target), and
`--report-floor`. Naive timestamps are read as UTC unless `--assume-tz` says
otherwise.

## Core concepts

| Term | Meaning |
|---|---|
| **Metric** | A named time series, optionally with dimensions: `payments.approved{country=DE}` |
| **Envelope** | The band of values considered normal at each moment, tuned so 99.5% of normal points fall inside it |
| **Episode** | A run of consecutive out-of-envelope samples - the unit that gets scored |
| **Anomaly** | A scored, explained episode (`score` 0–100) |
| **Regime change** | A persistent shift resolved as a *new normal* rather than an anomaly |
| **Incident** | Concurrent related anomalies grouped, ordered by who moved first |
| **Report floor** | Episodes scoring below it (default 40) are counted as expected envelope noise, not reported |

## Input data

`fit`, `detect`, and `fit_detect` accept pandas DataFrames in two shapes.

**Long format** - columns for metric, timestamp, and value (extra columns become
dimensions):

```python
import pandas as pd

df = pd.DataFrame({
    "metric": "payments.approved",
    "ts": pd.date_range("2026-06-01", periods=8640, freq="5min", tz="UTC"),
    "value": values,
    "country": "DE",                      # -> payments.approved{country=DE}
})
```

Column names are matched case-insensitively: metric column from
`metric`/`name`/`series`, timestamp from `ts`/`timestamp`/`time`/`date`/`datetime`,
value from `value`/`y`/`val`. Dimensions can also be inline in the metric name:
`"payments.approved{country=DE,issuer=visa}"`.

**Wide format** - a `DatetimeIndex` with one column per metric:

```python
df = pd.DataFrame({"cpu.total": cpu, "mem.used": mem}, index=timestamps)
```

A timestamp column works too (e.g. a frame straight from `read_csv`): when there
is no metric column, the timestamp column becomes the index automatically.

**Timestamps** must be timezone-aware (everything is normalized to UTC internally).
Naive timestamps raise an error unless you pass `assume_tz`:

```python
det.fit(df, assume_tz="UTC")
```

Duplicate `(metric, timestamp)` pairs resolve last-wins and are counted in
diagnostics. Missing stretches are handled automatically: small holes are
interpolated (and flagged), large gaps split the series and the most recent
contiguous stretch drives learning.

## Batch detection

```python
import tsanomaly as tsa

det = tsa.Detector.auto()
det.fit(history_df)                 # learn: seasonality, baseline, calibration
result = det.detect(recent_df)      # detect: scored episodes + incidents
```

`fit()` learns per metric with alerts suppressed. `detect()` runs the same per-sample
path with alerting on; between the two, the model keeps adapting online (level, scale,
calibration) while the learned seasonal shape stays fixed.

For a quick train/score split on one frame:

```python
result = det.fit_detect(df, split=0.7)   # fit on the first 70%, detect the rest
```

To also capture the per-point envelope for plotting:

```python
result = det.detect(recent_df, collect_envelopes=True)
env = result.envelopes["payments.approved{country=DE}"]
# each entry: {"ts", "observed", "expected", "lo", "hi", "z", "outside"}
```

## Understanding results

```python
result.summary()          # "8 anomalies (2 above alert threshold) across 3 metrics, 1 incidents"
result.alerts(70)         # anomalies with score >= 70
result.anomalies          # all reported anomalies, best first
result.incidents          # grouped incidents (see below)
result.diagnostics        # per-metric coverage error, warm-up, suppressed noise counts
result.to_frame()         # pandas DataFrame of the anomalies
result.to_json()          # deterministic JSON
```

Each `Anomaly` exposes:

```python
a = result.alerts(70)[0]
a.score                    # 0-100
a.metric.key()             # "payments.approved{country=DE}"
a.episode.start_ts         # epoch ns; end_ts is None while still open
a.episode.direction        # "up" | "down" | "both"
a.episode.kind             # ANOMALY | REGIME_CHANGE | DATA_QUALITY
a.breakdown                # p_mag, p_dur, p_shape, p_combined, noise_penalty, score
a.incident_id              # set when grouped into an incident
```

The score combines three questions, each judged against this metric's own history -
**magnitude** (how far outside normal did it go?), **duration** (how long did it
stay out?), and **persistence** (steady pressure or a single blip?) - then discounts
metrics that produce episodes chronically. Episodes below the **report floor**
(default 40) are the handful of points even a well-calibrated envelope lets out by
design; they are tallied in `diagnostics` (`suppressed_noise_episodes`), never
reported as anomalies.

## Expected range

What "normal" looks like for a metric, ahead of any data - the same expected
line and calibrated envelope that detection uses:

```python
env = det.expected("payments.approved{country=DE}", horizon=48)
env[0]            # Envelope(ts=..., expected=..., lo=..., hi=...)
```

One `Envelope` per upcoming sampling interval, starting right after the
metric's last seen sample. Useful for dashboards (draw the expected band ahead
of live data), capacity questions ("what does Sunday look like?"), and
pre-checking values ("would X alert right now?"). The local trend is only
extrapolated a few steps out; beyond that the level and seasonal shape carry
the prediction - long horizons describe the metric's rhythm, not a point
forecast.

## Explanations & model cards

```python
exp = a.explain()
exp.headline          # "`payments.approved{country=DE}` dropped to 549.6 (expected ...) - score 100."
exp.counterfactual    # "No alert would have fired for values between 935.9 and 1066.3 ..."
exp.evidence          # the full score breakdown
exp.seasonality       # learned components with strengths
exp.to_text()         # everything, formatted
a.provenance          # machine-readable: model, training window, coverage, notes
```

Per-metric global explainability:

```python
det.model_card("payments.approved{country=DE}")
# {"model": "RobustBaseline", "seasonality": [...], "noise_rate_per_week": ...,
#  "coverage_error": ..., "training": {..., "model_selection": {...}}}
```

## Streaming & real-time

Batch and streaming share one code path; `update()` feeds samples
incrementally with O(1) work per sample:

```python
det = tsa.Detector.auto()
det.fit(history_df)

for metric_key, ts_ns, value in source:
    out = det.update([(metric_key, ts_ns, value)])
    for a in out.anomalies:    # deviations that just ended, now fully scored
        page(a)                # (attach a sink to be notified mid-episode)

det.flush()    # drain the grace-window buffer at shutdown
```

**Out-of-order data.** A sample is held until one 2 sampling intervals newer has
arrived (`stream.grace_intervals`), then processed in timestamp order - so slightly
shuffled delivery gives the same results as ordered delivery, with detection
trailing the newest sample by those 2 intervals. A sample arriving later than that
cannot be slotted back in; it is counted in diagnostics (`backfill_dropped`), never
alerted.

**Alert lifecycle.** Attach sinks to receive lifecycle events while an episode is still open:

```python
from tsanomaly.sinks import CallbackSink

det.add_sink(CallbackSink(lambda event: print(event.kind, event.anomaly.score)))
# event.kind: "opened" -> "escalated" (score crossed the alert threshold,
#             while the episode is still open) -> "closed"; plus "data_quality"
```

Sinks are isolated - one failing sink never blocks another. `LogSink` logs via the
standard `logging` module; implement the `AlertSink` protocol for Slack/PagerDuty/etc.

**Stall detection.** If a metric goes silent, `check_stalls` reports it once as a
`DATA_QUALITY` finding - meaning "the data stopped", not "the values look wrong" -
and then stays quiet; when data starts flowing again, watching resumes, so a future
stall would be reported again:

```python
stalled = det.check_stalls(now_ns=time.time_ns())
```

## State persistence

```python
from tsanomaly.storage import SQLiteStateStore

det = tsa.Detector.auto(state=SQLiteStateStore("state.db"))
det.fit(history_df)
det.checkpoint()                      # persist all per-metric state

# later / another process:
det2 = tsa.Detector(det.config, SQLiteStateStore("state.db"))
det2.detect(new_df)                   # restores state lazily per metric
```

`MemoryStateStore` (the default) supports `snapshot(tag)`/`restore(tag)` for tests.
State is versioned with a migration chain, and everything is deterministic: the same
data and configuration always produce byte-identical results.

Stores are context managers; call `close()` (or use `with`) when done so the
database file is released - on Windows an open store blocks deleting or
replacing `state.db`.

## Incidents

When episodes on *different* metrics overlap in time far more than chance predicts,
they are grouped into an incident (batch `detect()` only):

```python
for inc in result.incidents:
    print(inc.id, inc.score)
    print(inc.narration["text"])
    # "2 metrics anomalous in the same window. api.checkout.latency_p99 moved first;
    #  payments.approved{country=DE} followed +30 min. ..."
    inc.narration["leader"]        # first mover - the root-cause hint
    inc.narration["members"]       # per-member lag_ns, score, leader flag
    inc.narration["m_eff"]         # effective number of independent signals
```

Membership is deliberately strict: two single-point noise blips never pair, and a
single-point episode only joins a multi-point episode whose span contains it.

## Events (deploys, campaigns)

An event is a real-world happening you tell the detector about - a deploy, a
campaign launch, a config change, a maintenance window. The detector cannot know
these from the metric data, so you register them yourself: a label, a start
timestamp, and optionally an end.

If an anomaly starts within 2 hours after a registered event, its explanation gets
a suspected-cause note - the alert itself tells the reader what happened just
before, instead of leaving them to dig:

```python
det.events.ingest([{"attr": "deploy checkout-svc v2.14", "start": deploy_ts_ns}])
# later: anomaly notes include
# "started 25 min after event 'deploy checkout-svc v2.14' - suspected cause"
```

Events only annotate explanations; detection, envelopes, and scores are unaffected.

## Feedback & alert priority

Feedback never rewrites statistics - it adjusts a separate *priority* with a visible
formula and a floor, so "why didn't this alert?" always has an inspectable answer:

```python
det.feedback.label("payments.approved{country=DE}", a.episode.start_ts, useful=False)
priority, reason = det.priority(a)
# priority < a.score;  reason: "6 of 6 labeled episodes on this metric were marked not useful"
# a.breakdown is untouched - the statistical score never changes
```

## Configuration

`Detector.auto(**overrides)` deep-merges overrides onto the defaults; a
`tsanomaly.toml` file can be loaded with `DetectorConfig.load(path)`.

```python
det = tsa.Detector.auto(
    budget="balanced",                          # enable the model-selection tournament
    envelope={"target_coverage": 0.99},         # 99% envelope instead of 99.5%
    score={"min_alert_score": 80, "report_floor": 30},
    stream={"grace_intervals": 4},
)
```

### Settings you may want to change

These five reflect decisions the library cannot make for you: how much compute to
spend, how sensitive detection should be, which scores count as alerts, and how
out-of-order your data delivery is:

| Key (default) | Meaning |
|---|---|
| `budget` (`"cheap"`) | `"cheap"` = robust default model; `"balanced"` also tries the other candidate models on held-out history and keeps whichever forecasts best |
| `envelope.target_coverage` (0.995) | Sensitivity: the fraction of normal points the envelope must contain. 0.995 means ~1 point in 200 falls outside during normal operation; raise it for fewer, bigger findings |
| `score.min_alert_score` (70) | What counts as an alert: the `alerts()` / escalation threshold |
| `score.report_floor` (40) | Episodes scoring below this are treated as expected envelope noise - tallied in diagnostics, not reported |
| `stream.grace_intervals` (2) | Out-of-order tolerance in streaming: a sample is held until one this many sampling intervals newer has arrived, then processed in timestamp order; samples arriving later than that are counted but never alerted |

### Internal settings

The rest are guardrails around the learning. They are expressed in per-metric
units - that metric's own sampling interval, sample counts, robust sigmas - so
they adapt to each metric's cadence and noise on their own. The defaults are
designed to be left alone:

| Key (default) | Meaning |
|---|---|
| `envelope.aci_gamma` (0.02) | How quickly the envelope width reacts when its realized coverage drifts off target |
| `envelope.absorb_delay` (64) | An envelope-breaking deviation waits this many samples before it counts as history: two or three anomalies arriving close together are all judged against the same pre-anomaly normal, instead of the first one softening the next one's score |
| `episodes.close_after` (3) | Consecutive in-envelope samples that close an episode |
| `episodes.merge_gap` (3) | Samples between excursions that merge into one episode |
| `season.max_components` (2) | Max simultaneous seasonal components |
| `season.strength_floor` (0.3) | Minimum seasonal strength to accept a period |
| `preprocess.hampel_k` (6.0) | Outlier scrub: ignore, for learning purposes, any training point more than this many robust sigmas from its local neighborhood |
| `preprocess.large_gap_intervals` (10) | Gap size that splits a series |
| `score.noise_halfsat` (5.0) | Penalty for chronically jumpy metrics: at this many episodes/week of normal-operation noise, scores lose 25 points (the penalty caps at 50 points at twice this rate). Routine blips on a noisy metric are silenced, while overwhelming evidence - a sustained outage - still alerts |
| `regime.min_samples` (24) | Samples a stationary shift must hold before "new normal" re-anchors the baseline |
| `regime.cooldown_samples` (64) | Settling-in period after a "new normal": scores are halved for this many samples while the freshly re-anchored baseline is still learning the new level (the regime-change finding itself is not damped) |
| `warmup.min_points` (64) | A new metric's scores are halved until it has seen this many points - too little history to alert at full confidence |

### If a single large jump must always alert

On most metrics it already does: a deviation rare enough in magnitude scores 70+
on its own, even when it lasts a single sample. The exception is a metric whose
own history is full of envelope-breaking noise - its scores are discounted
(`score.noise_halfsat`), so a brief jump can land below the alert threshold.
That is deliberate: on such a metric, large swings are routine. If those jumps
must alert anyway:

```python
det = tsa.Detector.auto(score={"noise_halfsat": 50})   # 10x weaker noise discount
```

Raising `noise_halfsat` weakens the discount (a very large value effectively
disables it); lowering `score.min_alert_score` is the blunter alternative. For a
mixed fleet, run a second `Detector` with stricter settings for the critical
metrics - and note that every metric's measured noise rate is visible in
`det.model_card(key)["noise_rate_per_week"]`, so you can see exactly which
metrics the discount affects.

## Evaluation utilities

A deterministic synthetic generator (with a labeled anomaly taxonomy: `spike`, `dip`,
`level_shift`, `variance_burst`, `silence`), range-aware precision/recall, and a
rolling-origin backtester:

```python
from tsanomaly.eval import SynthSpec, PlantedAnomaly, generate, range_prf

spec = SynthSpec(days=16, anomalies=(PlantedAnomaly("spike", 4200, 9),))
s = generate(spec, seed_key="demo")           # s.ts, s.values, s.labels

pred = [(a.episode.start_ts, a.episode.end_ts) for a in result.alerts(70)]
truth = [(t0, t1) for t0, t1, kind in s.labels]
print(range_prf(pred, truth))                 # precision / recall / F1 over ranges
```

## Visualization

tsanomaly does not draw charts itself - matplotlib stays optional
(`pip install tsanomaly[plot]`) - but `collect_envelopes=True` returns everything a
chart needs: per point, the observed value, the expected value, the envelope
bounds, and whether the point was outside. A complete example:

```python
import matplotlib.pyplot as plt
import pandas as pd

result = det.detect(recent_df, collect_envelopes=True)
key = "payments.approved{country=DE}"
env = result.envelopes[key]
t = pd.to_datetime([e["ts"] for e in env])

fig, ax = plt.subplots(figsize=(10, 3))
ax.fill_between(t, [e["lo"] for e in env], [e["hi"] for e in env],
                alpha=0.15, label="expected range")
ax.plot(t, [e["expected"] for e in env], "--", linewidth=1, label="expected")
ax.plot(t, [e["observed"] for e in env], linewidth=1.5, label="observed")
for a in result.anomalies:                    # shade each episode's window
    if a.metric.key() == key:
        ax.axvspan(pd.to_datetime(a.episode.start_ts),
                   pd.to_datetime(a.episode.end_ts or a.episode.start_ts),
                   color="red", alpha=0.1)
ax.legend()
```

To draw the expected band *ahead* of the data you have (dashboards, capacity
planning), plot `det.expected(key, horizon=...)` the same way - each `Envelope`
carries `ts`, `expected`, `lo`, and `hi`.

For polished charts - the style used for the images in the README -
[examples/plotting.py](../examples/plotting.py) is a self-contained set of
matplotlib helpers meant to be copied into your own project, and the scripts in
[examples/](../examples/) show it in use.

