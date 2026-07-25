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

## Installation

```bash
pip install tsanomaly
```

Python 3.9+ is supported.

## Command line

No Python required for a first look at a CSV (long `metric,ts,value` or wide
format, same shapes `fit()` accepts):

```bash
tsanomaly detect metrics.csv                # learn on 70%, detect the rest, explain alerts
tsanomaly detect metrics.csv --json         # deterministic JSON for scripts
tsanomaly detect nightly.csv --fail-on-alert   # exit 1 on any alert (cron/CI)
tsanomaly backtest metrics.csv              # alert rate it would have produced on this history
tsanomaly detect --help                     # all flags
```

Both commands accept `--min-score`, `--assume-tz`, `--budget cheap|balanced|thorough`,
`--coverage` (envelope target), and `--report-floor`. Naive timestamps are read
as UTC unless `--assume-tz` says otherwise.

## Core concepts

| Term | Meaning |
|---|---|
| **Metric** | A named time series, optionally with dimensions: `payments.approved{country=DE}` |
| **Envelope** | The calibrated corridor of normal values around the expected line (target: 99.5% of normal points inside) |
| **Episode** | A run of consecutive out-of-envelope samples - the unit that gets scored |
| **Anomaly** | A scored, explained episode (`score` 0–100) |
| **Regime change** | A persistent shift resolved as a *new normal* rather than an anomaly |
| **Incident** | Concurrent related anomalies grouped, ordered by who moved first |
| **Report floor** | Episodes scoring below it (default 25) are counted as expected envelope noise, not reported |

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
a.breakdown                # p_mag, p_dur, p_shape, p_combined, shrinkage, score
a.incident_id              # set when grouped into an incident
```

The score combines three probabilities - **magnitude** (how rare a deviation this
large is, from a learned tail model), **duration** (how rare an episode this long is,
from this metric's own episode history), and **persistence** (sustained pressure vs. a
blip) - then applies a noise discount for chronically flappy metrics. Episodes below
the **report floor** (default 25) are the envelope's expected exceedances; they are
tallied in `diagnostics` (`suppressed_noise_episodes`), never reported as anomalies.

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
    for a in out.anomalies:                 # episodes closed by this batch
        page(a)

det.flush()    # drain the grace-window buffer at shutdown
```

**Out-of-order data** is tolerated within a grace window (default 2 sampling
intervals): samples are held briefly and released in timestamp order, so mildly
shuffled delivery produces identical results to ordered delivery. Samples older than
the grace window are counted as backfill and never retro-alerted.

**Alert lifecycle.** Attach sinks to receive lifecycle events while an episode is still open:

```python
from tsanomaly.sinks import CallbackSink

det.add_sink(CallbackSink(lambda event: print(event.kind, event.anomaly.score)))
# event.kind: "opened" -> "escalated" (score crossed the alert threshold,
#             while the episode is still open) -> "closed"; plus "data_quality"
```

Sinks are isolated - one failing sink never blocks another. `LogSink` logs via the
standard `logging` module; implement the `AlertSink` protocol for Slack/PagerDuty/etc.

**Stall detection.** A metric whose expected arrivals stop produces one
`DATA_QUALITY` finding (not a value anomaly), and re-arms once data resumes:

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

Feed known events and episodes that start shortly after one get a suspected-cause
annotation in their explanation:

```python
det.events.ingest([{"attr": "deploy checkout-svc v2.14", "start": deploy_ts_ns}])
# later: anomaly notes include
# "started 25 min after event 'deploy checkout-svc v2.14' - suspected cause"
```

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

| Section | Key (default) | Meaning |
|---|---|---|
| - | `budget` (`"cheap"`) | `"cheap"` = robust default model; `"balanced"` runs a rolling-origin tournament between candidate models and records the scores |
| `envelope` | `target_coverage` (0.995) | Fraction of normal points the envelope must contain |
| | `aci_gamma` (0.02) | Conformal calibration step size |
| `episodes` | `close_after` (3) | Consecutive in-envelope samples that close an episode |
| | `merge_gap` (3) | Samples between excursions that merge into one episode |
| `season` | `max_components` (2) | Max simultaneous seasonal components |
| | `strength_floor` (0.3) | Minimum seasonal strength to accept a period |
| `preprocess` | `hampel_k` (6.0) | Outlier scrub threshold in robust sigmas |
| | `large_gap_intervals` (10) | Gap size that splits a series |
| `score` | `min_alert_score` (70) | `alerts()` / escalation threshold |
| | `report_floor` (25) | Below this, episodes count as expected noise |
| | `noise_halfsat` (5.0) | Episodes/week at which the noise discount reaches half strength |
| `regime` | `min_samples` (24) | Samples a stationary shift must hold before "new normal" re-anchors the baseline |
| | `cooldown_samples` (64) | Post-re-anchor samples with damped scores while the new envelope re-warms |
| `warmup` | `min_points` (64) | Points before scores are undamped |
| `stream` | `grace_intervals` (2) | Out-of-order tolerance |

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

