# Changelog

## 0.4.1

- Fixed broken images and links on the PyPI project page. No code changes.

## 0.4.0

- Fixed: healthy metrics slowly accumulated false alerts the longer detection
  ran. Scores are now calibrated - a 90 means the same rarity on any metric.
- Fixed: when several anomalies arrived close together, the first could mask
  the ones after it. Each now scores at full strength.
- Fixed: sparse and binary metrics produced false alerts on routine values.
  Bursts and sustained outages still alert.
- Fixed: on chronically noisy metrics, even major sustained problems could
  stay below alert strength. They now alert; brief blips remain quiet.
- Fixed: strongly skewed metrics (e.g. latencies) were modeled without their
  variance-stabilizing transform.
- Fixed: wide-format CSVs (a timestamp column plus one column per metric)
  were rejected.
- New: on categorical metrics, a value never seen in training is detected;
  known values never alert.
- Routine low-scoring findings are no longer reported by default (the
  `report_floor` default is now 40, was 25); alerts are unaffected.
- API: `ScoreBreakdown.shrinkage` is renamed `noise_penalty`, and anomalies
  in `Incident.members` now carry their `incident_id`.

## 0.3.1

- Fix: a NaN or infinite sample no longer silently disables detection for its
  metric; such samples are skipped and counted in diagnostics.
- Fix: a detector restored from a state store now scores identically to the
  one that saved it.
- Fix: clear error message when the value column is not numeric.
- Fix: streaming `update()` rejects timestamps that are not epoch nanoseconds
  (seconds/millis/micros) instead of silently dropping every sample.
- Scores on obvious anomalies are now consistent across metrics with limited
  history (envelope scale and noise-rate estimates no longer overreact to
  sampling noise).

## 0.3.0

- New `tsanomaly` command line: `tsanomaly detect metrics.csv` finds and
  explains anomalies; `tsanomaly backtest metrics.csv` reports the alert
  rate it would have produced. Tunable via `--budget`, `--coverage`, and
  `--report-floor`; `--fail-on-alert` exits 1 for cron/CI use.
- Fix `fit_detect` failing on string timestamp columns (e.g. a frame straight
  from `read_csv`).

## 0.2.1

- New: `det.expected(metric, horizon)` returns the expected value and normal
  range for upcoming intervals.

## 0.2.0

- Smaller installs: matplotlib is now optional. If you use the plotting
  examples, install `tsanomaly[plot]`.
- Support Python 3.13 and 3.14; tested on Linux, macOS, and Windows.
- Windows is now fully supported: config files with non-ASCII characters
  load correctly, and closing a state store (`store.close()` or `with`)
  releases `state.db` so it can be deleted or replaced.
- Everything in the docs is now importable as written, including
  `from tsanomaly.storage import SQLiteStateStore`, evaluation helpers from
  `tsanomaly.eval`, and `Incident` and the alert sinks from `tsanomaly`.
- Type checkers (mypy, pyright) now understand tsanomaly's types in your code.
- `tsanomaly.__version__` reports the correct version.

## 0.1.1

- Support Python 3.9.

## 0.1.0

Initial release.

- Autonomous per-metric learning: gap handling, robust outlier scrubbing
  (Hampel), variance-stabilizing transforms, feature-based metric profiling.
- Seasonality detection: Lomb-Scargle candidate periods verified by
  autocorrelation at integer multiples against a block-shuffle null; multiple
  simultaneous seasonalities; calendar snapping.
- Baselines: robust seasonal baseline (per-phase indices + Huberized Holt +
  phase-conditional scale), seasonal-naive, guard model; optional
  rolling-origin model-selection tournament.
- Calibrated envelopes: adaptive conformal inference keeps the envelope's
  coverage promise measured, not assumed; generalized Pareto tail model for
  honest rarity of large deviations.
- Detection: episode hysteresis, CUSUM slow-drift monitor, Bayesian online
  changepoint detection resolving persistent stationary shifts to
  "regime change" with fast baseline re-anchoring.
- Scoring: magnitude x duration x persistence evidence combined with a
  harmonic-mean p-value, per-metric noise shrinkage, 0-100 scores, report
  floor for expected envelope exceedances.
- Incidents: concurrent related episodes grouped with lead/lag ordering,
  effective-signal correction, and plain-language narration.
- Streaming: per-sample O(1) updates, grace-window reordering for
  out-of-order data, alert lifecycle (opened/escalated/closed) with pluggable
  sinks, stall detection, checkpoint/restore with in-memory or SQLite state.
- Explainability: full provenance on every anomaly, template headlines,
  counterfactuals, model cards.
- Evaluation: deterministic synthetic generator with an anomaly taxonomy,
  range-based precision/recall, rolling-origin backtesting.
