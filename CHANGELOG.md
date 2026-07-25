# Changelog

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
