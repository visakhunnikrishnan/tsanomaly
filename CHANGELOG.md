# Changelog

## Unreleased

- Support Python 3.13 and 3.14.
- tsanomaly's types now check correctly under mypy/pyright in user code.
- Fix `tsanomaly.__version__` reporting a stale version.
- Fix reading TOML config files with non-ASCII characters on Windows.
- State stores are context managers and `close()` releases the SQLite file,
  so `state.db` can be deleted or replaced on Windows.
- Fix `from tsanomaly.storage import SQLiteStateStore` failing to import.
- Export the full public API: `Incident`, `Sample`, `Provenance`, `Explanation`,
  alert sinks, and state stores from `tsanomaly`; evaluation utilities from
  `tsanomaly.eval`.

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
