# Architecture

## The pipeline

Every metric is processed independently by one repeating loop - learn normal
behavior, predict a corridor of expected values, detect departures from it, score
their severity, and explain them:

<img src="images/pipeline.png" alt="the tsanomaly pipeline" width="860">

Batch and streaming are the same path: `fit()` replays history with alerts off,
`detect()`/`update()` run the identical per-sample step with alerts on.

## 1. Ingest - `tsanomaly.io`

A metric is a **name plus dimensions** (`payments.approved{country=DE}`). Timestamps
are normalized to UTC; naive timestamps are rejected rather than guessed, because a
wrong guess silently shifts every seasonal pattern. Duplicates resolve last-wins and
are counted - nothing in this library is dropped silently.

## 2. Clean - `tsanomaly.preprocess`

Three steps, one rule: **flag, never delete** - points excluded from learning stay
visible to detection.

- **Gaps** (`gaps.py`): the native sampling interval is inferred (median of deltas);
  small holes are interpolated and flagged; a large gap splits the series and the most
  recent contiguous stretch drives learning.
- **Gross outliers** (`hampel.py`): a Hampel filter (rolling median ± 6 robust
  sigmas) flags wild points so they cannot bend what "normal" means. Medians, not
  means, so one broken-sensor value cannot drag the estimate toward itself.
- **Skew** (`transform.py`): strongly lopsided metrics (latencies, revenues) are
  transformed (`log1p`/`asinh`) internally and mapped back for display.

## 3. Profile - `tsanomaly.profile`

A documented, feature-based rule table classifies each metric - continuous, count,
sparse, enum, binary, constant - to route it to an appropriate model. Every
classification records its decision trace (which features fired which rule), so
"why was my metric treated this way" always has an answer.

## 4. Seasonality - `tsanomaly.season`

Rhythms are found with a **propose-then-verify** two-step, because each half covers
the other's weakness:

<img src="images/seasonality.png" alt="seasonality: propose with Lomb-Scargle, verify with ACF, accept the shortest period" width="620">

The parsimony rule matters: a true daily rhythm also verifies at the weekly period
(a week contains seven days), so picking the *strongest* period would always pick the
harmonic. Accepting the shortest adequate period, subtracting it, and looking again
both fixes that and discovers genuine daily + weekly combinations.

The learned rhythm is stored as per-phase **medians** (one value per slot of the
cycle) - robust to anomalies present in the training window.

## 5. Baseline - `tsanomaly.models`

With the rhythm subtracted, the remaining level/trend is tracked by exponential
smoothing with two protections:

- **Huber clipping**: a single sample's influence on the level is capped at ~3
  sigmas, so the baseline follows *sustained* change and ignores transient extremes.
- **Phase-conditional noise**: the noise estimate carries a per-slot multiplier,
  because busy and quiet periods have different natural variance.

Prediction = level (+ trend) + rhythm value at that moment's slot. Under
`budget="balanced"`, candidate models (robust baseline, seasonal-naive, guard)
compete on rolling-origin forecast error and the tournament scores are kept in the
model card.

## 6. The envelope - `tsanomaly.calibrate.conformal`

The corridor of normal around the prediction, tuned so 99.5% of normal points fall
inside. The width is not derived from a Gaussian assumption; it is **measured**:

<img src="images/envelope.png" alt="the self-calibrating envelope feedback loop" width="740">

That last asymmetry is essential: the coverage feedback must see the envelope's
failures (which are exactly the points that open episodes) or it drifts narrower
when it only ever observes successes; the error *memory* must not absorb anomalies or each anomaly
would hide its successors. Realized coverage is continuously reported per metric.

## 7. Tail rarity - `tsanomaly.calibrate.evt`

"How far outside" must become "how rare." Gaussian tails substantially overstate the rarity
of large deviations on real metrics, so the tail is fit empirically: the largest ~5%
of observed deviations feed a **Generalized Pareto** fit (extreme value theory),
yielding a calibrated `P(|deviation| >= x)` for any magnitude - the magnitude evidence
in the score. While too few exceedances have accumulated to estimate a tail shape,
an exponential tail (GPD with shape 0) is used instead, so probabilities keep
decaying for magnitudes beyond anything yet observed rather than flat-lining at the
empirical resolution.

## 8. Episodes - `tsanomaly.detect.episodes`

A single point outside a 99.5% envelope is *expected* once in 200 samples, so detection
works on **episodes** with hysteresis:

<img src="images/episodes.png" alt="episode state machine with hysteresis" width="760">

Episodes whose final score stays under the **report floor** are the envelope's
expected exceedances - counted in diagnostics, never surfaced as anomalies.

Two companions run alongside:

- **CUSUM** (`cusum.py`) - a slowly filling bucket that catches sub-envelope leans: a
  metric consistently half a sigma off never leaves the corridor but steadily fills
  the bucket. Also supplies the persistence evidence for scoring.
- **Page-Hinkley** (`drift.py`) - flags gradual forecast-error drift in diagnostics
  so callers can retrain early.

## 9. Regime change - `tsanomaly.detect.bocpd`

A deploy drops latency from 300ms to 150ms *permanently*. The correct output is a
single notification - "new normal" - not days of repeated alerts. **Bayesian online changepoint
detection** continuously answers *"how long ago did the current statistical behavior
begin?"*; during an open episode, if that answer matches the episode's own age, the
process restarted when the episode began:

<img src="images/regime.png" alt="the gates a shift must pass to become a regime change" width="640">

Regime resolution applies to non-seasonal metrics only - on a seasonal one, an
hours-long plateau is indistinguishable from a calendar effect. And for
`regime.cooldown_samples` after a re-anchor, scores are damped exactly as during
warm-up: the new envelope was rebuilt from a short post-shift history and cannot yet
support high-confidence scores.

## 10. Scoring - `tsanomaly.score`

Three independent probabilities, each "how likely would normal operation produce
this?":

<img src="images/scoring.png" alt="scoring: three probabilities combined, discounted, mapped to 0-100" width="760">

Every intermediate value is kept on the anomaly (`breakdown`), so the score is
decomposable on demand.

## 11. Incidents - `tsanomaly.incidents`

Episodes on different metrics whose time spans overlap far more than chance predicts
merge into one incident. Only anomalies at alert strength (score >=
`score.min_alert_score`) can become members, so cascades are built from confident
findings rather than sub-alert noise. Members are ordered by start time -
"who moved first" is the built-in root-cause hint (a hint, not causal proof, and the
narration says so).
Because members' evidence overlaps, a Galwey eigenvalue computation reports the
**effective number of independent signals** (2 perfectly correlated members ≈ 1).
Guardrails keep incidents meaningful: two single-point blips never pair; a
single-point episode only joins a multi-point episode whose span contains it.

## 12. Streaming semantics - `tsanomaly.detector`

- **Freeze during episodes**: the model, tail model, and calibration memory stop
  learning while an episode is open - an anomaly must not teach the system that
  anomalies are normal (the envelope-width feedback keeps running; see §6).
- **Grace window**: samples are buffered ~2 intervals and released in timestamp
  order, so mildly out-of-order delivery is byte-identical to ordered delivery.
  Older late samples become backfill - counted, never retro-alerted.
- **Alert lifecycle**: `opened` when an episode starts, `escalated` the moment the
  live score crosses the alert threshold (while it is still happening), `closed` with
  the final anomaly; `data_quality` for silent metrics. Sinks are isolated.
- **Determinism**: no wall clock in statistical code, all randomness seeded from
  stable keys - same data + config always gives identical output.

## Acknowledgements

The overall architecture - autonomous per-metric baselines, scoring anomalies against
a metric's own history, automatic seasonality detection, and condensing concurrent
anomalies into incidents - is inspired by the monitoring system described in
**Anodot's published patents**:

- [US 10,061,632 - Transforming observed metrics into detected and scored anomalies](https://patents.google.com/patent/US10061632B2/en)
- [US 10,061,677 - Fast automated detection of seasonal patterns in time series](https://patents.google.com/patent/US10061677B2/en)
- [US 2016/0210556 A1 - Heuristic inference of topological representation of metric relationships](https://patents.google.com/patent/US20160210556A1/en)
- [US 2020/0233774 A1 - Efficient estimation of high-cardinality time-series models](https://patents.google.com/patent/US20200233774A1/en)
- [US 12,101,343 - Event-based machine learning for a time-series metric](https://patents.google.com/patent/US12101343B2/en)

The mechanisms here are different by design: adaptive conformal calibration instead
of Gaussian envelopes, generalized-Pareto tails instead of distributional
assumptions, periodogram-plus-ACF-verification instead of exhaustive ACF scans,
Bayesian online changepoint detection for regime resolution, harmonic-mean p-value
evidence combination, and eigenvalue-based effective-signal correction for incident
scoring.

## Method references

- Gibbs & Candès, [*Adaptive Conformal Inference Under Distribution Shift*](https://arxiv.org/abs/2106.00170) (NeurIPS 2021)
- Siffer et al., [*Anomaly Detection in Streams with Extreme Value Theory*](https://doi.org/10.1145/3097983.3098144) (KDD 2017)
- Adams & MacKay, [*Bayesian Online Changepoint Detection*](https://arxiv.org/abs/0710.3742) (2007)
- Wilson, [*The harmonic mean p-value for combining dependent tests*](https://doi.org/10.1073/pnas.1814092116) (PNAS 2019)
- Galwey, [*A new measure of the effective number of tests*](https://doi.org/10.1002/gepi.20408) (Genetic Epidemiology 2009)
- VanderPlas, [*Understanding the Lomb–Scargle Periodogram*](https://doi.org/10.3847/1538-4365/aab766) (ApJS 2018)
