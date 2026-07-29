# Architecture

## The pipeline

Every metric is processed independently by one repeating loop - learn normal
behavior, predict the range of values it should stay inside, detect departures from
it, score their severity, and explain them:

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
"why was my metric treated this way" always has an answer. The type changes what
"anomalous" means: category (enum) metrics are judged on membership - values in
the learned set are normal however far apart they sit numerically, and only an
unknown value is anomalous.

## 4. Seasonality - `tsanomaly.season`

Repeating patterns (daily, weekly, ...) are found in two steps, because each step
covers the other's weakness: a periodogram is good at *suggesting* periods but easy
to fool, and an autocorrelation test is a strict judge but needs candidates to
judge. So Lomb-Scargle proposes and the ACF verifies:

<img src="images/seasonality.png" alt="seasonality: propose with Lomb-Scargle, verify with ACF, accept the shortest period" width="620">

One rule matters more than it looks: accept the **shortest** verified period, not
the strongest. A truly daily pattern also passes the weekly test (a week contains
seven days), so "strongest" would report weekly when the truth is daily. Accepting
daily, subtracting it, and looking again avoids that mistake - and finds genuine
daily + weekly combinations.

The learned seasonality is stored as per-phase **medians** (one value per slot of the
cycle) - robust to anomalies present in the training window.

## 5. Baseline - `tsanomaly.models`

With the seasonality subtracted, the remaining level/trend is tracked by exponential
smoothing with two protections:

- **Huber clipping**: a single sample's influence on the level is capped at ~3
  sigmas, so the baseline follows *sustained* change and ignores transient extremes.
- **Phase-conditional noise**: the noise estimate varies with position in the
  cycle, because Monday 9am and Sunday 3am have different natural variance - and
  the envelope width follows.

Prediction = level (+ trend) + the seasonal value at that moment. Under
`budget="balanced"`, candidate models (robust baseline, seasonal-naive, guard)
compete on forecast accuracy over held-out history, and the scores are kept in the
model card - "why this model for my metric" has a numeric answer.

## 6. The envelope - `tsanomaly.calibrate.conformal`

The band of normal around the prediction, tuned so 99.5% of normal points fall
inside. Its width is not derived from a Gaussian assumption; it is **measured**,
by a loop that runs on every sample:

<img src="images/envelope.png" alt="the self-calibrating envelope feedback loop" width="740">

1. The model supplies an expected value and a typical error size for this moment;
   the new sample's deviation is expressed as a multiple of that typical error.
2. The last few hundred deviations from normal samples are kept in memory, and the
   envelope's half-width is read directly off them: the width that would have
   contained 99.5% of recent deviations.
3. Each sample's outcome - inside or outside - feeds back into the coverage level
   used in step 2. A miss nudges the envelope wider roughly 200 times harder than
   a hit nudges it narrower, so the two forces balance exactly when 1 point in 200
   falls outside: the 99.5% target holds no matter what the model gets wrong
   (`aci_gamma` sets the nudge size).

While an episode is open, the calibrator learns from only one sample: the first
one that fell outside the envelope.

- The opening sample must be learned. Without it, the calibrator would observe
  only successful predictions and the envelope would gradually narrow.
- The rest of the episode is not learned. Otherwise a long anomaly would widen
  the envelope until later anomalies fell inside it.
- The opening sample is additionally held back for `absorb_delay` samples
  before it enters the record, so anomalies arriving close together are all
  evaluated against the same pre-anomaly baseline and none of them reduces the
  score of the next.

As a result, after a major disruption the envelope remains wider for some time -
the following days genuinely are harder to predict - and narrows again as
forecast errors return to normal. Realized coverage is continuously reported per
metric.

## 7. Tail rarity - `tsanomaly.calibrate.evt`

When a sample lands outside the envelope, scoring must answer: how rare is a
deviation of *this* size on *this* metric - a weekly event or a yearly one?
Assuming a bell curve gets this wrong: real metrics produce large deviations far
more often than a bell curve allows, so bell-curve math would call routine spikes
astronomically rare and score everything 100.

Instead the answer is read from the metric's own record. Its largest ~5% of
deviations are collected and a smooth curve is fitted through them (a
**Generalized Pareto** fit - extreme value theory, the statistics of rare extremes
like floods). The curve gives `P(deviation >= x)` for any size x, *including sizes
larger than anything seen yet* - which raw counting could never answer - and that
probability is the magnitude evidence in the score. Until a metric has produced
enough large deviations to fit the curve's shape (~30), a simpler exponential
curve stands in, preserving the property that matters: bigger deviations always
get smaller probabilities, even beyond the largest deviation on record.

## 8. Episodes - `tsanomaly.detect.episodes`

The envelope is designed to contain 99.5% of normal points - which means a
perfectly healthy metric pushes a point outside once every 200 samples. A single
outside point can therefore never be an alert.

So the unit of detection is the **episode**: a whole excursion, treated as one
finding. An episode opens at the first outside sample, stays open while samples
keep landing outside, and closes only after 3 consecutive samples back inside - a
value wobbling around the boundary reads as one event, not an alert storm. A new
excursion shortly after the close re-opens the same episode instead of starting
another, and the finished episode is scored as a whole:

<img src="images/episodes.png" alt="episode state machine with hysteresis" width="760">

Some episodes are just that expected one-in-200 leakage - a mildly outside point
or two, nothing more. They score low, land under the **report floor**, and are
counted in diagnostics rather than surfaced as anomalies: filtered, never hidden.

Two companions run alongside:

- **CUSUM** (`cusum.py`) - catches what the envelope cannot see by construction: a
  metric running consistently a little high, never far enough to leave the
  envelope. It keeps a running total of these small one-sided errors - random
  noise cancels itself out, but a steady lean accumulates until it crosses a
  threshold. It also supplies the persistence evidence in the score.
- **Page-Hinkley** (`drift.py`) - watches whether the model's prediction errors
  are slowly growing over time, the sign of a stale model. It raises a flag in
  diagnostics (`drifting`) so callers can refit early; it never alerts by itself.

## 9. Regime change - `tsanomaly.detect.bocpd`

A deploy drops latency from 300ms to 150ms *permanently*. To the envelope this is
an anomaly that never ends - handled naively, it would alert for days. The correct
output is one finding - "this metric moved to a new normal" - and a baseline
rebuilt at the new level.

Telling a permanent shift from a long anomaly is the job of **Bayesian online
changepoint detection**, a tracker that continuously estimates how many samples
ago the current behavior began. On a stable metric that age keeps growing; after a
genuine break it points at the break. During a persistent episode the two clocks
are compared: if the tracker says the current behavior is exactly as old as the
episode, the data itself is saying the old process ended when the episode began -
a new normal, not a deviation that will recover. The shift must also hold long
enough, sit steady at the new level (a decaying transient is a recovering anomaly,
not a regime), and still be outside the envelope:

<img src="images/regime.png" alt="the gates a shift must pass to become a regime change" width="640">

Two safety rules. This applies to non-seasonal metrics only: on a metric with a
daily pattern, an hours-long plateau looks exactly like a calendar effect. And for
`regime.cooldown_samples` after a re-anchor, scores are damped just as during
warm-up - the new envelope was rebuilt from a short post-shift history and cannot
yet support full-confidence scores.

## 10. Scoring - `tsanomaly.score`

An episode's score answers one question three ways: how likely is it that normal
operation produced this? Each answer is a probability, judged against this
metric's own history:

- **magnitude** - how rare is a deviation this large? (the tail model of §7)
- **duration** - how rare is an episode this long? (the metric's own past episodes)
- **persistence** - steady pressure or one wild point? (CUSUM, §8)

The three are combined into a single probability (with a method that stays valid
even though they overlap), discounted for chronically noisy metrics - a metric
that misbehaves weekly needs rarer evidence to reach the same score - and mapped
to 0-100, where rarer means higher:

<img src="images/scoring.png" alt="scoring: three probabilities combined, discounted, mapped to 0-100" width="760">

Because everything is measured against the metric's own history, a 90 means the
same rarity on any metric. Every intermediate value is kept on the anomaly
(`breakdown`), so a score can always be taken apart and inspected.

## 11. Incidents - `tsanomaly.incidents`

One real outage rarely breaks a single metric - a database slowdown drags latency,
error rate, and queue depth with it. Reported separately, that is N alerts for one
event; grouped, it is one incident with a story.

Episodes on *different* metrics are grouped when their time spans overlap far more
than chance would predict. Only anomalies at alert strength (score >=
`score.min_alert_score`) can join, so incidents are built from confident findings,
not sub-alert noise. Members are listed in the order they started: whoever moved
first is the built-in root-cause hint - a hint, not causal proof, and the incident
narration says so explicitly.

Because the members' evidence overlaps, each incident also reports its **effective
number of independent signals** (Galwey's estimator): two perfectly correlated
members count as one signal, not two, so a cascade of copies is never mistaken for
independent confirmation.

Two guardrails keep incidents meaningful: two single-point blips never pair (that
is exactly what unrelated noise looks like), and a single-point episode may only
join a longer episode whose span actually contains it.

## 12. Streaming semantics - `tsanomaly.detector`

- **Freeze during episodes**: while an episode is open, the model and its memories
  stop learning - otherwise a two-hour outage would gradually become the new
  definition of normal, and the alert would fade while the problem was still
  happening. (The episode's opening sample is the last thing learned: one anomaly
  counts as one envelope miss; see §6.)
- **Grace window**: a sample is held until one ~2 intervals newer has arrived,
  then processed in timestamp order - so mildly out-of-order delivery produces
  results identical to ordered delivery. A sample arriving later than that cannot
  be slotted back in: it is counted as backfill, never alerted after the fact.
- **Alert lifecycle**: sinks receive `opened` when an episode starts, `escalated`
  the moment its live score crosses the alert threshold - while the problem is
  still happening, not after - and `closed` with the final scored anomaly;
  `data_quality` covers metrics that go silent. A failing sink is isolated: it
  never blocks another sink or detection itself.
- **Determinism**: statistical code never reads the wall clock, and all randomness
  is seeded from stable keys - the same data and configuration always produce
  byte-identical output, so results can be reproduced, diffed, and tested.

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
