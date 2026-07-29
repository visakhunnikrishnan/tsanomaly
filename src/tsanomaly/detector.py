"""Detector facade: the one pipeline, batch = replayed
streaming.

fit()    -> learn per metric: regularize -> Hampel -> profile -> transform ->
            seasonality -> baseline fit -> calibrator warm-up -> noise-rate
            replay (the training data seeds ACI, the EVT tail, and the
            duration model, so scoring works from episode #1).
detect() -> per-sample O(1) decisions: predict -> conformal envelope ->
            episode machine -> score on close; ongoing episodes are reported
            live with duration-so-far.
update() -> the same per-sample path, incremental (streaming).
"""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import field, replace
from tsanomaly.core.compat import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd

from tsanomaly.calibrate.conformal import ACICalibrator
from tsanomaly.calibrate.evt import TailModel
from tsanomaly.core.config import DetectorConfig
from tsanomaly.core.errors import IngestionError
from tsanomaly.core.result import DetectionResult
from tsanomaly.core.types import (
    Anomaly,
    Envelope,
    Episode,
    EpisodeKind,
    MetricId,
    MetricType,
    Profile,
    SeasonalComponent,
)
from tsanomaly.detect.bocpd import Bocpd
from tsanomaly.detect.cusum import Cusum
from tsanomaly.detect.drift import PageHinkley
from tsanomaly.detect.episodes import EpisodeTracker
from tsanomaly.events.store import EventStore
from tsanomaly.feedback.labels import LabelStore
from tsanomaly.sinks import AlertEvent, AlertSink, dispatch
from tsanomaly.explain.provenance import build_provenance
from tsanomaly.incidents.grouping import form_incidents
from tsanomaly.io.frames import to_series_map
from tsanomaly.models.guard import GuardModel
from tsanomaly.models.robust_baseline import RobustBaseline
from tsanomaly.preprocess import transform as vtransform
from tsanomaly.preprocess.gaps import (
    FLAG_INTERP,
    infer_interval_ns,
    regularize,
    split_segments,
)
from tsanomaly.preprocess.hampel import hampel_flags
from tsanomaly.profile.classifier import profile_series
from tsanomaly.score.duration import DurationModel
from tsanomaly.score.scoring import score_episode
from tsanomaly.season.detector import detect_seasons
from tsanomaly.storage.memory import MemoryStateStore
from tsanomaly.storage.state import MetricState, StateStore

_WEEK_NS = 7 * 86_400 * 10**9
_MODELLED_TYPES = (MetricType.CONTINUOUS, MetricType.COUNT)


@dataclass(slots=True)
class _MetricRuntime:
    metric: MetricId
    profile: Profile
    components: list[SeasonalComponent]
    model: Any  # BaselineModel
    aci: ACICalibrator
    tail: TailModel
    cusum: Cusum
    durations: DurationModel
    tracker: EpisodeTracker
    n_points: int = 0
    last_ts: int = 0
    fitted: bool = False
    training: dict[str, Any] = field(default_factory=dict)
    bocpd: Bocpd = field(default_factory=Bocpd)
    drift: PageHinkley = field(default_factory=PageHinkley)
    pending: list[tuple[int, float]] = field(default_factory=list)  # grace-window reorder buffer
    newest_ts: int = 0
    backfill_dropped: int = 0
    alerted: bool = False
    stalled: bool = False
    nonfinite_dropped: int = 0
    recent_z: deque = field(default_factory=lambda: deque(maxlen=8))
    cooldown_left: int = 0  # post-regime samples with damped scores
    quarantine: list = field(default_factory=list)  # [samples_left, |z|] per crosser


class Detector:
    def __init__(self, config: DetectorConfig | None = None, state: StateStore | None = None):
        self.config = config or DetectorConfig()
        self.store: StateStore = state or MemoryStateStore()
        self._runtimes: dict[MetricId, _MetricRuntime] = {}
        self._suppressed: dict[str, int] = {}  # sub-report-floor episode tally
        self._sinks: list[AlertSink] = []
        self.feedback = LabelStore()  # policy layer -- never touches stats
        self.events = EventStore()

    def add_sink(self, sink: AlertSink) -> None:
        self._sinks.append(sink)

    def priority(self, anomaly: Anomaly) -> tuple[float, str]:
        """Policy priority (feedback-adjusted) beside the untouched score."""
        return self.feedback.priority(anomaly)

    @classmethod
    def auto(cls, state: StateStore | None = None, **overrides: Any) -> "Detector":
        cfg = DetectorConfig.load(overrides=overrides) if overrides else DetectorConfig()
        return cls(cfg, state)

    # ------------------------------------------------------------------ fit

    def fit(self, df: pd.DataFrame, assume_tz: str | None = "UTC") -> "Detector":
        series = to_series_map(df, assume_tz=assume_tz)
        for mid, (ts, vals) in series.items():
            if len(ts) >= 8:
                self._runtimes[mid] = self._fit_metric(mid, ts, vals)
        return self

    def _fit_metric(self, mid: MetricId, ts: np.ndarray, vals: np.ndarray) -> _MetricRuntime:
        cfg = self.config
        interval = infer_interval_ns(ts)
        segs = split_segments(ts, interval, cfg.preprocess.large_gap_intervals)
        # Most recent contiguous segment governs learning;
        # fall back to everything if it is too short.
        seg = segs[-1]
        if seg.stop - seg.start < 16:
            seg = slice(0, len(ts))
        grid_ts, grid_vals, flags = regularize(ts[seg], vals[seg], interval)

        interp = flags == FLAG_INTERP
        # Profile before the outlier scrub: Hampel would strip exactly what
        # classification needs (a binary metric's zeros, a latency tail's skew).
        prof = profile_series(grid_vals[~interp], interval)
        if prof.metric_type in _MODELLED_TYPES:
            hflags = hampel_flags(
                grid_vals, cfg.preprocess.hampel_window, cfg.preprocess.hampel_k
            )
            mask = hflags | interp
        else:
            mask = interp.copy()
        x = np.asarray(vtransform.apply(prof.transform, grid_vals), dtype=np.float64)
        clean = x.copy()
        clean[mask] = np.nan

        components: list[SeasonalComponent] = []
        idx_arrays: list[np.ndarray] = []
        selection_trace: dict[str, Any] = {"selected": "robust_baseline", "method": "default"}
        if prof.metric_type in _MODELLED_TYPES:
            components, idx_arrays = detect_seasons(
                grid_ts, clean, interval, cfg.season, seed_key=mid.key()
            )
            season_lens = [c.season_len for c in components]
            if cfg.budget != "cheap":
                # Tournament by measured forecast skill; trace retained
                # so "why this model" has a numeric answer.
                from tsanomaly.models.selection import select_model

                _, selection_trace = select_model(
                    grid_ts, clean, interval, season_lens, idx_arrays, cfg.budget
                )
            name = selection_trace["selected"]
            if name == "seasonal_naive" and season_lens:
                from tsanomaly.models.seasonal_naive import SeasonalNaive

                model: Any = SeasonalNaive(interval, season_lens[0])
            elif name == "guard":
                model = GuardModel(interval)
            else:
                model = RobustBaseline(interval, season_lens=season_lens, season_indices=idx_arrays)
        else:
            model = GuardModel(interval)
        model.fit(grid_ts, x, mask=mask)

        aci = ACICalibrator(
            cfg.envelope.target_coverage, cfg.envelope.aci_gamma, cfg.envelope.reservoir
        )
        tail = TailModel()
        durations = DurationModel()
        noise_rate = 0.0

        residuals = getattr(model, "fit_residuals_", None)
        scales = getattr(model, "fit_scales_", None)
        if residuals is not None and scales is not None:
            with np.errstate(invalid="ignore", divide="ignore"):
                s = np.abs(residuals) / np.maximum(scales, 1e-12)
            finite = np.isfinite(s)
            aci.warm(s[finite])
            tail.warm(s[finite])
        # Replay: how often would this metric have alarmed under normal
        # operation? -> noise rate + duration-model seed. Skipped for enums:
        # training values are learned categories, not exceedances.
        if (residuals is not None and scales is not None
                and prof.metric_type is not MetricType.ENUM):
            q = aci.halfwidth(1.0)
            outside = finite & (s >= q) & (s > 0)
            # Exceedances during the scale estimate's cold-start convergence
            # are artifacts, not flappiness.
            outside[: max(64, len(outside) // 10)] = False
            n_episodes = 0
            run = 0
            ep_len = 0
            for o in outside:
                if o:
                    if ep_len == 0:
                        n_episodes += 1
                    ep_len += 1
                    run = 0
                elif ep_len > 0:
                    run += 1
                    if run >= cfg.episodes.close_after:
                        durations.add(ep_len)
                        ep_len = 0
                        run = 0
            if ep_len > 0:
                durations.add(ep_len)
            weeks = max(0.2, (grid_ts[-1] - grid_ts[0]) / _WEEK_NS)
            # Noise = episode rate IN EXCESS of what the envelope's nominal
            # miscoverage predicts (a calibrated 99.5% envelope legitimately lets
            # ~0.5% of points out; only the surplus is "this metric is flappy"),
            # with a 2-sigma allowance for sampling noise in that count.
            base = (1.0 - self.config.envelope.target_coverage) * finite.sum()
            expected_eps = base + 2.0 * base**0.5
            noise_rate = round(max(0.0, n_episodes - expected_eps) / weeks, 3)

        prof = replace(prof, noise_rate=noise_rate)
        return _MetricRuntime(
            metric=mid,
            profile=prof,
            components=components,
            model=model,
            aci=aci,
            tail=tail,
            cusum=Cusum(),
            durations=durations,
            tracker=EpisodeTracker(mid, cfg.episodes),
            n_points=len(grid_ts),
            last_ts=int(grid_ts[-1]) if len(grid_ts) else 0,
            fitted=True,
            training={
                "n_points": int(len(grid_ts)),
                "n_masked": int(mask.sum()),
                "window": [int(grid_ts[0]), int(grid_ts[-1])] if len(grid_ts) else None,
                "segments_dropped": len(segs) - 1,
                "model_selection": selection_trace,
            },
        )

    # --------------------------------------------------------------- detect

    def detect(
        self,
        df: pd.DataFrame,
        assume_tz: str | None = "UTC",
        collect_envelopes: bool = False,
    ) -> DetectionResult:
        series = to_series_map(df, assume_tz=assume_tz)
        anomalies: list[Anomaly] = []
        diagnostics: dict[str, Any] = {"metrics": {}}
        envelopes: dict[str, list[dict[str, Any]]] | None = {} if collect_envelopes else None
        for mid, (ts, vals) in series.items():
            rt = self._runtime_for(mid, ts, vals)
            if rt is None:
                diagnostics["metrics"][mid.key()] = {"skipped": "too little data to bootstrap"}
                continue
            env_sink: list[dict[str, Any]] | None = None
            if envelopes is not None:
                env_sink = envelopes.setdefault(mid.key(), [])
            self._suppressed.pop(mid.key(), None)
            for t, v in zip(ts, vals):
                self._step(rt, int(t), float(v), anomalies, env_sink=env_sink)
            if rt.tracker.open is not None:
                self._emit(rt, self._make_anomaly(rt, copy.deepcopy(rt.tracker.open)), anomalies)
            diagnostics["metrics"][mid.key()] = {
                "coverage_error": rt.aci.coverage_error(),
                "n_points": rt.n_points,
                "warmup": rt.n_points < self.config.warmup.min_points,
                "suppressed_noise_episodes": self._suppressed.get(mid.key(), 0),
                "nonfinite_dropped": rt.nonfinite_dropped,
                "drifting": rt.drift.drifting,  # early-refit signal
                "backfill_dropped": rt.backfill_dropped,
            }
        # Incident formation: condense concurrent related episodes into ranked
        # incidents with lead/lag root-cause hints.
        window_ns = 0
        all_ts = [ts for _, (ts, _) in series.items() if len(ts)]
        if all_ts:
            window_ns = int(max(t[-1] for t in all_ts) - min(t[0] for t in all_ts))
        anomalies, incidents = form_incidents(
            anomalies, window_ns, min_score=self.config.score.min_alert_score
        )
        return DetectionResult(
            anomalies=anomalies,
            incidents=incidents,
            diagnostics=diagnostics,
            config_hash=self.config.config_hash(),
            envelopes=envelopes,
        )

    def update(
        self, samples: pd.DataFrame | Iterable[tuple[Any, int, float]], assume_tz: str | None = "UTC"
    ) -> DetectionResult:
        """Streaming entry: same per-sample path as detect(); returns only
        episodes closed by this batch (open ones keep accumulating)."""
        if isinstance(samples, pd.DataFrame):
            series = to_series_map(samples, assume_tz=assume_tz)
        else:
            from tsanomaly.io.dimensions import parse_metric_key

            grouped: dict[MetricId, list[tuple[int, float]]] = {}
            for key, t, v in samples:
                t = int(t)
                if 0 < t < 10**16:
                    # Epoch nanoseconds for any modern date exceed 1e18;
                    # smaller values are seconds/millis/micros and would
                    # silently vanish as ancient backfill.
                    raise IngestionError(
                        f"timestamp {t} looks like seconds/millis/micros; "
                        "update() expects epoch nanoseconds"
                    )
                mid = key if isinstance(key, MetricId) else parse_metric_key(str(key))
                grouped.setdefault(mid, []).append((t, float(v)))
            series = {
                mid: (
                    np.array([t for t, _ in pts], dtype=np.int64),
                    np.array([v for _, v in pts], dtype=np.float64),
                )
                for mid, pts in grouped.items()
            }
        anomalies: list[Anomaly] = []
        for mid, (ts, vals) in series.items():
            rt = self._runtime_for(mid, ts, vals)
            if rt is None:
                continue
            grace_ns = self.config.stream.grace_intervals * rt.profile.interval_ns
            order = np.argsort(ts, kind="stable")
            for i in order:
                t, v = int(ts[i]), float(vals[i])
                if t <= rt.last_ts:
                    # post-window late sample: backfill only, never retro-alerted
                    #
                    rt.backfill_dropped += 1
                    continue
                rt.pending.append((t, v))
                rt.newest_ts = max(rt.newest_ts, t)
            # release everything older than the grace window, in timestamp order
            ready = sorted(s for s in rt.pending if s[0] <= rt.newest_ts - grace_ns)
            rt.pending = [s for s in rt.pending if s[0] > rt.newest_ts - grace_ns]
            for t, v in ready:
                self._step(rt, t, v, anomalies)
        return DetectionResult(
            anomalies=anomalies, diagnostics={}, config_hash=self.config.config_hash()
        )

    def flush(self) -> DetectionResult:
        """Process everything still held in grace-window buffers (shutdown /
        end-of-stream)."""
        anomalies: list[Anomaly] = []
        for rt in self._runtimes.values():
            pend = sorted(rt.pending)
            rt.pending = []
            for t, v in pend:
                self._step(rt, t, v, anomalies)
        return DetectionResult(
            anomalies=anomalies, diagnostics={}, config_hash=self.config.config_hash()
        )

    def check_stalls(self, now_ns: int) -> list[Anomaly]:
        """Heartbeat check: a metric whose
        expected arrivals stopped gets ONE data-quality finding, not value
        anomalies; cleared when data resumes."""
        found: list[Anomaly] = []
        for rt in self._runtimes.values():
            if not rt.fitted or rt.last_ts == 0 or rt.stalled:
                continue
            gap = self.config.preprocess.large_gap_intervals * rt.profile.interval_ns
            if now_ns - rt.last_ts > gap:
                rt.stalled = True
                ep = Episode(
                    metric=rt.metric,
                    start_ts=rt.last_ts + rt.profile.interval_ns,
                    direction="both",
                    kind=EpisodeKind.DATA_QUALITY,
                )
                an = self._make_anomaly(
                    rt, ep, notes=["metric went silent; last observed value was normal"]
                )
                found.append(an)
                if self._sinks:
                    dispatch(self._sinks, AlertEvent("data_quality", an, now_ns))
        return found

    def fit_detect(self, df: pd.DataFrame, split: float = 0.7, assume_tz: str | None = "UTC") -> DetectionResult:
        ts_col = None
        for c in df.columns:
            if str(c).lower() in ("ts", "timestamp", "time", "date", "datetime"):
                ts_col = c
                break
        if ts_col is None:
            raise ValueError("fit_detect needs an explicit timestamp column")
        ts = pd.to_datetime(df[ts_col], errors="raise")
        cutoff = ts.quantile(split)
        self.fit(df[ts <= cutoff], assume_tz=assume_tz)
        return self.detect(df[ts > cutoff], assume_tz=assume_tz)

    # ----------------------------------------------------------- internals

    def _runtime_for(
        self, mid: MetricId, ts: np.ndarray, vals: np.ndarray
    ) -> _MetricRuntime | None:
        rt = self._runtimes.get(mid)
        if rt is not None:
            return rt
        restored = self._restore(mid)
        if restored is not None:
            self._runtimes[mid] = restored
            return restored
        # Unknown metric arriving on the detect path: bootstrap a guard-model
        # runtime in warm-up; it upgrades at next fit().
        if len(ts) < 8:
            return None
        interval = infer_interval_ns(ts)
        prof = profile_series(vals, interval)
        model = GuardModel(interval)
        boot_n = min(len(ts), 8)
        model.fit(ts[:boot_n], np.asarray(vtransform.apply(prof.transform, vals[:boot_n])))
        rt = _MetricRuntime(
            metric=mid,
            profile=prof,
            components=[],
            model=model,
            aci=ACICalibrator(
                self.config.envelope.target_coverage,
                self.config.envelope.aci_gamma,
                self.config.envelope.reservoir,
            ),
            tail=TailModel(),
            cusum=Cusum(),
            durations=DurationModel(),
            tracker=EpisodeTracker(mid, self.config.episodes),
            n_points=0,
            last_ts=0,
            fitted=False,
            training={"bootstrap": True},
        )
        self._runtimes[mid] = rt
        return rt

    def _step(
        self,
        rt: _MetricRuntime,
        ts: int,
        value: float,
        sink: list[Anomaly],
        env_sink: list[dict[str, Any]] | None = None,
    ) -> None:
        cfg = self.config
        interval = rt.profile.interval_ns

        if not np.isfinite(value):
            # A non-finite reading is a data defect, not a measurement; one
            # NaN inside the online model poisons the learned level forever.
            rt.nonfinite_dropped += 1
            return

        # Large ingestion gap: force-close and note it.
        if rt.last_ts and ts - rt.last_ts > cfg.preprocess.large_gap_intervals * interval:
            ep = rt.tracker.force_close(rt.last_ts)
            if ep is not None:
                sink.append(self._make_anomaly(rt, ep, notes=["episode closed by a data gap"]))
            rt.cusum.reset()

        x = float(vtransform.apply(rt.profile.transform, value))
        pf = rt.model.predict_at(ts)
        hw = rt.aci.halfwidth(pf.scale)
        lo_t, hi_t = pf.expected - hw, pf.expected + hw
        z = (x - pf.expected) / pf.scale
        # Boundary-touching deviations are outside (on discrete metrics the
        # quantile IS a data value); zero deviations never are, or zero-width
        # stretches would flag every on-expectation sample.
        outside = abs(x - pf.expected) >= hw and x != pf.expected
        if rt.profile.metric_type is MetricType.ENUM:
            # Category data: only a value outside the learned set is anomalous.
            lo_v, hi_v = rt.profile.value_range
            outside = value < lo_v or value > hi_v

        env = Envelope(
            ts=ts,
            expected=float(vtransform.invert(rt.profile.transform, pf.expected)),
            lo=float(vtransform.invert(rt.profile.transform, lo_t)),
            hi=float(vtransform.invert(rt.profile.transform, hi_t)),
            components={k: round(float(v), 6) for k, v in pf.components.items()},
        )
        if env_sink is not None:
            env_sink.append(
                {
                    "ts": ts,
                    "observed": value,
                    "expected": env.expected,
                    "lo": env.lo,
                    "hi": env.hi,
                    "z": round(z, 4),
                    "outside": bool(outside),
                }
            )
        was_open = rt.tracker.open is not None
        events = rt.tracker.step(ts, value, env, z, outside)

        in_episode = rt.tracker.open is not None
        # Calibration learns up to and INCLUDING the episode-opening sample
        # (one anomaly = one coverage miss); envelope-breaking magnitudes are
        # quarantined for absorb_delay samples so nearby anomalies are judged
        # against the same pre-anomaly normal.
        if not was_open:
            rt.aci.observe(abs(z), outside, learn_score=not outside)
            if outside:
                rt.quarantine.append([cfg.envelope.absorb_delay, abs(z)])
            else:
                rt.tail.observe(abs(z))
        if rt.quarantine:
            for item in rt.quarantine:
                item[0] -= 1
            while rt.quarantine and rt.quarantine[0][0] <= 0:
                _, s = rt.quarantine.pop(0)
                rt.aci.learn_score(s)
                rt.tail.observe(s)
        if not in_episode:
            rt.model.update(ts, x)
            rt.drift.update(abs(z))  # gradual-drift monitor
        rt.cusum.update(z)
        rt.bocpd.update(z)  # regime monitor runs on the full stream
        rt.recent_z.append(z)

        rt.n_points += 1
        rt.last_ts = ts
        rt.stalled = False
        if rt.cooldown_left:
            rt.cooldown_left -= 1

        for ev in events:
            if ev.kind == "opened" and self._sinks:
                rt.alerted = False
                dispatch(
                    self._sinks,
                    AlertEvent("opened", self._make_anomaly(rt, copy.deepcopy(ev.episode)), ts),
                )
            if ev.kind == "closed":
                dur_samples = ev.episode.duration_ns() / interval + 1
                rt.durations.add(dur_samples)
                anomaly = self._make_anomaly(rt, ev.episode)
                self._emit(rt, anomaly, sink)
                if self._sinks and (rt.alerted or anomaly.score >= cfg.score.report_floor):
                    dispatch(self._sinks, AlertEvent("closed", anomaly, ts))
                rt.cusum.reset()
                rt.alerted = False

        open_ep = rt.tracker.open
        if open_ep is not None:
            # Regime resolution: episode age matching BOCPD's MAP run length
            # means the process restarted when the episode began -- a new
            # normal, not an anomaly. Non-seasonal metrics only (on a seasonal
            # one a long plateau is indistinguishable from a calendar effect),
            # and only while stationary at the new level (a decaying transient
            # is a recovering anomaly, not a regime).
            n_open = len(open_ep.points)
            stationary = (
                len(rt.recent_z) == rt.recent_z.maxlen
                and (max(rt.recent_z) - min(rt.recent_z)) < 4.0
            )
            if (
                not rt.components
                and n_open >= cfg.regime.min_samples
                and stationary
                and rt.tracker.open_and_outside
                and rt.bocpd.restarted_at(n_open)
            ):
                ep = rt.tracker.force_close(ts)
                assert ep is not None
                ep.kind = EpisodeKind.REGIME_CHANGE
                self._relearn_after_regime(rt, ep)
                anomaly = self._make_anomaly(
                    rt, ep, notes=["metric moved to a new normal; baseline re-anchored"]
                )
                self._emit(rt, anomaly, sink)
                if self._sinks:
                    dispatch(self._sinks, AlertEvent("closed", anomaly, ts))
                rt.tracker.clear_merge()  # the world restarted; nothing merges back
                rt.cusum.reset()
                rt.alerted = False
                # set after the regime anomaly is scored: cooldown damps only
                # what follows the re-anchor, never the finding itself
                rt.cooldown_left = cfg.regime.cooldown_samples
            elif self._sinks and not rt.alerted:
                # live escalation
                quick = self._quick_score(rt, open_ep, ts)
                if quick >= cfg.score.min_alert_score:
                    rt.alerted = True
                    dispatch(
                        self._sinks,
                        AlertEvent(
                            "escalated", self._make_anomaly(rt, copy.deepcopy(open_ep)), ts
                        ),
                    )

    def _quick_score(self, rt: _MetricRuntime, episode: Episode, now_ts: int) -> float:
        dur = episode.duration_ns(now_ts) / rt.profile.interval_ns + 1
        bd = score_episode(
            rt.tail.tail_p(abs(episode.peak_z)),
            rt.durations.survival(dur),
            rt.cusum.p_shape(),
            rt.profile.noise_rate,
            self.config.score,
            warmup_damp=self.config.warmup.damp
            if rt.n_points < self.config.warmup.min_points or rt.cooldown_left
            else 1.0,
        )
        return bd.score

    def _relearn_after_regime(self, rt: _MetricRuntime, ep: Episode) -> None:
        """Fast relearn: re-anchor the level at the new regime, keep the
        seasonal shape, reset the calibrator's level."""
        pts = ep.points[-min(12, len(ep.points)) :]
        if not pts:
            return
        xs = []
        for t, obs, _env in pts:
            xv = float(vtransform.apply(rt.profile.transform, obs))
            seasonal = rt.model._seasonal_at(t)[0] if isinstance(rt.model, RobustBaseline) else 0.0
            xs.append(xv - seasonal)
        med = float(np.median(xs))
        if isinstance(rt.model, RobustBaseline):
            rt.model.level = med
            rt.model.trend = 0.0
            rt.model.last_ts = pts[-1][0]
        else:
            for t, obs, _env in pts:
                rt.model.update(t, float(vtransform.apply(rt.profile.transform, obs)))
        rt.aci.alpha_t = rt.aci.alpha_target

    def _emit(self, rt: _MetricRuntime, anomaly: Anomaly, sink: list[Anomaly]) -> None:
        """Report floor: sub-floor episodes are the envelope's
        expected exceedances -- tallied, never emitted. Not silent: the count
        lands in diagnostics per metric. Regime changes and data-quality
        findings always report -- they are classifications, not noise.

        The floor scales with warm-up/cooldown damping, or damping would hide
        every early-life finding.

        A merge-reopened episode that closes again SUPERSEDES its earlier
        report (same metric + start): the sink keeps one entry per episode."""
        sink[:] = [
            x for x in sink
            if not (x.metric == anomaly.metric
                    and x.episode.start_ts == anomaly.episode.start_ts)
        ]
        cfg = self.config
        damped = rt.n_points < cfg.warmup.min_points or rt.cooldown_left > 0
        floor = cfg.score.report_floor * (cfg.warmup.damp if damped else 1.0)
        if anomaly.episode.kind is not EpisodeKind.ANOMALY or anomaly.score >= floor:
            sink.append(anomaly)
        else:
            self._suppressed[rt.metric.key()] = self._suppressed.get(rt.metric.key(), 0) + 1

    def _make_anomaly(
        self, rt: _MetricRuntime, episode: Episode, notes: list[str] | None = None
    ) -> Anomaly:
        cfg = self.config
        interval = rt.profile.interval_ns
        now_ts = episode.points[-1][0] if episode.points else episode.start_ts
        dur_samples = episode.duration_ns(now_ts) / interval + 1

        p_mag = rt.tail.tail_p(abs(episode.peak_z))
        p_dur = rt.durations.survival(dur_samples)
        p_shape = rt.cusum.p_shape()
        warm = rt.n_points < cfg.warmup.min_points
        cooling = rt.cooldown_left > 0 and episode.kind is not EpisodeKind.REGIME_CHANGE
        breakdown = score_episode(
            p_mag,
            p_dur,
            p_shape,
            rt.profile.noise_rate,
            cfg.score,
            warmup_damp=cfg.warmup.damp if warm or cooling else 1.0,
        )
        all_notes = list(notes or [])
        cause = self.events.suspected_cause(episode.start_ts)
        if cause:
            all_notes.append(cause)
        if warm:
            all_notes.append(
                f"metric in warm-up ({rt.n_points}/{cfg.warmup.min_points} points); score damped"
            )
        elif cooling:
            all_notes.append(
                "baseline recently re-anchored (regime cooldown); score damped"
            )
        if episode.is_open:
            all_notes.append("episode still open; score uses duration so far")

        model_summary: dict[str, Any] = {}
        if isinstance(rt.model, RobustBaseline):
            model_summary = {
                "level": rt.model.level,
                "trend_per_step": rt.model.trend,
                "sigma": rt.model.sigma,
            }
        prov = build_provenance(
            metric_key=rt.metric.key(),
            model_kind=type(rt.model).__name__,
            model_summary=model_summary,
            profile=rt.profile,
            components=rt.components,
            coverage_error=rt.aci.coverage_error(),
            config_hash=cfg.config_hash(),
            training=rt.training or {},
            notes=all_notes,
        )
        return Anomaly(episode=episode, breakdown=breakdown, provenance=prov)

    # -------------------------------------------------------------- state

    def checkpoint(self) -> None:
        for mid, rt in self._runtimes.items():
            payload = {
                "profile": rt.profile.to_dict(),
                "components": [c.to_dict() for c in rt.components],
                "model": rt.model.state_dict(),
                "aci": rt.aci.state_dict(),
                "tail": rt.tail.state_dict(),
                "cusum": rt.cusum.state_dict(),
                "durations": rt.durations.state_dict(),
                "bocpd": rt.bocpd.state_dict(),
                "drift": rt.drift.state_dict(),
                "n_points": rt.n_points,
                "last_ts": rt.last_ts,
                "fitted": rt.fitted,
                "training": rt.training,
                "cooldown_left": rt.cooldown_left,
                "quarantine": [[int(n), float(s)] for n, s in rt.quarantine],
            }
            self.store.put(mid, MetricState(payload=payload, updated_ts=rt.last_ts))

    def _restore(self, mid: MetricId) -> _MetricRuntime | None:
        state = self.store.get(mid)
        if state is None:
            return None
        p = state.migrated().payload
        model_state = p["model"]
        model: Any
        if model_state["kind"] == "robust_baseline":
            model = RobustBaseline.from_state(model_state)
        elif model_state["kind"] == "seasonal_naive":
            from tsanomaly.models.seasonal_naive import SeasonalNaive

            model = SeasonalNaive.from_state(model_state)
        else:
            model = GuardModel.from_state(model_state)
        return _MetricRuntime(
            metric=mid,
            profile=Profile.from_dict(p["profile"]),
            components=[SeasonalComponent.from_dict(c) for c in p["components"]],
            model=model,
            aci=ACICalibrator.from_state(p["aci"]),
            tail=TailModel.from_state(p["tail"]),
            cusum=Cusum.from_state(p["cusum"]),
            durations=DurationModel.from_state(p["durations"]),
            tracker=EpisodeTracker(mid, self.config.episodes),
            n_points=p["n_points"],
            last_ts=p["last_ts"],
            fitted=p["fitted"],
            training=p.get("training") or {},
            bocpd=Bocpd.from_state(p["bocpd"]) if "bocpd" in p else Bocpd(),
            drift=PageHinkley.from_state(p["drift"]) if "drift" in p else PageHinkley(),
            cooldown_left=p.get("cooldown_left", 0),
            quarantine=[[int(n), float(s)] for n, s in p.get("quarantine", [])],
        )

    def expected(self, metric_key: str, horizon: int = 1) -> list[Envelope]:
        """Expected value and normal range for the next ``horizon`` sampling
        intervals of a fitted metric - the same expected line and calibrated
        envelope that detection itself uses, one :class:`Envelope` per
        upcoming interval starting right after the metric's last seen sample.

        The local trend is extrapolated only a few steps out; beyond that the
        level and seasonal shape carry the prediction, so long horizons
        describe the metric's rhythm rather than a point forecast."""
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        from tsanomaly.io.dimensions import parse_metric_key

        mid = parse_metric_key(metric_key)
        rt = self._runtimes.get(mid)
        if rt is None:
            raise KeyError(f"unknown metric {metric_key!r}")
        interval = rt.profile.interval_ns
        out: list[Envelope] = []
        for k in range(1, horizon + 1):
            ts = rt.last_ts + k * interval
            pf = rt.model.predict_at(ts)
            hw = rt.aci.halfwidth(pf.scale)
            out.append(
                Envelope(
                    ts=ts,
                    expected=float(vtransform.invert(rt.profile.transform, pf.expected)),
                    lo=float(vtransform.invert(rt.profile.transform, pf.expected - hw)),
                    hi=float(vtransform.invert(rt.profile.transform, pf.expected + hw)),
                    components={c: round(float(v), 6) for c, v in pf.components.items()},
                )
            )
        return out

    def model_card(self, metric_key: str) -> dict[str, Any]:
        """Per-metric global explainability."""
        from tsanomaly.io.dimensions import parse_metric_key

        mid = parse_metric_key(metric_key)
        rt = self._runtimes.get(mid)
        if rt is None:
            raise KeyError(f"unknown metric {metric_key!r}")
        return {
            "metric": mid.key(),
            "profile": rt.profile.to_dict(),
            "seasonality": [c.to_dict() for c in rt.components],
            "model": type(rt.model).__name__,
            "noise_rate_per_week": rt.profile.noise_rate,
            "coverage_error": rt.aci.coverage_error(),
            "n_points": rt.n_points,
            "training": rt.training,
        }
