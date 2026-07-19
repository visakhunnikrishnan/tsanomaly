"""Episode hysteresis state machine.

Open on the first out-of-envelope sample; close after ``close_after``
consecutive in-envelope samples; a new excursion within ``merge_gap`` samples
of the last close re-opens (merges into) it. Emits lifecycle deltas
(opened/updated/closed) consumed by scoring and, later, alert sinks.
"""

from __future__ import annotations

from tsanomaly.core.compat import dataclass
from typing import Literal

from tsanomaly.core.config import EpisodeConfig
from tsanomaly.core.types import Envelope, Episode, MetricId

EventKind = Literal["opened", "updated", "closed"]


@dataclass(slots=True)
class EpisodeEvent:
    kind: EventKind
    episode: Episode


class EpisodeTracker:
    def __init__(self, metric: MetricId, cfg: EpisodeConfig) -> None:
        self.metric = metric
        self.cfg = cfg
        self.open: Episode | None = None
        self._inside_run = 0
        self._last_closed: Episode | None = None
        self._samples_since_close = 0

    def step(
        self,
        ts: int,
        observed: float,
        env: Envelope,
        z: float,
        outside: bool,
    ) -> list[EpisodeEvent]:
        events: list[EpisodeEvent] = []
        direction: Literal["up", "down"] = "up" if z > 0 else "down"

        if self.open is None:
            self._samples_since_close += 1
            if not outside:
                return events
            merged = (
                self._last_closed is not None
                and self._samples_since_close <= self.cfg.merge_gap
                and self._last_closed.direction in (direction, "both")
            )
            if merged and self._last_closed is not None:
                self.open = self._last_closed
                self.open.end_ts = None
                self._last_closed = None
                kind: EventKind = "updated"
            else:
                self.open = Episode(metric=self.metric, start_ts=ts, direction=direction)
                kind = "opened"
            self._inside_run = 0
            self._append(ts, observed, env, z)
            events.append(EpisodeEvent(kind, self.open))
            return events

        # an episode is open
        self._append(ts, observed, env, z)
        if outside:
            self._inside_run = 0
            if self.open.direction != direction:
                self.open.direction = "both"
            events.append(EpisodeEvent("updated", self.open))
        else:
            self._inside_run += 1
            if self._inside_run >= self.cfg.close_after:
                self._close(ts)
                events.append(EpisodeEvent("closed", self._last_closed))  # type: ignore[arg-type]
            else:
                events.append(EpisodeEvent("updated", self.open))
        return events

    def _append(self, ts: int, observed: float, env: Envelope, z: float) -> None:
        ep = self.open
        assert ep is not None
        if len(ep.points) < self.cfg.max_points:
            ep.points.append((ts, observed, env))
        if abs(z) > abs(ep.peak_z):
            ep.peak_z = z
        ep.integral_z += abs(z)

    def _close(self, now_ts: int) -> None:
        ep = self.open
        assert ep is not None
        # end at the last out-of-envelope sample: trim trailing inside points' time
        n_trailing = self._inside_run
        if len(ep.points) > n_trailing:
            ep.end_ts = ep.points[-(n_trailing + 1)][0]
        else:
            ep.end_ts = now_ts
        self.open = None
        self._last_closed = ep
        self._samples_since_close = 0
        self._inside_run = 0

    @property
    def open_and_outside(self) -> bool:
        """Open episode whose latest sample is still out of envelope -- the
        deviation is ongoing (regime resolution requires this; an episode
        already returning to normal is an anomaly, not a new normal)."""
        return self.open is not None and self._inside_run == 0

    def clear_merge(self) -> None:
        """Forget the last closed episode so nothing merges into it (used
        after a regime re-anchor: the world restarted, the episode is done)."""
        self._last_closed = None
        self._samples_since_close = 0

    def force_close(self, now_ts: int) -> Episode | None:
        """Close any open episode (large gap / shutdown); returns it if one existed."""
        if self.open is None:
            return None
        self.open.end_ts = self.open.points[-1][0] if self.open.points else now_ts
        ep = self.open
        self.open = None
        self._last_closed = ep
        self._samples_since_close = 0
        return ep
