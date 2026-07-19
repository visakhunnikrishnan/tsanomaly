"""Event ingestion + deploy annotation.

Events (deploys, campaigns, holidays) are ingested with attribute + span; an
episode starting shortly after an event gets a suspected-cause annotation in
its explanation. Learning each event's numeric influence on the baseline is a
planned extension; for now events annotate explanations and never adjust the
envelope.
"""

from __future__ import annotations

from dataclasses import field
from tsanomaly.core.compat import dataclass

_DEFAULT_WINDOW_NS = 2 * 3600 * 10**9  # look back 2 h for a suspected cause


@dataclass(frozen=True, slots=True)
class EventRecord:
    attr: str
    start_ts: int
    end_ts: int | None = None


@dataclass(slots=True)
class EventStore:
    events: list[EventRecord] = field(default_factory=list)

    def ingest(self, records: list[dict]) -> None:
        for r in records:
            self.events.append(
                EventRecord(str(r["attr"]), int(r["start"]), int(r["end"]) if r.get("end") else None)
            )

    def suspected_cause(self, episode_start_ts: int, window_ns: int = _DEFAULT_WINDOW_NS) -> str | None:
        best: EventRecord | None = None
        for ev in self.events:
            if 0 <= episode_start_ts - ev.start_ts <= window_ns:
                if best is None or ev.start_ts > best.start_ts:
                    best = ev
        if best is None:
            return None
        mins = (episode_start_ts - best.start_ts) / 60e9
        return f"started {mins:.0f} min after event '{best.attr}' - suspected cause"
