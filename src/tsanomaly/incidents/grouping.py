"""Incident formation.

Concurrent episodes on *different* metrics whose overlap beats chance are
clustered (union-find) into one Incident. Members are ordered by episode start
-- whoever moved first leads, with the lag attached: the built-in root-cause
hint (a hint, not causal certainty). Narration states shared
dimensions, the leader, per-member lags, and the evidence type; the effective
number of independent signals (Galwey) is reported so correlated members are
never double-counted.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from tsanomaly.core.types import Anomaly, Incident
from tsanomaly.relate.coanomaly import CoEdge, episode_span, overlap_edge
from tsanomaly.relate.efftests import effective_tests

_CHANCE_MAX = 0.05  # overlap must be at least this unlikely by chance


def form_incidents(
    anomalies: list[Anomaly],
    window_ns: int,
    slack_intervals: int = 2,
    min_score: float = 0.0,
) -> tuple[list[Anomaly], list[Incident]]:
    """Return (anomalies with incident_id attached, incidents).

    Only anomalies scoring at least ``min_score`` can become incident members.
    """
    n = len(anomalies)
    if n < 2:
        return anomalies, []
    eligible = {i for i, a in enumerate(anomalies) if a.score >= min_score}

    def interval_of(a: Anomaly) -> int:
        return int(a.provenance.profile.get("interval_ns", 60_000_000_000))

    # pairwise co-anomaly edges between different metrics
    edges: dict[tuple[int, int], CoEdge] = {}
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        parent[find(i)] = find(j)

    for i in range(n):
        for j in range(i + 1, n):
            if i not in eligible or j not in eligible:
                continue
            a, b = anomalies[i], anomalies[j]
            if a.metric == b.metric:
                continue
            interval = max(interval_of(a), interval_of(b))
            slack = slack_intervals * interval
            edge = overlap_edge(a.episode, b.episode, window_ns, slack, interval)
            if edge is not None and edge.chance_p <= _CHANCE_MAX:
                edges[(i, j)] = edge
                union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    incidents: list[Incident] = []
    out = list(anomalies)
    inc_num = 0
    for members_idx in sorted(groups.values(), key=lambda g: anomalies[g[0]].episode.start_ts):
        if len(members_idx) < 2:
            continue
        inc_num += 1
        inc_id = f"inc-{inc_num}"
        members_idx.sort(key=lambda i: anomalies[i].episode.start_ts)
        members = [anomalies[i] for i in members_idx]
        leader = members[0]

        # weight matrix -> effective independent signals
        k = len(members)
        corr = np.eye(k)
        chance_ps = []
        for a_pos in range(k):
            for b_pos in range(a_pos + 1, k):
                gi, gj = members_idx[a_pos], members_idx[b_pos]
                e = edges.get((min(gi, gj), max(gi, gj)))
                w = e.weight if e else 0.0
                corr[a_pos, b_pos] = corr[b_pos, a_pos] = w
                if e:
                    chance_ps.append(e.chance_p)
        m_eff = round(effective_tests(corr), 2)

        shared = _shared_dimensions(members)
        started = leader.episode.start_ts
        ended_candidates = [episode_span(m.episode)[1] for m in members]
        member_facts = [
            {
                "metric": m.metric.key(),
                "score": m.score,
                "start_ts": m.episode.start_ts,
                "end_ts": m.episode.end_ts,
                "lag_ns": m.episode.start_ts - started,
                "leader": m is leader,
            }
            for m in members
        ]
        narration = {
            "text": _narrate(members, shared, chance_ps),
            "leader": leader.metric.key(),
            "members": member_facts,
            "shared_dimensions": shared,
            "m_eff": m_eff,
            "evidence": "co-anomaly (concurrent episodes)",
            "chance_p": max(chance_ps) if chance_ps else None,
        }
        for i in members_idx:
            out[i] = replace(anomalies[i], incident_id=inc_id)
        tagged = [out[i] for i in members_idx]
        incidents.append(
            Incident(
                id=inc_id,
                members=tuple(tagged),
                aggregate=max(tagged, key=lambda m: m.score).breakdown,
                narration=narration,
                started_ts=started,
                ended_ts=max(ended_candidates),
            )
        )
    return out, incidents


def _shared_dimensions(members: list[Anomaly]) -> dict[str, str]:
    sets = [set(m.metric.dimensions) for m in members]
    common = set.intersection(*sets) if sets else set()
    return dict(sorted(common))


def _fmt_lag(lag_ns: int) -> str:
    minutes = lag_ns / 60e9
    return f"+{minutes:.0f} min" if minutes < 120 else f"+{minutes / 60:.1f} h"


def _narrate(members: list[Anomaly], shared: dict[str, str], chance_ps: list[float]) -> str:
    leader = members[0]
    n_metrics = len({m.metric.key() for m in members})
    if n_metrics == len(members):
        parts = [f"{len(members)} metrics anomalous in the same window."]
    else:
        parts = [
            f"{len(members)} anomalies across {n_metrics} metrics in the same window."
        ]
    followers = [
        f"{m.metric.key()} followed {_fmt_lag(m.episode.start_ts - leader.episode.start_ts)}"
        for m in members[1:]
    ]
    if len(followers) > 4:  # summarize large cascades instead of listing all
        max_lag = _fmt_lag(members[-1].episode.start_ts - leader.episode.start_ts)
        parts.append(
            f"{leader.metric.key()} moved first; " + "; ".join(followers[:3])
            + f"; and {len(followers) - 3} more followed within {max_lag}."
        )
    else:
        parts.append(f"{leader.metric.key()} moved first; " + "; ".join(followers) + ".")
    if shared:
        dims = ", ".join(f"{k}={v}" for k, v in shared.items())
        parts.append(f"All members share {dims}.")
    if chance_ps:
        parts.append(
            f"Linked by concurrent anomalies (chance overlap p<={max(chance_ps):.2f}); "
            "lead/lag order is a root-cause hint, not causal proof."
        )
    return " ".join(parts)
