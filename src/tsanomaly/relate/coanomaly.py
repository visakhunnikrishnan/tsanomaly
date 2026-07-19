"""Co-anomaly evidence.

Metrics whose episodes overlap in time far more than chance predicts are
related *right now*, whatever their historical correlation. Each qualifying
pair gets an edge carrying: a weight (overlap fraction), the **lag** between
episode starts -- the "who moved first" root-cause hint -- and the chance
probability that independent metrics would overlap like this. Edges are
labeled with their evidence type so the explanation never overstates what is
known.
"""

from __future__ import annotations

from tsanomaly.core.compat import dataclass

from tsanomaly.core.types import Episode


@dataclass(frozen=True, slots=True)
class CoEdge:
    weight: float  # overlap fraction in (0, 1]
    lag_ns: int  # positive: episode A started first (A leads B)
    chance_p: float  # P(this overlap | independent metrics), conservative


def episode_span(ep: Episode) -> tuple[int, int]:
    end = ep.end_ts if ep.end_ts is not None else (ep.points[-1][0] if ep.points else ep.start_ts)
    return ep.start_ts, max(end, ep.start_ts)


def overlap_edge(
    ep_a: Episode,
    ep_b: Episode,
    window_ns: int,
    slack_ns: int,
    interval_ns: int,
) -> CoEdge | None:
    """Edge between two episodes of *different* metrics if their (slack-padded)
    spans overlap; None otherwise.

    Membership rules (keep incidents meaningful, not noise-chained):
    - two single-point episodes never pair -- two marginal exceedances landing
      near each other is exactly what independent noise does;
    - a single-point episode may join only a multi-point episode whose
      (slack-padded) span actually contains it.
    """
    a0, a1 = episode_span(ep_a)
    b0, b1 = episode_span(ep_b)
    dur_a, dur_b = a1 - a0, b1 - b0
    singleton_a, singleton_b = dur_a < interval_ns, dur_b < interval_ns
    if singleton_a and singleton_b:
        return None
    ov = min(a1, b1) - max(a0, b0) + slack_ns
    if ov <= 0:
        return None
    # Chance an independently-placed episode of dur_b overlaps ep_a within the
    # observation window (uniform placement, conservative).
    chance = min(1.0, (dur_a + dur_b + 2 * slack_ns) / max(window_ns, 1))
    weight = max(0.05, min(1.0, ov / (min(dur_a, dur_b) + slack_ns)))
    return CoEdge(weight=round(weight, 3), lag_ns=b0 - a0, chance_p=round(chance, 4))
