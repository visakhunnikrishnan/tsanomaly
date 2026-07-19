"""Season detection orchestrator: candidates -> verify -> peel.

Features: multiple simultaneous seasonalities (iterative peel), calendar
priors treated as candidates only, distribution-free significance testing,
and a full decision trace on every component.
"""

from __future__ import annotations

import numpy as np

from tsanomaly.core.config import SeasonConfig
from tsanomaly.core.determinism import rng_for
from tsanomaly.core.types import SeasonalComponent
from tsanomaly.preprocess.detrend import remove_trend
from tsanomaly.season import acf_verify, indices as sidx, lombscargle
from tsanomaly.season.calendar import CAL_UNITS_NS, snap_to_calendar


def detect_seasons(
    ts_ns: np.ndarray,
    values: np.ndarray,
    interval_ns: int,
    cfg: SeasonConfig,
    seed_key: str = "",
) -> tuple[list[SeasonalComponent], list[np.ndarray]]:
    """Return (components, index_arrays), strongest first.

    ``values`` should already be Hampel-cleaned (flagged points as NaN) and
    transformed; detrending happens here.
    """
    components: list[SeasonalComponent] = []
    index_arrays: list[np.ndarray] = []
    if cfg.max_components == 0 or len(values) < 32:
        return components, index_arrays

    rng = rng_for("season", seed_key)
    span_ns = int(ts_ns[-1] - ts_ns[0])
    min_period_ns = 4 * interval_ns
    max_period_ns = int(span_ns / cfg.min_cycles)
    if max_period_ns <= min_period_ns:
        return components, index_arrays

    work, _, _ = remove_trend(ts_ns, values.astype(np.float64).copy())

    for _ in range(cfg.max_components):
        cands = lombscargle.candidate_periods(
            ts_ns, work, min_period_ns, max_period_ns, top_k=cfg.n_candidates
        )
        # Calendar priors are candidates only, never auto-accepted.
        for unit_ns in CAL_UNITS_NS.values():
            if min_period_ns <= unit_ns <= max_period_ns:
                cands.append((unit_ns, 0.0))

        seen: set[int] = {c.season_len for c in components}
        accepted: list[tuple[float, SeasonalComponent, np.ndarray]] = []
        trace_all: list[dict] = []
        for period_ns, power in cands:
            snapped_ns, unit = snap_to_calendar(period_ns)
            season_len = max(2, round(snapped_ns / interval_ns))
            if season_len in seen or season_len >= len(work) // cfg.min_cycles:
                continue
            seen.add(season_len)
            verdict = acf_verify.verify_period(
                work, season_len, rng, cfg.null_shuffles, cfg.null_quantile
            )
            verdict["periodogram_power"] = round(power, 4)
            verdict["calendar_unit"] = unit
            trace_all.append(verdict)
            if not verdict["accepted"]:
                continue
            idx = sidx.seasonal_indices(ts_ns, work, interval_ns, season_len)
            deseason = sidx.remove_seasonal(ts_ns, work, interval_ns, idx)
            strength = sidx.seasonal_strength(work, deseason)
            verdict["strength"] = round(strength, 4)
            if strength < cfg.strength_floor:
                continue
            comp = SeasonalComponent(
                period_ns=int(season_len * interval_ns),
                season_len=season_len,
                calendar_unit=unit,
                strength=strength,
                confidence=min(1.0, verdict["acf_1p"] / max(verdict["null_threshold"], 1e-6) / 3),
                trace={"verdict": verdict, "considered": trace_all},
            )
            accepted.append((strength, comp, idx))

        if not accepted:
            break
        # Parsimony, ascending-period peel (MSTL-style): a multiple kT always
        # explains at least as much variance as the fundamental T, so raw
        # max-strength would pick harmonics. Instead take the SHORTEST accepted
        # period that carries a meaningful share of the best strength; longer
        # components (e.g. weekly on top of daily) are found on the residual in
        # the next iteration.
        max_strength = max(s for s, _, _ in accepted)
        _, comp, idx = min(
            (c for c in accepted if c[0] >= 0.5 * max_strength),
            key=lambda c: c[1].season_len,
        )
        components.append(comp)
        index_arrays.append(idx)
        work = sidx.remove_seasonal(ts_ns, work, interval_ns, idx)

    return components, index_arrays
