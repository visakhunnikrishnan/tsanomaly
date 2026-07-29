"""Configuration tree.

Three layers: built-in defaults -> tsanomaly.toml -> per-call overrides.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from tsanomaly.core.errors import ConfigError


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EnvelopeConfig(_Section):
    target_coverage: float = Field(0.995, gt=0.5, lt=1.0)  # fraction of normal points inside the envelope
    aci_gamma: float = Field(0.02, gt=0.0, lt=0.5)  # ACI step size
    reservoir: int = Field(512, ge=32)  # conformal residual reservoir
    # An envelope-breaking magnitude waits this many samples before joining
    # the learned history: anomalies closer together than this are all judged
    # against the same pre-anomaly normal.
    absorb_delay: int = Field(64, ge=0)


class EpisodeConfig(_Section):
    close_after: int = Field(3, ge=1)  # consecutive in-envelope samples to close
    merge_gap: int = Field(3, ge=0)  # samples between episodes that merge
    max_points: int = Field(5000, ge=10)  # bounded episode point buffer


class SeasonConfig(_Section):
    max_components: int = Field(2, ge=0)  # max simultaneous seasonal components
    strength_floor: float = Field(0.3, ge=0.0, le=1.0)  # Hyndman F_s floor
    n_candidates: int = Field(8, ge=1)  # top-K periodogram peaks
    null_shuffles: int = Field(100, ge=10)  # block-permutation null size
    null_quantile: float = Field(0.99, gt=0.5, lt=1.0)
    min_cycles: float = Field(2.0, ge=1.5)  # data must span >= this many periods


class PreprocessConfig(_Section):
    hampel_k: float = Field(6.0, gt=0.0)  # rolling median +/- k*MAD outlier threshold
    hampel_window: int = Field(25, ge=5)
    large_gap_intervals: int = Field(10, ge=2)  # gap > this*interval splits segments


class ScoreConfig(_Section):
    min_alert_score: float = Field(70.0, ge=0.0, le=100.0)
    log10_full_scale: float = Field(6.0, gt=0.0)  # p=1e-6 -> score 100
    noise_halfsat: float = Field(5.0, gt=0.0)  # episodes/week at which the noise penalty reaches half its cap
    # Episodes below this score are the envelope's *expected* exceedances (a
    # calibrated 99.5% envelope emits ~0.5% of points by design); they are
    # tallied in diagnostics, never emitted as anomalies. Not a silent cap:
    # the count is always reported.
    report_floor: float = Field(40.0, ge=0.0, le=100.0)


class RegimeConfig(_Section):
    min_samples: int = Field(24, ge=4)  # stationary samples before a shift becomes a re-anchor
    cooldown_samples: int = Field(64, ge=0)  # post-re-anchor samples with warm-up-damped scores


class WarmupConfig(_Section):
    min_points: int = Field(64, ge=8)  # minimum points before scores are undamped
    damp: float = Field(0.5, gt=0.0, le=1.0)


class StreamConfig(_Section):
    grace_intervals: int = Field(2, ge=0)  # out-of-order tolerance, in sampling intervals


class DetectorConfig(_Section):
    budget: str = "cheap"  # cheap | balanced | thorough (gates model registry)
    envelope: EnvelopeConfig = EnvelopeConfig()
    episodes: EpisodeConfig = EpisodeConfig()
    season: SeasonConfig = SeasonConfig()
    preprocess: PreprocessConfig = PreprocessConfig()
    score: ScoreConfig = ScoreConfig()
    regime: RegimeConfig = RegimeConfig()
    warmup: WarmupConfig = WarmupConfig()
    stream: StreamConfig = StreamConfig()

    def config_hash(self) -> str:
        blob = json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    @classmethod
    def load(
        cls,
        toml_path: str | Path | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> "DetectorConfig":
        """Resolve defaults -> toml file -> overrides."""
        data: dict[str, Any] = {}
        if toml_path is not None:
            try:
                import tomllib  # Python 3.11+
            except ImportError:  # pragma: no cover - Python 3.10
                try:
                    import tomli as tomllib  # type: ignore[no-redef]
                except ImportError as exc:
                    raise ConfigError(
                        "reading TOML config on Python 3.10 requires `pip install tomli`"
                    ) from exc

            p = Path(toml_path)
            if not p.exists():
                raise ConfigError(f"config file not found: {p}")
            data = tomllib.loads(p.read_text(encoding="utf-8"))
        if overrides:
            data = _deep_merge(data, overrides)
        try:
            return cls.model_validate(data)
        except Exception as exc:  # pydantic ValidationError -> our error type
            raise ConfigError(str(exc)) from exc


def _deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out
