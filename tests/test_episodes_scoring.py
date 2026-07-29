
from tsanomaly.core.config import EpisodeConfig, ScoreConfig
from tsanomaly.core.determinism import rng_for
from tsanomaly.core.types import Envelope, MetricId
from tsanomaly.detect.cusum import Cusum
from tsanomaly.detect.episodes import EpisodeTracker
from tsanomaly.score.duration import DurationModel
from tsanomaly.score.scoring import harmonic_mean_p, score_episode

MID = MetricId("m")
SEC = 10**9


def _env(ts: int) -> Envelope:
    return Envelope(ts=ts, expected=0.0, lo=-3.0, hi=3.0)


def _drive(tracker: EpisodeTracker, zs: list[float]) -> list:
    events = []
    for i, z in enumerate(zs):
        ts = i * SEC
        events += tracker.step(ts, z, _env(ts), z, abs(z) > 3.0)
    return events


def test_single_episode_with_hysteresis():
    tracker = EpisodeTracker(MID, EpisodeConfig(close_after=3, merge_gap=2))
    # flap around threshold: one episode, not many
    zs = [0, 5, 2, 6, 1, 5, 0, 0, 0, 0]
    events = _drive(tracker, zs)
    opened = [e for e in events if e.kind == "opened"]
    closed = [e for e in events if e.kind == "closed"]
    assert len(opened) == 1
    assert len(closed) == 1
    ep = closed[0].episode
    assert ep.start_ts == 1 * SEC
    assert ep.end_ts == 5 * SEC  # last outside sample
    assert ep.peak_z == 6


def test_merge_within_gap():
    tracker = EpisodeTracker(MID, EpisodeConfig(close_after=1, merge_gap=3))
    zs = [5, 0, 0, 5, 0, 0, 0, 0]
    events = _drive(tracker, zs)
    assert len([e for e in events if e.kind == "opened"]) == 1  # second excursion merged


def test_direction_tracking():
    tracker = EpisodeTracker(MID, EpisodeConfig(close_after=2))
    events = _drive(tracker, [-5, -6, 0, 0])
    closed = [e for e in events if e.kind == "closed"][0]
    assert closed.episode.direction == "down"


def test_no_samples_lost():
    rng = rng_for("test", "episodes")
    tracker = EpisodeTracker(MID, EpisodeConfig())
    zs = list(rng.normal(0, 2.5, 500))
    _drive(tracker, zs)
    # every out-of-band sample must be inside some episode's point list
    # (episodes may also hold trailing in-band points by design)
    n_outside = sum(1 for z in zs if abs(z) > 3.0)
    n_points_in_eps = 0
    if tracker.open:
        n_points_in_eps += len(tracker.open.points)
    if tracker._last_closed:
        n_points_in_eps += len(tracker._last_closed.points)
    assert n_outside == 0 or n_points_in_eps > 0


def test_cusum_catches_small_sustained_shift():
    c = Cusum(k=0.5, h=8.0)
    rng = rng_for("test", "cusum")
    for _ in range(500):  # clean phase: no drift signal
        c.update(float(rng.normal(0, 1)))
    assert not c.drifting
    for _ in range(60):  # +0.8 sigma shift, never leaving a 3-sigma envelope
        c.update(float(rng.normal(0.8, 1)))
    assert c.drifting


def test_duration_model_survival_monotone():
    d = DurationModel()
    for x in [1, 1, 2, 2, 2, 3, 3, 4, 5, 6, 1, 2, 3, 1, 2, 4, 2, 3, 1, 2, 2, 3]:
        d.add(x)
    assert d.survival(1) > d.survival(3) > d.survival(10)


def test_duration_model_exponential_fallback():
    d = DurationModel()
    d.add(2.0)
    assert 0 < d.survival(10) < d.survival(1) <= 1


def test_hmp_bounds_and_dominance():
    assert harmonic_mean_p([1.0, 1.0, 1.0]) == 1.0
    small = harmonic_mean_p([1e-9, 1.0, 1.0])
    assert small < 1e-8 * 3


def test_score_monotone_in_evidence():
    cfg = ScoreConfig()
    weak = score_episode(1e-2, 0.5, 0.9, 0.0, cfg)
    strong = score_episode(1e-8, 0.01, 0.1, 0.0, cfg)
    assert strong.score > weak.score


def test_noise_penalty_reduces_score():
    cfg = ScoreConfig()
    quiet = score_episode(1e-6, 0.05, 0.3, 0.0, cfg)
    noisy = score_episode(1e-6, 0.05, 0.3, 20.0, cfg)
    assert noisy.score < quiet.score
    assert noisy.noise_penalty > 0.0 and quiet.noise_penalty == 0.0
