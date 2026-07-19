"""Reusable matplotlib helpers for tsanomaly charts.

Copy this file into your own project as a starting point for dashboards. The
palette and drawing rules match the images in the README: a vivid blue observed
line inside a soft periwinkle "envelope", score-100 anomalous stretches painted
red on the line, lower-score ones in a softer amber.

"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # render without a display; harmless when one exists

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = {
    "line": "#2e6ff0",        # observed
    "band": "#2e6ff0",        # envelope fill (drawn at low alpha)
    "band_alpha": 0.16,
    "expected": "#9aa3af",    # dashed expected line
    "anomaly": "#e2492c",     # score-100 stretches / points (red)
    "anomaly_minor": "#f3b25a",  # lower-score stretches (amber)
    "ink": "#17355e",         # headings
    "ink2": "#5b6675",        # secondary text
    "grid": "#eaedf2",
    "bg": "#ffffff",
}


def to_dt(ts_ns) -> np.ndarray:
    """Epoch-nanosecond timestamps -> matplotlib-friendly datetimes."""
    return pd.to_datetime(np.asarray(ts_ns, dtype=np.int64)).to_pydatetime()


def style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(PALETTE["bg"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#ccd3dc")
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=PALETTE["ink2"], labelsize=9)
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def plot_detection(ax, envelopes, anomalies=None, title=None, show_minor=True):
    """Draw one metric's envelope chart.

    Parameters
    ----------
    ax : matplotlib Axes
    envelopes : list of dicts from ``Detector.detect(..., collect_envelopes=True)``
        via ``result.envelopes[metric_key]`` - each entry carries
        ``ts, observed, expected, lo, hi, outside``.
    anomalies : optional list of Anomaly for this metric; score-100 episodes are
        painted red, lower-score ones in a soft amber; episodes at alert
        strength (score >= 70) carry their score as a label.
    title : optional axes title (metric name).
    show_minor : set False to draw only score-100 episodes and leave everything
        else blue.
    """
    ts_ns = np.array([e["ts"] for e in envelopes], dtype=np.int64)
    ts = to_dt(ts_ns)
    observed = np.array([e["observed"] for e in envelopes], dtype=float)
    expected = np.array([e["expected"] for e in envelopes], dtype=float)
    lo = np.array([e["lo"] for e in envelopes], dtype=float)
    hi = np.array([e["hi"] for e in envelopes], dtype=float)
    outside = np.array([bool(e["outside"]) for e in envelopes])

    style_axis(ax)
    ax.fill_between(ts, lo, hi, color=PALETTE["band"], alpha=PALETTE["band_alpha"],
                    linewidth=0, label="99.5% envelope")
    ax.plot(ts, expected, color=PALETTE["expected"], linewidth=1.1,
            linestyle=(0, (5, 4)), label="expected")
    ax.plot(ts, observed, color=PALETTE["line"], linewidth=1.6, label="observed")

    anomalies = list(anomalies or [])
    major = [a for a in anomalies if a.score >= 99.5]

    def _in_windows(alist):
        m = np.zeros(len(ts_ns), dtype=bool)
        for a in alist:
            end = a.episode.end_ts or a.episode.start_ts
            m |= (ts_ns >= a.episode.start_ts) & (ts_ns <= end)
        return m

    # red = stretches inside score-100 episodes, amber = other envelope exits
    major_mask = outside & _in_windows(major)
    minor_mask = (outside & ~major_mask) if show_minor else np.zeros_like(outside)
    for mask, color, lw, ms, label in (
        (minor_mask, PALETTE["anomaly_minor"], 2.0, 3.4, "lower-score anomaly"),
        (major_mask, PALETTE["anomaly"], 2.2, 4.0, "anomaly (score 100)"),
    ):
        if not mask.any():
            continue
        ax.plot(ts, np.where(_stretch_mask(mask), observed, np.nan), color=color,
                linewidth=lw, label=label, solid_capstyle="round")
        ax.plot(np.array(ts)[mask], observed[mask], "o", color=color,
                markersize=ms, markeredgecolor="white", markeredgewidth=0.8)

    span_ns = max(int(ts_ns[-1] - ts_ns[0]), 1) if len(ts_ns) else 1
    last_label_x = -1.0
    for a in sorted(anomalies, key=lambda a: a.episode.start_ts):
        is_major = a.score >= 99.5
        if not is_major and not show_minor:
            continue
        t0 = pd.to_datetime(a.episode.start_ts)
        t1 = pd.to_datetime(a.episode.end_ts or a.episode.start_ts)
        color = PALETTE["anomaly"] if is_major else PALETTE["anomaly_minor"]
        ax.axvspan(t0, t1, color=color, alpha=0.07 if is_major else 0.05, zorder=0)
        # label episodes at alert strength (score >= 70), skipping collisions
        mid_x = (a.episode.start_ts + (a.episode.end_ts or a.episode.start_ts)) / 2
        xfrac = (mid_x - ts_ns[0]) / span_ns if len(ts_ns) else 0.0
        if (is_major or a.score >= 70) and xfrac - last_label_x >= 0.06:
            ax.text(t0 + (t1 - t0) / 2, ax.get_ylim()[1], f"score {a.score:.0f}",
                    ha="center", va="top", fontsize=8.5, fontweight="bold",
                    color=color)
            last_label_x = xfrac

    if title:
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold",
                     color=PALETTE["ink"], pad=10)


def _stretch_mask(outside: np.ndarray) -> np.ndarray:
    """Extend each outside-run by one sample on each side so the orange line
    connects to the blue line instead of floating."""
    mask = outside.copy()
    mask[:-1] |= outside[1:]
    mask[1:] |= outside[:-1]
    return mask


def add_legend(ax) -> None:
    ax.legend(loc="upper left", frameon=False, fontsize=8.5,
              labelcolor=PALETTE["ink2"], ncols=4)


def finish(fig, path: str, caption: str | None = None) -> None:
    """Apply the shared figure style and save."""
    fig.patch.set_facecolor(PALETTE["bg"])
    if caption:
        fig.text(0.005, 0.005, caption, fontsize=8, color=PALETTE["ink2"], ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor=PALETTE["bg"])
    print(f"saved {path}")
