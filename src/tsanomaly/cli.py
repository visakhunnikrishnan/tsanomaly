"""Command line: ``tsanomaly detect`` and ``tsanomaly backtest``.

Thin wrappers over the library API for CSV files in any shape ``fit()``
accepts (long metric/ts/value or wide with a datetime index).
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from tsanomaly import Detector, __version__
from tsanomaly.core.errors import ConfigError


def _read(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        raise SystemExit(f"tsanomaly: cannot read {path!r}: {exc}") from exc


def _detector(args: argparse.Namespace) -> Detector:
    overrides: dict = {}
    if args.budget is not None:
        overrides["budget"] = args.budget
    if args.coverage is not None:
        overrides["envelope"] = {"target_coverage": args.coverage}
    if args.report_floor is not None:
        overrides["score"] = {"report_floor": args.report_floor}
    try:
        return Detector.auto(**overrides)
    except ConfigError as exc:
        raise SystemExit(f"tsanomaly: invalid option: {exc}") from exc


def _detect(args: argparse.Namespace) -> int:
    df = _read(args.file)
    result = _detector(args).fit_detect(df, split=args.split, assume_tz=args.assume_tz)
    alerts = result.alerts(min_score=args.min_score)
    if args.json:
        print(result.to_json())
    else:
        print(result.summary())
        for anomaly in alerts:
            print()
            print(anomaly.explain().headline)
    if args.fail_on_alert and alerts:
        return 1
    return 0


def _backtest(args: argparse.Namespace) -> int:
    from tsanomaly.io.frames import to_series_map

    df = _read(args.file)
    all_ts = sorted(
        int(t)
        for ts, _ in to_series_map(df, assume_tz=args.assume_tz).values()
        for t in ts
    )
    if len(all_ts) < 32:
        raise SystemExit("tsanomaly: not enough data to backtest (need >= 32 samples)")
    origins = [0.5 + 0.5 * k / args.windows for k in range(args.windows + 1)]
    bounds = [all_ts[min(len(all_ts) - 1, int(q * (len(all_ts) - 1)))] for q in origins]

    rows = []
    for lo, hi_ts in zip(origins[:-1], bounds[1:]):
        result = _detector(args).fit_detect(df, split=lo, assume_tz=args.assume_tz)
        anomalies = [a for a in result.anomalies if a.episode.start_ts <= hi_ts]
        rows.append({
            "fit_fraction": round(lo, 3),
            "anomalies": len(anomalies),
            "alerts": sum(1 for a in anomalies if a.score >= args.min_score),
        })
    total_alerts = sum(r["alerts"] for r in rows)
    if args.json:
        import json

        print(json.dumps({"windows": rows, "total_alerts": total_alerts}))
        return 0
    for r in rows:
        print(f"fit on first {r['fit_fraction']:.0%}: "
              f"{r['anomalies']} anomalies, {r['alerts']} alerts >= {args.min_score:.0f}")
    print(f"total alerts across {args.windows} windows: {total_alerts}")
    return 0


def main(argv: list[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("file", help="CSV: long (metric,ts,value) or wide format")
    common.add_argument("--min-score", type=float, default=70.0,
                        help="score at which an anomaly counts as an alert (default 70)")
    common.add_argument("--assume-tz", default="UTC",
                        help="timezone for naive timestamps (default UTC)")
    common.add_argument("--budget", choices=("cheap", "balanced", "thorough"), default=None,
                        help="model-selection effort (default cheap)")
    common.add_argument("--coverage", type=float, default=None,
                        help="envelope target coverage, e.g. 0.995 (default 0.995)")
    common.add_argument("--report-floor", type=float, default=None,
                        help="episodes scoring below this are counted as noise, "
                             "not reported (default 25)")
    common.add_argument("--json", action="store_true", help="machine-readable output")

    parser = argparse.ArgumentParser(
        prog="tsanomaly",
        description="Autonomous, explainable anomaly detection on time-series CSVs.",
    )
    parser.add_argument("--version", action="version", version=f"tsanomaly {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_detect = sub.add_parser("detect", parents=[common],
                              help="find and explain anomalies in a CSV")
    p_detect.add_argument("--split", type=float, default=0.7,
                          help="fraction of the file to learn from (default 0.7)")
    p_detect.add_argument("--fail-on-alert", action="store_true",
                          help="exit 1 if any alert >= --min-score fires (for cron/CI)")
    p_detect.set_defaults(func=_detect)

    p_back = sub.add_parser(
        "backtest", parents=[common],
        help="alert rate the detector would have produced on this history",
    )
    p_back.add_argument("--windows", type=int, default=3,
                        help="rolling evaluation windows over the last half (default 3)")
    p_back.set_defaults(func=_backtest)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
