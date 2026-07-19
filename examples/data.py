"""Real datasets for the examples: the Numenta Anomaly Benchmark (NAB) corpus.

NAB is a collection of real-world time series with labeled, known-cause
anomalies - NYC taxi ridership, industrial sensor readings, AWS CloudWatch
metrics, highway traffic, tweet volumes. It is available on Kaggle
(https://www.kaggle.com/datasets/boltzmannbrain/nab) and canonically on GitHub
(https://github.com/numenta/NAB); the files are identical. This helper
downloads individual series (each well under 1 MB) on first use and caches
them in ``examples/data/`` (git-ignored - the data is redistributed under
NAB's own license, so we fetch rather than vendor it).

NAB timestamps are naive local wall-clock; they are treated as UTC here, which
preserves the daily/weekly structure the detector learns.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

RAW_BASE = "https://raw.githubusercontent.com/numenta/NAB/master/data/"

DATASETS = {
    # famous: NYC Marathon, Thanksgiving, Christmas, New Year, Jan 2015 blizzard
    "nyc_taxi": "realKnownCause/nyc_taxi.csv",
    # industrial sensor: planned shutdown, then catastrophic failure (Feb 2014)
    "machine_temperature": "realKnownCause/machine_temperature_system_failure.csv",
    "ambient_temperature": "realKnownCause/ambient_temperature_system_failure.csv",
    "ec2_request_latency": "realKnownCause/ec2_request_latency_system_failure.csv",
    "ec2_cpu": "realAWSCloudwatch/ec2_cpu_utilization_825cc2.csv",
    "elb_requests": "realAWSCloudwatch/elb_request_count_8c0756.csv",
    "ec2_network_in": "realAWSCloudwatch/ec2_network_in_257a54.csv",
    "rds_cpu": "realAWSCloudwatch/rds_cpu_utilization_e47b3b.csv",
    # Twin Cities road network: sensor stations + route travel times; a jam
    # propagates across them with lags
    "traffic_occupancy": "realTraffic/occupancy_t4013.csv",
    "traffic_speed": "realTraffic/speed_t4013.csv",
    "speed_6005": "realTraffic/speed_6005.csv",
    "speed_7578": "realTraffic/speed_7578.csv",
    "occupancy_6005": "realTraffic/occupancy_6005.csv",
    "travel_time_387": "realTraffic/TravelTime_387.csv",
    "travel_time_451": "realTraffic/TravelTime_451.csv",
    "twitter_aapl": "realTweets/Twitter_volume_AAPL.csv",
}

CACHE = Path(__file__).parent / "data"


def fetch(name: str) -> Path:
    """Download one NAB series to the local cache (no-op if already there)."""
    path = CACHE / f"{name}.csv"
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        url = RAW_BASE + DATASETS[name]
        print(f"downloading {name} <- {url}")
        urllib.request.urlretrieve(url, path)
    return path


def load(name: str, metric: str | None = None) -> pd.DataFrame:
    """Load one series as a tsanomaly-ready long frame (metric, ts, value)."""
    raw = pd.read_csv(fetch(name))
    return pd.DataFrame(
        {
            "metric": metric or name,
            "ts": pd.to_datetime(raw["timestamp"]).dt.tz_localize("UTC"),
            "value": raw["value"].astype(float),
        }
    )


def split_by_time(df: pd.DataFrame, cutoff: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split one frame into (before, from) a cutoff timestamp string."""
    edge = pd.Timestamp(cutoff, tz="UTC")
    return df[df["ts"] < edge], df[df["ts"] >= edge]


# ---------------------------------------------------------------------------
# Bosch CNC Machining dataset: real tri-axial accelerometer data (2 kHz) from
# inside a production CNC milling machine. github.com/boschresearch/CNC_Machining
# (Tnani, Feil & Diepold, Procedia CIRP 107, 2022). Machine M01, process OP07:
# 47 machining cycles across five timeframes, four of them labeled anomalous.

CNC_BASE = "https://raw.githubusercontent.com/boschresearch/CNC_Machining/main/data/M01/OP07/"
CNC_CYCLES = {  # timeframe -> (n good files, n bad files); indices are contiguous
    "Feb_2019": (5, 1),
    "Aug_2019": (16, 1),
    "Feb_2020": (4, 0),
    "Feb_2021": (15, 0),
    "Aug_2021": (3, 2),
}
CNC_METRIC = "cnc.vibration_rms{machine=M01,process=OP07}"


def load_cnc(start: str = "2021-01-01") -> tuple[pd.DataFrame, list[dict]]:
    """Per-second vibration RMS across all 47 M01/OP07 machining cycles.

    Downloads the ~12 MB of .h5 files on first use (cached in
    ``examples/data/cnc/``). Each cycle's 2 kHz tri-axial signal is reduced to
    one RMS value per second and the cycles are butted end-to-end on a nominal
    1 Hz clock starting at ``start`` - the corpus records each cycle's
    timeframe (Feb 2019 ... Aug 2021), not wall-clock timestamps.

    Returns ``(frame, cycles)``: a tsanomaly long frame, plus one metadata
    dict per cycle (``ts_start``, ``ts_end``, ``label``, ``timeframe``,
    ``name``) in the same order the samples were laid down. Requires h5py
    (``pip install h5py``).
    """
    try:
        import h5py
    except ImportError as err:
        raise ImportError("the CNC example needs h5py: pip install h5py") from err

    cache = CACHE / "cnc"
    cache.mkdir(parents=True, exist_ok=True)
    entries = []  # (year, month, index, label, timeframe, filename)
    for timeframe, (n_good, n_bad) in CNC_CYCLES.items():
        month, year = timeframe.split("_")
        month_no = {"Feb": 2, "Aug": 8}[month]
        for label, count in (("good", n_good), ("bad", n_bad)):
            for i in range(count):
                name = f"M01_{timeframe}_OP07_{i:03d}.h5"
                entries.append((int(year), month_no, i, label, timeframe, name))
    entries.sort()

    t0 = pd.Timestamp(start, tz="UTC")
    values: list[float] = []
    cycles: list[dict] = []
    for year, month_no, i, label, timeframe, name in entries:
        path = cache / f"{label}__{name}"
        if not path.exists():
            url = f"{CNC_BASE}{label}/{name}"
            print(f"downloading {name} <- {url}")
            urllib.request.urlretrieve(url, path)
        with h5py.File(path) as h:
            arr = h[next(iter(h.keys()))][:].astype(float)
        n_sec = len(arr) // 2000
        rms = np.sqrt((arr[: n_sec * 2000].reshape(n_sec, 2000, 3) ** 2).mean(axis=(1, 2)))
        cycles.append(
            {
                "ts_start": t0 + pd.to_timedelta(len(values), unit="s"),
                "ts_end": t0 + pd.to_timedelta(len(values) + n_sec, unit="s"),
                "label": label,
                "timeframe": timeframe.replace("_", " "),
                "name": name.removesuffix(".h5"),
            }
        )
        values.extend(rms)

    frame = pd.DataFrame(
        {
            "metric": CNC_METRIC,
            "ts": t0 + pd.to_timedelta(range(len(values)), unit="s"),
            "value": values,
        }
    )
    return frame, cycles
