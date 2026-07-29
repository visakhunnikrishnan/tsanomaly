import json

import pandas as pd
import pytest

import tsanomaly
from tsanomaly.cli import main
from conftest import make_seasonal_series


@pytest.fixture()
def csv_with_spike(tmp_path):
    ts, v = make_seasonal_series(days=10, seed_key="cli")
    v = v.copy()
    v[-120:-112] += 150.0
    df = pd.DataFrame({
        "metric": "cli.metric",
        "ts": pd.to_datetime(ts, utc=True).tz_localize(None),  # naive: default --assume-tz path
        "value": v,
    })
    path = tmp_path / "metrics.csv"
    df.to_csv(path, index=False)
    return path


def test_detect_finds_planted_spike(csv_with_spike, capsys):
    assert main(["detect", str(csv_with_spike)]) == 0
    out = capsys.readouterr().out
    assert "anomalies" in out
    assert "cli.metric" in out and "score" in out


def test_detect_accepts_wide_csv(tmp_path, capsys):
    ts, v = make_seasonal_series(days=10, seed_key="cli-wide")
    v = v.copy()
    v[-120:-112] += 150.0
    df = pd.DataFrame({
        "ts": pd.to_datetime(ts, utc=True).tz_localize(None),
        "cpu.total": v,
    })
    path = tmp_path / "wide.csv"
    df.to_csv(path, index=False)
    assert main(["detect", str(path)]) == 0
    out = capsys.readouterr().out
    assert "cpu.total" in out


def test_detect_json_is_machine_readable(csv_with_spike, capsys):
    assert main(["detect", str(csv_with_spike), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["anomalies"]


def test_backtest_reports_alert_rate(csv_with_spike, capsys):
    assert main(["backtest", str(csv_with_spike), "--windows", "2"]) == 0
    out = capsys.readouterr().out
    assert "total alerts across 2 windows" in out
    assert main(["backtest", str(csv_with_spike), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["windows"]) == 3  # default --windows
    assert isinstance(payload["total_alerts"], int)


def test_fail_on_alert_exit_codes(csv_with_spike, capsys):
    assert main(["detect", str(csv_with_spike), "--fail-on-alert"]) == 1
    assert main(["detect", str(csv_with_spike), "--fail-on-alert", "--min-score", "101"]) == 0


def test_tuning_flags_accepted(csv_with_spike, capsys):
    assert main([
        "detect", str(csv_with_spike),
        "--budget", "balanced", "--coverage", "0.99", "--report-floor", "10",
    ]) == 0


def test_invalid_coverage_fails_cleanly(csv_with_spike):
    with pytest.raises(SystemExit) as exc:
        main(["detect", str(csv_with_spike), "--coverage", "1.5"])
    assert "invalid option" in str(exc.value)


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert tsanomaly.__version__ in capsys.readouterr().out


def test_missing_file_fails_cleanly(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["detect", "no-such-file.csv"])
    assert exc.value.code != 0
