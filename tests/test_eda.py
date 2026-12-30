from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from adsl.cli import app
from adsl.dashboard import data
from adsl.eda import render, write_eda
from adsl.eda_analysis import analyze

NOW = datetime(2026, 1, 1, 12, 0, 0)


def table(rows=600):
    rng = np.random.default_rng(3)
    signal = rng.normal(size=rows)
    y = np.concatenate([np.zeros(3), signal[:-3]]) + rng.normal(scale=0.05, size=rows)
    frame = pd.DataFrame(
        {"ts": pd.date_range("2025-01-01", periods=rows, freq="h"), "signal": signal, "y": y}
    )
    frame["y.SP"] = y
    frame["stuck"] = np.where(np.arange(rows) < 300, signal, 1.0)
    frame["level"] = np.where(np.arange(rows) < 480, 0.0, 10.0) + rng.normal(size=rows)
    return frame.drop(range(100, 130))  # a gap in time


def test_finds_leads_drift_frozen_columns_and_leakage():
    report = analyze(table(), "y", "ts", NOW)
    lead = next(x for x in report.leads if x.name == "signal")
    assert lead.steps_ahead == 3 and lead.best > 0.98 > abs(lead.now)
    assert {e.name: e.reason for e in report.exclude} == {"y.SP": "named after the target"}
    assert [e.name for e in report.unused] == ["stuck"]
    assert report.drift[0].name == "level" and report.drift[0].shift > 5
    assert next(c for c in report.columns if c.name == "stuck").frozen_since == "2025-01-13"
    assert any(p.mean is None for p in report.series)  # the gap stays visible
    assert "## Exclusiones sugeridas" in render(report) and "y.SP" in render(report)
    english = render(report, "en")
    assert "## Suggested exclusions" in english and "Columna" not in english


@pytest.mark.parametrize(("target", "rows"), [("nope", 500), ("y", 80)])
def test_refuses_what_it_cannot_analyse(target, rows):
    with pytest.raises(ValueError):
        analyze(table().head(rows), target, "ts", NOW)


def test_command_writes_a_report_the_dashboard_reads(home, lab, monkeypatch, tmp_path):
    monkeypatch.setenv("ADSL_HOME", str(home))
    table().to_parquet(tmp_path / "part.parquet")
    args = ["eda", "--dataset", str(tmp_path / "part.parquet"), "--target", "y", "--time-column", "ts"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "exclude: ['y.SP']" in result.output

    (found,) = data.explorations(lab)["explorations"]
    assert found["target"] == "y" and data.exploration(lab, found["id"])["rows"] == 570
    assert data.exploration(lab, "..") is None and data.exploration(lab, "20000101-000000") is None


def test_an_earlier_analysis_is_not_overwritten(tmp_path):
    report = analyze(table(), "y", "ts", NOW)
    write_eda(tmp_path, report)
    with pytest.raises(FileExistsError):
        write_eda(tmp_path, report)
