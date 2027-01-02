import dataclasses

import numpy as np
import pandas as pd
import pytest

from adsl.contracts.result import Diagnostics
from adsl.execution.job_types import JobContext
from adsl.jobs.data_quality import quality_warnings
from adsl.jobs.tabular_regression import JOB, Params
from adsl.reporting.language import translate


def context(tmp_path, rows=300, **params):
    rng = np.random.default_rng(1)
    signal = rng.normal(size=rows)
    table = pd.DataFrame(
        {
            "ts": pd.date_range("2026-01-01", periods=rows, freq="h"),
            "signal": signal,
            "y": 3 * signal + rng.normal(scale=0.1, size=rows),
            "label": "text columns are ignored",
        }
    )
    table["y_copy"] = table["y"]
    parts = [tmp_path / "part-0.parquet", tmp_path / "part-1.parquet"]
    table.iloc[rows // 2 :].to_parquet(parts[0])  # out of order on purpose
    table.iloc[: rows // 2].to_parquet(parts[1])
    params = Params(**({"target": "y", "time_column": "ts", "exclude": ["y_*"]} | params))
    return JobContext(params=params, seed=1, work_dir=tmp_path, datasets=tuple(parts))


def test_splits_in_time_order_and_excludes_leaking_columns(tmp_path):
    output = JOB.run(context(tmp_path))
    assert set(output.metrics) == set(JOB.metrics)
    assert output.metrics["r2"] > 0.9 > output.metrics["baseline_r2"]
    assert "180 train / 60 validation / 60 holdout rows, 1 features" in output.summary
    predictions = pd.read_csv(tmp_path / "validation_predictions.csv", parse_dates=["ts"])
    assert predictions["ts"].is_monotonic_increasing
    assert predictions["ts"].iloc[0] == pd.Timestamp("2026-01-08 12:00")


@pytest.mark.parametrize(("changes", "message"), [({"target": "nope"}, "not in the table"), ({}, "too few")])
def test_bad_requests_fail_clearly(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        JOB.run(context(tmp_path, rows=80 if not changes else 300, **changes))


def test_frozen_target_is_refused(tmp_path):
    ctx = context(tmp_path)
    for path in ctx.datasets:
        table = pd.read_parquet(path)
        table.assign(y=1.0).to_parquet(path)
    with pytest.raises(ValueError, match="constant in the validation"):
        JOB.run(ctx)


def test_a_redesign_cannot_change_the_question():
    assert set(JOB.frozen_params) == {
        "target",
        "time_column",
        "exclude",
        "validation_fraction",
        "holdout_fraction",
        "split",
        "target_transform",
        "validation_periods",
    }
    assert set(JOB.frozen_params) <= set(Params.model_fields)


def test_diagnostics_name_leaks_and_data_problems(tmp_path):
    ctx = context(tmp_path, exclude=[])
    output = JOB.run(ctx)
    found = Diagnostics.model_validate_json((tmp_path / "diagnostics.json").read_bytes())
    assert found.importance[0].feature == "y_copy"
    assert any("possible leakage: y_copy" in w for w in found.warnings)
    assert any("y_copy, named after the target" in w for w in found.warnings)
    assert "warning: possible leakage" in output.summary


def test_quality_warnings_see_frozen_values_gaps_and_outliers():
    times = pd.date_range("2026-01-01", periods=200, freq="h").delete(range(50, 90))
    y = np.r_[np.random.default_rng(0).normal(size=99), 500.0, np.full(60, 2.0)]
    table = pd.DataFrame({"ts": times, "y": y, "stuck": 1.0, "empty": np.nan})
    text = " | ".join(quality_warnings(table, "y", "ts"))
    for expected in (
        "gaps in time",
        "keeps the value 2 for 60 rows",
        "far outside",
        "half empty: empty",
        "never change in the last 40% of rows: stuck",
    ):
        assert expected in text, (expected, text)
    assert quality_warnings(pd.DataFrame({"a": np.arange(100.0)})) == []


def test_without_holdout_nothing_about_it_is_returned(tmp_path):
    output = JOB.run(dataclasses.replace(context(tmp_path), score_holdout=False))
    assert set(output.metrics) == set(JOB.metrics) - JOB.holdout_metrics
    assert "holdout_" not in (tmp_path / "metrics.json").read_text(encoding="utf-8")


def test_history_features_only_look_back(tmp_path):
    rows = 300
    x = np.random.default_rng(3).normal(size=rows)
    table = pd.DataFrame({"ts": pd.date_range("2026-01-01", periods=rows, freq="h"), "x": x})
    table["y"] = np.r_[0, 0, 0, x[:-3]]  # x moves the target three rows later
    path = tmp_path / "late.parquet"
    table.to_parquet(path)

    def score(**params):
        p = Params(target="y", time_column="ts", model="ridge", **params)
        return JOB.run(JobContext(params=p, seed=1, work_dir=tmp_path, datasets=(path,))).metrics["r2"]

    assert score() < 0.2 and score(lags=[1, 2]) < 0.2 and score(lags=[3]) > 0.99
    assert score(rolling_windows=[4]) > 0.1

    table["y"] = np.r_[x[1:], 0]  # the target comes first: no feature may reveal it
    table.to_parquet(path)
    assert score(lags=[1, 2, 3], rolling_windows=[2, 5]) < 0.2


def test_training_options_and_the_baseline_choice(tmp_path):
    output = JOB.run(context(tmp_path, recent_fraction=0.5, max_missing=0.5))
    assert "90 train / 60 validation" in output.summary and output.metrics["train_r2"] > 0.5

    table = pd.DataFrame({"ts": pd.date_range("2026-01-01", periods=300, freq="h")})
    table["y"] = np.arange(300.0)
    table["x"] = np.random.default_rng(0).normal(size=300)
    table.to_parquet(tmp_path / "drift.parquet")
    found = {}
    for known in (True, False):
        p = Params(target="y", time_column="ts", previous_value_known=known)
        ctx = JobContext(params=p, seed=1, work_dir=tmp_path, datasets=(tmp_path / "drift.parquet",))
        found[known] = JOB.run(ctx).summary
    assert "baseline: previous value" in found[True] and "baseline: training mean" in found[False]
    assert JOB.user_params == ("previous_value_known", "history")


def test_the_error_analysis_tells_an_offset_from_a_lack_of_signal(tmp_path):
    ctx = context(tmp_path, model="ridge")
    for path in ctx.datasets:
        table = pd.read_parquet(path)
        late = table["ts"] >= "2026-01-08 12:00"  # validation and holdout
        table["level"] = 10.0 * late + table["signal"] * 0.01
        table["y"] += 5.0 * late
        table.to_parquet(path)
    ctx.params.exclude.append("level")
    summary = JOB.run(ctx).summary
    assert "too low, r2 would be 0.99" in summary
    found = translate(summary, "es")
    assert translate(summary, "en") == summary
    assert "en promedio predice" in found and "objetivo alto" in found and "sin ese desfase" in found


def test_the_error_analysis_names_the_inputs_that_moved(tmp_path):
    ctx = context(tmp_path)
    for path in ctx.datasets:
        table = pd.read_parquet(path)
        table["level"] = np.where(table["ts"] >= "2026-01-08 12:00", 9.0, 0.0) + table["signal"]
        table.to_parquet(path)
    assert "since training, in standard deviations: level +" in JOB.run(ctx).summary


def growing(tmp_path, **params):
    """Three years that repeat the same seasons, one level higher each time."""
    rng = np.random.default_rng(3)
    times = pd.Series(pd.date_range("2023-01-01", "2025-12-31", freq="6h"))
    level = times.dt.year - 2023
    table = pd.DataFrame({"ts": times, "signal": rng.normal(size=len(times))})
    table["y"] = 5 * level + table["signal"] + 2 * np.sin(times.dt.day_of_year / 58)
    path = tmp_path / "growing.parquet"
    table.to_parquet(path)
    params = Params(**({"target": "y", "time_column": "ts", "split": "weeks"} | params))
    return JobContext(params=params, seed=1, work_dir=tmp_path, datasets=(path,))


def test_elapsed_days_tell_one_year_from_another(tmp_path):
    season = JOB.run(growing(tmp_path, calendar=["day_of_year"])).metrics["rmse"]
    trend = JOB.run(growing(tmp_path, calendar=["day_of_year", "elapsed_days"])).metrics["rmse"]
    assert season > 3 and trend < 0.5


def test_elapsed_days_never_group_the_target(tmp_path):
    with pytest.raises(ValueError, match="elapsed_days"):
        JOB.run(growing(tmp_path, history=[{"by": ["elapsed_days"], "per_series": False}]))
    found = JOB.check(Params(target="y", time_column="ts", history=[{"by": ["elapsed_days"]}]), ["y", "ts"])
    assert any("elapsed_days" in text for text in found)


def test_elapsed_days_are_not_reported_as_an_input_that_moved(tmp_path):
    output = JOB.run(context(tmp_path, calendar=["elapsed_days"]))
    assert "error analysis" in output.summary and "elapsed_days" not in output.summary
