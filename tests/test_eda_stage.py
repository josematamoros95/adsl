"""The eda stage: no model, training rows only, and a profile that the planner receives."""

import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from adsl.cli import app
from adsl.config import load_lab, new_profile
from adsl.contracts.investigation import Exploration, InvestigationRequest, InvestigationState, Status
from adsl.contracts.llm import ExperimentDesign
from adsl.dashboard import data
from adsl.execution.job_types import JobContext
from adsl.jobs import _tabular_features as build
from adsl.jobs import table_profile, tabular_classification, tabular_regression
from adsl.llm.fake import FakeBackend
from adsl.llm.ledger import connect
from adsl.orchestration.engine import Engine, RequestError

ROWS = 1000
TRAIN, HOLDOUT = 600, 800  # where validation and the holdout start, with the default fractions


def sensors(change=None):
    """`ahead` moves the target three hours later; `stuck` stops, and `spiky` jumps, inside training."""
    rng = np.random.default_rng(0)
    ahead = rng.normal(size=ROWS)
    y = np.r_[np.zeros(3), ahead[:-3]] + rng.normal(0, 0.1, ROWS)
    table = pd.DataFrame(
        {
            "time": pd.date_range("2026-01-01", periods=ROWS, freq="h"),
            "ahead": ahead,
            "stuck": np.where(np.arange(ROWS) < 400, rng.normal(size=ROWS), 1.0),
            "spiky": np.where(np.arange(ROWS) % 97 == 5, 500.0, rng.normal(size=ROWS)),
            "holes": np.where(np.arange(ROWS) % 4 == 0, np.nan, rng.normal(size=ROWS)),
            "twin": y * 2 + rng.normal(0, 0.001, ROWS),
            "site": np.where(np.arange(ROWS) % 2, "SECRET-A", "SECRET-B"),
            "y": y,
            "kind": np.where(y > 0, "SECRET-up", "SECRET-down"),
        }
    )
    return change(table) if change else table


def spoiled(table, rows):
    """Other values, gaps, texts and classes in these rows. The target keeps its values: it sets the cuts."""
    table, rows = table.copy(), np.arange(ROWS)[rows]
    for name in ("ahead", "stuck", "spiky", "twin"):
        table.loc[rows, name] = 1e6
    table.loc[rows, "holes"] = np.nan
    table.loc[rows, "site"] = "SECRET-new"
    table.loc[rows, "y"] = 777.0 + rows
    table.loc[rows, "kind"] = "SECRET-other"
    return table


@pytest.fixture
def measure(tmp_path):
    def go(table, job=table_profile.JOB, **params):
        path = tmp_path / "table.parquet"
        table.to_parquet(path)
        output = job.run(JobContext(job.params_model(**params), 1, tmp_path, (path,), False))
        return (tmp_path / table_profile.FACTS).read_bytes() if job is table_profile.JOB else output

    return go


# Only training rows ------------------------------------------------------------


QUESTIONS = [
    {"kind": "target_by", "column": "ahead"},
    {"kind": "correlation", "column": "ahead", "lag": 3},
    {"kind": "flat_runs", "column": "site"},
    {"kind": "missing", "column": "holes", "by": "site"},
    {"kind": "interaction", "column": "ahead", "by": "site"},
]


@pytest.mark.parametrize("rows", [slice(TRAIN, HOLDOUT), slice(HOLDOUT, None)], ids=["validation", "holdout"])
@pytest.mark.parametrize("questions", [[], QUESTIONS], ids=["profile", "answers"])
@pytest.mark.parametrize("target", ["y", "kind"])
def test_the_eda_never_uses_validation_or_holdout_rows(measure, target, questions, rows):
    asked = {"target": target, "time_column": "time", "task": "any", "questions": questions}
    asked["exclude"] = ["kind"] if target == "y" else ["y"]
    assert measure(sensors(), **asked) == measure(spoiled(sensors(), rows), **asked)
    # The comparison can fail: the same change inside training is seen.
    assert measure(sensors(), **asked) != measure(spoiled(sensors(), slice(300, 400)), **asked)


def test_random_splits_are_cut_like_the_job_too(measure):
    from adsl.jobs._tabular_classes import _parts

    table = sensors().drop(columns=["time", "y"])
    params = tabular_classification.Params(target="kind")
    (training, _), *_ = _parts(params, table, None)[0]
    noisy = table.assign(ahead=np.where(training, table.ahead, 1e6))
    assert measure(table, target="kind", task="any") == measure(noisy, target="kind", task="any")

    table = sensors().drop(columns=["time", "kind"])
    later = build.with_order(table.assign(row=np.arange(ROWS)))["row"].to_numpy()[TRAIN:]
    noisy = table.assign(ahead=np.where(np.isin(np.arange(ROWS), later), 1e6, table.ahead))
    assert measure(table, target="y") == measure(noisy, target="y")


def test_earlier_validation_periods_are_left_out(measure):
    asked = {"target": "y", "time_column": "time", "validation_periods": 3}
    found = json.loads(measure(sensors(), **asked))
    assert found["rows"] == 200
    assert measure(spoiled(sensors(), slice(200, None)), **asked) == measure(sensors(), **asked)


def test_rows_without_target_move_the_cuts_as_in_the_job(measure):
    table = sensors(lambda t: t.assign(y=t.y.where(t.index < 700)))
    found = json.loads(measure(table, target="y", time_column="time"))
    done = measure(table, tabular_regression.JOB, target="y", time_column="time", n_estimators=5)
    assert found["rows"] == 420 and "420 train / 140 validation / 140 holdout" in done.summary


@pytest.mark.parametrize("target", ["y", "kind"])
def test_what_a_job_tells_about_data_problems_comes_from_training(measure, target):
    job = {"y": tabular_regression.JOB, "kind": tabular_classification.JOB}[target]
    asked = {"target": target, "time_column": "time", "n_estimators": 5}
    asked["exclude"] = ["kind"] if target == "y" else ["y"]
    clean = measure(sensors(), job, **asked).summary

    def late(table):
        table = spoiled(table, slice(HOLDOUT, None))
        table.loc[HOLDOUT:950, "y"] = 777.0  # a frozen sensor, only in the holdout
        return table

    assert measure(sensors(late), job, **asked).summary == clean


def test_it_points_out_what_matters(measure):
    found = json.loads(measure(sensors(), target="y", time_column="time", exclude=["kind"]))
    assert found["frozen_inputs"] == [{"column": "stuck", "since": "2026-01-17 16:00"}]
    assert [o["column"] for o in found["outliers_in_inputs"]] == ["spiky"]
    (lead,) = found["signals_ahead_of_the_target"]
    assert lead["column"] == "ahead" and lead["steps_before"] == 3 and lead["best"] > 0.9
    assert [x["column"] for x in found["possible_leakage"]] == ["twin"]
    assert {c["name"]: c["missing"] for c in found["columns"]}["holes"] == 0.25
    assert "SECRET" not in json.dumps(found)
    assert "holds dates" in json.loads(measure(sensors(), target="y"))["warnings"][0]


def test_signals_are_looked_for_inside_each_series(measure):
    parts = [sensors().assign(unit=n, y=lambda t, n=n: t.y + 100 * n) for n in range(3)]
    parts[1]["stuck"] = np.random.default_rng(5).normal(size=ROWS)
    table = pd.concat(parts, ignore_index=True).drop(columns=["kind", "twin", "site"])
    found = json.loads(measure(table, target="y", time_column="time"))
    assert found["several_series_told_apart_by"] == ["unit"]
    assert found["frozen_inputs"] == [{"column": "stuck", "series_affected": 2, "of": 3}]
    assert found["signals_ahead_of_the_target"][0]["steps_before"] == 3


# In an investigation -----------------------------------------------------------

GRID = {"learning_rate": [0.05, 0.2]}
CRITERIA = [{"metric": "r2", "op": ">=", "threshold": 0.5}]


def design(job_type="tabular_regression", metric="r2", **parameters):
    return {
        "hypothesis": "H",
        "rationale": "R",
        "job_type": job_type,
        "objective_metric": metric,
        "acceptance_criteria": [{"metric": metric, "op": ">=", "threshold": 0.5}],
        "parameters": {"grid": GRID, "n_estimators": 20, "lags": [3]} | parameters,
    }


@pytest.fixture
def start(tracked_lab, tmp_path):
    folder = tmp_path / "tables"
    new_profile(tracked_lab, "plant", folder, True)

    def go(script=None, table=None, manual=None, **changes):
        path = folder / "table.parquet"
        (sensors() if table is None else table).to_parquet(path)
        go.backend = FakeBackend({"design": [design()]} | (script or {}))
        go.engine = Engine(tracked_lab, "plant", go.backend)
        values = {"title": "T", "objective": "O", "profile": "plant", "datasets": [str(path)]}
        values |= {"target": "y", "time_column": "time", "explore": False, "max_llm_calls": 20}
        values |= {"approval_required": True, "features": "features" in (script or {})}
        return go.engine.start(InvestigationRequest(**(values | changes)), manual)

    go.lab = tracked_lab
    return go


def asked(backend, stage):
    return [r.prompt for r in backend.requests if r.stage == stage]


def test_the_planner_gets_the_profile_without_any_extra_call(start):
    state = start()
    assert [r.stage for r in start.backend.requests] == ["triage", "design"]
    assert state.status is Status.AWAITING_APPROVAL, (state.reason, state.errors)
    (prompt,) = asked(start.backend, "design")
    for text in ("frozen_inputs", "signals_ahead_of_the_target", "possible_leakage", "outliers_in_inputs"):
        assert text in prompt
    assert "relations_with_the_target" in prompt and "SECRET" not in prompt
    first = state.iterations[0].design.parameters
    assert first["target"] == "y" and first["time_column"] == "time" and first["holdout_fraction"] == 0.2
    shown = data.detail(start.lab, str(state.request.investigation_id))
    json.dumps(shown, allow_nan=False)
    assert {"stage": "eda", "status": "done"} in shown["stages"]
    assert "explore_data" not in [s["stage"] for s in shown["stages"]]
    state = start.engine.approve(str(state.request.investigation_id))
    assert state.stage == "done", (state.reason, state.errors)
    text = (start.lab.reports / str(state.request.investigation_id) / "report.md").read_text("utf-8")
    assert "600 filas de entrenamiento" in text and "**Señales congeladas:** stuck" in text


def test_no_prompt_before_the_critic_changes_with_the_holdout(start):
    """Two experiments that fail the criteria, so that the redesign reads the first one's summary."""
    weak = design(exclude=["twin"]) | {
        "acceptance_criteria": [{"metric": "r2", "op": ">=", "threshold": 0.9999}]
    }
    again = {"hypothesis": "H", "rationale": "R", "parameters": {"grid": GRID, "n_estimators": 30}}
    script = {"design": [weak], "redesign": [again]}
    seen = []
    for table in (sensors(), spoiled(sensors(), slice(HOLDOUT, None))):
        state = start(script, table, max_iterations=2)
        start.engine.approve(str(state.request.investigation_id))
        seen.append([r.prompt for r in start.backend.requests if r.stage != "critic"])
    assert len(seen[0]) == 3 and seen[0] == seen[1]


def test_a_plan_cannot_move_the_question(start):
    state = start({"design": [design(holdout_fraction=0.1), design(target="ahead")]})
    assert state.status is Status.NEEDS_REVIEW and "already fixed target" in state.reason
    wrong = design("tabular_classification", "accuracy")
    assert "must be one of ['tabular_regression']" in start({"design": [wrong]}).reason
    tracks = [
        {"track": n, "hypothesis": "H", "rationale": "R", "parameters": {"grid": GRID, "lags": [k]}}
        for k, n in enumerate(("A", "B"), 1)
    ]
    plan = {"rationale": "R", "job_type": "tabular_regression", "objective_metric": "r2"}
    state = start({"plan": [plan | {"acceptance_criteria": CRITERIA, "tracks": tracks}]}, tracks=2)
    assert state.status is Status.AWAITING_APPROVAL, state.reason
    assert [i.design.parameters["target"] for i in state.iterations] == ["y", "y"]


def test_a_text_target_is_a_class(start):
    plan = design("tabular_classification", "accuracy")
    del plan["parameters"]["lags"]
    state = start({"design": [plan]}, target="kind")
    assert state.status is Status.AWAITING_APPROVAL, state.reason
    assert state.exploration.facts["task"] == "classification"


def test_the_team_still_studies_what_was_measured(start):
    state = start(explore=True, features=False)
    stages = [r.stage for r in start.backend.requests]
    assert stages == ["triage", "explore", "explore", "explore", "doubts", "brief", "design"]
    assert state.exploration.brief and len(state.exploration.answers) == 1


def test_a_table_needs_a_target(start):
    with pytest.raises(RequestError, match="--target"):
        start(target=None, time_column=None)
    state = start(target="nope")
    assert state.status is Status.NEEDS_REVIEW and "not in the table" in state.reason
    assert "design" not in [r.stage for r in start.backend.requests]


def test_the_data_policy_decides_what_is_sent(start, edit_yaml):
    edit_yaml(start.lab.home / "config/profiles/plant.yaml", data_policy__allowed_payload=["metadata"])
    start.lab = load_lab(start.lab.home)
    state = start(explore=True)
    assert state.exploration.facts and not state.exploration.analysts
    assert [r.stage for r in start.backend.requests] == ["triage", "design"]
    assert "frozen_inputs" not in asked(start.backend, "design")[0]


def test_a_wide_table_still_fits_in_the_prompt(start):
    rng = np.random.default_rng(0)
    many = {f"PLANT_AREA_{n:03d}.SENSOR_WITH_A_LONG_NAME.PV": rng.normal(size=ROWS) for n in range(150)}
    state = start(table=pd.concat([sensors(), pd.DataFrame(many)], axis=1))
    assert state.status is Status.AWAITING_APPROVAL, state.reason


def test_without_a_table_the_stage_is_skipped(tracked_lab):
    request = InvestigationRequest(title="T", objective="O", profile="demo", max_iterations=2)
    state = Engine(tracked_lab, "demo", FakeBackend()).start(request)
    shown = data.detail(tracked_lab, str(request.investigation_id))
    assert state.exploration is None and "eda" not in [s["stage"] for s in shown["stages"]]


def test_an_investigation_saved_before_still_opens(start):
    """Its request has no target, and its study has the facts and the stage of then."""
    manual = ExperimentDesign.model_validate(design(target="y", time_column="time"))
    state = start(manual=manual, target=None, time_column=None)
    old = state.model_dump(mode="json")
    del old["request"]["target"], old["request"]["time_column"]
    old["exploration"] = Exploration().model_dump() | {
        "facts": {
            "measured_on": "training and validation periods; the holdout was not looked at",
            "rows": 5,
            "columns": [{"name": "ahead", "missing": 0.0, "distinct": 3}],
            "other_columns": [],
        }
    }
    opened = InvestigationState.model_validate_json(json.dumps(old))
    store, key = start.engine.store, str(opened.request.investigation_id)
    with connect(start.lab.db_path) as db:
        db.execute("UPDATE events SET stage = 'explore_data' WHERE stage = 'eda'")
    store.save(opened, None)
    shown = data.detail(start.lab, key)
    json.dumps(shown, allow_nan=False)
    assert "explore_data" in [s["stage"] for s in shown["stages"]]
    state = start.engine.approve(key)
    assert state.stage == "done" and (start.lab.reports / key / "report.md").exists(), state.errors


def test_the_command_takes_the_question(home, lab, monkeypatch, tmp_path):
    monkeypatch.setenv("ADSL_HOME", str(home))
    new_profile(lab, "plant", tmp_path / "tables", True)
    path = tmp_path / "tables" / "t.parquet"
    sensors().to_parquet(path)
    base = ["run", "O", "--profile", "plant", "--dataset", str(path), "--offline", "--queue"]
    done = CliRunner().invoke(app, [*base, "--target", "y", "--time-column", "time"])
    assert done.exit_code == 0, done.output
    assert CliRunner().invoke(app, [*base, "--time-column", "time"]).exit_code != 0


def test_the_eda_tells_a_trend_from_a_season(measure):
    times = pd.Series(pd.date_range("2023-01-01", "2025-12-31", freq="6h"))
    season = 10 * np.sin(times.dt.day_of_year / 58) + np.random.default_rng(0).normal(size=len(times))
    found = {}
    for name, slope in (("season", 0), ("trend", 0.01)):
        y = season + slope * (times - times[0]).dt.days
        table = pd.DataFrame({"time": times, "x": season, "y": y})
        facts = json.loads(measure(table, target="y", time_column="time"))
        found[name] = facts["correlation_of_the_target_with_elapsed_days"]
    assert abs(found["season"]["same_series_month_and_hour"]) < 0.2
    assert found["trend"]["same_series_month_and_hour"] > 0.7


def test_the_eda_finds_a_trend_that_another_input_hides(measure):
    rng = np.random.default_rng(0)
    times = pd.Series(pd.date_range("2025-01-01", periods=3000, freq="2h"))
    size = rng.normal(0, 10, len(times))
    found = {}
    for name, slope in (("still", 0), ("moving", 0.01)):
        y = size + slope * (times - times[0]).dt.days + rng.normal(0, 0.1, len(times))
        facts = json.loads(
            measure(pd.DataFrame({"time": times, "size": size, "y": y}), target="y", time_column="time")
        )
        found[name] = facts["correlation_of_the_target_with_elapsed_days"]
    left = "beyond_other_inputs"
    assert abs(found["moving"]["overall"]) < 0.15 < 0.25 < found["moving"][left]
    assert abs(found["still"][left]) < 0.1
    better = {k: v["rmse_without_and_with_days"] for k, v in found.items()}
    assert better["moving"][1] < 0.9 * better["moving"][0] and better["still"][1] > 0.9 * better["still"][0]
