"""The team studies the table, cleans, builds features and searches hyperparameters."""

import json

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from adsl.config import new_profile
from adsl.contracts.investigation import InvestigationRequest, Status
from adsl.contracts.llm import DataQuestion, ExperimentDesign
from adsl.dashboard import data
from adsl.execution.job_types import JobContext
from adsl.jobs import _tabular_features as build
from adsl.jobs import table_profile
from adsl.jobs.tabular_regression import JOB, Params, check
from adsl.llm.base import QuotaExhausted
from adsl.llm.fake import FakeBackend
from adsl.orchestration.engine import Engine

HOURS = 400


def machines(change=None):
    """Three machines with their own level, a daily cycle, and one that reports zeros while it is off."""
    rng = np.random.default_rng(0)
    parts = []
    for number, name in enumerate(["SECRET-A", "SECRET-B", "SECRET-C"]):
        time = pd.date_range("2026-01-01", periods=HOURS, freq="h")
        heat = rng.normal(size=HOURS)
        load = (
            20 * (number + 1)
            + 5 * np.sin(time.hour.to_numpy() * np.pi / 12)
            + 3 * heat
            + rng.normal(0, 0.2, HOURS)
        )
        if number == 2:
            load[20:80] = 0
        parts.append(
            pd.DataFrame({"time": time, "machine": name, "unit": number, "heat": heat, "load": load})
        )
    table = pd.concat(parts, ignore_index=True)
    return change(table) if change else table


@pytest.fixture
def run(tmp_path):
    def go(job=JOB, table=None, **params):
        path = tmp_path / "table.parquet"
        (machines() if table is None else table).to_parquet(path)
        values = {"target": "load", "time_column": "time"} | params
        ctx = JobContext(job.params_model(**values), 1, tmp_path, (path,), False)
        output = job.run(ctx)
        facts = tmp_path / table_profile.FACTS
        return json.loads(facts.read_text(encoding="utf-8")) if job is table_profile.JOB else output

    return go


# Cleaning and features -------------------------------------------------------


def test_flat_runs_are_counted_inside_each_series():
    values = np.array([0, 0, 0, 5, 0, 5, 1, 5.0])
    series = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    assert build.flat_runs(values, series).tolist() == [3, 1, 3, 3, 3, 3, 1, 3]


def test_cleaning_only_drops_training_rows(run):
    plain = run(series=["machine"], calendar=["hour"], categorical=["machine"])
    clean = run(series=["machine"], calendar=["hour"], categorical=["machine"], drop_zero_runs=24)
    assert "720 train / 240 validation" in plain.summary
    assert "660 train / 240 validation" in clean.summary and "60 in zero runs" in clean.summary
    assert clean.metrics["rmse"] < plain.metrics["rmse"]
    late = machines(lambda t: t.assign(load=np.where(t.time >= "2026-01-14 08:00", 0.0, t.load)))
    with pytest.raises(ValueError, match="constant in the holdout"):
        run(table=late, series=["machine"], drop_zero_runs=24)


def test_history_never_shows_a_training_row_its_own_period():
    rows = 100
    y = np.arange(rows, dtype=float)
    table = pd.DataFrame({"a": np.zeros(rows)})
    train = np.arange(rows) < 80
    params = Params(target="y", time_column="t", history=[{"by": ["a"], "per_series": False}])
    found = build.history(params, table, {}, np.zeros(rows, int), y, train, train)["history mean by a"]
    assert found[0] == pytest.approx(y[16:80].mean())  # the first of five blocks is left out
    assert found[99] == pytest.approx(y[:80].mean())  # later rows see all of training and nothing else


def test_the_past_and_the_gaps_stay_inside_a_series():
    x = pd.DataFrame({"v": [1.0, 10.0, np.nan, 20.0, 3.0, np.nan]})
    series, everything = np.array([0, 1, 0, 1, 0, 1]), np.ones(6, bool)
    assert build.impute(x, series, everything, "forward_fill")["v"].tolist() == [1, 10, 1, 20, 3, 20]
    params = Params(target="y", time_column="t", lags=[1], past_of=["v"])
    past = build.with_past(x, np.arange(6.0), everything, series, params)["v lag 1"]
    assert past.isna().tolist() == [True, True, False, False, True, False] and past[3] == 10


def test_every_model_runs_with_the_whole_catalogue(run):
    options = {
        "hist_gradient_boosting": {"learning_rate": [0.05, 0.2]},
        "random_forest": {"max_depth": [3, None]},
        "extra_trees": {"min_samples_leaf": [1, 10]},
        "ridge": {"ridge_alpha": [0.1, 10]},
    }
    for model, grid in options.items():
        found = run(
            model=model,
            n_estimators=20,
            grid=grid,
            series=["machine"],
            categorical=["machine"],
            calendar=["hour", "weekday"],
            history=[{"by": ["hour"]}, {"by": ["heat"], "stat": "median"}],
            interactions=[["heat", "unit"]],
            log_features=["unit"],
            lags=[1, 24],
            rolling_windows=[3],
            impute="series_median",
            drop_outliers=10,
            target_transform="log1p",
        )
        assert found.metrics["r2"] > found.metrics["baseline_r2"], model
        assert "grid search of 2 on the end of training: best" in found.summary
        assert "SECRET" not in found.summary and "of 3 series" in found.summary


def test_a_track_can_choose_its_features(run):
    found = run(
        calendar=["hour"], history=[{"by": ["hour"]}], series=["machine"], features=["history *", "heat"]
    )
    assert " 2 features" in found.summary
    with pytest.raises(ValueError, match="not in the table"):
        run(series=["nope"])
    with pytest.raises(ValueError, match="cannot be used"):
        run(exclude=["unit"], history=[{"by": ["unit"]}])


def test_a_grid_is_bounded_and_valid():
    base = {"target": "y", "time_column": "t"}
    for grid, message in (
        ({"ridge_alpha": [1, 2]}, "cannot tune"),
        ({"max_depth": [1, 2, 3, 4, 5], "l2": [0, 1, 2, 3, 4]}, "25 combinations"),
        ({"learning_rate": [0.1, 7]}, "less than or equal to 1"),
    ):
        with pytest.raises(ValidationError, match=message):
            Params(**base, grid=grid)
    alone = Params(**base, series=["x"], history=[{"by": ["hour", "y"]}])
    text = " ".join(check(alone, ["y", "t"]))
    assert "no columns ['x']" in text and "its own features" in text and "give a grid" in text


# Measuring -------------------------------------------------------------------


def test_the_table_is_measured_without_the_holdout_or_text_values(run):
    found = run(table_profile.JOB)
    text = json.dumps(found)
    assert found["several_series_told_apart_by"] in (["machine"], ["unit"]) and "SECRET" not in text
    heat = found["relations_with_the_target"][0]
    assert heat["column"] in ("heat", "unit")
    inside = {r["column"]: r["inside_series"] for r in found["relations_with_the_target"]}
    overall = {r["column"]: r["overall"] for r in found["relations_with_the_target"]}
    assert inside["heat"] > overall["heat"] + 0.03
    assert found["target"]["training"]["in_runs_of_24_or_more_zeros"] == pytest.approx(60 / 720, abs=0.001)
    assert found["rows"] == 720 and found["period"][1] == "2026-01-10 23:00"


def test_every_question_gets_a_number(run):
    asked = [
        {"kind": "target_by", "column": "hour"},
        {"kind": "target_by", "column": "heat", "by": "machine"},
        {"kind": "correlation", "column": "heat", "by": "machine", "lag": 1},
        {"kind": "interaction", "column": "hour", "by": "machine"},
        {"kind": "flat_runs", "column": "machine"},
        {"kind": "missing", "column": "heat", "by": "unit"},
    ]
    questions = [DataQuestion(**q) for q in asked]
    found = run(table_profile.JOB, questions=questions, series=["machine"])
    assert len(found) == 6 and all(item["answer"] for item in found)
    assert "SECRET" not in json.dumps(found)
    both = found[3]["answer"]
    assert both["variance explained by both together"] > both["variance explained by hour"]


# The team --------------------------------------------------------------------

GRID = {"learning_rate": [0.05, 0.2]}
CHOSEN = {"series": ["machine"], "categorical": ["machine"], "calendar": ["hour"], "drop_zero_runs": 24}


def tracks(**parameters):
    return {
        "rationale": "R",
        "tracks": [{"track": "Clean", "hypothesis": "H", "rationale": "R", "parameters": parameters}],
    }


@pytest.fixture
def team(tracked_lab, tmp_path):
    folder = tmp_path / "tables"
    new_profile(tracked_lab, "plant", folder, True)
    path = folder / "machines.parquet"
    machines().to_parquet(path)
    manual = ExperimentDesign(
        hypothesis="H",
        rationale="R",
        job_type="tabular_regression",
        parameters={"target": "load", "time_column": "time", "previous_value_known": False},
        objective_metric="r2",
        acceptance_criteria=[{"metric": "r2", "op": ">=", "threshold": 0.9}],
    )

    def go(script=None, **changes):
        finish = [{"summary": "S", "decision": "finish", "chosen_iteration": 2}]
        script = {"plan": [tracks(**CHOSEN, grid=GRID)], "expert": finish} | (script or {})
        go.backend = FakeBackend(script)
        go.engine = Engine(tracked_lab, "plant", go.backend)
        values = {"title": "T", "objective": "O", "profile": "plant", "datasets": [str(path)]}
        values |= {"tracks": 2, "consult": False, "max_llm_calls": 20}
        return go.engine.start(InvestigationRequest(**(values | changes)), manual)

    return go


def prompts_of(backend, stage):
    return [r.prompt for r in backend.requests if r.stage == stage]


def test_the_team_shares_what_it_finds_before_planning(team, tracked_lab):
    state = team()
    assert [r.stage for r in team.backend.requests] == ["explore"] * 3 + ["doubts", "features", "plan"]
    found = state.exploration
    assert state.status is Status.AWAITING_APPROVAL and not found.problems
    assert [a.name for a in found.analysts] == ["Data quality", "Relations", "Process"]
    assert len(found.answers) == 1  # the three asked the same
    first, _, third = prompts_of(team.backend, "explore")
    talk = "Canned offline finding"
    assert talk not in first and third.count(talk) == 2
    assert "variance_explained" in prompts_of(team.backend, "doubts")[0]
    assert "Canned offline doubt" in prompts_of(team.backend, "features")[0]
    assert "Canned offline feature plan" in prompts_of(team.backend, "plan")[0]
    assert not any("SECRET" in r.prompt for r in team.backend.requests)

    key = str(state.request.investigation_id)
    state = team.engine.approve(key)
    assert state.status is Status.ACCEPTED, (state.reason, state.errors)
    assert "grid search of 2" in state.iterations[1].result.summary
    assert "Canned offline feature plan" in prompts_of(team.backend, "expert")[0]
    report = (tracked_lab.reports / key / "report.md").read_text(encoding="utf-8")
    assert "Lo que el equipo halló en los datos" in report
    shown = data.detail(tracked_lab, key)
    json.dumps(shown, allow_nan=False)
    assert shown["state"]["exploration"]["measured"] and "facts" not in shown["state"]["exploration"]
    done = [s["stage"] for s in shown["stages"] if s["status"] == "done"]
    assert done.index("eda") < done.index("explore_data") < done.index("design")
    assert shown["state"]["exploration"]["profile"]["columns"]


def test_a_plan_needs_a_grid_and_columns_that_exist(team):
    state = team(
        {"plan": [tracks(**CHOSEN), tracks(series=["nope"], grid=GRID), tracks(**CHOSEN, grid=GRID)]}
    )
    assert state.status is Status.NEEDS_REVIEW and "no columns ['nope']" in state.reason
    state = team({"plan": [tracks(**CHOSEN), tracks(**CHOSEN, grid=GRID)]})
    assert state.status is Status.AWAITING_APPROVAL


def test_a_study_that_fails_does_not_stop_the_work(team):
    state = team({"brief": ["not json"]}, features=False)
    assert state.exploration.problems and state.status is Status.AWAITING_APPROVAL
    assert "relations_with_the_target" in prompts_of(team.backend, "plan")[0]
    assert team({"explore": [QuotaExhausted("no")]}).status is Status.NEEDS_REVIEW
    assert team(max_llm_calls=6).exploration.analysts == []
    alone = team(explore=False).exploration
    assert alone.facts and not alone.analysts and not alone.brief and not alone.problems


def test_the_page_shows_the_researchers_while_they_study(team, tracked_lab, monkeypatch):
    seen = []
    save = Engine.__init__.__globals__["Store"].save

    def spy(store, state, message):
        save(store, state, message)
        if state.stage == "explore_data" and state.exploration:
            seen.append([p["doing"] for p in data._analysts(state)])

    monkeypatch.setattr(Engine.__init__.__globals__["Store"], "save", spy)
    team()
    assert ["thinking", "queued", "queued"] in seen and ["done", "thinking", "queued"] in seen
    assert seen[-1] == ["done"] * 3
