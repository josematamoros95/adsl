"""Classes in tables, dated or not, and tables of numbers without dates."""

import json

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from adsl.config import new_profile
from adsl.contracts.investigation import InvestigationRequest, Status
from adsl.contracts.llm import DataQuestion, ExperimentDesign
from adsl.execution.job_types import JobContext
from adsl.jobs import table_profile, tabular_regression
from adsl.jobs.tabular_classification import JOB, Params, check, stricter
from adsl.llm.fake import FakeBackend
from adsl.orchestration.engine import Engine

ROWS = 1200


def flowers(change=None):
    """Three kinds: size tells one apart, and only size with colour the other two."""
    rng = np.random.default_rng(0)
    kind = rng.choice(3, ROWS, p=[0.6, 0.3, 0.1])
    size = rng.normal(size=ROWS) + 4 * (kind == 0)
    table = pd.DataFrame(
        {
            "size": size,
            "noise": rng.normal(size=ROWS),
            "colour": np.where(
                rng.random(ROWS) < 0.05, "SECRET-gray", np.array(["SECRET-r", "SECRET-r", "SECRET-b"])[kind]
            ),
            "plant": np.arange(ROWS) // 4,
            "kind": np.array(["SECRET-x", "SECRET-y", "SECRET-z"])[kind],
        }
    )
    return change(table) if change else table


@pytest.fixture
def run(tmp_path):
    def go(table=None, job=JOB, holdout=False, **params):
        path = tmp_path / "table.parquet"
        (flowers() if table is None else table).to_parquet(path)
        values = params if job is not JOB else {"target": "kind", "exclude": ["plant"]} | params
        return job.run(JobContext(job.params_model(**values), 1, tmp_path, (path,), holdout))

    go.read = lambda name: json.loads((tmp_path / name).read_text(encoding="utf-8"))
    return go


@pytest.mark.parametrize("model", ["hist_gradient_boosting", "random_forest", "extra_trees", "logistic"])
def test_every_model_beats_the_usual_shares(run, model):
    size = {} if model == "logistic" else {"n_estimators": 20}
    done = run(model=model, categorical=["colour"], holdout=True, **size)
    assert done.metrics["accuracy"] > 0.9 > done.metrics["baseline_accuracy"] + 0.2
    assert done.metrics["holdout_log_loss"] < done.metrics["baseline_log_loss"]
    assert set(done.metrics) == set(JOB.metrics)
    texts = done.summary + json.dumps(run.read("errors.json")) + json.dumps(run.read("diagnostics.json"))
    assert "SECRET" not in texts and "level 1" in texts


def test_the_split_is_the_same_for_every_seed_and_keeps_groups_together():
    from adsl.jobs._classes import random_parts

    labels, groups = np.repeat([0, 1], [900, 100]), np.arange(1000) // 5
    p = Params(target="t", validation_periods=3)
    parts, holdout = random_parts(labels, None, p)
    assert len(parts) == 3 and not (parts[0] & parts[1]).any() and not (parts[0] & holdout).any()
    assert [labels[m].mean() for m in (*parts, holdout)] == [0.1] * 4
    assert (random_parts(labels, None, p)[1] == holdout).all()
    parts, holdout = random_parts(labels, None, p, groups)
    for mask in (*parts, holdout):
        assert pd.Series(mask).groupby(groups).nunique().max() == 1


def test_in_time_order_nothing_later_teaches(run):
    dated = flowers(lambda t: t.assign(day=pd.date_range("2026-01-01", periods=ROWS, freq="h")))
    asked = {"time_column": "day", "n_estimators": 10, "validation_periods": 2, "calendar": ["hour"]}
    one = run(dated, **asked)
    late = dated.assign(size=dated["size"].where(dated.day < dated.day[960], 99))
    assert (
        run(late, time_column="day", n_estimators=10, validation_periods=2, calendar=["hour"]).metrics
        == one.metrics
    )
    assert "in time order" in one.summary and "mean of 2 validation parts" in one.summary


def test_cleaning_repeated_and_contradictory_rows(run):
    double = flowers(lambda t: pd.concat([t, t.assign(kind="SECRET-y")], ignore_index=True))
    assert "identical with different classes" in run(double, drop_conflicts=True, n_estimators=5).summary
    assert "repeated" in run(pd.concat([flowers()] * 2), drop_duplicates=True, n_estimators=5).summary


def test_a_grid_and_created_features(run):
    done = run(model="logistic", grid={"c": [0.01, 1]}, ratios=[["size", "noise"]], features=["size*"])
    assert "grid search of 2" in done.summary and "2 features" in done.summary


def test_proposals_are_checked():
    for bad in (
        {"calendar": ["hour"]},
        {"lags": [1], "past_of": ["size"]},
        {"grid": {"c": [1, 2]}},
        {"time_column": "day", "group_column": "plant"},
    ):
        with pytest.raises(ValidationError):
            Params(target="kind", **bad)
    problems = check(Params(target="kind", categorical=["kind", "none"]), ["size"])
    assert len(problems) == 3
    assert stricter({"target": "kind"})["validation_periods"] == 3
    assert (
        stricter({"target": "k", "validation_fraction": 0.4, "holdout_fraction": 0.4})["validation_periods"]
        == 1
    )


def test_what_the_team_is_told_about_classes(run):
    asked = [
        DataQuestion(kind="target_by", column="colour"),
        DataQuestion(kind="interaction", column="colour", by="size"),
        DataQuestion(kind="correlation", column="size"),
        DataQuestion(kind="missing", column="size"),
        DataQuestion(kind="flat_runs", column="size"),
        DataQuestion(kind="target_by", column="hour"),
    ]
    own = {"job": table_profile.JOB, "task": "classification", "target": "kind", "exclude": ["plant"]}
    run(**own)
    facts = run.read("facts.json")
    assert facts["target"]["classes"] == 3 and facts["relations_with_the_target"][0]["column"] == "size"
    assert facts["classes_hardest_to_tell_apart"][0]["classes"] == ["level 2", "level 3"]
    run(**own, questions=[q.model_dump() for q in asked])
    answers = [a["answer"] for a in run.read("facts.json")]
    both = answers[1]["accuracy guessing by both together"]
    assert both > answers[1]["accuracy guessing by colour"] and answers[2]["separation"] > 0.5
    assert "not_measured" in answers[4] and "not_measured" in answers[5]
    assert "SECRET" not in json.dumps([facts, answers])


def test_numbers_without_dates(run):
    table = flowers(lambda t: t.assign(price=3 * t["size"] + t.noise)).drop(columns="kind")
    job = tabular_regression.JOB
    done = run(table, job=job, target="price", model="ridge", validation_periods=3)
    assert done.metrics["r2"] > 0.99 and "mean of 3 validation periods" in done.summary
    assert "rmse_by_month" not in run.read("errors.json")
    run(table, job=table_profile.JOB, target="price")
    facts = run.read("facts.json")
    assert facts["time_column"] is None and "random order" not in json.dumps(facts)
    with pytest.raises(ValidationError, match="need a time_column"):
        job.params_model(target="price", calendar=["hour"])


def test_the_team_classifies(tracked_lab, tmp_path):
    folder = tmp_path / "tables"
    new_profile(tracked_lab, "plants", folder, True)
    flowers().to_parquet(folder / "flowers.parquet")
    manual = ExperimentDesign(
        hypothesis="H",
        rationale="R",
        job_type="tabular_classification",
        parameters={"target": "kind", "n_estimators": 10},
        objective_metric="macro_f1",
        acceptance_criteria=[{"metric": "macro_f1", "op": ">=", "threshold": 0.8}],
    )
    chosen = {"categorical": ["colour"], "n_estimators": 20, "grid": {"max_depth": [2, 4]}}
    backend = FakeBackend(
        {
            "plan": [
                {
                    "rationale": "R",
                    "tracks": [{"track": "A", "hypothesis": "H", "rationale": "R", "parameters": chosen}],
                }
            ],
            "expert": [{"summary": "S", "decision": "finish", "chosen_iteration": 2}],
        }
    )
    engine = Engine(tracked_lab, "plants", backend)
    request = InvestigationRequest(
        title="T",
        objective="O",
        profile="plants",
        datasets=[str(folder / "flowers.parquet")],
        tracks=2,
        consult=False,
        max_llm_calls=20,
    )
    state = engine.start(request, manual)
    assert state.status is Status.AWAITING_APPROVAL, (state.reason, state.errors)
    state = engine.approve(str(state.request.investigation_id))
    assert state.status is Status.ACCEPTED, (state.reason, state.errors, state.exploration.problems)
    assert state.exploration.brief and "worst_classes_recall" in state.failures
    assert "SECRET" not in "".join(r.prompt for r in backend.requests)


@pytest.mark.parametrize("model", ["hist_gradient_boosting", "extra_trees", "logistic"])
def test_gaps_everywhere(run, model):
    def gaps(table):
        lost = np.arange(ROWS) % 3 == 0
        few = pd.Series(np.arange(ROWS) % 4, dtype="float64").where(~lost)
        texts = table.colour.where(np.arange(ROWS) % 5 > 0)
        empty = np.nan
        return table.assign(noise=table.noise.where(~lost), few=few, colour=texts, empty=empty)

    own = {"categorical": ["colour"], "missing_flags": True, "grid": {}}
    done = run(flowers(gaps), model=model, **own, **({} if model == "logistic" else {"n_estimators": 10}))
    assert np.isfinite(done.metrics["log_loss"]) and "wrong" in run.read("errors.json")
    run(flowers(gaps), job=table_profile.JOB, task="classification", target="kind")
    assert run.read("facts.json")["columns"]


def test_the_errors_have_a_group_for_what_is_missing():
    from adsl.jobs._classes import _by_groups

    column = pd.Series(np.arange(200.0)).where(np.arange(200) >= 50)
    wrong = np.arange(200) < 50
    assert _by_groups(pd.DataFrame({"x": column}), wrong)["x"]["missing"] == 1.0
