"""An investigation without an answer starts again with what was learned."""

import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from adsl.cli import _start_again, app
from adsl.contracts.investigation import Status
from adsl.contracts.llm import ExperimentDesign, Focus
from adsl.dashboard import data
from adsl.execution.job_types import JobContext
from adsl.jobs.tabular_regression import JOB, Params
from adsl.llm.base import LLMError, QuotaExhausted
from adsl.llm.gateway import Section
from adsl.orchestration.cycles import DID_NOT_HOLD, carry_on, goes_on, next_cycle
from adsl.orchestration.queue import Queue
from adsl.orchestration.tracks import without_repeating
from test_explore import machines, prompts_of, run, team, tracks  # noqa: F401

STAY = [{"summary": "S", "decision": "finish", "lessons": ["Lesson of the expert"]}]


def hopeless(team, script=None, **changes):  # noqa: F811
    """Nothing passes: one round, and every track is weak."""
    weak = tracks(model="ridge", series=["machine"], features=["heat"], grid={"ridge_alpha": [1, 2]})
    script = {"plan": [weak], "expert": STAY} | (script or {})
    state = team(
        script, **({"cycles": 3, "max_rounds": 1, "autonomous": True, "max_llm_calls": 30} | changes)
    )
    return team.engine.approve(str(state.request.investigation_id))


def test_the_team_decides_to_start_again_and_the_next_cycle_inherits(team, tracked_lab):  # noqa: F811
    state = hopeless(team)
    assert state.status is Status.REJECTED, (state.reason, state.errors)
    assert [r.stage for r in team.backend.requests][-4:] == ["critic", "retrospective", "objections", "focus"]
    assert "holdout_rmse" not in prompts_of(team.backend, "retrospective")[0]
    assert "where_the_best_fails" in prompts_of(team.backend, "retrospective")[0]
    report = (tracked_lab.reports / str(state.request.investigation_id) / "report.md").read_text("utf-8")
    assert "¿Volver a empezar?" in report and "Canned offline focus" in report

    _start_again(tracked_lab, state)
    _, item = Queue(tracked_lab.db_path).claim()
    asked = item.request
    assert (asked.cycle, asked.cycles, asked.title) == (2, 3, "T (ciclo 2)")
    assert asked.follows == asked.approved_in == state.request.investigation_id != asked.investigation_id
    assert item.manual.acceptance_criteria == state.iterations[0].design.acceptance_criteria

    weak = tracks(model="ridge", series=["machine"], features=["heat", "unit"], grid={"ridge_alpha": [1, 2]})
    team({"plan": [weak], "expert": STAY})  # a new engine with this script
    after = team.engine.start(asked, item.manual, [], item.earlier)
    assert after.approved_at and after.status is Status.REJECTED, (after.status, after.reason)
    first = next(r.prompt for r in team.backend.requests[::-1] if r.stage == "plan")
    for text in ("Lesson of the expert", "Canned offline focus", "Canned offline objection", "rmse_by_month"):
        assert text in first
    shown = data.detail(tracked_lab, str(asked.investigation_id))["state"]
    assert shown["cycle"] == 2 and shown["inherited"]["focus"]["focus"].startswith("Canned")
    assert next_cycle(after, JOB).request.title == "T (ciclo 3)"


def test_a_person_approves_each_cycle_unless_told_otherwise(team):  # noqa: F811
    state = hopeless(team, autonomous=False)
    assert next_cycle(state, JOB).request.approved_in is None


def test_the_critic_can_change_the_decision(team, tracked_lab):  # noqa: F811
    script = {
        "retrospective": [{"restart": True, "reason": "A"}, {"restart": False, "reason": "B"}],
        "objections": [{"agrees": False, "objections": ["It repeats"]}],
    }
    state = hopeless(team, script)
    assert "It repeats" in prompts_of(team.backend, "retrospective")[1]
    assert state.retrospective.reason == "B" and state.focus is None and not goes_on(state)
    _start_again(tracked_lab, state)
    assert Queue(tracked_lab.db_path).claim() is None


@pytest.mark.parametrize(
    ("script", "changes", "again"),
    [
        ({}, {"cycles": 1, "autonomous": False}, False),
        ({"retrospective": [QuotaExhausted("no")]}, {}, False),
        ({"retrospective": ["not json"]}, {}, True),
    ],
)
def test_when_it_starts_again(team, script, changes, again):  # noqa: F811
    assert goes_on(hopeless(team, script, **changes)) is again


def test_an_accepted_investigation_does_not_start_again(team):  # noqa: F811
    done = team(cycles=3, max_llm_calls=30)
    done = team.engine.approve(str(done.request.investigation_id))
    assert done.status is Status.ACCEPTED and not goes_on(done) and done.retrospective is None


def test_a_result_that_did_not_hold_makes_validation_harder(team):  # noqa: F811
    state = hopeless(team)
    state.verdict = Status.INCONCLUSIVE
    state.iterations[-1].final = True
    design, earlier = carry_on(state, JOB, offline=True)
    assert earlier.outcome == DID_NOT_HOLD and design.parameters["validation_periods"] == 3
    assert "holdout_r" not in earlier.model_dump_json()  # only the parameter holdout_fraction
    assert isinstance(design, ExperimentDesign)
    assert carry_on(state, JOB, offline=False)[1].retrospective is None  # canned lessons stay offline


def test_the_command_line_asks_for_cycles(tracked_lab, monkeypatch):
    monkeypatch.setenv("ADSL_HOME", str(tracked_lab.home))
    result = CliRunner().invoke(app, ["run", "X", "--autonomous"])
    assert result.exit_code == 1 and "needs --cycles" in result.output


# Validation on several periods, and one model per group ----------------------


def test_each_period_is_trained_only_on_what_came_before(tmp_path):
    def score(table, **params):
        path = tmp_path / "t.parquet"
        table.to_parquet(path)
        p = Params(target="load", time_column="time", series=["machine"], **params)
        return JOB.run(JobContext(p, 1, tmp_path, (path,), False))

    one = score(machines(), model="ridge")
    three = score(machines(), model="ridge", validation_periods=3)
    assert "mean of 3 validation periods" in three.summary and "periods" not in one.summary
    assert three.metrics["train_rmse"] == one.metrics["train_rmse"]
    # A change in the last period leaves the earlier ones as they were.
    late = machines(lambda t: t.assign(load=t.load + 50 * (t.time >= "2026-01-11 00:00")))
    listed = [
        s.split("latest back: ")[1].split(";")[0].split(", ")
        for s in (three.summary, score(late, model="ridge", validation_periods=3).summary)
    ]
    assert listed[0][1:] == listed[1][1:] and listed[0][0] != listed[1][0]
    assert (
        "mean of"
        not in score(machines(), model="ridge", validation_periods=2, validation_fraction=0.4).summary
    )


def test_separate_models_for_groups_that_behave_differently(run):  # noqa: F811
    def opposite(table):
        return table.assign(load=np.where(table.unit == 1, -1, 1) * 10 * table.heat + 100)

    common = run(table=machines(opposite), model="ridge", exclude=["unit"])
    apart = run(table=machines(opposite), model="ridge", exclude=["unit"], separate_by="machine")
    assert apart.metrics["r2"] > 0.99 > common.metrics["r2"] + 0.3
    many = machines(lambda t: t.assign(machine=pd.Series(range(len(t))).mod(20).astype(str)))
    with pytest.raises(ValueError, match="more than 12"):
        run(table=many, separate_by="machine")


def test_the_errors_name_the_worst_series_without_its_text(run, tmp_path):  # noqa: F811
    late = machines(
        lambda t: t.assign(load=t.load + 40 * ((t.machine == "SECRET-B") & (t.time >= "2026-01-10")))
    )
    run(table=late, series=["machine"], categorical=["machine"])
    text = (tmp_path / "errors.json").read_text(encoding="utf-8")
    worst = json.loads(text)["worst_series"][0]
    assert "SECRET" not in text and worst["series"] == {"machine": "level 2"}
    assert worst["share_of_squared_error"] > 0.7 and worst["bias"] < -20
    assert worst["validation"]["mean"] > worst["training"]["mean"] + 20


def test_what_is_repeated_is_said_once():
    records = [{"track": str(n), "parameters": {"model": "ridge", "alpha": n}} for n in (1, 2, 2)]
    short = without_repeating(records, "experiments")
    assert short["parameters_of_all_experiments"] == {"model": "ridge"}
    assert [r["parameters"] for r in short["experiments"]] == [{"alpha": 1}, {"alpha": 2}]
    assert records[0]["parameters"]["model"] == "ridge"
    assert without_repeating(records[:1], "experiments") == {"experiments": records[:1]}


def test_the_oldest_experiments_keep_their_numbers_when_nothing_else_can_go(team):  # noqa: F811
    hopeless(team)
    gateway = team.engine._gateway
    one = {"hypothesis": "h" * 300, "summary": "s" * 300, "relies_on": {"x": 1.0}, "decision": "rejected"}
    tried = [one | {"iteration": n, "parameters": {"p": n}, "metrics": {"r2": n}} for n in range(24)]
    history = Section("metrics", "experiments", {"iterations": tried})
    gateway.policy = gateway.policy.model_copy(update={"max_prompt_chars": 8_000})
    prompt = gateway._render("I", [history], Focus)
    left = json.loads(prompt.split("<context>")[1].split("</context>")[0])["experiments"]["iterations"]
    assert [i["metrics"]["r2"] for i in left] == list(range(24)) and [i["parameters"]["p"] for i in left][
        0
    ] == 0
    assert "hypothesis" not in left[0] and left[-1] == tried[-1]


def test_a_long_memory_is_shortened_instead_of_stopping_the_work(team):  # noqa: F811
    state = hopeless(team)
    gateway = team.engine._gateway
    old = [{"track": str(n), "parameters": {"p": "x" * 900}, "metrics": {"r2": n}} for n in range(40)]
    memory = Section("metrics", "earlier_investigations", {"lessons": ["Keep me"], "experiments": old})
    gateway.policy = gateway.policy.model_copy(update={"max_prompt_chars": 20_000})
    prompt = gateway._render("I", [memory, team.engine._request_section(state)], Focus)
    assert len(prompt) <= 20_000 and "Keep me" in prompt and "left out" in prompt
    assert '"track": "39"' in prompt and '"track": "0"' not in prompt
    with pytest.raises(LLMError, match="policy limit"):
        gateway._render("I" * 20_000, [memory], Focus)
