"""The feature plan: declarative, justified by the EDA, causal and approved with the design."""

import json

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from adsl.contracts.investigation import InvestigationState, Status
from adsl.contracts.llm import ExperimentDesign, FeatureStep
from adsl.dashboard import data
from adsl.jobs import _tabular_features as build
from adsl.jobs import tabular_classification, tabular_regression
from adsl.llm.base import QuotaExhausted
from adsl.orchestration.cycles import carry_on
from test_eda_stage import CRITERIA, GRID, asked, design, measure, sensors, spoiled, start  # noqa: F401

STEPS = [
    {"op": "lag", "columns": ["a"], "rows": 2},
    {"op": "rolling_mean", "columns": ["a", "b"], "rows": 3},
    {"op": "rolling_std", "columns": ["a"], "rows": 3},
    {"op": "diff", "columns": ["a"], "rows": 1},
    {"op": "ratio", "columns": ["a"], "by": "b"},
    {"op": "impute", "columns": ["b"], "how": "forward_fill"},
    {"op": "clip", "columns": ["a"], "low": 0.05, "high": 0.95},
]


def applied(x, steps, series=None, train=None):
    series = np.zeros(len(x), int) if series is None else series
    train = np.arange(len(x)) < 60 if train is None else train
    return build.apply_steps(x, series, train, [FeatureStep(**s) for s in steps])


# The operations ----------------------------------------------------------------


def test_each_operation_computes_what_it_says():
    x = pd.DataFrame({"a": [1.0, 2, 4, 8], "b": [0.0, 2, np.nan, 4]})
    everything = np.ones(4, bool)
    found = applied(x, [s for s in STEPS if s["op"] != "clip"], train=everything)
    nan = np.nan
    expected = {
        "a lag 2": [nan, nan, 1, 2],
        "a mean 3": [1, 1.5, 7 / 3, 14 / 3],
        "a std 3": [nan, np.std([1, 2], ddof=1), np.std([1, 2, 4], ddof=1), np.std([2, 4, 8], ddof=1)],
        "a diff 1": [nan, 1, 2, 4],
        "a / b": [nan, 1, 2, 2],  # by zero is a gap; the gap of b was filled before
        "b": [0, 2, 2, 4],
    }
    for name, values in expected.items():
        np.testing.assert_allclose(found[name], values, err_msg=name)
    clipped = applied(pd.DataFrame({"a": np.arange(100.0)}), [STEPS[-1]])["a"]
    assert clipped.max() == pytest.approx(59 * 0.95) and clipped.min() == pytest.approx(59 * 0.05)


def test_nothing_looks_at_a_later_row_or_learns_outside_training():
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"a": rng.normal(size=100), "b": rng.normal(size=100)})
    x.loc[::7, "b"] = np.nan
    steps = [*STEPS, {"op": "impute", "columns": ["a"], "how": "median"}]
    series = np.arange(100) % 2
    before = applied(x, steps, series)
    for row in (60, 75, 99):
        later = x.copy()
        later.loc[row:] = 1e9
        pd.testing.assert_frame_equal(applied(later, steps, series).iloc[:row], before.iloc[:row])


def test_the_past_stays_inside_a_series():
    x = pd.DataFrame({"a": [1.0, 10, 2, 20, 3, 30]})
    steps = [{"op": "lag", "columns": ["a"], "rows": 1}, {"op": "rolling_mean", "columns": ["a"], "rows": 2}]
    found = applied(x, steps, np.array([0, 1, 0, 1, 0, 1]))
    np.testing.assert_allclose(found["a lag 1"], [np.nan, np.nan, 1, 10, 2, 20])
    np.testing.assert_allclose(found["a mean 2"], [1, 10, 1.5, 15, 2.5, 25])


@pytest.mark.parametrize("module", [tabular_regression, tabular_classification])
def test_the_target_is_never_an_input(module):
    for step in (
        {"op": "lag", "columns": ["y"], "rows": 1},
        {"op": "ratio", "columns": ["a"], "by": "y"},
    ):
        with pytest.raises(ValidationError, match="never an input"):
            module.Params(target="y", time_column="t", steps=[step])
    with pytest.raises(ValidationError, match="needs a time_column"):
        module.Params(target="y", steps=[STEPS[0]])
    for wrong in ({"op": "exec", "columns": ["a"]}, {"op": "lag", "columns": ["a"]}, {"op": "ratio"}):
        with pytest.raises(ValidationError):
            FeatureStep(**wrong)


@pytest.mark.parametrize("target", ["y", "kind"])
def test_both_jobs_run_the_steps(measure, target):  # noqa: F811
    job = {"y": tabular_regression.JOB, "kind": tabular_classification.JOB}[target]
    metric = {"y": "r2", "kind": "accuracy"}[target]
    given = {"target": target, "time_column": "time", "n_estimators": 20}
    given["exclude"] = ["kind", "twin"] if target == "y" else ["y", "twin"]
    steps = [
        {"op": "lag", "columns": ["ahead"], "rows": 3},
        {"op": "clip", "columns": ["spiky"]},
        {"op": "impute", "columns": ["holes"]},
        {"op": "ratio", "columns": ["spiky"], "by": "holes"},
    ]
    plain, planned = measure(sensors(), job, **given), measure(sensors(), job, steps=steps, **given)
    assert planned.metrics[metric] > plain.metrics[metric] + 0.2
    assert "6 features" in planned.summary and "4 features" in plain.summary
    with pytest.raises(ValueError, match="steps need numeric"):
        measure(sensors(), job, steps=[{"op": "clip", "columns": ["twin"]}], **given)


# The plan ----------------------------------------------------------------------

LAG = {"op": "lag", "columns": ["ahead"], "rows": 3, "finding": "ahead", "reason": "0.99 three rows before"}
CLIP = {"op": "clip", "columns": ["spiky"], "finding": "outliers", "reason": "1.2% far away"}
FILL = {"op": "impute", "columns": ["holes"], "finding": "missing", "reason": "25% empty"}
MEAN = {"op": "rolling_mean", "columns": ["ahead"], "rows": 6, "finding": "ahead", "reason": "noise"}
TWIN = {"column": "twin", "finding": "leakage", "reason": "it is the target"}
STUCK = {"column": "stuck", "finding": "frozen", "reason": "stopped"}


def plan(**changes):
    variations = [
        {"name": "Delay", "hypothesis": "The delay is enough.", "without": [2]},
        {"name": "Smooth", "hypothesis": "The level matters too.", "add": [MEAN]},
    ]
    return {"summary": "S", "base": [LAG, CLIP], "exclude": [TWIN, STUCK], "variations": variations} | changes


def proposal(**parameters):
    found = design(**parameters)
    del found["parameters"]["lags"]
    return found


def tracks(*steps):
    listed = [
        {
            "track": name,
            "hypothesis": "H",
            "rationale": "R",
            "parameters": {"grid": GRID, "n_estimators": 20} | own,
        }
        for name, own in steps
    ]
    return {"rationale": "R", "job_type": "tabular_regression", "objective_metric": "r2"} | {
        "acceptance_criteria": CRITERIA,
        "tracks": listed,
    }


def ops(iteration):
    return [s["op"] for s in iteration.design.parameters["steps"]]


TWO = tracks(("A", {"feature_set": "Delay"}), ("B", {"feature_set": "Smooth"}))


def test_the_plan_is_approved_with_the_design(start):  # noqa: F811
    state = start({"features": [plan()], "design": [proposal(feature_set="Smooth")]})
    assert [r.stage for r in start.backend.requests] == ["triage", "features", "design"]
    assert state.status is Status.AWAITING_APPROVAL, (state.reason, state.features.problems)
    (iteration,) = state.iterations
    assert ops(iteration) == ["lag", "clip", "rolling_mean"]
    assert iteration.design.parameters["exclude"] == ["twin", "stuck"]
    (prompt,) = asked(start.backend, "design")
    schema = prompt[prompt.index("parameters_schema") : prompt.index("question_fixed")]
    assert "how_to_use_it" in prompt and '"lags"' not in schema and '"history"' not in schema
    assert "SECRET" not in "".join(r.prompt for r in start.backend.requests)

    key = str(state.request.investigation_id)
    shown = data.detail(start.lab, key)
    json.dumps(shown, allow_nan=False)
    assert {"stage": "features", "status": "done"} in shown["stages"]
    assert shown["state"]["features"]["plan"]["base"][0]["label"] == "lag 3: ahead"
    state = start.engine.approve(key)
    assert state.status is Status.ACCEPTED, (state.reason, state.errors)
    report = (start.lab.reports / key / "report.md").read_text("utf-8")
    assert "## Plan de variables" in report and "lag 3: ahead" in report
    assert carry_on(state, tabular_regression.JOB, offline=True)[1].features.base


@pytest.mark.parametrize(
    ("wrong", "message"),
    [
        ({"base": [LAG | {"columns": ["holes"]}]}, "ahead says nothing about ['holes']"),
        ({"base": [CLIP | {"columns": ["nope"]}]}, "says nothing about ['nope']"),
        ({"base": [LAG | {"columns": ["y"]}]}, "says nothing about ['y']"),
        (
            {
                "base": [{"op": "ratio", "by": "y", "columns": ["ahead"], "finding": "ahead", "reason": "R"}],
                "variations": [],
            },
            "target",
        ),
        ({"base": [LAG, CLIP], "exclude": [TWIN | {"column": "holes"}]}, "leakage says nothing"),
        (
            {"exclude": [{"column": "spiky", "finding": "outliers", "reason": "R"}]},
            "excluded columns ['spiky']",
        ),
        ({"variations": [{"name": "base", "hypothesis": "H", "without": [1]}]}, "base is taken"),
        ({"variations": [{"name": "X", "hypothesis": "H", "without": [7]}]}, "no steps [7]"),
        ({"variations": [{"name": "X", "hypothesis": "H"}]}, "changes nothing"),
        ({"base": [LAG | {"op": "python"}]}, "base.0.op"),
    ],
)
def test_a_step_without_a_finding_or_outside_the_list_is_refused(start, wrong, message):  # noqa: F811
    state = start({"features": [plan(**wrong)], "design": [design()]})
    assert message in state.features.problems[0], state.features.problems
    assert state.features.plan is None and state.status is Status.AWAITING_APPROVAL  # it goes on without
    state = start({"features": [plan(**wrong), plan()], "design": [proposal()]})
    assert state.features.plan and ops(state.iterations[0]) == ["lag", "clip"]  # repaired; base by default


def test_tracks_share_the_base_and_cannot_leave_the_plan(start):  # noqa: F811
    state = start({"features": [plan()], "plan": [TWO]}, tracks=2)
    assert state.status is Status.AWAITING_APPROVAL, state.reason
    assert [ops(i) for i in state.iterations] == [["lag"], ["lag", "clip", "rolling_mean"]]
    for own, message in (
        ({"lags": [1]}, "leave out ['lags']"),
        ({"history": [{"by": ["ahead"]}]}, "leave out ['history']"),
        ({"steps": [STEPS[0]]}, "first experiments use the plan"),
        ({"feature_set": "Nope"}, "must be one of"),
        ({"exclude": []}, "already fixed exclude"),
    ):
        state = start({"features": [plan()], "plan": [tracks(("A", own))]}, tracks=2)
        assert state.status is Status.NEEDS_REVIEW and message in state.reason, (own, state.reason)


def test_history_belongs_to_the_person_even_without_a_plan(start):  # noqa: F811
    wrong = design(history=[{"by": ["ahead"]}])
    state = start({"design": [wrong]}, features=False)
    assert "only the user's design file can set history" in state.reason
    manual = ExperimentDesign.model_validate(
        design(target="y", time_column="time", history=[{"by": ["ahead"]}], exclude=["twin"])
    )
    state = start(manual=manual, target=None, time_column=None, max_iterations=1, features=True)
    assert state.features is None  # nobody else is going to propose anything
    assert (
        start.engine.approve(str(state.request.investigation_id)).iterations[0].result.status == "succeeded"
    )


def test_the_expert_adjusts_features_but_not_the_exclusions(start):  # noqa: F811
    mine = [{"op": "lag", "columns": ["ahead"], "rows": 2}, {"op": "lag", "columns": ["ahead"], "rows": 3}]

    def review(**parameters):
        step = {"track": "A", "hypothesis": "H", "rationale": "R"}
        step["parameters"] = {"grid": GRID, "n_estimators": 20} | parameters
        stopped = [{"track": "B", "reason": "R"}]
        return {"summary": "S", "decision": "continue", "stopped": stopped, "next_steps": [step]}

    finish = {"summary": "S", "decision": "finish", "chosen_iteration": 3}
    banned = review(steps=[{"op": "lag", "columns": ["twin"], "rows": 1}])
    script = {"features": [plan()], "plan": [TWO]}
    script["expert"] = [banned, review(steps=mine, exclude=[]), finish]
    state = start(script, tracks=2, consult=False, max_rounds=2)
    state = start.engine.approve(str(state.request.investigation_id))
    assert state.status is Status.ACCEPTED, (state.reason, state.errors)
    third = state.iterations[2].design.parameters
    assert third["steps"] == mine and third["exclude"] == ["twin", "stuck"]
    prompts = asked(start.backend, "expert")
    assert "excluded columns ['twin']" in prompts[1] and "feature_plan" in prompts[0]


def test_a_design_file_keeps_its_exclusions(start):  # noqa: F811
    manual = ExperimentDesign.model_validate(
        design(target="y", time_column="time", exclude=["twin", "stu*"], previous_value_known=False)
    )
    changes = {"target": None, "time_column": None, "tracks": 3}
    script = {"features": [plan(), plan(exclude=[])], "plan": [{k: TWO[k] for k in ("rationale", "tracks")}]}
    state = start(script, manual=manual, **changes)
    assert "already froze the exclusions" in asked(start.backend, "features")[1]
    assert state.status is Status.AWAITING_APPROVAL, state.reason
    assert all(i.design.parameters["exclude"] == ["twin", "stu*"] for i in state.iterations)
    assert "steps" not in state.iterations[0].design.parameters  # the person's own runs as it is


def test_a_note_plans_the_features_again(start):  # noqa: F811
    script = {"features": [plan(), plan(base=[LAG])], "plan": [TWO, tracks(("A", {"feature_set": "Smooth"}))]}
    script["features"][1]["variations"] = plan()["variations"][1:]
    state = start(script, tracks=2)
    state = start.engine.approve(str(state.request.investigation_id), note="do not clip")
    assert "do not clip" in asked(start.backend, "features")[1]
    assert state.status is Status.AWAITING_APPROVAL and [ops(i) for i in state.iterations] == [
        ["lag", "rolling_mean"]
    ]


def test_the_plan_takes_the_place_of_the_agreement(start):  # noqa: F811
    state = start({"features": [plan()], "design": [proposal()]}, explore=True)
    stages = [r.stage for r in start.backend.requests]
    assert stages == ["triage", "explore", "explore", "explore", "doubts", "features", "design"]
    (prompt,) = asked(start.backend, "features")
    assert "Canned offline finding" in prompt and "Canned offline doubt" in prompt and state.features.plan


def test_the_limits_of_calls_hold(start):  # noqa: F811
    state = start({"design": [design()]}, max_llm_calls=4, features=True)
    assert "not enough calls" in state.features.problems[0] and state.status is Status.AWAITING_APPROVAL
    assert start({"features": [QuotaExhausted("no")]}).status is Status.NEEDS_REVIEW


def test_no_prompt_of_the_plan_changes_with_later_rows(start):  # noqa: F811
    seen = []
    for rows in (None, slice(600, 800), slice(800, None)):
        table = sensors() if rows is None else spoiled(sensors(), rows)
        start({"features": [plan()], "design": [proposal()]}, table)
        seen.append([r.prompt for r in start.backend.requests])
    assert len(seen[0]) == 3 and seen[0] == seen[1] == seen[2]


def test_a_very_wide_table_still_gets_its_plan(start):  # noqa: F811
    rng = np.random.default_rng(0)
    many = {
        f"PLANT_AREA_{n:03d}.SENSOR_WITH_A_LONG_NAME.PV": np.where(
            rng.random(1000) < 0.02, np.nan, rng.normal(size=1000)
        )
        for n in range(700)
    }
    table = pd.concat([sensors(), pd.DataFrame(many)], axis=1)
    script = {"features": [plan()], "design": [proposal()]}
    state = start(script, table, explore=True)
    assert state.status is Status.AWAITING_APPROVAL, (state.reason, state.features.problems)
    assert state.features.plan and state.exploration.analysts
    limit = start.engine.profile.data_policy.max_prompt_chars
    assert max(len(r.prompt) for r in start.backend.requests) <= limit
    assert "columns_not_listed" in asked(start.backend, "design")[0]
    assert "signals_ahead_of_the_target" in asked(start.backend, "design")[0]


def test_an_investigation_of_before_the_plan_still_opens(start):  # noqa: F811
    state = start(features=False)
    old = state.model_dump(mode="json")
    del old["features"], old["request"]["features"]
    opened = InvestigationState.model_validate_json(json.dumps(old))
    start.engine.store.save(opened, None)
    key = str(opened.request.investigation_id)
    assert "features" not in [s["stage"] for s in data.detail(start.lab, key)["stages"]]
    done = start.engine.approve(key)
    assert done.stage == "done" and done.features is None, done.errors
