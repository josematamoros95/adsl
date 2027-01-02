"""A small invented competition, from its CSV files to the submission, with the fake backend."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from adsl.cli import app
from adsl.config import new_profile
from adsl.contracts.investigation import InvestigationRequest, Paper, Stage, Status
from adsl.contracts.llm import JoinPlan
from adsl.dashboard import data
from adsl.execution.job_types import JobContext
from adsl.jobs import _tabular_features as build
from adsl.jobs import competition as jobs
from adsl.jobs import table_profile, tabular_regression
from adsl.library import search
from adsl.llm.base import PromptTooLong
from adsl.llm.fake import FakeBackend
from adsl.orchestration.competition import join_problems
from adsl.orchestration.engine import Engine, RequestError

BUILDINGS, DAYS = 12, 105
JOINS = [
    {"table": "buildings", "on": ["building"], "reason": "its size"},
    {"table": "weather_train", "table_for_test": "weather_test", "on": ["site", "when"], "reason": "heat"},
]


def use(building, hour, heat):
    """The truth: a level for each building, a cycle of the day and the weather."""
    return np.expm1(1 + building / 4 + 0.5 * np.sin(hour / 24 * 2 * np.pi) + 0.03 * heat)


def write_competition(folder):
    rng = np.random.default_rng(0)
    folder.mkdir(parents=True, exist_ok=True)
    meta = pd.DataFrame({"building": range(BUILDINGS), "site": np.arange(BUILDINGS) % 2})
    meta = meta.assign(
        size=rng.integers(100, 999, BUILDINGS), use=["SECRET-a", "SECRET-b"] * (BUILDINGS // 2)
    )
    meta.to_csv(folder / "buildings.csv", index=False)
    truth = None
    for side, start in (("train", "2016-01-01"), ("test", "2016-04-15")):
        when = pd.date_range(start, periods=DAYS * 8, freq="3h")
        heat = pd.DataFrame({"site": np.repeat([0, 1], len(when)), "when": np.tile(when, 2)})
        heat["heat"] = (10 + 8 * np.sin(heat.index / 300) + rng.normal(0, 2, len(heat))).round(2)
        heat.to_csv(folder / f"weather_{side}.csv", index=False)
        rows = pd.DataFrame(
            {"building": np.tile(range(BUILDINGS), len(when)), "when": when.repeat(BUILDINGS)}
        )
        full = rows.merge(meta).merge(heat).sort_values(["when", "building"])
        value = use(full.building, full.when.dt.hour, full.heat) * np.exp(rng.normal(0, 0.05, len(full)))
        if side == "train":
            rows = rows.assign(only_in_train=value.to_numpy() * 2, reading=value.round(4).to_numpy())
        else:
            rows.insert(0, "row", np.arange(len(rows)) + 7000)
            truth = value.to_numpy()
        rows.to_csv(folder / f"{side}.csv", index=False)
    pd.DataFrame({"row": np.arange(len(truth)) + 7000, "reading": 0}).to_csv(
        folder / "sample_submission.csv", index=False
    )
    return truth


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder = tmp_path_factory.mktemp("made") / "little"
    return folder, write_competition(folder)


def run_job(job, folder, paths, **params):
    folder.mkdir()
    return job.run(JobContext(job.params_model(**params), 1, folder, tuple(paths), False))


@pytest.fixture(scope="module")
def parts(made, tmp_path_factory):
    """The tables read and joined in two parts."""
    root = tmp_path_factory.mktemp("parts")
    run_job(jobs.READ, root / "tables", sorted(made[0].glob("*.csv")))
    tables = sorted((root / "tables").glob("*.parquet"))
    asked = {"target": "reading", "time_column": "when", "joins": JOINS, "rows_per_part": 6000}
    run_job(jobs.JOIN, root / "parts", tables, **asked)
    return root


# Reading and joining -----------------------------------------------------------


def test_the_join_is_the_one_asked_for_and_loses_nothing(made, parts):
    folder = made[0]
    done = json.loads((parts / "parts" / jobs.PREPARED).read_text())
    assert (done["parts"], done["kept_together"], done["split"]) == (2, "building", "weeks")
    assert done["left_out_because_test_lacks_them"] == ["only_in_train"]
    meta = pd.read_csv(folder / "buildings.csv")
    for side in ("train", "test"):
        found = [pd.read_parquet(parts / "parts" / f"{side}-00{n}.parquet") for n in range(2)]
        assert not set(found[0].building) & set(found[1].building)
        weather = pd.read_csv(folder / f"weather_{side}.csv", parse_dates=["when"])
        expected = pd.read_csv(folder / f"{side}.csv", parse_dates=["when"]).merge(meta).merge(weather)
        keys = ["when", "building"]
        got = pd.concat(found).sort_values(keys)
        expected = expected.sort_values(keys)
        assert len(got) == len(expected) and "only_in_train" not in got
        for name in ("site", "size", "heat"):
            np.testing.assert_allclose(got[name], expected[name], rtol=1e-6)
        assert got["use"].tolist() == expected["use"].tolist()
        if side == "test":
            assert sorted(got[jobs.POSITION]) == list(range(len(expected))) and "row" not in got
            assert "reading" not in got


def test_a_join_that_repeats_rows_is_refused(made, parts, tmp_path):
    tables = json.loads((parts / "tables" / jobs.TABLES).read_text())

    def problems(*joins):
        return " ".join(join_problems(JoinPlan(joins=list(joins)), tables))

    assert problems(*JOINS) == ""
    assert "would be duplicated" in problems(JOINS[0], JOINS[1] | {"on": ["when"]})
    assert "have no columns ['site']" in problems(JOINS[1], JOINS[0])
    assert "cannot be joined: ['train']" in problems({"table": "train", "on": ["building"]})
    assert "joined twice" in problems(JOINS[0], JOINS[0])
    paths = sorted((parts / "tables").glob("*.parquet"))
    with pytest.raises(ValueError, match="duplicate rows"):
        wrong = [JOINS[0], JOINS[1] | {"on": ["when"]}]
        run_job(jobs.JOIN, tmp_path / "x", paths, target="reading", time_column="when", joins=wrong)


def test_types_that_change_late_in_a_file_are_read(tmp_path, monkeypatch):
    from adsl.jobs import _competition

    monkeypatch.setattr(_competition, "BLOCK_BYTES", 2000)
    rows = pd.DataFrame({"n": range(900), "empty_at_first": [None] * 600 + [1.5] * 300})
    rows["code"] = [str(i) for i in range(800)] + ["B1"] * 100
    rows["whole"] = [1] * 850 + [0.5] * 50
    rows.to_csv(tmp_path / "t.csv", index=False)
    _competition._convert(tmp_path / "t.csv", tmp_path / "t.parquet")
    found = pd.read_parquet(tmp_path / "t.parquet")
    assert found.code.iloc[-1] == "B1" and found.code.iloc[3] == "3"
    assert found.whole.iloc[-1] == 0.5 and found.empty_at_first.notna().sum() == 300


# Whole weeks -------------------------------------------------------------------


def weeks_of(table):
    p = tabular_regression.Params(target="reading", time_column="when", split="weeks")
    return build.split_rows(table.when, p)


def test_hidden_weeks_are_whole_and_from_every_season():
    times = pd.Series(pd.date_range("2016-01-01", "2016-12-31 23:00", freq="h"))
    p = tabular_regression.Params(target="y", time_column="t", split="weeks")
    split = build.split_rows(times, p)
    week = build.weeks(times)
    sets = [set(week[rows]) for rows in split]
    assert sum(map(len, split)) == len(times) and sum(map(len, sets)) == len(set(week))
    for rows in split[1:]:
        assert 0.15 < len(rows) / len(times) < 0.25
        assert set(times[rows].dt.quarter) == {1, 2, 3, 4}


SPLIT = {"target": "reading", "time_column": "when", "split": "weeks", "target_transform": "log1p"}


@pytest.fixture
def table(parts):
    found = pd.read_parquet(parts / "parts/train-000.parquet")
    return found.sort_values("when", kind="stable").reset_index(drop=True)


def spoiled(table, rows):
    table = table.copy()
    table.loc[rows, ["heat", "size"]] = 9e5
    table.loc[rows, "reading"] = 9e5 + np.arange(len(rows))
    table.loc[rows, "use"] = "SECRET-new"
    return table


@pytest.mark.parametrize("which", [1, 2], ids=["validation", "holdout"])
def test_the_eda_never_uses_the_hidden_weeks(table, tmp_path, which):
    def measure(rows, name):
        path = tmp_path / f"{name}.parquet"
        rows.to_parquet(path)
        run_job(table_profile.JOB, tmp_path / name, [path], **SPLIT)
        return (tmp_path / name / table_profile.FACTS).read_bytes()

    parts = weeks_of(table)
    clean = measure(table, "clean")
    assert measure(spoiled(table, parts[which]), "hidden") == clean
    assert measure(spoiled(table, parts[0][:50]), "seen") != clean  # the comparison can fail
    assert b"SECRET" not in clean and b"gaps in time" not in clean


def test_nothing_but_the_holdout_metrics_depends_on_the_holdout(table, tmp_path):
    asked = SPLIT | {
        "previous_value_known": False,
        "series": ["building"],
        "history": [{"by": ["hour"]}],
        "categorical": ["use"],
        "calendar": ["hour"],
        "grid": {"learning_rate": [0.05, 0.2]},
        "n_estimators": 20,
    }

    def outcome(rows, name):
        path = tmp_path / f"{name}.parquet"
        rows.to_parquet(path)
        done = run_job(tabular_regression.JOB, tmp_path / name, [path], **asked)
        return done.metrics, done.summary, (tmp_path / name / "errors.json").read_text()

    parts = weeks_of(table)
    for false_alarm in ("gaps in time", "rests on history"):
        assert false_alarm not in outcome(table, false_alarm[:4])[1]
    assert outcome(table, "a") == outcome(spoiled(table, parts[2]), "b")
    assert outcome(table, "c")[0] != outcome(spoiled(table, parts[0][:50]), "d")[0]


# The submission ----------------------------------------------------------------


@pytest.fixture
def pieces(tmp_path):
    def go(sample, test, positions, values):
        pd.DataFrame({"id": sample, "y": 0}).to_parquet(tmp_path / "sample_submission.parquet")
        pd.DataFrame({"id": test, "x": 1}).to_parquet(tmp_path / "test.parquet")
        rows = pd.DataFrame({"position": positions, "prediction": values})
        rows.to_parquet(tmp_path / jobs.PREDICTIONS)
        paths = [tmp_path / f"{n}.parquet" for n in ("sample_submission", "test", "predictions")]
        run_job(jobs.WRITE, tmp_path / "out", paths, id_column="id", prediction_column="y")
        return pd.read_csv(tmp_path / "out" / jobs.SUBMISSION)

    return go


def test_the_submission_follows_the_ids_of_the_sample(pieces):
    found = pieces(["c", "a", "b"], ["a", "b", "c"], [2, 0, 1], [3.0, 1.0, 2.0])
    assert found.to_dict("list") == {"id": ["c", "a", "b"], "y": [3.0, 1.0, 2.0]}


@pytest.mark.parametrize(
    ("sample", "positions", "values", "message"),
    [
        ([1, 2, 9], [0, 1, 2], [1.0, 1.0, 1.0], "not the same"),
        ([1, 1, 2], [0, 1, 2], [1.0, 1.0, 1.0], "not the same"),
        ([1, 2, 3], [0, 1], [1.0, 1.0], "1 test rows do not have exactly one"),
        ([1, 2, 3], [0, 1, 2, 2], [1.0] * 4, "1 test rows do not have exactly one"),
        ([1, 2, 3], [0, 1, 2], [1.0, np.nan, 1.0], "not finite"),
    ],
)
def test_a_wrong_submission_is_never_written(pieces, tmp_path, sample, positions, values, message):
    with pytest.raises(ValueError, match=message):
        pieces(sample, [1, 2, 3], positions, values)
    assert not (tmp_path / "out" / jobs.SUBMISSION).exists()


# The whole way -----------------------------------------------------------------

GOOD = {
    "series": ["building"],
    "calendar": ["hour"],
    "history": [{"by": []}, {"by": ["hour"]}],
    "grid": {"learning_rate": [0.1, 0.2]},
    "n_estimators": 40,
}
PLAN = {
    "rationale": "R",
    "job_type": "tabular_regression",
    "objective_metric": "r2",
    "acceptance_criteria": [{"metric": "r2", "op": ">=", "threshold": 0.01}],
    "tracks": [
        {"track": "Level", "hypothesis": "H", "rationale": "R", "parameters": GOOD},
        {
            "track": "Plain",
            "hypothesis": "H",
            "rationale": "R",
            "parameters": {"n_estimators": 10, "grid": {"learning_rate": [0.1, 0.3]}},
        },
    ],
}
FINISH = {"summary": "S", "lessons": [], "decision": "finish", "chosen_iteration": 1}
SCRIPT = {"joins": [{"joins": JOINS}], "plan": [PLAN], "expert": [FINISH]}


@pytest.fixture
def compete(tracked_lab, made):
    new_profile(tracked_lab, "little", made[0], True)

    def go(script=None, engine=None, files=None, **changes):
        go.backend = FakeBackend(SCRIPT | (script or {}))
        go.engine = Engine(tracked_lab, "little", go.backend)
        if engine:
            engine(go.engine)
        values = {"title": "T", "objective": "O", "profile": "little", "target": "reading"}
        values |= {"datasets": files or [str(f) for f in sorted(made[0].glob("*.csv"))]}
        values |= {"competition": {"metric": "rmsle", "rows_per_part": 6000}, "tracks": 2}
        values |= {"explore": False, "consult": False, "max_llm_calls": 15}
        return go.engine.start(InvestigationRequest(**(values | changes)))

    go.lab = tracked_lab
    return go


def test_it_goes_from_the_files_to_a_good_submission_without_stopping(compete, made):
    state = compete()
    assert state.status is Status.ACCEPTED, (state.reason, state.errors, state.competition.problems)
    stages = [r.stage for r in compete.backend.requests]
    assert stages == ["triage", "joins", "features", "plan", "expert", "critic"]
    assert not any("SECRET" in r.prompt for r in compete.backend.requests)

    found = pd.read_csv(state.competition.submission)
    sample = pd.read_csv(made[0] / "sample_submission.csv")
    assert list(found) == list(sample) and found.row.tolist() == sample.row.tolist()
    error = np.sqrt(np.mean((np.log1p(found.reading) - np.log1p(made[1])) ** 2))
    assert error < 0.15 < 0.8 < np.log1p(made[1]).std()

    design = state.iterations[0].design
    (criterion,) = design.acceptance_criteria  # the model asked for an easy one of its own
    assert (design.objective_metric, criterion.metric, criterion.op) == ("rmse", "rmse", "<=")
    mean = state.exploration.facts["error_of_predicting_the_mean"]["rmse"]
    assert criterion.threshold == mean
    first = state.iterations[0].result.parameters
    assert first["split"] == "weeks" and first["target_transform"] == "log1p"
    assert first["history"] and first["previous_value_known"] is False
    assert [i.result.holdout_measured for i in state.iterations] == [False, False, True]

    shown = data.detail(compete.lab, str(state.request.investigation_id))
    json.dumps(shown, allow_nan=False)
    done = {s["stage"] for s in shown["stages"] if s["status"] == "done"}
    assert {"prepare_tables", "submission"} <= done
    assert shown["state"]["competition"]["parts_done"] == 2
    report = Path(state.report_path).read_text("utf-8")
    assert "submission.csv" in report and "semanas completas" in report


def test_the_goal_of_the_person_wins_and_a_miss_still_gives_a_file(compete):
    state = compete(competition={"metric": "rmsle", "rows_per_part": 6000, "goal": 0.001}, max_rounds=1)
    assert state.iterations[0].design.acceptance_criteria[0].threshold == 0.001
    # The expert may not confirm what missed the goal, and then the calls end: the verdict says so.
    assert state.status is not Status.ACCEPTED
    assert state.competition.iteration == 1 and Path(state.competition.submission).is_file()
    assert not any(i.result.holdout_measured for i in state.iterations)


def test_a_wrong_join_is_sent_back_once_and_then_stops_the_run(compete):
    wrong = {"joins": [JOINS[0], JOINS[1] | {"on": ["when"]}]}
    state = compete({"joins": [wrong, {"joins": JOINS}]})
    assert state.status is Status.ACCEPTED
    assert "would be duplicated" in [r.prompt for r in compete.backend.requests if r.stage == "joins"][1]
    state = compete({"joins": [wrong]})
    assert state.status is Status.NEEDS_REVIEW and not state.iterations


def test_a_failed_prediction_is_told_and_keeps_the_verdict(compete, monkeypatch):
    from adsl.orchestration.competition import CompetitionFlow

    real = CompetitionFlow._run

    def fails(self, state, job_type, params, data_, name):
        if name == "predict-001":
            params = {"parameters": params["parameters"] | {"categorical": ["nothing"]}}
        return real(self, state, job_type, params, data_, name)

    monkeypatch.setattr(CompetitionFlow, "_run", fails)
    state = compete()
    assert state.status is Status.ACCEPTED and state.competition.submission is None
    assert state.competition.parts_done == 1 and "nothing" in state.competition.problems[-1]
    assert "Sin archivo de envío" in Path(state.report_path).read_text("utf-8")


def test_history_stays_closed_outside_a_competition(tracked_lab, parts):
    folder = parts / "parts"
    new_profile(tracked_lab, "plain", folder, True)
    design = {k: v for k, v in PLAN.items() if k != "tracks"} | {"hypothesis": "H", "parameters": GOOD}
    backend = FakeBackend({"design": [design]})
    values = {"title": "T", "objective": "O", "profile": "plain", "features": False, "explore": False}
    values |= {"datasets": [str(folder / "train-000.parquet")], "target": "reading", "time_column": "when"}
    state = Engine(tracked_lab, "plain", backend).start(InvestigationRequest(**values))
    assert state.status is Status.NEEDS_REVIEW and "history" in state.reason


def test_the_team_is_seen_joining_and_predicting(compete, monkeypatch):
    seen = {}

    def watch(engine):
        save = engine.store.save

        def spy(state, message):
            save(state, message)
            if state.stage in (Stage.PREPARE, Stage.EDA, Stage.SUBMISSION):
                people = data.live(compete.lab)["people"]
                seen.setdefault(state.stage, []).append(
                    [p["says"] for p in people if p["doing"] == "working"]
                )

        monkeypatch.setattr(engine.store, "save", spy)

    compete(engine=watch)
    assert seen[Stage.PREPARE][0] == ["leyendo los archivos"]
    assert seen[Stage.PREPARE][-1] == ["uniendo las tablas"]
    assert seen[Stage.EDA][0] == ["midiendo las filas de entrenamiento"]
    assert [s[0] for s in seen[Stage.SUBMISSION]][-3:] == [
        f"prediciendo las filas de test: {n} de 2 partes" for n in range(3)
    ]


def test_a_long_search_still_fits_in_the_prompt_of_the_expert(compete, monkeypatch):
    """Found with a table as wide as ASHRAE: the first review did not fit, and the search ended there."""
    policy = {"llm_enabled": True, "allowed_payload": ["metadata", "metrics"], "max_prompt_chars": 25000}

    def narrow(engine):
        engine.profile = engine.profile.model_copy(
            update={"data_policy": engine.profile.data_policy.model_validate(policy)}
        )

    def again(n):
        step = PLAN["tracks"][0] | {"parameters": GOOD | {"n_estimators": 40 + n}}
        return (
            FINISH
            | {"decision": "continue", "chosen_iteration": None, "next_steps": [step]}
            | {"stopped": [{"track": "Plain", "reason": "R"}] if n == 1 else []}
        )

    expert = [*(again(n) for n in range(1, 6)), FINISH]
    state = compete({"expert": expert}, engine=narrow, max_rounds=6)
    assert state.status is Status.ACCEPTED, state.reason
    prompts = [r.prompt for r in compete.backend.requests if r.stage == "expert"]
    assert len(prompts) == 6 and max(map(len, prompts)) <= 25000
    context = json.loads(prompts[-1].split("<context>")[1].split("</context>")[0])
    tried = context["experiments"]["iterations"]
    assert len(tried) == 7 and all("rmse" in i["metrics"] for i in tried)
    assert "summary" not in tried[0] and "summary" in tried[-1]


def test_the_best_is_confirmed_when_the_review_does_not_fit(compete):
    state = compete({"expert": [PromptTooLong("prompt has 40000 characters")]})
    assert state.status is Status.ACCEPTED and "no longer fit" in str(
        [e["message"] for e in compete.engine.store.events(str(state.request.investigation_id))]
    )


def test_the_searches_of_a_competition_wait_and_the_rest_does_not(compete, monkeypatch):
    monkeypatch.setattr(FakeBackend, "name", "scripted")  # offline runs search nothing
    monkeypatch.setattr(
        search,
        "find_papers",
        lambda queries, space: ([Paper(id="paper-1", title="Loads", authors="A", abstract="A", url="u")], []),
    )
    state = compete(papers=True)
    assert state.status is Status.AWAITING_APPROVAL and state.stage is Stage.LIBRARY
    assert state.competition.prepared and not state.library.papers and not state.iterations
    done = compete.engine.approve(str(state.request.investigation_id))
    assert done.status is Status.ACCEPTED and done.library.papers and done.competition.submission


def test_what_a_competition_does_not_take(compete, made):
    with pytest.raises(RequestError, match="cycles"):
        compete(cycles=2)
    with pytest.raises(RequestError, match="exactly one file for test"):
        compete(files=[str(made[0] / "train.csv")])


def test_the_command_checks_the_folder_and_keeps_one_profile_for_it(home, made, tmp_path, monkeypatch):
    monkeypatch.setenv("ADSL_HOME", str(home))
    asked = ["--target", "reading", "--metric", "rmsle", "--queue"]
    runner = CliRunner()
    (tmp_path / "empty").mkdir()
    assert "--papers" in runner.invoke(app, ["kaggle", "--help"], env={"COLUMNS": "200"}).output
    result = runner.invoke(app, ["kaggle", str(tmp_path / "empty"), *asked])
    assert result.exit_code == 1 and "exactly one file for train.csv" in result.output
    for _ in range(2):
        result = runner.invoke(app, ["kaggle", str(made[0]), *asked])
        assert result.exit_code == 0 and "queued as" in result.output, result.output
    assert (home / "config/profiles/kaggle-little.yaml").is_file()
    other = tmp_path / "little"
    write_competition(other)
    result = runner.invoke(app, ["kaggle", str(other), *asked])
    assert result.exit_code == 1 and "is for another folder" in result.output
    result = runner.invoke(app, ["kaggle", str(made[0]), "--target", "reading", "--metric", "auc"])
    assert result.exit_code == 1
