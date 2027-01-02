import copy
import json
import threading
import time

import pytest
from typer.testing import CliRunner

from adsl.cli import app
from adsl.config import load_lab
from adsl.contracts.investigation import InvestigationRequest, Status
from adsl.contracts.llm import ExperimentDesign
from adsl.dashboard import data
from adsl.execution.runner import JobRunner
from adsl.llm.base import QuotaExhausted
from adsl.llm.fake import DEMO_REPLIES, FakeBackend
from adsl.orchestration.engine import Engine, RequestError
from adsl.orchestration.tracks import continue_from
from test_end_to_end import STRONG, WEAK, design, request

FINISH = {"summary": "S", "decision": "finish"}


def step(track, **parameters):
    return {"track": track, "hypothesis": f"H {track}", "rationale": "R", "parameters": parameters}


def plan(*steps, threshold=0.6):
    return copy.deepcopy(DEMO_REPLIES["plan"][0]) | {
        "tracks": list(steps),
        "acceptance_criteria": [{"metric": "r2", "op": ">=", "threshold": threshold}],
    }


@pytest.fixture
def go(tracked_lab):
    def start(script=None, manual=None, earlier=None, **changes):
        start.backend = FakeBackend(script)
        start.engine = Engine(tracked_lab, "demo", start.backend)
        return start.engine.start(request(**({"tracks": 3} | changes)), manual, None, earlier)

    return start


def asked(backend, stage):
    return [r.prompt for r in backend.requests if r.stage == stage]


def test_tracks_run_in_rounds_and_only_the_chosen_one_sees_the_holdout(go, tracked_lab):
    state = go()
    assert state.status is Status.ACCEPTED, (state.reason, state.errors)
    assert [(i.round, i.track, i.final) for i in state.iterations] == [
        (1, "Small boosting", False),
        (1, "Shallow forest", False),
        (1, "Slow boosting", False),
        (1, "Slow boosting", False),  # it had fallen behind and asked for help
        (2, "Small boosting", False),
        (2, "Slow boosting", False),
        (2, "Small boosting", True),
    ]
    *tried, final = state.iterations
    assert not any("holdout_r2" in i.result.metrics or i.result.holdout_measured for i in tried)
    assert "holdout_r2" in final.result.metrics and final.evaluation.checks["reproducible"]
    assert "iteration 5" in state.reason and state.approved_at is None
    assert [r.stage for r in go.backend.requests] == ["triage", "plan", "help", "expert", "expert", "critic"]
    assert all("holdout_r2" not in p.split("</context>")[0] for p in asked(go.backend, "expert"))
    assert go.engine._holdout_uses(state)["experiments"] == 1
    assert go.engine.store.load(str(state.request.investigation_id)) == state

    key = str(state.request.investigation_id)
    report = (tracked_lab.reports / key / "report.md").read_text(encoding="utf-8")
    assert "**Aceptada:**" in report and "Descartada Shallow forest" in report
    assert len(report.splitlines()) < 75  # one page

    shown = data.detail(tracked_lab, key)
    json.dumps(shown, allow_nan=False)
    assert shown["state"]["iteration"] == 2 and len(shown["reviews"]) == 2
    people = {p["name"]: p for p in shown["office"]}
    assert people["Shallow forest"]["doing"] == "stopped" and people["Small boosting"]["final"]
    assert people["Expert"]["doing"] == "done" and "You" not in people
    assert "expert_review" in [s["stage"] for s in shown["stages"]]


def test_a_track_in_trouble_asks_the_best_one_once_a_round(go, tracked_lab):
    state = go(max_rounds=1)
    asked_for = state.consultations
    assert [(c.round, c.track, c.helper) for c in asked_for] == [(1, "Slow boosting", "Shallow forest")]
    again = state.iterations[3]
    assert again.track == "Slow boosting" and again.design.rationale == asked_for[0].answer
    assert "holdout_r2" not in asked(go.backend, "help")[0].split("</context>")[0]
    assert '"consultations"' in asked(go.backend, "expert")[0]
    shown = data.detail(tracked_lab, str(state.request.investigation_id))
    assert {p["track"]: p["helper"] for p in shown["benches"]}["Slow boosting"] == "Shallow forest"

    alone = go(max_rounds=1, consult=False)
    assert alone.consultations == [] and asked(go.backend, "help") == []


def test_an_experiment_that_mlflow_lost_is_not_shown_as_recorded(go, tracked_lab):
    state = go()
    state.errors.append("MLflow tracking is incomplete: gone")
    go.engine.store.save(state, None)
    shown = data.detail(tracked_lab, str(state.request.investigation_id))
    assert shown["state"]["logged"] == 0 and not any(p["tracked"] for p in shown["benches"])


def test_a_failed_consultation_changes_nothing(go):
    state = go({"help": ["not json"], "expert": [FINISH]}, max_rounds=1)
    assert len(state.iterations) == 3 and state.consultations[0].answer is None
    assert len(state.reviews) == 1 and state.status is Status.REJECTED


def test_jobs_of_a_round_overlap(go):
    state = go({"plan": [plan(step("A", **WEAK), step("B", **STRONG))], "expert": [FINISH]}, max_rounds=1)
    a, b = (i.result for i in state.iterations[:2])
    assert max(a.started_at, b.started_at) < min(a.finished_at, b.finished_at)


def test_a_job_waits_for_the_memory_that_another_one_uses(go, monkeypatch):
    running, most = [], []
    run = Engine._run_job

    def counted(self, *args, **kwargs):
        running.append(1)
        most.append(len(running))
        try:
            return run(self, *args, **kwargs)
        finally:
            running.pop()

    monkeypatch.setattr(Engine, "_run_job", counted)
    # Little memory for whoever hands out the jobs, enough for a job that is alone.
    alone = threading.main_thread()
    monkeypatch.setattr(JobRunner, "enough_memory", lambda self: threading.current_thread() is not alone)
    steps = (step("A", **WEAK), step("B", **STRONG), step("C", **(WEAK | {"n_estimators": 7})))
    state = go({"plan": [plan(*steps)], "expert": [FINISH]}, max_rounds=1, consult=False)
    assert [i.result.status for i in state.iterations] == ["succeeded"] * 3 and max(most) == 1


def test_a_person_can_redirect_the_plan_and_the_expert(go, tracked_lab):
    first, second = plan(step("A", **WEAK), step("B", **STRONG)), plan(step("C", **STRONG), step("D", **WEAK))
    script = {"plan": [first, second], "expert": [FINISH, FINISH | {"chosen_iteration": 1}]}
    state = go(script, approval_required=True, pause_after_review=True)
    key = str(state.request.investigation_id)
    assert state.status is Status.AWAITING_APPROVAL and not state.iterations[0].result
    assert data.detail(tracked_lab, key)["office"][-1]["id"] == "you"

    state = go.engine.approve(key, "Use C")
    assert state.status is Status.AWAITING_APPROVAL and [i.track for i in state.iterations] == ["C", "D"]
    assert "Use C" in asked(go.backend, "plan")[-1]

    state = go.engine.approve(key)
    assert state.status is Status.AWAITING_APPROVAL and state.stage == "expert_review"
    state = go.engine.approve(key, "I trust C")
    assert len(state.reviews) == 1 and state.reviews[0].note == "I trust C"
    state = go.engine.approve(key)
    assert state.status is Status.ACCEPTED and state.iterations[-1].track == "C"


def test_expert_answers_are_checked(go):
    two = plan(step("A", **WEAK), step("B", **STRONG))
    going_on = {"summary": "S", "decision": "continue"}
    bad = [
        FINISH | {"chosen_iteration": 1},  # did not pass
        going_on | {"next_steps": [step("A", **WEAK)]},  # repeated, and B is unaccounted for
    ]
    for answer, message in zip(bad, ("one that passed validation", "every active track"), strict=True):
        state = go({"plan": [two], "expert": [answer]})
        assert state.status is Status.NEEDS_REVIEW and message in state.reason
    state = go({"plan": [two], "expert": [bad[1], FINISH | {"chosen_iteration": 2}]})  # repaired
    assert state.status is Status.ACCEPTED


def test_an_expert_who_trusts_nothing_leaves_it_to_a_person(go):
    state = go({"plan": [plan(step("A", **STRONG), step("B", **WEAK))], "expert": [FINISH]})
    assert state.status is Status.NEEDS_REVIEW and "trusts none" in state.reason
    assert not any(i.final for i in state.iterations)


def test_nothing_good_enough_is_rejected_and_quota_stops_the_run(go):
    weak = plan(step("A", **WEAK), step("B", **(WEAK | {"max_depth": 2})), threshold=0.99)
    state = go({"plan": [weak], "expert": [FINISH]}, max_rounds=1)
    assert state.status is Status.REJECTED and state.critique
    state = go({"plan": [weak], "expert": [QuotaExhausted("no")]})
    assert state.status is Status.NEEDS_REVIEW and "quota_exhausted" in state.reason


def test_without_calls_left_the_measurements_choose(go):
    tracks = plan(step("A", **STRONG), step("B", **WEAK))
    state = go({"plan": [tracks]}, max_llm_calls=3)  # triage, plan and critic
    assert state.status is Status.ACCEPTED and not state.reviews and state.iterations[-1].track == "A"


def test_a_design_file_becomes_the_reference_track(go):
    manual = ExperimentDesign.model_validate(design(WEAK))
    tracks = {"rationale": "R", "tracks": [step("Big", noise=1.0, **STRONG)]}
    state = go({"plan": [tracks], "expert": [FINISH | {"chosen_iteration": 2}]}, manual, consult=False)
    assert [i.track for i in state.iterations] == ["Reference", "Big", "Big"]
    # The question is the user's: a model cannot make it easier.
    assert state.iterations[1].result.parameters["noise"] == state.iterations[0].result.parameters["noise"]
    assert state.iterations[1].design.acceptance_criteria == manual.acceptance_criteria


def test_tracks_of_one_plan_must_ask_the_same_question(go):
    state = go({"plan": [plan(step("A", **STRONG), step("B", noise=1.0, **STRONG))]})
    assert state.status is Status.NEEDS_REVIEW and "fixed parameter" in state.reason


def test_bad_requests_are_refused(go):
    with pytest.raises(RequestError, match="at least 2"):
        go(tracks=1)


def test_a_follow_up_starts_from_the_best_and_never_hears_of_the_holdout(go):
    before = go()
    job = go.engine._job_type(before)
    manual, earlier = continue_from(before, job, offline=True)
    assert manual.parameters["n_estimators"] == 200
    assert "Low capacity underfits this target." in earlier.lessons and len(earlier.experiments) == 6
    assert "holdout" not in earlier.model_dump_json()
    assert continue_from(before, job, offline=False)[1].lessons == []

    tracks = {"rationale": "R", "tracks": [step("New", n_estimators=100)]}
    after = go(
        {"plan": [tracks], "expert": [FINISH]}, manual, earlier, follows=before.request.investigation_id
    )
    assert "Low capacity underfits" in asked(go.backend, "plan")[0]
    assert continue_from(after, job, offline=True)[1].lessons == earlier.lessons


def test_ctrl_c_ends_every_running_job(go, monkeypatch):
    import adsl.orchestration.engine as module

    def interrupted(*_args, **_kwargs):
        time.sleep(1)
        raise KeyboardInterrupt

    monkeypatch.setattr(module, "wait", interrupted)
    slow = {"n_samples": 50_000, "n_features": 100, "n_estimators": 500}
    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        go({"plan": [plan(step("A", **slow), step("B", model="random_forest", **slow))]})
    assert time.monotonic() - started < 30
    (row,) = go.engine.store.recent()
    assert row["status"] == "needs_review"


@pytest.fixture
def cli(tracked_lab, monkeypatch):
    monkeypatch.setenv("ADSL_HOME", str(tracked_lab.home))
    return lambda *args: CliRunner().invoke(app, list(args))


def test_the_queue_runs_requests_in_order_and_survives_failures(cli, tracked_lab):
    quick = ("--profile", "demo", "--offline", "--queue")
    assert "queued as 1" in cli("run", "First", "--tracks", "3", *quick).output
    cli("run", "Second", *quick)
    cli("run", "Never", *quick)
    cli("run", "Broken", *quick, "--dataset", "C:/nowhere/x.parquet")
    assert cli("queue", "--cancel", "3").exit_code == 0
    assert cli("queue", "--cancel", "3").exit_code == 1
    assert [r["title"] for r in data.queue(tracked_lab)["queue"]] == ["First", "Second", "Broken"]

    result = cli("work")
    assert result.exit_code == 0 and "the queue is empty" in result.output, result.output
    rows = {r["title"]: r for r in data.queue(tracked_lab)["queue"]}
    assert list(rows) == ["Broken"] and rows["Broken"]["status"] == "failed"
    listing = data.investigations(tracked_lab)["investigations"]
    assert {(r["title"], r["status"]) for r in listing} == {("First", "accepted"), ("Second", "accepted")}


def test_the_worker_stops_at_the_nightly_cap(cli, home, edit_yaml, tracked_lab):
    edit_yaml(home / "config/models.yaml", quota__max_calls_per_night=3)
    cli("run", "Real", "--profile", "demo", "--queue")
    result = cli("work")
    assert "used up" in result.output and data.queue(tracked_lab)["queue"][0]["status"] == "pending"


def test_an_approval_while_the_lab_is_busy_is_queued(cli, tracked_lab):
    from adsl.orchestration.lock import investigation_lock

    cli("run", "Wait", "--profile", "demo", "--offline", "--require-approval")
    key = data.investigations(tracked_lab)["investigations"][0]["id"]
    with investigation_lock(tracked_lab.runtime):
        assert "approval queued" in cli("approve", key, "--offline").output
    cli("work")
    assert data.investigations(tracked_lab)["investigations"][0]["status"] == "accepted"


def test_follow_from_the_command_line(cli, tracked_lab):
    cli("run-demo", "--offline", "--tracks")
    key = data.investigations(tracked_lab)["investigations"][0]["id"]
    result = cli("run", "Go on", "--follow", key, "--offline")
    assert result.exit_code == 0, result.output
    newest = data.investigations(tracked_lab)["investigations"][0]
    assert newest["profile"] == "demo"
    assert data.detail(tracked_lab, newest["id"])["state"]["follows"] == key


def test_the_live_office_is_always_staffed(cli, tracked_lab, monkeypatch):
    idle = data.live(tracked_lab)
    assert [p["name"] for p in idle["people"]][-3:] == [
        "Investigador 1",
        "Investigadora 2",
        "Investigador 3",
    ]
    assert {p["doing"] for p in idle["people"]} == {"idle"} and idle["active"] is None

    assert "queued as 1" in cli("run-demo", "--offline", "--tracks", "--queue", "--title", "Job").output
    assert data.live(tracked_lab)["queue"][0]["title"] == "Job"
    cli("work")
    shown = data.live(tracked_lab)  # the outcome stays for a moment
    json.dumps(shown, allow_nan=False)
    benches = [p for p in shown["people"] if p["role"] == "scientist"]
    assert [p["track"] for p in benches] == ["Small boosting", "Shallow forest", "Slow boosting"]
    assert benches[0]["final"] and benches[1]["doing"] == "stopped"
    assert all(p["tracked"] for p in benches) and shown["active"]["logged"] == 7

    monkeypatch.setattr(data, "LINGER_SECONDS", -1)
    after = data.live(tracked_lab)
    assert {p["doing"] for p in after["people"]} == {"idle"} and after["ended"][0]["title"] == "Job"


def test_a_new_track_takes_the_place_of_a_stopped_one(go):
    going = {"summary": "S", "decision": "continue", "stopped": [{"track": "A", "reason": "R"}]}
    going["next_steps"] = [step("New", n_estimators=9), step("B", n_estimators=8)]
    script = {"plan": [plan(step("A", **WEAK), step("B", **STRONG))], "expert": [going, FINISH]}
    state = go(script, tracks=2)
    assert [p.get("track") for p in data._benches(state, "en")] == ["New", "B", None]


def test_the_language_reaches_the_report_the_model_and_the_page(tracked_lab, edit_yaml, monkeypatch):
    edit_yaml(tracked_lab.home / "config/settings.yaml", language="en")
    lab = load_lab(tracked_lab.home)
    backend = FakeBackend()
    request = InvestigationRequest(title="T", objective="O", profile="demo", tracks=3)
    state = Engine(lab, "demo", backend).start(request)
    report = (lab.reports / str(request.investigation_id) / "report.md").read_text(encoding="utf-8")
    assert state.status is Status.ACCEPTED and "**Accepted:**" in report and "## Limitations" in report
    assert not [c for c in report if c in "áéíóúñ¿¡"]
    assert all("in English" in r.system for r in backend.requests)
    assert data.live(lab)["people"][-1]["name"] == "Researcher 3"
