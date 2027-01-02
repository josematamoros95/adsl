"""A watching worker waits for the quota, and the holdout must beat the baseline too."""

from datetime import UTC, datetime, timedelta

import pytest
from typer.testing import CliRunner

from adsl import cli as commands
from adsl.contracts.investigation import InvestigationRequest, Status
from adsl.dashboard import data
from adsl.execution.evaluator import evaluate
from adsl.execution.registry import JobRegistry
from adsl.llm.base import QuotaExhausted
from adsl.llm.fake import DEMO_REPLIES, FakeBackend
from adsl.llm.ledger import next_night, night_of
from adsl.orchestration.engine import Engine

START = datetime(2026, 1, 1, 20, tzinfo=UTC)


class Clock:
    """Sleeping moves it, so that a night passes at once."""

    def __init__(self):
        self.now, self.slept = START, 0.0

    def sleep(self, seconds):
        self.slept += seconds
        self.now += timedelta(seconds=seconds)


@pytest.fixture
def patient(tracked_lab):
    def go(script=None, patient=True, quota=None, **changes):
        if quota:
            tracked_lab.llm.quota = tracked_lab.llm.quota.model_copy(update=quota)
        go.clock, go.backend = Clock(), FakeBackend(script)
        go.engine = engine = Engine(tracked_lab, "demo", go.backend, patient=patient)
        engine.ledger._now, engine.ledger.timezone = (lambda: go.clock.now), "UTC"
        engine.sleep = go.clock.sleep
        values = {"title": "T", "objective": "O", "profile": "demo", "max_llm_calls": 12}
        return engine.start(InvestigationRequest(**(values | changes)))

    go.lab = tracked_lab
    return go


def told(lab, state):
    return [e["message"] for e in data.detail(lab, str(state.request.investigation_id))["events"]]


@pytest.mark.parametrize("hour", [0, 11, 12, 20])
def test_the_next_night_begins_at_noon(hour):
    now = datetime(2026, 1, 1, hour, 30, tzinfo=UTC)
    then = next_night(now, "UTC")
    assert then.hour == 12 and timedelta(0) < then - now <= timedelta(days=1)
    assert night_of(then - timedelta(seconds=1), "UTC") == night_of(now, "UTC") < night_of(then, "UTC")


def test_it_waits_for_the_next_night_and_goes_on_where_it_was(patient):
    state = patient(quota={"max_calls_per_night": 1})
    assert state.status is Status.ACCEPTED, (state.reason, state.errors)
    stages = [r.stage for r in patient.backend.requests]
    assert stages == ["triage", "design", "redesign", "critic"]  # none was asked twice
    assert patient.clock.now >= datetime(2026, 1, 4, 12, tzinfo=UTC)  # one call a night, as the cap says
    assert state.waiting is None and state.active_seconds < 600 < patient.clock.slept
    messages = told(patient.lab, state)
    assert sum(m.startswith("waiting until") for m in messages) == 3
    with_cap = patient.engine.ledger
    assert with_cap.remaining_calls("", 99, "fake") == 0


def test_without_patience_it_stops_as_before(patient):
    state = patient(patient=False, quota={"max_calls_per_night": 1})
    assert state.status is Status.NEEDS_REVIEW and "cap_reached" in state.reason
    assert patient.clock.slept == 0


def test_it_asks_the_subscription_again_seldom(patient):
    out = QuotaExhausted("usage limit")
    state = patient({"design": [out, out, *DEMO_REPLIES["design"]]})
    assert state.status is Status.ACCEPTED, (state.reason, state.errors)
    assert patient.clock.slept == 3 * 3600  # one hour, then two
    calls = patient.engine.ledger.calls(str(state.request.investigation_id))
    assert [c["status"] for c in calls].count("quota_exhausted") == 2  # the tries count as calls


def test_a_subscription_that_never_comes_back_ends_at_the_calls_of_the_investigation(patient):
    state = patient({"design": [QuotaExhausted("usage limit")]}, max_llm_calls=5)
    assert state.status is Status.NEEDS_REVIEW and "call budget" in state.reason
    assert len(patient.backend.requests) == 5


def test_the_caps_of_the_investigation_are_not_waited_for(patient):
    state = patient(max_runtime_minutes=0.00001)
    assert state.status is Status.NEEDS_REVIEW and "wall-clock" in state.reason
    assert patient.clock.slept == 0


def test_run_time_left_for_less_than_an_experiment_waits(patient):
    seen = []
    engine_wait = Engine._wait

    def spy(self, state, why, refused):
        seen.append(str(why))
        engine_wait(self, state, why, refused)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Engine, "_wait", spy)
        patient.lab.llm.quota = patient.lab.llm.quota.model_copy(
            update={"max_wall_clock_minutes_per_night": 60}
        )
        first = Engine(patient.lab, "demo", FakeBackend())
        first.ledger._now, first.ledger.timezone = (lambda: START), "UTC"
        spent = first.ledger.open_session("other", "fake")
        spent._started -= 55 * 60
        spent.beat()
        state = patient()
    assert state.status is Status.ACCEPTED and seen == ["tonight's run time is used up"]


def test_a_waiting_run_shows_it_and_keeps_a_sign_of_life(patient, monkeypatch):
    shown = []
    wait = Clock.sleep

    def look(self, seconds):
        wait(self, seconds)
        if not shown:
            shown.append(data.live(patient.lab)["active"]["waiting"])

    monkeypatch.setattr(Clock, "sleep", look)
    saves = []
    save = Engine.__init__

    def init(self, *args, **kwargs):
        save(self, *args, **kwargs)
        original = self.store.save
        self.store.save = lambda state, message: (saves.append(message), original(state, message))[1]

    monkeypatch.setattr(Engine, "__init__", init)
    patient(quota={"max_calls_per_night": 2})
    assert shown and shown[0][:4] == "2026"
    assert saves.count(None) > 100  # every four minutes of sixteen hours


def test_the_watching_worker_waits_while_the_other_stops(tracked_lab, edit_yaml, monkeypatch):
    monkeypatch.setenv("ADSL_HOME", str(tracked_lab.home))
    edit_yaml(tracked_lab.home / "config/models.yaml", quota__max_calls_per_night=3)
    run = CliRunner()
    run.invoke(commands.app, ["run", "Real", "--profile", "demo", "--queue"])
    naps = []

    def nap(seconds):
        naps.append(seconds)
        if len(naps) == 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(commands.time, "sleep", nap)
    result = run.invoke(commands.app, ["work", "--watch"])
    assert result.output.count("waiting for it to come back") == 1 and "stopped" in result.output
    assert naps == [commands.CAP_POLL_SECONDS] * 3
    assert data.queue(tracked_lab)["queue"][0]["status"] == "pending"


@pytest.mark.parametrize(
    "holdout, decision", [(0.25, "accepted"), (0.27, "inconclusive"), (0.28, "inconclusive")]
)
def test_the_holdout_must_beat_the_average_too(holdout, decision):
    from types import SimpleNamespace

    from adsl.contracts.llm import ExperimentDesign
    from adsl.jobs.tabular_regression import JOB

    design = ExperimentDesign(
        hypothesis="H",
        rationale="R",
        job_type=JOB.name,
        objective_metric="rmse",
        acceptance_criteria=[{"metric": "rmse", "op": "<=", "threshold": 0.3}],  # an easy one
    )
    metrics = {"rmse": 0.25, "baseline_rmse": 0.27, "holdout_rmse": holdout, "holdout_baseline_rmse": 0.27}
    result = SimpleNamespace(status="succeeded", metrics=metrics, artifacts=[], work_dir="w")
    found = evaluate(design, result, JOB)
    assert found.decision == decision
    assert found.checks["beats_baseline_on_holdout"] is (decision == "accepted")
    hidden = {"holdout_rmse", "holdout_baseline_rmse"}
    assert hidden <= JOB.holdout_metrics <= JOB.reference_metrics  # no model sees it or aims at it
    assert JobRegistry([JOB]).get(JOB.name) is JOB
