import copy
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

import adsl.orchestration.engine as engine_module
from adsl.cli import app
from adsl.config import load_lab
from adsl.contracts.investigation import InvestigationRequest, InvestigationState, Stage, Status
from adsl.contracts.llm import ExperimentDesign
from adsl.llm.base import QuotaExhausted, TransientError
from adsl.llm.fake import DEMO_REPLIES, FakeBackend
from adsl.orchestration.engine import Engine, RequestError
from adsl.orchestration.lock import LabBusyError, investigation_lock
from adsl.tracking.mlflow_client import TrackingUnavailable

STRONG = {"n_samples": 400, "n_estimators": 150, "max_depth": 4}
WEAK = {"n_samples": 400, "n_estimators": 5, "max_depth": 1}


def design(params=STRONG, threshold=0.6, **changes):
    base = copy.deepcopy(DEMO_REPLIES["design"][0])
    base["parameters"] = params
    base["acceptance_criteria"][0]["threshold"] = threshold
    return base | changes


def request(profile="demo", **changes):
    return InvestigationRequest(**({"title": "T", "objective": "O", "profile": profile} | changes))


@pytest.fixture
def start(tracked_lab):
    def go(script=None, profile="demo", manual=None, **changes):
        backend = FakeBackend(script)
        go.engine, go.backend = Engine(tracked_lab, profile, backend), backend
        return go.engine.start(request(profile, **changes), manual)

    return go


def stages(backend):
    return [r.stage for r in backend.requests]


def test_offline_demo_loops_and_is_fully_documented(start, tracked_lab):
    state = start()
    assert state.status is Status.ACCEPTED, (state.reason, state.errors)
    assert [i.evaluation.decision for i in state.iterations] == ["rejected", "accepted"]
    assert state.iterations[1].evaluation.checks["reproducible"]
    first, second = (i.design.acceptance_criteria for i in state.iterations)
    assert first == second
    redesign = next(r for r in start.backend.requests if r.stage == "redesign")
    assert '"baseline_r2"' in redesign.prompt and "holdout_" not in redesign.prompt.split("</context>")[0]

    key = str(state.request.investigation_id)
    report = (tracked_lab.reports / key / "report.md").read_text(encoding="utf-8")
    result = state.iterations[1].result
    for expected in (
        key,
        state.mlflow_run_id,
        result.dataset_hash,
        f"{result.metrics['rmse']:.4g}",
        "Corrida offline",
    ):
        assert expected in report
    client = start.engine.tracker.client
    assert client.get_run(state.mlflow_run_id).data.tags["status"] == "accepted"
    assert [a.path for a in client.list_artifacts(state.mlflow_run_id)] == ["report.md"]
    assert start.engine.store.load(key) == state


def test_loop_stops_at_max_iterations(start):
    script = {
        "design": [design(WEAK, 0.999)],
        "redesign": [
            {"hypothesis": "h", "rationale": "r", "parameters": WEAK | {"n_estimators": n}} for n in (6, 7, 8)
        ],
    }
    state = start(script, max_iterations=2)
    assert state.status is Status.REJECTED and len(state.iterations) == 2
    assert stages(start.backend) == ["triage", "design", "redesign", "critic"]


def test_loop_leaves_a_call_for_the_critic(start):
    state = start({"design": [design(WEAK, 0.999)]}, max_llm_calls=3)
    assert state.status is Status.REJECTED and len(state.iterations) == 1
    assert "call budget" in state.reason and state.critique


def test_repeating_parameters_ends_the_loop(start):
    repeat = {"hypothesis": "h", "rationale": "r", "parameters": WEAK}
    state = start({"design": [design(WEAK, 0.999)], "redesign": [repeat]})
    assert state.status is Status.NEEDS_REVIEW and len(state.iterations) == 1
    assert "already tried" in state.reason


@pytest.mark.parametrize("stage", ["triage", "design", "critic"])
def test_quota_exhaustion_stops_the_run(start, stage):
    script = {"design": [design()], stage: [QuotaExhausted("usage limit reached")]}
    state = start(script)
    assert state.status is Status.NEEDS_REVIEW
    assert stages(start.backend).count(stage) == 1 and stages(start.backend)[-1] == stage
    assert state.report_path


def test_failed_critic_prevents_acceptance(start):
    state = start({"design": [design()], "critic": [TransientError("down")]})
    assert state.iterations[0].evaluation.decision == "accepted"
    assert state.status is Status.NEEDS_REVIEW


def test_blocking_concern_downgrades_but_does_not_alter_metrics(start):
    concern = {"kind": "leakage", "severity": "blocking", "detail": "d"}
    state = start({"design": [design()], "critic": [{"summary": "s", "concerns": [concern]}]})
    assert state.status is Status.NEEDS_REVIEW
    measured = json.loads(
        (
            start.engine.lab.workspaces / str(state.request.investigation_id) / "iteration-01/metrics.json"
        ).read_text()
    )
    assert state.iterations[0].result.metrics == measured


def test_invalid_designs_never_execute(start, tracked_lab):
    bad = [
        design(job_type="shell"),
        design({"command": "dir"}),
        design(objective_metric="holdout_r2"),
        design(acceptance_criteria=[{"metric": "r2", "op": "<=", "threshold": 1}]),
    ]
    for reply in bad:
        state = start({"design": [reply]})
        assert state.status is Status.NEEDS_REVIEW and not state.iterations
    assert list(tracked_lab.workspaces.iterdir()) == []


def test_a_closed_profile_never_reaches_a_backend(start):
    with pytest.raises(RequestError, match="disables LLM"):
        start(profile="private")
    manual = ExperimentDesign(**design())
    state = start(profile="private", manual=manual)
    assert (state.status, state.stage) == (Status.AWAITING_APPROVAL, Stage.APPROVAL)
    state = start.engine.approve(str(state.request.investigation_id))
    assert state.iterations[0].evaluation.decision == "accepted"
    assert state.status is Status.NEEDS_REVIEW
    assert (
        start.backend.requests == [] and start.engine.ledger.calls(str(state.request.investigation_id)) == []
    )
    with pytest.raises(RequestError, match="not awaiting"):
        start.engine.approve(str(state.request.investigation_id))


def test_dataset_outside_roots_is_refused_up_front(start, tmp_path):
    (tmp_path / "d.csv").write_text("x")
    with pytest.raises(RequestError, match="outside"):
        start(datasets=[str(tmp_path / "d.csv")])
    assert start.engine.store.recent() == []


def test_interrupted_run_is_recovered_to_needs_review(start):
    start({"triage": [QuotaExhausted("x")]})
    orphan = InvestigationState(request=request(), stage=Stage.EXECUTE)
    start.engine.store.save(orphan, "simulated crash")
    start({"triage": [QuotaExhausted("x")]})
    recovered = start.engine.store.load(str(orphan.request.investigation_id))
    assert recovered.status is Status.NEEDS_REVIEW and "execute_job" in recovered.reason


def test_internal_error_is_reported_as_failed(start, monkeypatch):
    def explode(*_args, **_kwargs):
        raise RuntimeError("bad sk-ant-api03-abcdefghijklmnopqrstuvwx")

    monkeypatch.setattr(engine_module, "evaluate", explode)
    state = start({"design": [design()]})
    assert state.status is Status.FAILED
    assert "RuntimeError" in state.errors[0] and "abcdef" not in state.errors[0]


def test_second_investigation_is_refused(start, tracked_lab):
    with investigation_lock(tracked_lab.runtime), pytest.raises(LabBusyError):
        start()


def test_wall_clock_cap(start):
    state = start(max_runtime_minutes=0.00001)
    assert state.status is Status.NEEDS_REVIEW and "wall-clock" in state.reason
    assert start.backend.requests == []


def test_no_secret_reaches_disk(start, tracked_lab, monkeypatch):
    secret = "sk-ant-api03-SENTINELSENTINELSENTINEL"
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret)
    start({"design": [design()], "critic": [TransientError(f"failed with {secret}")]})
    files = [p for p in tracked_lab.home.rglob("*") if p.is_file() and not p.name.endswith(".lock")]
    assert len(files) > 8
    assert not [p for p in files if b"SENTINEL" in p.read_bytes()]


def test_cli(tracked_lab, monkeypatch, tmp_path, edit_yaml):
    monkeypatch.setenv("ADSL_HOME", str(tracked_lab.home))
    cli = CliRunner()
    refused = cli.invoke(app, ["run", "objective"])
    assert refused.exit_code == 1 and "not authorized" in refused.output
    path = tmp_path / "design.yaml"
    path.write_text(json.dumps(design()), encoding="utf-8")
    done = cli.invoke(app, ["run", "objective", "--offline", "--design", str(path)])
    assert done.exit_code == 0 and "accepted" in done.output, done.output
    key = done.output.split()[1]
    assert "accepted" in cli.invoke(app, ["status", key]).output
    assert "report.md" in cli.invoke(app, ["report", key]).output
    assert "caps per backend" in cli.invoke(app, ["quota"]).output
    assert cli.invoke(app, ["status", "nope"]).exit_code == 1
    edit_yaml(tracked_lab.home / "config/models.yaml", backend="api")
    assert load_lab(tracked_lab.home).llm.backend == "api"
    stub = cli.invoke(app, ["run", "objective"])
    assert stub.exit_code == 1 and "not implemented" in stub.output


@pytest.mark.parametrize("method", ["log_iteration", "finish_investigation"])
def test_losing_mlflow_keeps_results_but_blocks_acceptance(start, monkeypatch, method):
    def down(*_args):
        raise ConnectionError("server is down")

    monkeypatch.setattr(engine_module.Tracker, method, down)
    state = start({"design": [design()]})
    assert state.status is Status.NEEDS_REVIEW and state.stage is Stage.DONE
    assert state.iterations[0].evaluation.decision == "accepted"
    assert "MLflow está incompleto" in Path(state.report_path).read_text(encoding="utf-8")


def test_unreachable_mlflow_is_refused_before_any_call(start, monkeypatch):
    def down(_self):
        raise TrackingUnavailable("no answer")

    monkeypatch.setattr(engine_module.Tracker, "check", down)
    with pytest.raises(RequestError, match="no answer"):
        start()
    assert start.backend.requests == [] and start.engine.store.recent() == []


def test_redesign_keeps_the_frozen_parameters(start, monkeypatch):
    from adsl.jobs.synthetic_regression import JOB

    monkeypatch.setitem(JOB.__dict__, "frozen_params", ("n_samples",))
    script = {
        "design": [design(WEAK, 0.999)],
        "redesign": [
            {
                "hypothesis": "h",
                "rationale": "r",
                "parameters": WEAK | {"n_samples": 900} | {"n_estimators": 6},
            }
        ],
    }
    state = start(script, max_iterations=2)
    assert state.iterations[1].result.parameters["n_samples"] == WEAK["n_samples"]
    assert state.iterations[1].result.parameters["n_estimators"] == 6
