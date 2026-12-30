import socket
import uuid
from datetime import UTC, datetime
from urllib.parse import urlparse

import pytest
from pydantic import ValidationError

from adsl.config import MlflowSettings
from adsl.contracts.investigation import InvestigationRequest, InvestigationState, Iteration, Status
from adsl.contracts.llm import ExperimentDesign
from adsl.contracts.result import Evaluation, ExperimentResult
from adsl.tracking.mlflow_client import Tracker, TrackingUnavailable, check_server


def test_parent_and_child_runs_are_recorded_locally(tracked_lab, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    for name in ("metrics.json", "result.json"):
        (work / name).write_text("{}")
    now = datetime.now(UTC)
    iteration = Iteration(
        number=1,
        design=ExperimentDesign(
            hypothesis="h", rationale="r", job_type="j", objective_metric="rmse",
            acceptance_criteria=[{"metric": "rmse", "op": "<=", "threshold": 1}],
        ),
        result=ExperimentResult(
            experiment_id=uuid.uuid4(), status="succeeded", started_at=now, finished_at=now,
            parameters={"depth": 3}, random_seed=1, metrics={"rmse": 0.5},
            artifacts={"metrics.json": "x"}, work_dir=str(work), code_revision="c",
        ),
        evaluation=Evaluation(decision="accepted", rationale="ok"),
    )  # fmt: skip
    request = InvestigationRequest(title="t", objective="o", profile="demo")
    state = InvestigationState(request=request, iterations=[iteration])
    tracker = Tracker(tracked_lab)
    state.mlflow_run_id = tracker.start_investigation(state, {"model.fast": "m"})
    tracker.log_iteration(state, iteration)
    tracker.finish_investigation(state, Status.ACCEPTED, None)

    client = tracker.client
    parent = client.get_run(state.mlflow_run_id)
    assert parent.data.tags["status"] == "accepted" and parent.info.status == "FINISHED"
    (child,) = client.search_runs(
        [parent.info.experiment_id], f"tags.`mlflow.parentRunId` = '{state.mlflow_run_id}'"
    )
    assert child.data.params == {"depth": "3", "random_seed": "1"}
    assert child.data.metrics["rmse"] == 0.5
    assert {a.path for a in client.list_artifacts(child.info.run_id)} == {"metrics.json", "result.json"}
    assert urlparse(child.info.artifact_uri).scheme == "file"


def test_only_local_tracking_is_configurable():
    assert MlflowSettings().tracking_uri == "local"
    for uri in ("http://example.com:5000", "https://127.0.0.1", "databricks", "http://127.0.0.1@evil.com"):
        with pytest.raises(ValidationError):
            MlflowSettings(tracking_uri=uri)


def test_missing_server_is_detected():
    with socket.create_server(("127.0.0.1", 0)) as server:
        port = server.getsockname()[1]
    with pytest.raises(TrackingUnavailable, match="start it first"):
        check_server(f"http://127.0.0.1:{port}")
