"""Tracking on the workstation's own MLflow server. Configuration only admits local addresses."""

from __future__ import annotations

import os

# MLflow 3 reports usage to an external endpoint unless told not to before it is imported.
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["DO_NOT_TRACK"] = "true"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
# These messages contain emoji, which raise an error on a cp1252 console.
os.environ["MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT"] = "true"
# Fail in seconds, not minutes, when the server is down.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "15")

import http.client  # noqa: E402
from pathlib import Path  # noqa: E402
from urllib.parse import urlsplit  # noqa: E402

from mlflow import MlflowClient  # noqa: E402
from mlflow.utils.mlflow_tags import MLFLOW_PARENT_RUN_ID, MLFLOW_RUN_NAME  # noqa: E402

from adsl.config import Lab  # noqa: E402
from adsl.contracts.investigation import InvestigationState, Iteration, Status  # noqa: E402


class TrackingUnavailable(Exception):
    pass


def check_server(uri: str) -> str:
    """Raise unless the tracking server answers. File-backed stores need no server."""
    parsed = urlsplit(uri)
    if parsed.scheme == "http":
        connection = http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=5)
        try:
            connection.request("GET", "/health")
            status = connection.getresponse().status
        except OSError as exc:
            raise TrackingUnavailable(f"MLflow does not answer at {uri}; start it first ({exc})") from exc
        finally:
            connection.close()
        if status != 200:
            raise TrackingUnavailable(f"MLflow at {uri} is unhealthy (HTTP {status})")
    return uri


class Tracker:
    def __init__(self, lab: Lab) -> None:
        self.lab = lab
        lab.make_dirs()
        self.uri = lab.tracking_uri
        self.client = MlflowClient(tracking_uri=self.uri)

    def check(self) -> str:
        return check_server(self.uri)

    def _experiment_id(self) -> str:
        name = self.lab.settings.mlflow.experiment
        found = self.client.get_experiment_by_name(name)
        if found:
            return found.experiment_id
        if self.uri.startswith("http"):  # the server knows where its artifacts go
            return self.client.create_experiment(name)
        location = (self.lab.runtime / "mlflow-artifacts").resolve()
        return self.client.create_experiment(name, artifact_location=location.as_uri())

    def start_investigation(self, state: InvestigationState, llm: dict[str, str]) -> str:
        request = state.request
        run = self.client.create_run(
            self._experiment_id(),
            tags={
                MLFLOW_RUN_NAME: f"investigation-{str(request.investigation_id)[:8]}",
                "investigation_id": str(request.investigation_id),
                "mode": request.mode,
                "profile": request.profile,
                "objective": request.objective[:1000],
                "offline": str(state.offline).lower(),
                **({"follows": str(request.follows)} if request.follows else {}),
                **llm,
            },
        )
        return run.info.run_id

    def log_iteration(self, state: InvestigationState, iteration: Iteration) -> None:
        result, design = iteration.result, iteration.design
        name = f"iteration-{iteration.number}"
        variant = {}
        if iteration.label:
            name = f"{'final' if iteration.final else name}: {iteration.label}"
            variant = {
                "track" if iteration.track else "variant": iteration.label,
                "final": str(iteration.final).lower(),
            }
        if iteration.round:
            variant["round"] = str(iteration.round)
        run_id = self.client.create_run(
            self.client.get_run(state.mlflow_run_id).info.experiment_id,
            tags={
                MLFLOW_PARENT_RUN_ID: state.mlflow_run_id,
                MLFLOW_RUN_NAME: name,
                **variant,
                "investigation_id": str(state.request.investigation_id),
                "experiment_id": str(result.experiment_id),
                "job_type": design.job_type,
                "hypothesis": design.hypothesis[:1000],
                "decision": iteration.evaluation.decision,
                "dataset_hash": result.dataset_hash or "n/a",
                "code_revision": result.code_revision,
                **{f"env.{k}": v for k, v in result.environment_info.items()},
            },
        ).info.run_id
        for key, value in {**result.parameters, "random_seed": result.random_seed}.items():
            self.client.log_param(run_id, key, value)
        for key, value in result.metrics.items():
            self.client.log_metric(run_id, key, value)
        self.client.log_metric(run_id, "duration_seconds", result.duration_seconds)
        self.client.log_metric(run_id, "peak_memory_mb", result.peak_memory_mb)
        for name in [*result.artifacts, "result.json"]:
            self.client.log_artifact(run_id, str(Path(result.work_dir) / name))
        self.client.set_terminated(run_id, "FINISHED" if result.status == "succeeded" else "FAILED")

    def finish_investigation(self, state: InvestigationState, status: Status, report: Path | None) -> None:
        run_id = state.mlflow_run_id
        self.client.set_tag(run_id, "status", status.value)
        self.client.log_metric(run_id, "iterations", len(state.iterations))
        final = next((i for i in state.iterations if i.final and i.result), None)
        if final:  # so that investigations can be compared by their parent runs
            self.client.set_tag(run_id, "winner", final.label)
            for key, value in final.result.metrics.items():
                self.client.log_metric(run_id, key, value)
        if report:
            self.client.log_artifact(run_id, str(report))
        self.client.set_terminated(run_id, "FAILED" if status is Status.FAILED else "FINISHED")
