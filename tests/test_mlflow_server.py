"""Runs the installed CLI against a real, temporary MLflow HTTP server."""

import json
import os
import socket
import subprocess
import sys
import time

import psutil
import pytest

from adsl.config import load_lab
from adsl.llm.fake import DEMO_REPLIES
from adsl.tracking.mlflow_client import Tracker, TrackingUnavailable, check_server


@pytest.fixture
def server(tmp_path, mlflow_template):
    with socket.create_server(("127.0.0.1", 0)) as probe:
        port = probe.getsockname()[1]
    (tmp_path / "server").mkdir()
    database = tmp_path / "server" / "mlflow.db"
    database.write_bytes(mlflow_template.read_bytes())
    command = [sys.executable, "-m", "mlflow", "server", "--host", "127.0.0.1", "--port", str(port)]
    command += ["--workers", "1", "--backend-store-uri", f"sqlite:///{database.as_posix()}"]
    command += ["--default-artifact-root", (tmp_path / "server" / "artifacts").as_uri()]
    with open(tmp_path / "server" / "log.txt", "w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=log)
    uri = f"http://127.0.0.1:{port}"
    try:
        for _ in range(90):
            try:
                check_server(uri)
                break
            except TrackingUnavailable:
                time.sleep(0.5)
        else:
            pytest.fail((tmp_path / "server" / "log.txt").read_text())
        yield uri
    finally:
        tree = [process, *psutil.Process(process.pid).children(recursive=True)]
        for member in tree:
            try:
                member.kill()
            except psutil.Error:
                pass
        process.wait(10)


def test_run_is_tracked_over_http_on_a_cp1252_console(home, server, edit_yaml, tmp_path):
    edit_yaml(home / "config/settings.yaml", mlflow__tracking_uri=server)
    design = DEMO_REPLIES["design"][0] | {
        "parameters": {"n_samples": 400, "n_estimators": 150, "max_depth": 4},
        "hypothesis": "r2 \u2265 0.8 \U0001f3c3",
    }
    path = tmp_path / "design.yaml"
    path.write_text(json.dumps(design, ensure_ascii=False), encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "-m", "adsl.cli", "run", "objective \u2265", "--offline", "--design", str(path)],
        env={**os.environ, "ADSL_HOME": str(home), "PYTHONIOENCODING": "cp1252"},
        capture_output=True,
        encoding="cp1252",
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "accepted (stage done)" in done.stdout, done.stdout

    client = Tracker(load_lab(home)).client
    experiment = client.get_experiment_by_name("ADSL")
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 2 and {r.info.status for r in runs} == {"FINISHED"}
    names = {a.path for r in runs for a in client.list_artifacts(r.info.run_id)}
    assert {"report.md", "result.json", "metrics.json"} <= names
