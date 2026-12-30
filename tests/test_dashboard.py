import csv
import json
import re
import socket
import sqlite3
import subprocess
import sys
import threading
from datetime import UTC, datetime, timedelta
from http.client import HTTPConnection
from importlib.resources import files
from uuid import uuid4

import pytest
from typer.testing import CliRunner

from adsl.cli import app
from adsl.contracts.investigation import InvestigationRequest, InvestigationState, Iteration, Stage, Status
from adsl.contracts.llm import ExperimentDesign
from adsl.contracts.result import ExperimentResult
from adsl.dashboard import data
from adsl.dashboard.server import SECURITY_HEADERS, DashboardServer
from adsl.llm.fake import DEMO_REPLIES, FakeBackend
from adsl.llm.ledger import Ledger
from adsl.orchestration.engine import Engine
from adsl.orchestration.store import Store


@pytest.fixture
def serve():
    servers = []

    def start(lab):
        server = DashboardServer(lab, 0)
        servers.append(server)
        threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()

        def request(path, method="GET", host=None, body=None):
            connection = HTTPConnection(
                "127.0.0.1", server.server_port, timeout=60
            )  # first use imports sklearn
            connection.request(method, path, body=body, headers={"Host": host} if host else {})
            response = connection.getresponse()
            result = response.status, response.headers, response.read()
            connection.close()
            return result

        request.port = server.server_port
        return request

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


UNKNOWN = "11111111-2222-4333-8444-555555555555"


def as_json(reply):
    status, headers, body = reply
    assert headers["Content-Type"].startswith("application/json")
    return status, json.loads(body)


def constructed(stage=Stage.EXECUTE, status=Status.RUNNING, title="T", iterations=1, **changes):
    design = ExperimentDesign.model_validate(DEMO_REPLIES["design"][0])
    return InvestigationState(
        request=InvestigationRequest(title=title, objective=title, profile="demo"),
        stage=stage,
        status=status,
        iterations=[Iteration(number=n + 1, design=design) for n in range(iterations)],
        **changes,
    )


def test_offline_run_is_listed_detailed_and_counted(tracked_lab, serve):
    state = Engine(tracked_lab, "demo", FakeBackend()).start(
        InvestigationRequest(title="Demo", objective="O", profile="demo")
    )
    key = str(state.request.investigation_id)
    get = serve(tracked_lab)

    status, listing = as_json(get("/api/investigations"))
    assert status == 200
    (row,) = listing["investigations"]
    assert row == row | {"id": key, "title": "Demo", "status": "accepted", "stage": "done"}
    assert row["offline"] is True and row["profile"] == "demo" and row["created"] <= row["updated"]

    status, detail = as_json(get(f"/api/investigations/{key.upper()}"))
    assert status == 200 and detail["report"] and detail["mlflow_url"] is None  # sqlite tracking
    assert detail["state"]["verdict"] == "accepted" and detail["state"]["iteration"] == 2
    first, second = detail["iterations"]
    assert first["evaluation"]["decision"] == "rejected" and first["changed"] == {}
    assert second["changed"] == {"n_estimators": 5, "max_depth": 2}
    assert second["result"]["peak_memory_mb"] > 0 and second["evaluation"]["checks"]["reproducible"]
    chart = detail["chart"]
    assert chart["metric"] == "r2" and chart["criterion"]["threshold"] == 0.8
    point = chart["points"][1]
    assert point["validation"] == second["result"]["metrics"]["r2"]
    assert point["holdout"] == second["result"]["metrics"]["holdout_r2"]
    assert point["baseline"] == second["result"]["metrics"]["baseline_r2"]
    assert {s["status"] for s in detail["stages"]} == {"done", "skipped"}  # only approval is skipped
    assert [c["stage"] for c in detail["calls"]] == ["triage", "design", "redesign", "critic"]
    assert detail["events"][0]["message"] == "created"
    assert str(tracked_lab.home.name) not in json.dumps(detail)  # no workspace or report paths

    status, quota = as_json(get("/api/quota"))
    used = {b["backend"]: b for b in quota["backends"]}
    assert status == 200 and used["fake"]["calls"] == 4 and used["fake"]["seconds"] > 0
    assert used["claude_cli"]["calls"] == 0 and quota["max_calls"] == 40

    status, headers, body = get(f"/report/{key}")
    assert status == 200 and headers["Content-Type"].startswith("text/plain")
    assert body == (tracked_lab.reports / key / "report.md").read_bytes()


def test_missing_database_is_empty_and_is_not_created(lab, serve):
    get = serve(lab)
    assert as_json(get("/api/investigations")) == (200, {"investigations": [], "language": "es"})
    status, quota = as_json(get("/api/quota"))
    unused = {"backend": "claude_cli", "calls": 0, "seconds": 0.0, "input": 0, "output": 0}
    assert status == 200 and quota["backends"] == [unused]
    assert as_json(get("/api/tokens"))[1]["total"] is None
    assert get(f"/api/investigations/{uuid4()}")[0] == 404
    assert not lab.db_path.exists()


def test_stage_progress_and_charts_of_unfinished_runs(lab, serve):
    store = Store(lab.db_path)
    failed_job = ExperimentResult(
        experiment_id=uuid4(),
        status="failed",
        started_at=datetime.now(UTC),
        finished_at=datetime.now(UTC),
        random_seed=1,
        work_dir="w",
        code_revision="x",
        error_kind="timeout",
    )
    state = constructed(Stage.VALIDATE, iterations=0)
    for stage in (Stage.VALIDATE, Stage.DESIGN, Stage.APPROVAL):
        state.stage = stage
        store.save(state, "m")
    state.iterations = constructed().iterations
    state.iterations[0].result = failed_job
    state.stage = Stage.DESIGN  # redesigning after a failed first iteration
    for stage in (Stage.EXECUTE, Stage.EVALUATE, Stage.DESIGN):
        state.stage = stage
        store.save(state, "m")

    detail = data.detail(lab, str(state.request.investigation_id))
    progress = {s["stage"]: s["status"] for s in detail["stages"]}
    assert progress["validate_request"] == "done" and progress["triage"] == "skipped"  # manual design
    assert progress["design"] == "current" and progress["execute_job"] == "pending"
    assert detail["state"]["iteration"] == 2
    assert detail["chart"]["points"] == [{"number": 1, "validation": None, "holdout": None, "baseline": None}]

    state.status = Status.FAILED
    store.save(state, "internal error")
    progress = {
        s["stage"]: s["status"] for s in data.detail(lab, str(state.request.investigation_id))["stages"]
    }
    assert progress["design"] == "stopped" and progress["critic_review"] == "skipped"


def test_broken_profile_falls_back_to_metric_prefixes(lab):
    (lab.home / "config/profiles/demo.yaml").write_text("name: demo\njob_types: [missing]\n")
    state = constructed()
    Store(lab.db_path).save(state, "m")
    detail = data.detail(lab, str(state.request.investigation_id))
    assert detail["chart"]["metric"] == "r2" and detail["iterations"][0]["parameters"]["max_depth"] == 2


@pytest.mark.parametrize(
    "path",
    [
        "/api/investigations/nope",
        "/api/investigations/" + "0" * 32,
        f"/api/investigations/{UNKNOWN}",
        f"/report/{UNKNOWN}",
        "/report/..%2f..%2fconfig%2fmodels.yaml",
        "/report/../config/models.yaml",
        "/../config/models.yaml",
        "/%2e%2e/config/models.yaml",
        "/static/app.js",
        "/app.js/../../data.py",
    ],
)
def test_unknown_ids_and_traversal_find_nothing(lab, serve, path):
    Store(lab.db_path).save(constructed(), "m")
    status, body = as_json(serve(lab)(path))
    assert status == 404 and body == {"error": "not found"}


def test_host_methods_and_security_headers(lab, serve):
    get = serve(lab)
    for path, kind in (
        ("/", "text/html"),
        ("/app.js", "text/javascript"),
        ("/office.js", "text/javascript"),
        ("/style.css", "text/css"),
        ("/mark.svg", "image/svg+xml"),
        ("/favicon.ico", "image/x-icon"),
    ):
        status, headers, body = get(path, host=f"localhost:{get.port}")
        assert status == 200 and body and headers["Content-Type"].startswith(kind)
        assert {name: headers[name] for name in SECURITY_HEADERS} == SECURITY_HEADERS

    for host in ("evil.example", f"evil.example:{get.port}", "127.0.0.1", "127.0.0.1:1"):
        for method in ("GET", "POST"):
            status, headers, body = get("/api/investigations", method, host)
            assert status == 403 and headers["Content-Security-Policy"], (host, method)
            assert b"investigations" not in body

    for method in ("POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"):
        status, headers, _ = get("/api/investigations", method, body=b"x=1")
        assert status == 405 and headers["Allow"] == "GET" and headers["X-Content-Type-Options"] == "nosniff"
    assert SECURITY_HEADERS["Content-Security-Policy"].startswith("default-src 'none'; script-src 'self';")


def test_internal_errors_say_nothing(lab, serve, capsys):
    Store(lab.db_path).save(constructed(), "m")
    with sqlite3.connect(lab.db_path) as db:
        key = db.execute("SELECT id FROM investigations").fetchone()[0]
        db.execute("UPDATE investigations SET state='{}'")
    db.close()
    status, body = as_json(serve(lab)(f"/api/investigations/{key}"))
    assert status == 500 and body == {"error": "saved by another version of ADSL; restart adsl ui"}
    assert "ValidationError" in capsys.readouterr().err


def test_reads_coexist_with_a_writer_and_report_a_locked_database(lab, serve, monkeypatch):
    monkeypatch.setattr(data, "BUSY_TIMEOUT_SECONDS", 0.1)
    state = constructed()
    Store(lab.db_path).save(state, "m")
    get = serve(lab)
    writer = sqlite3.connect(lab.db_path, isolation_level=None, timeout=0)
    try:
        assert writer.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        writer.execute("BEGIN IMMEDIATE")  # what Store and Ledger hold while they write
        writer.execute("UPDATE investigations SET status='failed'")
        status, listing = as_json(get("/api/investigations"))
        assert status == 200 and listing["investigations"][0]["status"] == "running"
        assert get(f"/api/investigations/{state.request.investigation_id}")[0] == 200
        writer.execute("COMMIT")  # succeeds at once: no reader kept a lock

        writer.execute("BEGIN EXCLUSIVE")  # the moment of a commit: readers have to wait
        status, body = as_json(get("/api/investigations"))
        assert status == 503 and str(lab.db_path) not in body["error"]
        writer.execute("ROLLBACK")
        assert get("/api/investigations")[0] == 200
    finally:
        writer.close()


def test_hostile_text_stays_data(lab, serve):
    hostile = '<img src=x onerror="alert(1)"></script>'
    state = constructed(title=hostile)
    Store(lab.db_path).save(state, hostile)
    get = serve(lab)
    status, detail = as_json(get(f"/api/investigations/{state.request.investigation_id}"))
    assert status == 200 and detail["state"]["title"] == hostile
    assert detail["events"][0]["message"] == hostile

    static = files("adsl.dashboard") / "static"
    script = "".join((static / name).read_text(encoding="utf-8") for name in ("app.js", "office.js"))
    assert not re.search(
        r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\b|Function\(", script
    )
    page = (static / "index.html").read_text(encoding="utf-8")
    assert not re.search(r"<style|style=|\son\w+=|<script(?![^>]*\ssrc=)", page)
    assert not re.search(r"(src|href)=[\"']https?:|@import|url\(", page + script.replace("www.w3.org", ""))


def test_ui_command_refuses_a_busy_port(home, monkeypatch):
    monkeypatch.setenv("ADSL_HOME", str(home))

    def never(*_):
        raise AssertionError("the server must not start on a busy port")

    monkeypatch.setattr(DashboardServer, "serve_forever", never)
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        result = CliRunner().invoke(app, ["ui", "--no-browser", "--port", str(other.getsockname()[1])])
    assert result.exit_code == 1 and "in use" in result.output


def test_ui_command_refuses_a_second_dashboard_and_stops_on_ctrl_c(home, lab, serve, monkeypatch):
    monkeypatch.setenv("ADSL_HOME", str(home))
    port = serve(lab).port
    result = CliRunner().invoke(app, ["ui", "--no-browser", "--port", str(port)])
    assert result.exit_code == 1 and "in use" in result.output

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        free = probe.getsockname()[1]

    def interrupt(*_):
        raise KeyboardInterrupt

    opened = []
    monkeypatch.setattr(DashboardServer, "serve_forever", interrupt)
    monkeypatch.setattr("webbrowser.open", opened.append)
    result = CliRunner().invoke(app, ["ui", "--port", str(free)])
    assert result.exit_code == 0 and "stopped" in result.output
    assert opened == [f"http://127.0.0.1:{free}/"]


def test_compare_and_holdout_reuse(lab, serve):
    store = Store(lab.db_path)
    ids = []
    moment = datetime.now(UTC)  # the same for both: the Windows clock is coarse enough for ties
    for score in (0.5, 0.9):
        state = constructed(status=Status.NEEDS_REVIEW, stage=Stage.DONE)
        state.request = state.request.model_copy(update={"created_at": moment})
        state.iterations[0].result = ExperimentResult(
            experiment_id=uuid4(),
            status="succeeded",
            started_at=datetime.now(UTC),
            finished_at=datetime.now(UTC),
            random_seed=1,
            work_dir="w",
            code_revision="x",
            dataset_hash="abc",
            metrics={"r2": score, "holdout_r2": score, "baseline_r2": 0.1},
        )
        store.save(state, "m")
        ids.append(str(state.request.investigation_id))
    folder = lab.workspaces / ids[0] / "iteration-01"
    folder.mkdir(parents=True)
    (folder / "diagnostics.json").write_text('{"warnings": ["<b>careful</b>"]}')
    get = serve(lab)

    status, body = as_json(get("/api/compare"))
    assert status == 200 and [r["validation"] for r in body["runs"]] == [0.9, 0.5]
    assert {r["looks"] for r in body["runs"]} == {2} and body["runs"][0]["holdout"] == 0.9
    assert store.holdout_looks()[0]["dataset_hash"] == "abc"

    detail = as_json(get(f"/api/investigations/{ids[0]}"))[1]
    assert detail["holdout"] == {"experiments": 2, "investigations": 2}
    assert detail["iterations"][0]["diagnostics"] == {"importance": [], "warnings": ["<b>careful</b>"]}
    (folder / "diagnostics.json").write_text("not json")
    assert data.detail(lab, ids[0])["iterations"][0]["diagnostics"] is None


def test_the_board_has_a_place_for_every_stage():
    script = (files("adsl") / "dashboard/static/app.js").read_text(encoding="utf-8")
    placed = set(re.findall(r'"(\w+)"', " ".join(re.findall(r"cards: doing\((.*?)\)", script))))
    assert placed == set(Stage)


def test_token_use_is_added_up_and_can_be_audited_call_by_call(lab, serve, monkeypatch, tmp_path):
    state = constructed()
    Store(lab.db_path).save(state, "m")
    key = str(state.request.investigation_id)
    now = datetime.now(UTC)
    calls = (  # nights ago, backend, stage, tokens in, tokens out
        (0, "claude_cli", "triage", 100, 10),
        (0, "claude_cli", "critic", 5000, 700),
        (0, "claude_cli", "critic", None, None),  # it timed out
        (3, "claude_cli", "critic", 1000, 200),
        (90, "claude_cli", "critic", 9999, 9999),
        (0, "fake", "critic", 7, 7),
    )
    for nights_ago, backend, stage, sent, received in calls:
        moment = now - timedelta(days=nights_ago)
        ledger = Ledger(lab.db_path, lab.llm.quota, lab.settings.timezone, now=lambda at=moment: at)
        call = ledger.reserve(investigation_id=key, budget=99, backend=backend, stage=stage, alias="fast",
                              model="m", reason="r", prompt_sha256="0")  # fmt: skip
        ledger.finish(call, status="ok", duration=1, input_tokens=sent, output_tokens=received)

    status, found = as_json(serve(lab)("/api/tokens"))
    assert status == 200 and found["total"] == {"calls": 4, "input": 6100, "output": 910, "unknown": 1}
    assert [(r["name"], r["input"]) for r in found["by"]["stage"]] == [("critic", 6000), ("triage", 100)]
    assert [r["input"] for r in found["by"]["night"]] == [5100, 1000]  # latest first
    assert [(r["id"], r["name"]) for r in found["by"]["investigation"]] == [(key, state.request.title)]
    assert {b["backend"]: b["input"] for b in data.quota(lab)["backends"]} == {"claude_cli": 5100, "fake": 7}

    monkeypatch.setenv("ADSL_HOME", str(lab.home))
    saved = tmp_path / "tokens.csv"
    shown = CliRunner().invoke(app, ["tokens", "--by", "stage", "--csv", str(saved)])
    assert shown.exit_code == 0 and "6,100" in shown.output and "1 calls did not report" in shown.output
    rows = list(csv.DictReader(saved.read_text(encoding="utf-8-sig").splitlines()))
    assert [row["input_tokens"] for row in rows] == ["100", "5000", "", "1000"]
    again = CliRunner().invoke(app, ["tokens", "--csv", str(saved)])
    assert again.exit_code == 1 and "cannot write" in again.output  # never overwrites


def test_the_dashboard_and_the_job_list_stay_light():
    """These libraries would multiply the memory of a page that stays open all day."""
    code = (
        "import sys, adsl.cli, adsl.dashboard.server, adsl.jobs.synthetic_regression, "
        "adsl.jobs.tabular_regression; "
        "print({'numpy', 'pandas', 'pyarrow', 'sklearn', 'scipy', 'mlflow'} & set(sys.modules))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert done.stdout.strip() == "set()", done.stderr


def test_the_mlflow_corner_exists_only_while_a_server_answers(lab, monkeypatch):
    assert data.live(lab)["mlflow"] is False  # it records to a file
    monkeypatch.setattr(data, "_mlflow_seen", {})
    with socket.create_server(("127.0.0.1", 0)) as server:
        uri = f"http://127.0.0.1:{server.getsockname()[1]}"
        assert data._mlflow_answers(uri)
    assert data._mlflow_answers(uri)  # remembered for a moment
    monkeypatch.setattr(data, "MLFLOW_CHECK_SECONDS", 0)
    assert not data._mlflow_answers(uri)
