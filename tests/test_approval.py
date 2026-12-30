"""Approving from the page: only its own page, with the session's key, and only what was on screen."""

import json
import threading
from http.client import HTTPConnection

import pytest
from typer.testing import CliRunner

from adsl.cli import app
from adsl.contracts.investigation import Status
from adsl.dashboard.server import DashboardServer
from adsl.llm.fake import FakeBackend
from adsl.orchestration.engine import Engine
from adsl.orchestration.lock import held, investigation_lock
from adsl.orchestration.queue import Queue
from adsl.orchestration.store import Store
from test_end_to_end import request

KEY = "k" * 43


@pytest.fixture
def waiting(tracked_lab):
    state = Engine(tracked_lab, "demo", FakeBackend()).start(request(tracks=3, approval_required=True))
    assert state.status is Status.AWAITING_APPROVAL
    return str(state.request.investigation_id)


@pytest.fixture
def post(tracked_lab):
    servers = []

    def start(key=KEY):
        server = DashboardServer(tracked_lab, 0, key)
        servers.append(server)
        threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
        own = f"127.0.0.1:{server.server_port}"

        def send(investigation, answer=None, path=None, **headers):
            seen = Store(tracked_lab.db_path).updated_at(investigation)
            body = json.dumps({"seen": seen} | (answer or {}))
            sent = {
                "Host": own,
                "Origin": f"http://{own}",
                "Content-Type": "application/json",
                "X-ADSL-Key": KEY,
            } | {k.replace("_", "-"): v for k, v in headers.items()}
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=60)
            connection.request("POST", path or f"/api/approve/{investigation}", body, sent)
            response = connection.getresponse()
            result = response.status, json.loads(response.read())
            connection.close()
            return result

        return send

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def queued(lab):
    return [r for r in Queue(lab.db_path).rows() if r["kind"] == "approve"]


def test_an_approval_joins_the_queue_once_and_the_worker_continues(waiting, post, tracked_lab, monkeypatch):
    send = post()
    assert send(waiting) == (202, {"queued": True})
    assert send(waiting)[0] == 409  # a double click
    assert len(queued(tracked_lab)) == 1
    monkeypatch.setenv("ADSL_HOME", str(tracked_lab.home))
    CliRunner().invoke(app, ["work"])
    assert Store(tracked_lab.db_path).load(waiting).status is Status.ACCEPTED
    assert send(waiting)[0] == 409  # nothing waits any more


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({"X_ADSL_Key": "wrong"}, 403),
        ({"X_ADSL_Key": ""}, 403),
        ({"Origin": "https://evil.example"}, 403),
        ({"Origin": "null"}, 403),
        ({"Host": "evil.example"}, 403),
        ({"Content_Type": "text/plain"}, 403),
    ],
)
def test_others_cannot_approve(waiting, post, tracked_lab, headers, status):
    assert post()(waiting, **headers)[0] == status
    assert queued(tracked_lab) == []


def test_without_permission_the_page_only_reads(waiting, post, tracked_lab):
    assert post(key=None)(waiting)[0] == 405
    assert post()(waiting, path="/api/queue")[0] == 405
    assert queued(tracked_lab) == []


@pytest.mark.parametrize(
    ("answer", "status"),
    [
        ({"seen": "2020-01-01"}, 409),
        ({"note": "x" * 2001}, 400),
        ({"note": ""}, 400),
        ({"papers": False}, 409),
        ({"command": "x"}, 400),
        ({"note": "x" * 20_000}, 413),
    ],
)
def test_bad_or_outdated_answers_are_refused(waiting, post, tracked_lab, answer, status):
    assert post()(waiting, answer)[0] == status
    assert queued(tracked_lab) == []


def test_an_approval_does_not_reach_a_plan_nobody_saw(waiting, post, tracked_lab, monkeypatch):
    assert post()(waiting)[0] == 202
    Engine(tracked_lab, "demo", FakeBackend()).approve(waiting, "another idea")  # from the terminal
    monkeypatch.setenv("ADSL_HOME", str(tracked_lab.home))
    CliRunner().invoke(app, ["work"])
    assert Store(tracked_lab.db_path).load(waiting).status is Status.AWAITING_APPROVAL
    assert "changed after you looked" in queued(tracked_lab)[0]["message"]


def test_the_worker_is_noticed_without_taking_its_lock(tmp_path):
    assert not held(tmp_path, "worker")
    with investigation_lock(tmp_path, "worker"):
        assert held(tmp_path, "worker")
    assert not held(tmp_path, "worker")
