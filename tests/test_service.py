"""The lab goes on after its process dies, and lives as a scheduled task."""

import json
import sys
import threading
import urllib.request
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from adsl import cli as commands
from adsl import service
from adsl.contracts.investigation import InvestigationRequest, Status
from adsl.jobs import competition as competition_jobs
from adsl.llm.fake import FakeBackend
from adsl.orchestration.competition import CompetitionFlow
from adsl.orchestration.engine import MAX_RESUMES, Engine, recover_interrupted
from adsl.orchestration.queue import Queue, RunItem
from test_competition import compete, made  # noqa: F401
from test_explore import team  # noqa: F401


class Killed(BaseException):
    """Nobody catches it: like a process that ends, it leaves everything as it was saved."""


def request(**changes):
    values = {"title": "T", "objective": "O", "profile": "demo", "max_llm_calls": 15}
    return InvestigationRequest(**(values | changes))


@pytest.fixture
def worker(tracked_lab, monkeypatch):
    monkeypatch.setenv("ADSL_HOME", str(tracked_lab.home))

    def go():
        return CliRunner().invoke(commands.app, ["work"])

    go.lab, go.queue = tracked_lab, Queue(tracked_lab.db_path)
    return go


def die(monkeypatch, owner, name, when, leave=None):
    """`owner.name` kills the process in its call number `when`, once."""
    original, calls = getattr(owner, name), []

    def deadly(*args, **kwargs):
        calls.append(args)
        if len(calls) == when:
            if leave:
                leave(*args, **kwargs)
            raise Killed
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, deadly)
    return calls


def half_a_folder(self, state, iteration, folder, threads=None):
    left = self.lab.workspaces / str(state.request.investigation_id) / folder
    left.mkdir(parents=True)
    (left / "half.txt").write_text("unfinished")


def kill_then_go_on(worker, asked):
    worker.queue.add(RunItem(request=asked, offline=True))
    with pytest.raises(Killed):
        worker()
    # A process that dies cannot write this; the exception of the test did.
    from adsl.llm.ledger import connect

    with connect(worker.queue.path) as db:
        db.execute("UPDATE queue SET status='running'")
    store = Engine(worker.lab, asked.profile, FakeBackend()).store
    assert recover_interrupted(store) == []  # `adsl status` meanwhile leaves it for the worker
    result = worker()
    assert result.exit_code == 0, (result.output, result.exception)
    return store.load(str(asked.investigation_id)), result


@pytest.mark.parametrize("when", [1, 2, 3])  # two experiments and the repetition of the last
def test_it_goes_on_after_dying_in_any_experiment(worker, monkeypatch, when):
    calls = die(monkeypatch, Engine, "_run_job", when, half_a_folder)
    state, result = kill_then_go_on(worker, request())
    assert state.status is Status.ACCEPTED, (state.reason, state.errors)
    assert state.resumed == 1 and "the work goes on" in result.output
    folders = [c[3] for c in calls]
    repeated = [f for f in set(folders) if folders.count(f) > 1]
    assert folders[when - 1] in repeated  # and nothing else, except with the evaluation it belongs to
    assert len(repeated) == 1
    work = worker.lab.workspaces / str(state.request.investigation_id)
    assert not list(work.rglob("half.txt"))


@pytest.mark.parametrize("when", [1, 3, 5])
def test_parallel_tracks_go_on_too(worker, monkeypatch, when):
    die(monkeypatch, Engine, "_run_job", when, half_a_folder)
    state, _ = kill_then_go_on(worker, request(tracks=3))
    assert state.status is Status.ACCEPTED, (state.reason, state.errors)
    assert [i.number for i in state.iterations] == list(range(1, len(state.iterations) + 1))
    assert all(i.result.status == "succeeded" and i.evaluation for i in state.iterations)


@pytest.mark.parametrize("when", range(1, 5))
def test_it_goes_on_after_dying_in_a_model_call(worker, monkeypatch, when):
    calls = die(monkeypatch, FakeBackend, "complete", when)
    state, _ = kill_then_go_on(worker, request())
    assert state.status is Status.ACCEPTED, (state.reason, state.errors)
    stages = [args[1].stage for args in calls]
    assert stages[when - 1] == stages[when]  # only the cut call is made again
    assert len(stages) == 5


def test_an_investigation_that_had_ended_is_not_started_again(worker, monkeypatch):
    die(monkeypatch, commands, "_show", 1)
    finished = []
    monkeypatch.setattr(Queue, "finish", lambda self, *a: finished.append(a))
    asked = request()
    worker.queue.add(RunItem(request=asked, offline=True))
    with pytest.raises(Killed):
        worker()
    starts = die(monkeypatch, Engine, "start", 99)
    worker()
    assert starts == [] and finished[-1][1:] == ("done", "accepted")


def test_one_that_was_never_created_starts(worker, monkeypatch):
    die(monkeypatch, Engine, "start", 1)
    state, _ = kill_then_go_on(worker, request())
    assert state.status is Status.ACCEPTED and state.resumed == 0


def test_a_run_that_always_dies_is_given_up(tracked_lab, monkeypatch):
    asked = request()

    def dead(*args, **kwargs):
        raise Killed

    monkeypatch.setattr(FakeBackend, "complete", dead)
    with pytest.raises(Killed):
        Engine(tracked_lab, "demo", FakeBackend()).start(asked)
    for _ in range(MAX_RESUMES):
        with pytest.raises(Killed):
            Engine(tracked_lab, "demo", FakeBackend()).resume(str(asked.investigation_id))
    state = Engine(tracked_lab, "demo", FakeBackend()).resume(str(asked.investigation_id))
    assert state.status is Status.NEEDS_REVIEW and "4 times" in state.reason


@pytest.mark.parametrize("name", ["competition_read", "competition_join", "predict-001", "submission"])
def test_a_competition_goes_on(compete, made, monkeypatch, name):  # noqa: F811
    done, original = [], CompetitionFlow._run

    def deadly(self, state, job_type, params, paths, folder):
        done.append(folder)
        if name in (job_type.name, folder) and not self.engine.again:
            left = self._root(state) / folder
            left.mkdir(parents=True)
            (left / "half.txt").write_text("unfinished")
            raise Killed
        return original(self, state, job_type, params, paths, folder)

    monkeypatch.setattr(CompetitionFlow, "_run", deadly)
    with pytest.raises(Killed):
        compete()
    key = str(compete.engine.store.running()[0].request.investigation_id)
    engine = Engine(compete.lab, "little", compete.backend)
    state = engine.resume(key)
    assert state.status is Status.ACCEPTED, (state.reason, state.errors, state.competition.problems)
    found = pd.read_csv(state.competition.submission)
    assert found.row.tolist() == pd.read_csv(made[0] / "sample_submission.csv").row.tolist()
    if name in ("predict-001", "submission"):
        assert done.count("predict-000") == 1  # a part that ended is not trained again
    assert competition_jobs.SUBMISSION == Path(state.competition.submission).name


@pytest.mark.parametrize("when", [3, 4], ids=["third analyst", "critic"])
def test_the_study_of_the_team_goes_on_where_it_was(team, tracked_lab, monkeypatch, when):  # noqa: F811
    calls = die(monkeypatch, FakeBackend, "complete", when)
    with pytest.raises(Killed):
        team()
    key = str(team.engine.store.running()[0].request.investigation_id)
    state = Engine(tracked_lab, "plant", team.backend).resume(key)
    stages = [args[1].stage for args in calls]
    studied = ["explore"] * 3 + ["doubts"]
    assert stages[:5] == [*studied[:when], *studied[when - 1 :]]  # only the cut one is asked again
    assert len(state.exploration.analysts) == 3 and state.status is not Status.FAILED


def test_serve_opens_the_page_and_runs_the_queue(worker, monkeypatch):
    from adsl.dashboard.server import DashboardServer

    asked = request()
    worker.queue.add(RunItem(request=asked, offline=True))
    seen, real = {}, DashboardServer.__init__

    def any_port(self, lab, port, key=None):
        real(self, lab, 0, key)
        seen["url"] = self.url

    monkeypatch.setattr(DashboardServer, "__init__", any_port)

    def idle(seconds):  # the queue is empty: look at the page, then close
        with urllib.request.urlopen(seen["url"] + "api/investigations") as reply:
            seen["page"] = json.load(reply)["investigations"]
        raise KeyboardInterrupt

    def nap(seconds):
        if threading.current_thread() is threading.main_thread() and seconds == 2:
            idle(seconds)

    monkeypatch.setattr(commands.time, "sleep", nap)
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    commands.serve(port=8765, log=True)
    sys.stdout.close()
    assert [r["status"] for r in seen["page"]] == ["accepted"]
    log = (worker.lab.runtime / service.LOG).read_text("utf-8")
    assert "the lab is open" in log and "accepted" in log


def test_the_task_of_another_lab_is_not_replaced(tracked_lab, monkeypatch, tmp_path):
    ran = []

    def shell(script, **values):
        ran.append(script)
        return json.dumps({"state": "Ready", "folder": str(tmp_path / "other"), "last": 0})

    monkeypatch.setattr(service, "_powershell", shell)
    with pytest.raises(service.ServiceError, match="belongs to"):
        service.install(tracked_lab.home, 8765)
    assert ran == [service._SHOW]


def test_the_task_carries_no_value_inside_its_script(tracked_lab, monkeypatch):
    ran = {}

    def shell(script, **values):
        ran[script] = values
        return ""

    monkeypatch.setattr(service, "_powershell", shell)
    monkeypatch.setattr(service.Path, "exists", lambda self: True)
    service.install(tracked_lab.home, 9000)
    values = ran[service._INSTALL]
    assert values["ADSL_DIR"] == str(tracked_lab.home) and "--port 9000" in values["ADSL_ARGS"]
    assert values["ADSL_EXE"].endswith("pythonw.exe")


def test_the_log_does_not_grow_forever(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    (tmp_path / service.LOG).write_bytes(b"x" * (service.MAX_LOG_BYTES + 1))
    service.write_to_log(tmp_path)
    sys.stdout.close()
    assert (tmp_path / service.LOG).stat().st_size == 0


@pytest.mark.skipif(sys.platform != "win32", reason="a scheduled task of Windows")
def test_windows_says_when_there_is_no_task(tracked_lab, monkeypatch):
    monkeypatch.setattr(service, "TASK", "ADSL test that nobody installs")
    assert service.show() is None
    for action in (service.start, lambda: service.stop(tracked_lab.home)):
        with pytest.raises(service.ServiceError, match="not installed"):
            action()
