import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import psutil
import pytest

from adsl.config import DataPolicy, Quota
from adsl.contracts.llm import Triage
from adsl.llm import claude_cli
from adsl.llm.api import ApiBackend
from adsl.llm.base import (
    BackendRequest,
    CallsNotAllowed,
    CallTimeout,
    CapReached,
    InvalidOutput,
    LLMError,
    QuotaExhausted,
    TransientError,
)
from adsl.llm.fake import DEMO_REPLIES, FakeBackend
from adsl.llm.gateway import Gateway, Section, make_backend
from adsl.llm.ledger import Ledger, night_of

resolve_executable = claude_cli.resolve_executable  # captured before the autouse fixture blocks it
GOOD = DEMO_REPLIES["triage"][0]
OPEN = DataPolicy(llm_enabled=True, allowed_payload=["metadata"])


# claude_cli backend, against a stand-in executable -------------------------------


@pytest.fixture
def cli(tmp_path):
    def complete(mode, timeout=30, prompt="p"):
        backend = claude_cli.ClaudeCliBackend(
            authorized=True,
            config_dir="%USERPROFILE%\\.claude-other",
            cwd=tmp_path / "cwd",
            # A venv's python.exe is a launcher; killing it mid-start can strand the real interpreter.
            command=[sys._base_executable, str(Path(__file__).with_name("fake_claude.py"))],
        )
        return backend.complete(BackendRequest("triage", mode, 'sys "quoted"\nline', prompt, timeout))

    return complete


def test_child_is_isolated(cli, monkeypatch, tmp_path):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_X", "OTHER"):
        monkeypatch.setenv(name, "leak")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "wrong")
    response = cli("echo", prompt="ñandú ✓")
    seen = json.loads(response.text)
    names = {n.upper() for n in seen["env"]}
    # Set by Windows or by the stand-in's own Python interpreter, not by the backend.
    added_by_runtime = {"LC_CTYPE", "WINDIR", "PYTHONUSERBASE"}
    assert names - added_by_runtime <= {*claude_cli.OS_VARIABLES, "PATH", "CLAUDE_CONFIG_DIR"}
    assert set(claude_cli.build_env("x")) <= {*claude_cli.OS_VARIABLES, "PATH", "CLAUDE_CONFIG_DIR"}
    assert seen["env"]["CLAUDE_CONFIG_DIR"] == os.path.expandvars("%USERPROFILE%\\.claude-other")
    assert "leak" not in seen["env"].values()
    assert seen["prompt"] == "ñandú ✓" and "ñandú ✓" not in seen["argv"]
    argv = seen["argv"]
    assert argv[argv.index("--tools") + 1] == ""
    assert argv[argv.index("--system-prompt") + 1] == 'sys "quoted"\nline'
    assert {"--restricted", "--safe-mode", "--no-session-persistence"} <= set(argv)
    assert Path(seen["cwd"]) == tmp_path / "cwd"
    assert (response.model, response.input_tokens, response.output_tokens) == ("claude-real-name", 11, 7)


@pytest.mark.parametrize(
    ("mode", "error"),
    [
        ("quota", QuotaExhausted),
        ("quota-text", QuotaExhausted),
        ("auth", CallsNotAllowed),
        ("overloaded", TransientError),
        ("turns", LLMError),
        ("garbage", LLMError),
    ],
)
def test_failures_are_classified(cli, mode, error):
    with pytest.raises(error) as caught:
        cli(mode)
    assert type(caught.value) is error


def test_hanging_child_is_killed(cli):
    started = time.monotonic()
    with pytest.raises(CallTimeout):
        cli("hang", timeout=1)
    assert time.monotonic() - started < 15


def test_child_missed_by_the_first_kill_does_not_block(cli, monkeypatch):
    """The venv launcher can start its interpreter just as it is being killed."""

    class SeesNoChildren(psutil.Process):
        def children(self, recursive=False):
            return []

    monkeypatch.setattr(claude_cli.psutil, "Process", SeesNoChildren)
    started = time.monotonic()
    with pytest.raises(CallTimeout):
        cli("hang", timeout=3)
    assert time.monotonic() - started < 15


def test_killing_never_blocks_on_pipes_that_stay_open(monkeypatch):
    class Stuck:
        pid = 0

        def kill(self):
            pass

        def communicate(self, timeout=None):
            assert timeout, "an unbounded wait would hang"
            raise subprocess.TimeoutExpired("claude", timeout)

    def gone(_pid):
        raise claude_cli.psutil.NoSuchProcess(_pid)

    monkeypatch.setattr(claude_cli.psutil, "Process", gone)
    claude_cli._kill_tree(Stuck())


def test_unauthorized_backend_never_starts_a_process(lab, monkeypatch):
    monkeypatch.setattr(claude_cli, "run_isolated", lambda *a: pytest.fail("a process was started"))
    backend = make_backend(lab.llm, lab.runtime)
    with pytest.raises(CallsNotAllowed, match="not authorized"):
        backend.complete(BackendRequest("triage", "m", "s", "p", 1))


def test_newest_executable_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    for version in ("2.1.99", "2.1.358", "2.0.900"):
        folder = (
            tmp_path / f".vscode/extensions/anthropic.claude-code-{version}-win32-x64/resources/native-binary"
        )
        folder.mkdir(parents=True)
        (folder / "claude.exe").touch()
    assert "2.1.358" in str(resolve_executable())
    with pytest.raises(CallsNotAllowed):
        resolve_executable(str(tmp_path / "missing.exe"))


def test_api_backend_is_a_stub():
    with pytest.raises(NotImplementedError):
        ApiBackend().complete(None)


# Gateway -------------------------------------------------------------------------


@pytest.fixture
def ask(lab):
    ledger = Ledger(lab.db_path, lab.llm.quota, "America/Santiago")

    def call(replies, *, policy=OPEN, budget=10, seconds=100.0, kind="metadata", **kwargs):
        backend = FakeBackend({"triage": replies})
        gateway = Gateway(
            config=lab.llm, policy=policy, backend=backend, ledger=ledger,
            investigation_id="inv", call_budget=budget, remaining_seconds=lambda: seconds,
        )  # fmt: skip
        call.backend, call.gateway = backend, gateway
        return gateway.ask("triage", "go", [Section(kind, "x", {"a": 1})], Triage, **kwargs)

    call.ledger = ledger
    return call


def test_valid_answer_is_recorded(ask, lab):
    assert ask([GOOD]).confidence == 0.9
    (row,) = ask.ledger.calls("inv")
    assert (row["status"], row["alias"], row["model"]) == ("ok", "fast", lab.llm.models.fast)
    assert row["duration_seconds"] is not None


def test_fenced_json_is_accepted(ask):
    assert ask([f"```json\n{json.dumps(GOOD)}\n```"]).category == "exploration"


def test_one_repair_then_one_escalation_then_error(ask):
    assert ask(["nope", GOOD])
    assert len(ask.backend.requests) == 2 and "Previous reply: nope" in ask.backend.requests[1].prompt
    assert ask(["nope", {"extra": 1}, GOOD])
    assert ask.ledger.calls("inv")[-1]["alias"] == "reasoning"
    with pytest.raises(InvalidOutput):
        ask(["nope"], budget=100)
    assert len(ask.backend.requests) == 4


def test_low_confidence_escalates_once(ask):
    ask([{**GOOD, "confidence": 0.1}], unsure=lambda t: t.confidence < 0.6)
    assert [r.model for r in ask.backend.requests] == ["claude-haiku-5-5", "claude-sonnet-5-6"]


def test_transient_errors_are_retried_once(ask):
    assert ask([TransientError("x"), GOOD])
    with pytest.raises(TransientError):
        ask([TransientError("x")])
    assert len(ask.backend.requests) == 2


@pytest.mark.parametrize("reply", [QuotaExhausted("limit"), "You've hit your weekly limit"])
def test_quota_exhaustion_is_never_retried(ask, reply):
    with pytest.raises(QuotaExhausted):
        ask([reply])
    assert len(ask.backend.requests) == 1
    with pytest.raises(QuotaExhausted):
        ask.gateway.ask("critic", "go", [], Triage)
    assert len(ask.backend.requests) == 1


def test_valid_answer_that_mentions_limits_is_not_a_quota_error(ask):
    assert ask([{**GOOD, "risks": ["the API rate limit of the source system"]}])


def test_policy_blocks_before_any_call(ask):
    for kwargs in (
        {"policy": DataPolicy()},
        {"kind": "metrics"},
        {"policy": OPEN.model_copy(update={"max_prompt_chars": 5})},
    ):
        with pytest.raises(CallsNotAllowed):
            ask([GOOD], **kwargs)
        assert ask.backend.requests == []
    assert ask.ledger.calls("inv") == []


def test_budget_and_clock_caps(ask):
    with pytest.raises(CapReached, match="budget"):
        ask(["nope"], budget=1)
    assert len(ask.backend.requests) == 1
    with pytest.raises(CapReached, match="wall-clock"):
        ask([GOOD], seconds=0)


# Ledger --------------------------------------------------------------------------

CALL = dict(stage="s", alias="fast", model="m", reason="r", prompt_sha256="h")


def test_nightly_cap_spans_investigations_and_midnight(tmp_path):
    clock = [datetime(2026, 7, 2, 2, 0, tzinfo=UTC)]  # 22:00 in Santiago (UTC-4 in winter)
    ledger = Ledger(tmp_path / "l.db", Quota(max_calls_per_night=2), "America/Santiago", now=lambda: clock[0])
    ledger.reserve(investigation_id="a", budget=9, backend="claude_cli", **CALL)
    clock[0] = datetime(2026, 7, 2, 7, 0, tzinfo=UTC)  # 03:00, same night
    ledger.reserve(investigation_id="b", budget=9, backend="claude_cli", **CALL)
    with pytest.raises(CapReached, match="nightly"):
        ledger.reserve(investigation_id="c", budget=9, backend="claude_cli", **CALL)
    ledger.reserve(investigation_id="c", budget=9, backend="fake", **CALL)  # offline runs do not use it up
    clock[0] = datetime(2026, 7, 3, 2, 0, tzinfo=UTC)
    ledger.reserve(investigation_id="c", budget=9, backend="claude_cli", **CALL)


def test_night_runs_noon_to_noon():
    assert night_of(datetime(2026, 7, 2, 15, 59, tzinfo=UTC), "America/Santiago") == "2026-07-01"
    assert night_of(datetime(2026, 7, 2, 16, 1, tzinfo=UTC), "America/Santiago") == "2026-07-02"


def test_wall_clock_accumulates_over_sessions(tmp_path):
    clock = [0.0]
    quota = Quota(max_wall_clock_minutes_per_night=10)
    ledger = Ledger(tmp_path / "l.db", quota, "UTC", monotonic=lambda: clock[0])
    first = ledger.open_session("a", "claude_cli")
    clock[0] = 400
    first.beat()
    second = ledger.open_session("b", "claude_cli")
    clock[0] = 500
    assert second.remaining_seconds() == pytest.approx(100)
