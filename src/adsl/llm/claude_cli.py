"""Backend that runs `claude -p` as an isolated child process, using the subscription login."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import psutil

from adsl.llm.base import (
    BackendRequest,
    BackendResponse,
    CallsNotAllowed,
    CallTimeout,
    LLMError,
    QuotaExhausted,
    TransientError,
)
from adsl.redaction import redact

# Verified against `claude -p --help` of 2.1.358; `adsl doctor` re-checks them on the installed version.
# --max-turns is not a documented flag: a single turn follows from having no tools, and is verified
# in the response. --bare is unusable here because it never reads the subscription login.
BASE_FLAGS = (
    "--print",
    "--output-format", "json",
    "--tools", "",
    "--restricted",              # ignores user, project and local settings files
    "--safe-mode",               # no hooks, plugins, skills or CLAUDE.md
    "--strict-mcp-config",
    "--disable-slash-commands",
    "--no-chrome",
    "--no-session-persistence",
    "--permission-prompts", "none",
)  # fmt: skip
VALUE_FLAGS = ("--model", "--system-prompt")
KILL_GRACE_SECONDS = 5  # wait for the pipes of a killed child

# The child's environment is built from these OS variables and CLAUDE_CONFIG_DIR, nothing else.
OS_VARIABLES = ("SYSTEMROOT", "SYSTEMDRIVE", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP")

# "input_tokens" alone leaves out everything written to or read from the prompt cache.
INPUT_TOKEN_FIELDS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")

_QUOTA = re.compile(
    r"(hit|reached|exceeded) (your|the) [\w\s-]{0,30}limit"
    r"|(usage|session|weekly|5-hour|rate)[ -]limit"
    r"|limit reached|quota|out of (extra )?(usage|credits)|credit balance|too many requests",
    re.IGNORECASE,
)
_AUTH = re.compile(r"not logged in|/login|authenticat|oauth|unauthorized|invalid api key", re.IGNORECASE)
_TRANSIENT_STATUS = {408, 500, 502, 503, 504, 529}


def resolve_executable(configured: str | None = None) -> Path:
    """Return the configured binary or the newest one shipped with the VS Code extension."""
    if configured:
        path = Path(os.path.expandvars(configured))
        if not path.is_file():
            raise CallsNotAllowed(f"claude executable not found: {path}")
        return path
    extensions = Path(os.path.expandvars("%USERPROFILE%")) / ".vscode" / "extensions"
    found = []
    for path in extensions.glob("anthropic.claude-code-*/resources/native-binary/claude.exe"):
        match = re.search(r"claude-code-(\d+)\.(\d+)\.(\d+)", path.parts[-4])
        if match:
            found.append((tuple(map(int, match.groups())), path))
    if found:
        return max(found)[1]
    # Windows also looks in the current folder, where anybody's download could be called claude.exe.
    for folder in filter(os.path.isabs, os.environ.get("PATH", "").split(os.pathsep)):
        if (installed := Path(folder) / "claude.exe").is_file():
            return installed
    raise CallsNotAllowed(f"no claude.exe under {extensions} or in PATH; set claude_cli.executable")


def build_env(config_dir: str) -> dict[str, str]:
    env = {name: os.environ[name] for name in OS_VARIABLES if name in os.environ}
    system_root = env.get("SYSTEMROOT", r"C:\Windows")
    env["PATH"] = os.pathsep.join([rf"{system_root}\System32", system_root])
    env["CLAUDE_CONFIG_DIR"] = os.path.expandvars(config_dir)
    return env


def is_quota_message(text: str) -> bool:
    return _QUOTA.search(text) is not None


class ClaudeCliBackend:
    name = "claude_cli"

    def __init__(
        self,
        *,
        authorized: bool,
        config_dir: str,
        cwd: Path,
        executable: str | None = None,
        command: list[str] | None = None,
    ) -> None:
        self.authorized = authorized
        self.config_dir = config_dir
        self.cwd = cwd
        self.executable = executable
        self._command = command  # test seam: replaces the resolved executable

    def check_ready(self) -> None:
        if not self.authorized:
            raise CallsNotAllowed(
                "real claude calls are not authorized; set real_calls_authorized: true in config/models.yaml"
            )
        self._resolve()

    def _resolve(self) -> list[str]:
        if self._command is None:
            self._command = [str(resolve_executable(self.executable))]
        return self._command

    def complete(self, request: BackendRequest) -> BackendResponse:
        self.check_ready()
        argv = [*self._resolve(), *BASE_FLAGS, "--model", request.model, "--system-prompt", request.system]
        code, stdout, stderr = run_isolated(
            argv, build_env(self.config_dir), self.cwd, request.prompt, request.timeout_seconds
        )
        return parse_envelope(code, stdout, stderr, request.model)


def run_isolated(
    argv: list[str], env: dict[str, str], cwd: Path, stdin: str, timeout: float
) -> tuple[int, str, str]:
    cwd.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(
        argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        cwd=cwd,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        stdout, stderr = process.communicate(stdin, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise CallTimeout(f"claude did not answer within {timeout:.0f} s") from None
    finally:
        if process.poll() is None:
            _kill_tree(process)
    return process.returncode, stdout, stderr


def _kill_tree(process: subprocess.Popen) -> None:
    try:
        members = psutil.Process(process.pid).children(recursive=True)
    except psutil.Error:
        members = []
    process.kill()
    for member in members:
        try:
            member.kill()
        except psutil.Error:
            pass
    try:
        process.communicate(timeout=KILL_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        pass  # a survivor still holds the pipes; the timeout must be reported all the same


def parse_envelope(code: int, stdout: str, stderr: str, requested_model: str) -> BackendResponse:
    """Turn the CLI's JSON result into a response, or into the matching error."""
    try:
        envelope = json.loads(stdout)
    except ValueError:
        envelope = None
    if not isinstance(envelope, dict) or envelope.get("type") != "result":
        _raise_failure(f"{stderr.strip()} {stdout.strip()}".strip() or "no output", None, code)
    text = envelope.get("result")
    if code != 0 or envelope.get("is_error") or not isinstance(text, str):
        detail = (
            text if isinstance(text, str) and text else str(envelope.get("errors") or envelope.get("subtype"))
        )
        _raise_failure(f"{detail} {stderr.strip()}".strip(), envelope.get("api_error_status"), code)
    if envelope.get("num_turns", 1) > 1:
        raise LLMError(f"expected a single turn, got {envelope['num_turns']}")
    usage = envelope.get("usage") or {}
    models = envelope.get("modelUsage") or {}
    return BackendResponse(
        text=text,
        model=", ".join(models) or requested_model,
        input_tokens=sum(usage.get(k) or 0 for k in INPUT_TOKEN_FIELDS) if usage else None,
        output_tokens=usage.get("output_tokens"),
    )


def _raise_failure(detail: str, status: int | None, code: int) -> None:
    message = redact(f"claude failed (exit {code}, status {status}): {detail}", 500)
    if status == 429 or is_quota_message(detail):
        raise QuotaExhausted(message)
    if status in (401, 403) or _AUTH.search(detail):
        raise CallsNotAllowed(message)
    if status in _TRANSIENT_STATUS or "overloaded" in detail.lower():
        raise TransientError(message)
    raise LLMError(message)
