"""The lab as a scheduled task of Windows: it starts when you sign in, without windows.

It is not a Windows service on purpose. Those run with another account, which has neither your Claude
login nor your files. A task of yours needs no administrator and sees what you see.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

TASK = "ADSL"
LOG = "service.log"
MAX_LOG_BYTES = 5_000_000

# Values travel in the environment, never inside the script.
_COMMON = "$ErrorActionPreference = 'Stop'; [Console]::OutputEncoding = [Text.Encoding]::UTF8; "
_INSTALL = """
$me = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$do = New-ScheduledTaskAction -Execute $env:ADSL_EXE -Argument $env:ADSL_ARGS -WorkingDirectory $env:ADSL_DIR
$when = New-ScheduledTaskTrigger -AtLogOn -User $me
$when.Delay = 'PT30S'
# Windows only retries a task that could not start. This one opens the lab again if its process died; while it
# is alive, IgnoreNew makes it do nothing.
$check = New-ScheduledTaskTrigger -Once -At (Get-Date) -RepetitionInterval (New-TimeSpan -Minutes 5)
$who = New-ScheduledTaskPrincipal -UserId $me -LogonType Interactive -RunLevel Limited
$how = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
  -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName $env:ADSL_TASK -Action $do -Trigger $when, $check -Principal $who `
  -Settings $how -Description 'Autonomous Data Science Lab: page and worker' -Force | Out-Null
"""
_SHOW = """
$task = Get-ScheduledTask -TaskName $env:ADSL_TASK -ErrorAction SilentlyContinue
if ($task) {
  $info = $task | Get-ScheduledTaskInfo
  @{ state = "$($task.State)"; folder = $task.Actions[0].WorkingDirectory; last = $info.LastTaskResult
  } | ConvertTo-Json -Compress
}
"""
_START = (
    "Enable-ScheduledTask -TaskName $env:ADSL_TASK | Out-Null; Start-ScheduledTask -TaskName $env:ADSL_TASK"
)
# Disabled, or the next check would open it again.
_STOP = (
    "Disable-ScheduledTask -TaskName $env:ADSL_TASK | Out-Null; Stop-ScheduledTask -TaskName $env:ADSL_TASK"
)
_REMOVE = "Unregister-ScheduledTask -TaskName $env:ADSL_TASK -Confirm:$false"


class ServiceError(Exception):
    pass


def _powershell(script: str, **values: str) -> str:
    if sys.platform != "win32":
        raise ServiceError("the service needs Windows; elsewhere, run 'adsl serve' with your own supervisor")
    shell = Path(os.environ["SYSTEMROOT"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    done = subprocess.run(
        [str(shell), "-NoProfile", "-NonInteractive", "-Command", _COMMON + script + "\nexit 0"],
        env={**os.environ, "ADSL_TASK": TASK, **values},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if done.returncode:
        raise ServiceError(done.stderr.strip()[:500] or f"PowerShell ended with code {done.returncode}")
    return done.stdout.strip()


def show() -> dict | None:
    """state (Ready, Running, Disabled), folder and last result of the task; None if there is none."""
    found = _powershell(_SHOW)
    return json.loads(found) if found else None


def install(home: Path, port: int) -> None:
    if (now := show()) and Path(now["folder"]) != home:
        raise ServiceError(f"the service already belongs to {now['folder']}; remove it there first")
    windowless = Path(sys.executable).with_name("pythonw.exe")
    if not windowless.exists():
        raise ServiceError(f"{windowless} does not exist")
    if now:
        stop(home)
    _powershell(
        _INSTALL,
        ADSL_EXE=str(windowless),
        ADSL_ARGS=f"-X utf8 -m adsl.cli serve --port {port} --log",
        ADSL_DIR=str(home),
    )


def _needed() -> None:
    if not show():
        raise ServiceError("the service is not installed: 'adsl service install'")


def start() -> None:
    _needed()
    _powershell(_START)


def stop(home: Path, patience: float = 20) -> None:
    """Until the next start, also after signing in again. What was running goes on then."""
    from adsl.orchestration.lock import held

    _needed()
    _powershell(_STOP)
    until = time.monotonic() + patience
    while held(home / "runtime", "worker"):
        if time.monotonic() > until:
            raise ServiceError("the worker is still alive; is 'adsl work' open in a terminal?")
        time.sleep(0.5)


def remove(home: Path) -> None:
    stop(home)
    _powershell(_REMOVE)


def answers(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def write_to_log(runtime: Path) -> None:
    """pythonw has no console: everything that would be printed goes to a file."""
    path = runtime / LOG
    if path.exists() and path.stat().st_size > MAX_LOG_BYTES:
        path.replace(path.with_suffix(".log.1"))
    sys.stdout = sys.stderr = path.open("a", encoding="utf-8", errors="replace", buffering=1)
