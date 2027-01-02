"""Path policy: inputs stay inside data roots, outputs stay inside the workspace."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path


class PathPolicyError(Exception):
    pass


def resolve_inside(path: str | Path, roots: Iterable[str | Path]) -> Path:
    """Resolve links and return the real path if it is inside one of the roots."""
    path = Path(path)
    if ".." in path.parts:
        raise PathPolicyError(f"'..' is not allowed in paths: {path}")
    if not path.is_absolute():
        raise PathPolicyError(f"path must be absolute: {path}")
    try:
        real = path.resolve(strict=True)
    except OSError as exc:
        raise PathPolicyError(f"path cannot be resolved: {path}") from exc
    for root in roots:
        if real.is_relative_to(Path(root).resolve()):
            return real
    raise PathPolicyError(f"path is outside the authorized roots: {path}")


def resolve_dataset(path: str, data_roots: Iterable[str]) -> Path:
    real = resolve_inside(path, data_roots)
    if not real.is_file():
        raise PathPolicyError(f"dataset is not a regular file: {path}")
    return real


def resolve_artifact(name: str, work_dir: Path) -> Path:
    if Path(name).is_absolute():
        raise PathPolicyError(f"artifact path must be relative: {name}")
    real = resolve_inside(work_dir.resolve() / name, [work_dir])
    if not real.is_file():
        raise PathPolicyError(f"artifact is not a regular file: {name}")
    return real


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


# Accounts that stand for many people, and the access rights that let them change a folder.
_GROUPS = {"AU": "Authenticated Users", "BU": "Users", "WD": "Everyone", "IU": "Interactive", "BG": "Guests"}
_CHANGE = 0x2 | 0x4 | 0x40 | 0x10000 | 0x40000 | 0x80000  # add, delete, change permissions or owner


def groups_that_can_change(sddl: str) -> list[str]:
    """Read a Windows security descriptor, whose codes do not depend on the system's language."""
    found = set()
    for kind, rights, who in re.findall(r"\((\w+);[^;]*;([^;]*);[^;]*;[^;]*;([^;)]+)", sddl):
        if rights.startswith("0x"):
            changes = bool(int(rights, 16) & _CHANGE)
        else:
            changes = not {"FA", "GA", "GW", "FW", "SD", "WD", "WO"}.isdisjoint(re.findall("..", rights))
        if kind == "A" and changes and (who in _GROUPS or re.fullmatch(r"DU|S-1-5-21-[\d-]+-513", who)):
            found.add(_GROUPS.get(who, "Domain Users"))
    return sorted(found)


def writable_by_others(folder: Path) -> list[str]:
    if sys.platform != "win32":
        return []
    shell = Path(os.environ["SYSTEMROOT"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    ask = "(Get-Acl -LiteralPath $env:ADSL_FOLDER).Sddl"
    done = subprocess.run(
        [str(shell), "-NoProfile", "-NonInteractive", "-Command", ask],
        env={**os.environ, "ADSL_FOLDER": str(folder)}, capture_output=True, text=True, timeout=60,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )  # fmt: skip
    return groups_that_can_change(done.stdout)
