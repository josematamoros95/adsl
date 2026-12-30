"""Your own data sources: a named command that downloads files into a profile's data folder.

Only a person runs them, with `adsl fetch`. No model can start one, see its command or choose its values.
"""

from __future__ import annotations

import re
import string
import subprocess
import sys
from pathlib import Path

import psutil
import yaml
from pydantic import Field, field_validator, model_validator

from adsl.config import ConfigError, Lab
from adsl.contracts.base import Strict

SAFE_VALUE = r"[\w.:/-]+"
_SHELL = re.compile(r'[&|<>^%"\r\n]')  # .cmd files interpret these even without a shell


class Connection(Strict):
    description: str = ""
    profile: str
    command: list[str] = Field(min_length=1)  # {python}, {folder} and the names in params are replaced
    params: dict[str, str] = Field(default_factory=dict)  # name -> pattern its value must match
    timeout_seconds: float = Field(default=1800, gt=0)

    @field_validator("params", mode="before")
    @classmethod
    def patterns(cls, value: dict | None) -> dict:
        found = {name: pattern or SAFE_VALUE for name, pattern in (value or {}).items()}
        for pattern in found.values():
            re.compile(pattern)
        return found

    @model_validator(mode="after")
    def known_placeholders(self) -> Connection:
        used = {name for part in self.command for _, name, _, _ in string.Formatter().parse(part) if name}
        if unknown := used - {"python", "folder", *self.params}:
            raise ValueError(f"unknown placeholders in the command: {', '.join(sorted(unknown))}")
        return self


class _File(Strict):
    connections: dict[str, Connection] = Field(default_factory=dict)

    @field_validator("connections", mode="before")
    @classmethod
    def names(cls, value: dict | None) -> dict:
        for name in value or {}:
            if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", str(name)):
                raise ValueError(f"invalid connection name: {name}")
        return value or {}


def load_connections(lab: Lab) -> dict[str, Connection]:
    path = lab.home / "config" / "connections.yaml"
    if not path.is_file():
        return {}
    try:
        return _File.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")) or {}).connections
    except (yaml.YAMLError, ValueError, re.error) as exc:
        raise ConfigError(f"invalid {path}: {exc}") from exc


def fetch(lab: Lab, name: str, values: dict[str, str]) -> list[Path]:
    """Run one connection and return the parquet files it created or changed."""
    known = load_connections(lab)
    if name not in known:
        raise ConfigError(f"unknown connection '{name}'; available: {', '.join(known) or 'none'}")
    connection = known[name]
    if wrong := set(values) ^ set(connection.params):
        raise ConfigError(f"missing or unknown values: {', '.join(sorted(wrong))}")
    for key, value in values.items():
        unsafe = value.startswith("-") or ".." in re.split(r"[/\\]", value) or _SHELL.search(value)
        if unsafe or not re.fullmatch(connection.params[key], value):
            raise ConfigError(f"{key}={value!r} is not allowed; it must match {connection.params[key]}")
    roots = lab.profile(connection.profile).data_roots
    if not roots:
        raise ConfigError(f"profile '{connection.profile}' has no data folder")
    folder = Path(roots[0]) / name
    folder.mkdir(parents=True, exist_ok=True)

    before = _files(folder)
    filled = {"python": sys.executable, "folder": str(folder), **values}
    _run([part.format_map(filled) for part in connection.command], lab.home, connection.timeout_seconds)
    return sorted(path for path, stamp in _files(folder).items() if before.get(path) != stamp)


def _files(folder: Path) -> dict[Path, tuple[int, int]]:
    return {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in folder.rglob("*.parquet") if p.is_file()}


def _run(command: list[str], cwd: Path, timeout: float) -> None:
    """The command shares this console, so that it can ask for a login."""
    try:
        process = subprocess.Popen(command, cwd=cwd)
    except OSError as exc:
        raise ConfigError(f"cannot start {command[0]}: {exc}") from exc
    try:
        code = process.wait(timeout)
    except BaseException as exc:
        try:
            children = psutil.Process(process.pid).children(recursive=True)
        except psutil.Error:
            children = []
        for child in [*children, process]:
            try:
                child.kill()
            except psutil.Error:  # Windows denies access to a process that is already ending
                pass
        process.wait()
        if isinstance(exc, subprocess.TimeoutExpired):
            raise ConfigError(f"stopped after {timeout:g} seconds") from None
        raise
    if code:
        raise ConfigError(f"the command ended with code {code}")
