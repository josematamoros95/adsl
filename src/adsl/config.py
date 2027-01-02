"""Validated YAML configuration, resolved against an ADSL home directory."""

from __future__ import annotations

import os
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Literal, TypeVar
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import yaml
from pydantic import Field, field_validator

from adsl.contracts.base import Strict

PayloadKind = Literal["metadata", "metrics"]
CONFIG_FILES = ("settings.yaml", "models.yaml", "execution.yaml", "connections.yaml")
T = TypeVar("T", bound=Strict)


class ConfigError(Exception):
    pass


class Paths(Strict):
    runtime: str = "runtime"
    workspaces: str = "workspaces"
    reports: str = "reports"


class MlflowSettings(Strict):
    tracking_uri: str = "local"
    experiment: str = "ADSL"

    @field_validator("tracking_uri")
    @classmethod
    def local_only(cls, value: str) -> str:
        parsed = urlsplit(value)
        local_server = parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost", "::1")
        if value != "local" and not local_server and not value.startswith("sqlite:///"):
            raise ValueError("MLflow must be 'local', a server on this machine or a sqlite:/// file")
        return value


class Settings(Strict):
    lab_name: str = "ADSL"
    timezone: str = "local"
    default_profile: str = "demo"
    language: Literal["es", "en"] = "es"
    paths: Paths = Paths()
    mlflow: MlflowSettings = MlflowSettings()

    @field_validator("timezone")
    @classmethod
    def known_timezone(cls, value: str) -> str:
        if value != "local":
            ZoneInfo(value)
        return value


class ClaudeCliSettings(Strict):
    executable: str | None = None
    config_dir: str = "%USERPROFILE%\\.claude"


class Models(Strict):
    fast: str
    reasoning: str


Alias = Literal["fast", "reasoning"]


class Routing(Strict):
    triage: Alias = "fast"
    joins: Alias = "fast"
    queries: Alias = "fast"
    papers: Alias = "reasoning"
    explore: Alias = "fast"
    discuss: Alias = "fast"
    doubts: Alias = "reasoning"
    brief: Alias = "reasoning"
    features: Alias = "reasoning"
    design: Alias = "reasoning"
    redesign: Alias = "reasoning"
    plan: Alias = "reasoning"
    help: Alias = "fast"
    expert: Alias = "reasoning"
    critic: Alias = "reasoning"
    retrospective: Alias = "reasoning"
    objections: Alias = "reasoning"
    focus: Alias = "fast"


class Quota(Strict):
    max_calls_per_night: int = Field(default=40, ge=0)
    max_calls_per_investigation: int = Field(default=15, ge=0)
    max_wall_clock_minutes_per_night: float = Field(default=480, gt=0)


class LLMConfig(Strict):
    backend: Literal["claude_cli", "api"] = "claude_cli"
    real_calls_authorized: bool = False
    claude_cli: ClaudeCliSettings = ClaudeCliSettings()
    models: Models
    routing: Routing = Routing()
    max_escalations_per_stage: int = Field(default=1, ge=0, le=1)
    min_triage_confidence: float = Field(default=0.6, ge=0, le=1)
    call_timeout_seconds: float = Field(default=300, gt=0)
    max_transient_retries: int = Field(default=1, ge=0, le=3)
    max_repair_attempts: int = Field(default=1, ge=0, le=1)
    quota: Quota = Quota()


class ExecutionConfig(Strict):
    default_timeout_seconds: float = Field(default=600, gt=0)
    memory_limit_mb: int = Field(default=4096, gt=0)
    min_free_ram_mb: int = Field(default=4096, ge=0)
    critical_free_ram_mb: int = Field(default=1024, ge=0)
    poll_interval_seconds: float = Field(default=0.25, gt=0, le=5)
    max_cpu_threads: int = Field(default=4, ge=1)
    max_parallel_jobs: int = Field(default=3, ge=1, le=6)
    default_seed: int = Field(default=42, ge=0, lt=2**32)
    reproducibility_rel_tolerance: float = Field(default=1e-6, ge=0)


class DataPolicy(Strict):
    """Fails closed: a profile that says nothing about LLM use gets none."""

    llm_enabled: bool = False
    allowed_payload: list[PayloadKind] = Field(default_factory=list)
    max_prompt_chars: int = Field(default=30000, gt=0)


class Profile(Strict):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    description: str = ""
    plugins: list[str] = Field(default_factory=list)
    job_types: list[str] = Field(min_length=1)
    data_roots: list[str] = Field(default_factory=list)
    approval_required: bool = True
    data_policy: DataPolicy = DataPolicy()

    @field_validator("data_roots")
    @classmethod
    def absolute_roots(cls, value: list[str]) -> list[str]:
        for root in value:
            path = Path(root)
            if not path.is_absolute() or path == Path(path.anchor):
                raise ValueError(f"data root must be an absolute path below a drive root: {root}")
        return value


@dataclass(frozen=True)
class Lab:
    """Loaded configuration plus the directories derived from it."""

    home: Path
    settings: Settings
    llm: LLMConfig
    execution: ExecutionConfig

    @property
    def runtime(self) -> Path:
        return self.home / self.settings.paths.runtime

    @property
    def workspaces(self) -> Path:
        return self.home / self.settings.paths.workspaces

    @property
    def reports(self) -> Path:
        return self.home / self.settings.paths.reports

    @property
    def db_path(self) -> Path:
        return self.runtime / "adsl.db"

    @property
    def tracking_uri(self) -> str:
        uri = self.settings.mlflow.tracking_uri
        return f"sqlite:///{(self.runtime / 'mlflow.db').as_posix()}" if uri == "local" else uri

    def profile(self, name: str) -> Profile:
        directory = self.home / "config" / "profiles"
        available = sorted(p.stem for p in directory.glob("*.yaml"))
        if name not in available:
            raise ConfigError(f"unknown profile '{name}'; available: {', '.join(available) or 'none'}")
        profile = _load(directory / f"{name}.yaml", Profile)
        if profile.name != name:
            raise ConfigError(f"profile file {name}.yaml declares a different name: {profile.name}")
        return profile

    def make_dirs(self) -> None:
        for path in (self.runtime, self.workspaces, self.reports):
            path.mkdir(parents=True, exist_ok=True)


def _load(path: Path, model: type[T]) -> T:
    try:
        return model.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    except FileNotFoundError:
        raise ConfigError(f"missing {path}; run 'adsl init'") from None
    except (yaml.YAMLError, ValueError) as exc:
        raise ConfigError(f"invalid {path}: {exc}") from exc


def resolve_home(home: Path | None = None) -> Path:
    return (home or Path(os.environ.get("ADSL_HOME") or Path.cwd())).resolve()


def load_lab(home: Path | None = None) -> Lab:
    home = resolve_home(home)
    config = home / "config"
    return Lab(
        home=home,
        settings=_load(config / "settings.yaml", Settings),
        llm=_load(config / "models.yaml", LLMConfig),
        execution=_load(config / "execution.yaml", ExecutionConfig),
    )


DATA_KINDS = {
    "tables": ["tabular_regression", "tabular_classification"],
    "images": ["image_classification"],
}


def new_profile(lab: Lab, name: str, data: Path, llm: bool, kind: str = "tables") -> Path:
    """A profile for the tables or the images of one folder. Never overwrites."""
    if kind not in DATA_KINDS:
        raise ConfigError(f"unknown kind of data: {kind}; choose from {', '.join(DATA_KINDS)}")
    try:
        profile = Profile(
            name=name,
            description=f"{kind.capitalize()} in {data.name}.",
            plugins=[f"adsl.jobs.{job}" for job in DATA_KINDS[kind]],
            job_types=DATA_KINDS[kind],
            data_roots=[str(data)],
            data_policy=DataPolicy(llm_enabled=llm, allowed_payload=["metadata", "metrics"] if llm else []),
        )
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    path = lab.home / "config" / "profiles" / f"{name}.yaml"
    if path.exists():
        raise ConfigError(f"{path} already exists; edit it instead")
    data.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(profile.model_dump(), sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return path


def init_home(home: Path | None = None, language: str = "es") -> list[Path]:
    """Create missing configuration files and directories. Existing files are never touched."""
    if language not in ("es", "en"):
        raise ConfigError(f"language must be es or en, not {language!r}")
    home = resolve_home(home)
    defaults = files("adsl") / "defaults"
    created = []
    names = [*CONFIG_FILES, *(f"profiles/{p.name}" for p in (defaults / "profiles").iterdir())]
    for name in names:
        target = home / "config" / name
        if not target.exists() and name.endswith(".yaml"):
            target.parent.mkdir(parents=True, exist_ok=True)
            text = (defaults / name).read_text(encoding="utf-8")
            target.write_text(text.replace("language: es", f"language: {language}"), encoding="utf-8")
            created.append(target)
    load_lab(home).make_dirs()
    return created
