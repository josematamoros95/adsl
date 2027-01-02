"""Explicit registration of job types, restricted to what a profile declares."""

from __future__ import annotations

import sys
from collections.abc import Iterable
from importlib import import_module
from importlib.metadata import entry_points
from typing import Any

from pydantic import BaseModel

from adsl.config import Profile
from adsl.execution.job_types import JobType

ENTRY_POINT_GROUP = "adsl.job_types"


class RegistryError(Exception):
    pass


class JobRegistry:
    def __init__(self, job_types: Iterable[JobType] = ()) -> None:
        self._types: dict[str, JobType] = {}
        for job_type in job_types:
            self.register(job_type)

    def register(self, job_type: JobType) -> None:
        if not isinstance(job_type, JobType):
            raise RegistryError(f"not a JobType: {job_type!r}")
        if job_type.name in self._types:
            raise RegistryError(f"job type registered twice: {job_type.name}")
        if job_type.params_model.model_config.get("extra") != "forbid":
            raise RegistryError(f"{job_type.name}: params_model must set extra='forbid'")
        home = vars(sys.modules[job_type.run.__module__])
        if not any(value is job_type for value in home.values()):
            raise RegistryError(f"{job_type.name}: define the JobType in the module that defines run()")
        for name, spec in job_type.metrics.items():
            for ref in (spec.baseline, spec.holdout, spec.train, spec.holdout_baseline):
                if ref is not None and ref not in job_type.metrics:
                    raise RegistryError(f"{job_type.name}: metric {name} refers to undeclared {ref}")
        self._types[job_type.name] = job_type

    def get(self, name: str) -> JobType:
        try:
            return self._types[name]
        except KeyError:
            raise RegistryError(f"job type not allowed: {name}; allowed: {', '.join(self.names)}") from None

    @property
    def names(self) -> list[str]:
        return sorted(self._types)

    def validate_params(self, name: str, params: dict[str, Any]) -> BaseModel:
        return self.get(name).params_model.model_validate(params)

    @classmethod
    def for_profile(cls, profile: Profile) -> JobRegistry:
        """Load the profile's declared job types from entry points and its plugin modules.

        Plugin module names come only from the user's profile file, never from a model.
        """
        wanted = set(profile.job_types)
        found = [ep.load() for ep in entry_points(group=ENTRY_POINT_GROUP) if ep.name in wanted]
        for module_name in profile.plugins:
            try:
                module = import_module(module_name)
            except ImportError as exc:
                raise RegistryError(f"cannot import plugin {module_name}: {exc}") from exc
            found += [jt for jt in getattr(module, "JOB_TYPES", ()) if jt.name in wanted]
        # An interrupted install can list the same job twice; two different jobs with one name still clash.
        registry = cls(list({id(jt): jt for jt in found}.values()))
        missing = wanted - set(registry.names)
        if missing:
            raise RegistryError(f"profile {profile.name} declares unknown job types: {sorted(missing)}")
        return registry
