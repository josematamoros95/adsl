"""Backend interface and the error types the orchestrator reacts to."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class LLMError(Exception):
    """A call failed. The investigation cannot be accepted on the strength of it."""

    kind = "error"


class TransientError(LLMError):
    """Worth a bounded retry."""

    kind = "transient"


class CallTimeout(LLMError):
    kind = "timeout"


class InvalidOutput(LLMError):
    kind = "invalid_output"


class StopRun(LLMError):
    """No further call may be made in this run."""

    kind = "stopped"


class QuotaExhausted(StopRun):
    kind = "quota_exhausted"


class CapReached(StopRun):
    kind = "cap_reached"


class NightUsedUp(CapReached):
    """The calls or the run time of tonight; the next night has its own."""


class CallsNotAllowed(StopRun):
    """Blocked by policy, by the authorization latch or by missing setup."""

    kind = "not_allowed"


class PromptTooLong(CallsNotAllowed):
    """Even with less detail, the context does not fit the data policy."""


@dataclass(frozen=True)
class BackendRequest:
    stage: str
    model: str
    system: str
    prompt: str
    timeout_seconds: float


@dataclass(frozen=True)
class BackendResponse:
    text: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class LLMBackend(Protocol):
    name: str

    def check_ready(self) -> None:
        """Raise CallsNotAllowed if calls cannot or may not be made. Must not make one."""

    def complete(self, request: BackendRequest) -> BackendResponse: ...
