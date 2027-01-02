"""The only way to reach a model: policy, caps, routing, bounded retries, validation, ledger."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from adsl.config import Alias, DataPolicy, LLMConfig, PayloadKind
from adsl.llm.api import ApiBackend
from adsl.llm.base import (
    BackendRequest,
    CallsNotAllowed,
    CapReached,
    InvalidOutput,
    LLMBackend,
    LLMError,
    NightUsedUp,
    PromptTooLong,
    QuotaExhausted,
    StopRun,
    TransientError,
)
from adsl.llm.claude_cli import ClaudeCliBackend, is_quota_message
from adsl.llm.ledger import Ledger
from adsl.llm.prompts import LANGUAGES, REPAIR, SYSTEM
from adsl.redaction import contains_secret, redact

T = TypeVar("T", bound=BaseModel)
_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


@dataclass(frozen=True)
class Section:
    """A piece of context, labelled with the kind of data it carries so policy can refuse it."""

    kind: PayloadKind
    title: str
    data: Any


def make_backend(config: LLMConfig, runtime: Path) -> LLMBackend:
    if config.backend == "api":
        return ApiBackend()
    return ClaudeCliBackend(
        authorized=config.real_calls_authorized,
        config_dir=config.claude_cli.config_dir,
        executable=config.claude_cli.executable,
        cwd=runtime / "claude_cwd",
    )


class Gateway:
    def __init__(
        self,
        *,
        config: LLMConfig,
        policy: DataPolicy,
        backend: LLMBackend,
        ledger: Ledger,
        investigation_id: str,
        call_budget: int,
        remaining_seconds: Callable[[], float],
        language: str = "es",
        wait: Callable[[StopRun, int], None] | None = None,
    ) -> None:
        self.system = SYSTEM.format(language=LANGUAGES[language])
        self.config = config
        self.policy = policy
        self.backend = backend
        self.ledger = ledger
        self.investigation_id = investigation_id
        self.call_budget = min(call_budget, config.quota.max_calls_per_investigation)
        self.remaining_seconds = remaining_seconds
        self._wait = wait  # until the quota is back; None: the run stops
        self._quota_exhausted = False

    def check_ready(self) -> None:
        if not self.policy.llm_enabled:
            raise CallsNotAllowed("this profile's data policy disables LLM calls")
        self.backend.check_ready()

    def remaining_calls(self) -> int:
        left = self.ledger.budget_left if self._wait else self.ledger.remaining_calls
        return left(self.investigation_id, self.call_budget, self.backend.name)

    def ask(
        self,
        stage: str,
        instructions: str,
        sections: list[Section],
        output: type[T],
        problems: Callable[[T], list[str]] = lambda _: [],
        unsure: Callable[[T], bool] = lambda _: False,
    ) -> T:
        """Return a validated answer or raise LLMError. Every path has a fixed number of calls."""
        self.check_ready()
        prompt = self._render(instructions, sections, output)
        alias: Alias = getattr(self.config.routing, stage)
        can_escalate = alias == "fast" and self.config.max_escalations_per_stage > 0
        try:
            answer = self._validated(stage, alias, "default route", prompt, output, problems)
        except InvalidOutput:
            if not can_escalate:
                raise
            reason = "escalated: invalid output from fast model"
            return self._validated(stage, "reasoning", reason, prompt, output, problems)
        if can_escalate and unsure(answer):
            reason = "escalated: low confidence"
            return self._validated(stage, "reasoning", reason, prompt, output, problems)
        return answer

    def _render(self, instructions: str, sections: list[Section], output: type[BaseModel]) -> str:
        for section in sections:
            if section.kind not in self.policy.allowed_payload:
                raise CallsNotAllowed(f"data policy forbids sending {section.kind} ({section.title})")
        context = self._context(sections)
        # Keep context from closing its own delimiter.
        context = re.sub("</(?=context)", r"<\\/", context, flags=re.IGNORECASE)
        schema = json.dumps(output.model_json_schema())
        prompt = f"{instructions}\n\n<context>\n{context}\n</context>\n\nJSON Schema of your reply:\n{schema}"
        # A repair sends the same prompt with the rejected reply, and both must fit.
        full = len(prompt) > self.policy.max_prompt_chars * (1 - ROOM_TO_REPAIR)
        shorter = _shorter(sections) if full else None
        if shorter:
            return self._render(instructions, shorter, output)
        self._check_prompt(prompt)
        return prompt

    @staticmethod
    def _context(sections: list[Section]) -> str:
        """One JSON object with a line per section: indenting it all would double its size."""
        lines = [
            f"{json.dumps(s.title)}: {json.dumps(s.data, default=str, ensure_ascii=False)}" for s in sections
        ]
        return "{\n" + ",\n".join(lines) + "\n}"

    def _check_prompt(self, prompt: str) -> None:
        if len(prompt) > self.policy.max_prompt_chars:
            raise PromptTooLong(f"prompt has {len(prompt)} characters, over the policy limit")
        if contains_secret(prompt):
            raise CallsNotAllowed("prompt looks like it contains a credential")

    def _validated(self, stage, alias, reason, prompt, output: type[T], problems) -> T:
        attempt = prompt
        for repair in range(self.config.max_repair_attempts + 1):
            told = reason if not repair else f"{reason}; repair"
            text, answer, found = self._patiently(stage, alias, told, attempt, output)
            if answer is not None:
                found = problems(answer)
            if not found:
                return answer
            attempt = f"{prompt}\n\n{REPAIR}\nProblems: {json.dumps(found)}\nPrevious reply: {redact(text)}"
        raise InvalidOutput(redact(f"{stage}: {'; '.join(found)}", 500))

    def _patiently(self, *call) -> tuple[str, Any, list[str]]:
        """Ask until the quota allows an answer, if this run may wait for it."""
        refused = 0
        while True:
            try:
                return self._reply(*call)
            except (NightUsedUp, QuotaExhausted) as exc:
                if self._wait is None:
                    raise
                refused += isinstance(exc, QuotaExhausted)
                self._wait(exc, refused)
                self._quota_exhausted = False

    def _reply(
        self, stage: str, alias: Alias, reason: str, prompt: str, output: type[T]
    ) -> tuple[str, T | None, list[str]]:
        text = self._call(stage, alias, reason, prompt)
        try:
            return text, output.model_validate_json(_strip_fence(text)), []
        except ValidationError as exc:
            if is_quota_message(text) and len(text) < 500:
                self._quota_exhausted = True
                raise QuotaExhausted(redact(text, 300)) from None
            return text, None, [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:10]]

    def _call(self, stage: str, alias: Alias, reason: str, prompt: str) -> str:
        self._check_prompt(prompt)
        for attempt in range(self.config.max_transient_retries + 1):
            if self._quota_exhausted:
                raise QuotaExhausted("quota was already exhausted in this run")
            remaining = self.remaining_seconds()
            if remaining <= 0:
                raise CapReached("wall-clock cap reached")
            model = getattr(self.config.models, alias)
            call_id = self.ledger.reserve(
                investigation_id=self.investigation_id,
                budget=self.call_budget,
                backend=self.backend.name,
                stage=stage,
                alias=alias,
                model=model,
                reason=reason if not attempt else f"{reason}; retry",
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
            )
            started = time.monotonic()
            status, error, response = "crashed", None, None
            try:
                timeout = min(self.config.call_timeout_seconds, remaining)
                response = self.backend.complete(BackendRequest(stage, model, self.system, prompt, timeout))
                status = "ok"
                return response.text
            except LLMError as exc:
                status, error = exc.kind, redact(str(exc), 500)
                if isinstance(exc, QuotaExhausted):
                    self._quota_exhausted = True
                if not isinstance(exc, TransientError) or attempt == self.config.max_transient_retries:
                    raise
            finally:
                self.ledger.finish(
                    call_id,
                    status=status,
                    duration=time.monotonic() - started,
                    error=error,
                    reported_model=response and response.model,
                    input_tokens=response and response.input_tokens,
                    output_tokens=response and response.output_tokens,
                )
        raise AssertionError("unreachable")


ROOM_TO_REPAIR = 0.15  # of the longest prompt
KEPT_COLUMNS = 10  # a table is never told with fewer
KEPT_SUMMARIES = 3  # of the latest experiments
# What explains a section but is not its substance: what the researchers reply, why each feature was planned.
ASIDES = (
    ("researchers_talk", ("reply", "to")),
    ("feature_plan", ("reason", "summary")),
    ("researchers_talk", ("finding", "papers")),
    ("feature_plan", ("hypothesis",)),
)
BARE = ("iteration", "track", "round", "parameters", "metrics", "decision")  # of an old one, at the worst
# Lists with the most important first, and how many always stay.
DETAILS = (("where_the_best_fails", "worst_series", 2), ("table", "relations_with_the_target", 8))


def _without(data: Any, names: tuple[str, ...]) -> Any:
    if isinstance(data, dict):
        return {k: _without(v, names) for k, v in data.items() if k not in names}
    return [_without(v, names) for v in data] if isinstance(data, list) else data


def _shorter(sections: list[Section]) -> list[Section] | None:
    """The same with less detail, or None if nothing else can go.

    First the older half of the experiments of earlier investigations: their lessons stay, because a long
    line of cycles must not end when its memory no longer fits. Then the written summary and the checks of the
    oldest experiments of this one, whose parameters and metrics stay, and half of the long lists of details.
    Then the description of half of the columns of a wide table, which keep their names, and half of those
    names. What was found in them stays. Then what the researchers reply and the reasons of the feature plan,
    never the lessons or the steps; the summary of every experiment but the latest and, at last, the
    hypothesis and the inputs that the oldest ones relied on.
    """

    def replaced(number: int, data: dict) -> list[Section]:
        return [*sections[:number], replace(sections[number], data=data), *sections[number + 1 :]]

    held = {s.title: (n, s.data) for n, s in enumerate(sections) if isinstance(s.data, dict)}
    number, data = held.get("earlier_investigations", (0, {}))
    if old := data.get("experiments"):
        less = {"experiments": old[len(old) // 2 + 1 :], "older_experiments": "left out"}
        return replaced(number, data | less)
    number, data = held.get("experiments", (0, {}))
    tried = data.get("iterations") or []

    def without_summary(kept: int) -> list[Section] | None:
        """The oldest experiment that still has one loses it, if it is not among the latest `kept`."""
        where, all_of_them = held.get("experiments", (0, {}))
        first = next((n for n, one in enumerate(tried[:-kept]) if "summary" in one), None)
        if first is None:
            return None
        short = {k: v for k, v in tried[first].items() if k not in ("summary", "checks")}
        if "metrics" in short:  # every experiment has the same baseline, and the latest ones tell it
            named = short["metrics"].items()
            short["metrics"] = {k: v for k, v in named if not k.startswith("baseline_")}
        return replaced(where, all_of_them | {"iterations": [*tried[:first], short, *tried[first + 1 :]]})

    if shorter := without_summary(KEPT_SUMMARIES):
        return shorter
    for title, name, least in DETAILS:
        number, data = held.get(title, (0, {}))
        if len(listed := data.get(name) or []) > least:
            return replaced(number, data | {name: listed[: max(least, len(listed) // 2)]})
    number, data = held.get("table", (0, {}))
    columns, others = data.get("columns") or [], data.get("other_columns") or []
    if len(columns) > KEPT_COLUMNS:
        keep = max(KEPT_COLUMNS, len(columns) // 2)
        named = [c["name"] for c in columns[keep:]]
        return replaced(number, data | {"columns": columns[:keep], "other_columns": [*named, *others]})
    if len(others) > KEPT_COLUMNS:
        keep = len(others) // 2
        left = data.get("columns_not_listed", 0) + len(others) - keep
        return replaced(number, data | {"other_columns": others[:keep], "columns_not_listed": left})
    for title, names in ASIDES:
        for n, section in enumerate(sections):
            if section.title == title and (less := _without(section.data, names)) != section.data:
                return replaced(n, less)
    if shorter := without_summary(1):
        return shorter
    number, data = held.get("experiments", (0, {}))
    wordy = next((n for n, one in enumerate(tried[:-KEPT_SUMMARIES]) if "relies_on" in one), None)
    if wordy is None:
        return None
    bare = {k: v for k, v in tried[wordy].items() if k in BARE}
    return replaced(number, data | {"iterations": [*tried[:wordy], bare, *tried[wordy + 1 :]]})


def _strip_fence(text: str) -> str:
    text = text.strip()
    match = _FENCE.match(text)
    return match.group(1) if match else text
