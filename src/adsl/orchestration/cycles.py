"""Starting again with what was learned.

When an investigation ends rejected or inconclusive and the request allows more cycles, the team talks: the
expert proposes to start again or to stop, the critic objects, the expert answers, and triage frames the next
cycle. A new investigation then follows with the same data, question and criteria. Its reference is the best
experiment, and its researchers and planner receive the lessons, the objections, the focus, the study of the
table and where the best model failed.

They are told whether a result held on the holdout: that is a lesson about how far validation can be trusted.
They never receive a value measured there, nor the final review of the critic, who saw them. Every look at the
holdout is counted, and the report warns about it.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from uuid import uuid4

from adsl.contracts.investigation import (
    EarlierWork,
    InvestigationRequest,
    InvestigationState,
    Stage,
    Status,
)
from adsl.contracts.llm import ExperimentDesign, Focus, Objections, Retrospective
from adsl.execution.job_types import JobType
from adsl.llm import prompts
from adsl.llm.base import LLMError, QuotaExhausted
from adsl.llm.gateway import Section
from adsl.orchestration.queue import RunItem
from adsl.orchestration.tracks import continue_from
from adsl.redaction import redact

if TYPE_CHECKING:
    from adsl.orchestration.engine import Engine

UNSETTLED = (Status.REJECTED, Status.INCONCLUSIVE)
DID_NOT_HOLD = (
    "The chosen experiment met the criteria on validation data but not on a later period that nobody had "
    "seen: validation was too optimistic. Look for what holds in every period, not for the best value."
)
NOTHING_PASSED = "No experiment met the criteria on validation data."


def goes_on(state: InvestigationState) -> bool:
    """Whether another cycle is possible and nobody has decided against it."""
    if state.retrospective and not state.retrospective.restart:
        return False
    return state.request.cycle < state.request.cycles and state.verdict in UNSETTLED and not state.variants


def outcome(state: InvestigationState) -> str | None:
    if state.verdict is Status.INCONCLUSIVE and any(i.final for i in state.iterations):
        return DID_NOT_HOLD
    return NOTHING_PASSED if state.verdict is Status.REJECTED else None


def retrospective(engine: Engine, state: InvestigationState) -> tuple[Stage, str]:
    """The talk about starting again. If it fails, the next cycle still gets the expert's lessons."""
    ask, save = engine._gateway.ask, engine.store.save
    state.retrospective = Retrospective()
    facts = [
        engine._request_section(state),
        Section("metadata", "outcome", outcome(state)),
        engine._history_section(state, holdout=False),
        engine.tracks.reviews_section(state),
        *engine.tracks.failures_section(state),
        *engine.tracks.context(state),
    ]

    def proposal() -> Section:
        return Section("metrics", "proposal_of_the_expert", state.retrospective.model_dump())

    def verb() -> str:
        return "start again" if state.retrospective.restart else "stop"

    try:
        state.retrospective = ask("retrospective", prompts.RETROSPECTIVE, facts, Retrospective)
        save(state, f"the expert proposes to {verb()}")
        answer = ask("objections", prompts.OBJECTIONS, [*facts, proposal()], Objections)
        state.objections = answer.objections
        save(
            state,
            f"the critic {'agrees' if answer.agrees else 'disagrees'}: {len(answer.objections)} objections",
        )
        objected = Section("metrics", "objections_of_the_critic", answer.model_dump())
        if not answer.agrees:
            sections = [*facts, proposal(), objected]
            state.retrospective = ask("retrospective", prompts.RETROSPECTIVE, sections, Retrospective)
            save(state, f"the expert answers the critic: {verb()}")
        if state.retrospective.restart:
            state.focus = ask("focus", prompts.FOCUS, [facts[0], proposal(), objected], Focus)
    except LLMError as exc:
        if isinstance(exc, QuotaExhausted):
            state.retrospective.restart = False
        return Stage.REPORT, redact(f"the talk was cut short: {exc}", 500)
    if state.focus:
        return Stage.REPORT, f"the team starts again: {redact(state.focus.focus, 400)}"
    return Stage.REPORT, "the team decided not to start again"


def carry_on(
    state: InvestigationState, job_type: JobType | None, *, offline: bool
) -> tuple[ExperimentDesign | None, EarlierWork]:
    """The design and the memory of whoever continues this investigation, by hand or by itself."""
    design, earlier = continue_from(state, job_type, offline=offline)
    same = state.offline == offline
    found = state.exploration
    earlier = earlier.model_copy(
        update={
            "outcome": outcome(state),
            "brief": found.brief if same and found else None,
            "features": state.features.plan if same and state.features else None,
            "retrospective": state.retrospective if same else None,
            "objections": state.objections if same else [],
            "focus": state.focus if same else None,
            "failures": state.failures,
        }
    )
    design = design or state.manual_design
    if design and job_type and job_type.stricter and earlier.outcome == DID_NOT_HOLD:
        design = design.model_copy(update={"parameters": job_type.stricter(design.parameters)})
    return design, earlier


def next_cycle(state: InvestigationState, job_type: JobType, language: str = "es") -> RunItem:
    request, number = state.request, state.request.cycle + 1
    design, earlier = carry_on(state, job_type, offline=state.offline)
    title = re.sub(r" \((ciclo|cycle) \d+\)$", "", request.title)[:180]
    approved = request.approved_in or (state.approved_at and request.investigation_id)
    changes = {
        "investigation_id": uuid4(),
        "created_at": datetime.now(UTC),
        "title": f"{title} ({'ciclo' if language == 'es' else 'cycle'} {number})",
        "cycle": number,
        "follows": request.investigation_id,
        "approved_in": approved if request.autonomous else None,
        "papers": False,  # its findings are among the lessons
    }
    return RunItem(
        request=InvestigationRequest.model_validate(request.model_dump() | changes),
        manual=design,
        earlier=earlier,
        offline=state.offline,
    )
