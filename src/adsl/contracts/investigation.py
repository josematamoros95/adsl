from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import Field, field_validator

from adsl.contracts.base import Strict
from adsl.contracts.llm import Critique, ExperimentDesign, ExpertReview, PaperReview, Triage
from adsl.contracts.result import Evaluation, ExperimentResult
from adsl.redaction import contains_secret

Mode = Literal["exploration", "optimization", "debugging"]


class InvestigationRequest(Strict):
    investigation_id: UUID = Field(default_factory=uuid4)
    title: str = Field(min_length=1, max_length=200)
    objective: str = Field(min_length=1, max_length=4000)
    mode: Mode = "exploration"
    profile: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    datasets: list[str] = Field(default_factory=list, max_length=20)
    max_iterations: int = Field(default=3, ge=1, le=100)
    max_llm_calls: int = Field(default=12, ge=0, le=200)
    max_runtime_minutes: float = Field(default=60, gt=0, le=720)
    approval_required: bool = False
    tracks: int = Field(default=0, ge=0, le=6)  # parallel lines of work; 0: one experiment at a time
    max_rounds: int = Field(default=3, ge=1, le=8)  # with tracks: joint expert reviews at most
    pause_after_review: bool = False  # with tracks: a person confirms every expert decision
    papers: bool = False  # search published papers first, with queries that a person approves
    # Investigations of one project learn from each other; without it, a request stands alone.
    project: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9_-]{0,59}$")
    consult: bool = True  # with tracks: one that fails or falls behind may ask the best one, once a round
    follows: UUID | None = None  # the earlier investigation this one continues
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("title", "objective")
    @classmethod
    def no_secrets(cls, value: str) -> str:
        if contains_secret(value):
            raise ValueError("text looks like it contains a credential")
        return value


class Status(StrEnum):
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    INCONCLUSIVE = "inconclusive"
    NEEDS_REVIEW = "needs_review"
    FAILED = "failed"


class Stage(StrEnum):
    VALIDATE = "validate_request"
    TRIAGE = "triage"
    LIBRARY = "library"  # only when the request asks for papers
    DESIGN = "design"
    APPROVAL = "approval_gate"
    EXECUTE = "execute_job"
    EVALUATE = "evaluate_result"
    EXPERT = "expert_review"  # only with parallel tracks
    CRITIC = "critic_review"
    REPORT = "report"
    DONE = "done"


class Variant(Strict):
    """One user-defined configuration of a sweep."""

    name: str = Field(min_length=1, max_length=300)
    parameters: dict[str, Any]


class Iteration(Strict):
    number: int
    design: ExperimentDesign
    variant: str | None = None
    track: str | None = None
    round: int | None = None
    final: bool = False  # the winning variant or track, measured again with the holdout
    started_at: datetime | None = None
    result: ExperimentResult | None = None
    evaluation: Evaluation | None = None

    @property
    def label(self) -> str | None:
        return self.variant or self.track


class ExpertRecord(Strict):
    round: int
    review: ExpertReview
    note: str | None = None  # what the person asked for before this review


class Consultation(Strict):
    """Saved before the model is asked, so that a round never has a second one."""

    round: int
    track: str
    helper: str
    reason: str
    question: str | None = None  # None: there was no usable answer
    answer: str | None = None


class EarlierWork(Strict):
    """What a follow-up inherits. Nothing here comes from the holdout or from anyone who saw it."""

    objective: str
    lessons: list[str] = Field(default_factory=list)
    experiments: list[dict[str, Any]] = Field(default_factory=list)
    investigations: list[str] = Field(default_factory=list)  # of the same project


class Paper(Strict):
    """A record that ADSL brought from an open catalogue. A model cannot create one."""

    id: str
    title: str
    authors: str = ""
    year: int | None = None
    abstract: str = ""
    url: str
    arxiv_id: str | None = None
    excerpt: str = ""  # passages of the PDF, only until they are summarized
    full_text: bool = False  # the PDF was read, not just the abstract

    @property
    def reference(self) -> str:
        """The address as plain text: reports have no links."""
        address = self.url.removeprefix("https://")
        return address.replace("doi.org/", "doi:", 1) if address.startswith("doi.org/") else address


class Library(Strict):
    queries: list[str] = Field(default_factory=list)
    approved_at: datetime | None = None  # nothing is searched before
    searched_at: datetime | None = None
    papers: list[Paper] = Field(default_factory=list)
    review: PaperReview | None = None
    problems: list[str] = Field(default_factory=list)


class InvestigationState(Strict):
    """Everything persisted between stages. Never holds datasets, clients or secrets."""

    request: InvestigationRequest
    stage: Stage = Stage.VALIDATE
    status: Status = Status.RUNNING
    verdict: Status | None = None  # decided before the report, published as status at the end
    reason: str | None = None
    offline: bool = False
    active_seconds: float = 0  # run time in earlier sessions, excluding time awaiting approval
    manual_design: ExperimentDesign | None = None
    variants: list[Variant] = Field(default_factory=list, max_length=100)  # empty: no sweep
    approved_at: datetime | None = None
    triage: Triage | None = None
    iterations: list[Iteration] = Field(default_factory=list)
    reviews: list[ExpertRecord] = Field(default_factory=list)
    consultations: list[Consultation] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)  # guidance written by the person
    earlier: EarlierWork | None = None
    library: Library | None = None
    critique: Critique | None = None
    critic_note: str | None = None
    mlflow_run_id: str | None = None
    report_path: str | None = None
    errors: list[str] = Field(default_factory=list)
