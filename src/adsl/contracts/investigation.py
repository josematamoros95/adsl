from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import Field, field_validator

from adsl.contracts.base import Strict
from adsl.contracts.llm import (
    Critique,
    DataBrief,
    DataFindings,
    ExperimentDesign,
    ExpertReview,
    FeaturePlan,
    Focus,
    JoinPlan,
    PaperReview,
    ResearcherNote,
    Retrospective,
    Triage,
)
from adsl.contracts.result import Evaluation, ExperimentResult
from adsl.redaction import contains_secret

Mode = Literal["exploration", "optimization", "debugging"]


class Competition(Strict):
    """A folder with train, test and a sample submission, to end in a file of predictions."""

    metric: Literal["rmsle", "rmse", "mae"]
    goal: float | None = Field(default=None, gt=0)  # None: better than always predicting the mean
    rows_per_part: int | None = Field(default=None, ge=100)  # None: the default of the job


class InvestigationRequest(Strict):
    investigation_id: UUID = Field(default_factory=uuid4)
    title: str = Field(min_length=1, max_length=200)
    objective: str = Field(min_length=1, max_length=4000)
    mode: Mode = "exploration"
    profile: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    datasets: list[str] = Field(default_factory=list, max_length=20)
    # What to predict, when no design file says it. The split is then the default one of the job.
    target: str | None = Field(default=None, min_length=1, max_length=200)
    time_column: str | None = Field(default=None, min_length=1, max_length=200)
    competition: Competition | None = None  # datasets are then its CSV files
    max_iterations: int = Field(default=3, ge=1, le=100)
    max_llm_calls: int = Field(default=12, ge=0, le=200)
    max_runtime_minutes: float = Field(default=60, gt=0, le=720)
    approval_required: bool = False
    tracks: int = Field(default=0, ge=0, le=6)  # parallel lines of work; 0: one experiment at a time
    max_rounds: int = Field(default=3, ge=1, le=8)  # with tracks: joint expert reviews at most
    pause_after_review: bool = False  # with tracks: a person confirms every expert decision
    papers: bool = False  # search published papers first, with queries that a person approves
    explore: bool = True  # the team studies the table before planning
    features: bool = True  # with a table: a plan of features, approved with the design
    cycle: int = Field(default=1, ge=1, le=6)
    cycles: int = Field(default=1, ge=1, le=6)  # start again with what was learned, this many at most
    autonomous: bool = False  # the approval of one cycle covers the plans of the next ones
    approved_in: UUID | None = None  # that cycle; only the engine sets it, never a request of a person
    # Investigations of one project learn from each other; without it, a request stands alone.
    project: str | None = Field(default=None, pattern=r"^[a-z0-9][a-z0-9_-]{0,59}$")
    talk: bool = False  # with tracks: a researcher per track reads each round and talks to the others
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
    PREPARE = "prepare_tables"  # only in a competition: its files become one table
    LIBRARY = "library"  # only when the request asks for papers
    EDA = "eda"  # only for tables: the engine measures the training rows, without a model
    EXPLORE = "explore_data"  # the team studies what was measured
    FEATURES = "features"  # only for tables: a declarative plan from the findings of the EDA
    DESIGN = "design"
    APPROVAL = "approval_gate"
    EXECUTE = "execute_job"
    EVALUATE = "evaluate_result"
    EXPERT = "expert_review"  # only with parallel tracks
    CRITIC = "critic_review"
    SUBMISSION = "submission"  # only in a competition: the winner, trained again, predicts the test rows
    RETROSPECTIVE = "retrospective"  # only before another cycle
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


class TalkNote(ResearcherNote):
    round: int
    track: str


class EarlierWork(Strict):
    """What a follow-up inherits. Nothing here comes from the holdout or from anyone who saw it."""

    objective: str
    lessons: list[str] = Field(default_factory=list)
    experiments: list[dict[str, Any]] = Field(default_factory=list)
    investigations: list[str] = Field(default_factory=list)  # of the same project
    # From the cycle before, when this one continues it.
    outcome: str | None = None  # whether a result held on the holdout, never its value
    brief: DataBrief | None = None
    features: FeaturePlan | None = None
    failures: dict[str, Any] | None = None
    retrospective: Retrospective | None = None
    objections: list[str] = Field(default_factory=list)
    focus: Focus | None = None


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
    summarized: int = 0  # how many of the papers the review already covers
    asked_in: int | None = None  # the round in which the researchers asked for more, once at most
    problems: list[str] = Field(default_factory=list)


class Analyst(DataFindings):
    name: str


class Exploration(Strict):
    """What was measured in the data before planning, and what the team made of it. Never the holdout."""

    facts: dict[str, Any] | None = None
    analysts: list[Analyst] = Field(default_factory=list)
    answers: list[dict[str, Any]] = Field(default_factory=list)  # to the researchers' questions
    doubts: list[str] = Field(default_factory=list)
    brief: DataBrief | None = None
    problems: list[str] = Field(default_factory=list)


class FeatureWork(Strict):
    plan: FeaturePlan | None = None
    problems: list[str] = Field(default_factory=list)


class CompetitionWork(Strict):
    tables: list[dict[str, Any]] = Field(default_factory=list)  # names, kinds and counts
    plan: JoinPlan | None = None
    prepared: dict[str, Any] | None = None  # what the join did
    attempted: bool = False
    iteration: int | None = None  # the experiment behind the submission
    parts_done: int = 0
    submission: str | None = None  # the file, for the person to upload
    notes: list[str] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list)


class InvestigationState(Strict):
    """Everything persisted between stages. Never holds datasets, clients or secrets."""

    request: InvestigationRequest
    stage: Stage = Stage.VALIDATE
    status: Status = Status.RUNNING
    verdict: Status | None = None  # decided before the report, published as status at the end
    reason: str | None = None
    offline: bool = False
    waiting: str | None = None  # for the quota, and until when
    resumed: int = 0  # times that its process died and another one went on with it
    active_seconds: float = 0  # run time in earlier sessions, excluding time awaiting approval
    manual_design: ExperimentDesign | None = None
    variants: list[Variant] = Field(default_factory=list, max_length=100)  # empty: no sweep
    approved_at: datetime | None = None
    triage: Triage | None = None
    iterations: list[Iteration] = Field(default_factory=list)
    reviews: list[ExpertRecord] = Field(default_factory=list)
    consultations: list[Consultation] = Field(default_factory=list)
    talk: list[TalkNote] = Field(default_factory=list)  # of the researchers, after each round
    notes: list[str] = Field(default_factory=list)  # guidance written by the person
    earlier: EarlierWork | None = None
    library: Library | None = None
    exploration: Exploration | None = None
    features: FeatureWork | None = None
    competition: CompetitionWork | None = None
    failures: dict[str, Any] | None = None  # where the best experiment fails on validation data
    retrospective: Retrospective | None = None
    objections: list[str] = Field(default_factory=list)  # of the critic to starting again
    focus: Focus | None = None  # of the next cycle, by triage
    critique: Critique | None = None
    critic_note: str | None = None
    mlflow_run_id: str | None = None
    report_path: str | None = None
    errors: list[str] = Field(default_factory=list)
