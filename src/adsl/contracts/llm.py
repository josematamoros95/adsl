"""Schemas for everything a model may return. Models propose; they never supply measurements."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field

from adsl.contracts.base import Strict

PaperIds = Annotated[list[Annotated[str, Field(max_length=20)]], Field(max_length=5)]


class Searches(Strict):
    queries: list[Annotated[str, Field(max_length=100)]] = Field(min_length=1, max_length=3)


class PaperFinding(Strict):
    text: str = Field(min_length=1, max_length=600)
    papers: PaperIds = Field(min_length=1)


class PaperReview(Strict):
    """What the papers that ADSL found say about the question. It never supplies a measurement of ours."""

    summary: str = Field(max_length=1500)
    findings: list[PaperFinding] = Field(default_factory=list, max_length=6)
    pitfalls: list[PaperFinding] = Field(default_factory=list, max_length=4)


class Triage(Strict):
    category: Literal["exploration", "optimization", "debugging"]
    analysis_type: str = Field(max_length=500)
    missing_information: list[str] = Field(default_factory=list, max_length=20)
    risks: list[str] = Field(default_factory=list, max_length=20)
    confidence: float = Field(ge=0, le=1)


class Criterion(Strict):
    metric: str = Field(max_length=100)
    op: Literal["<=", ">="]
    threshold: float


class ExperimentDesign(Strict):
    hypothesis: str = Field(min_length=1, max_length=2000)
    rationale: str = Field(max_length=4000)
    job_type: str = Field(max_length=100)
    parameters: dict[str, Any] = Field(default_factory=dict)
    objective_metric: str = Field(max_length=100)
    acceptance_criteria: list[Criterion] = Field(min_length=1, max_length=10)
    papers: PaperIds = Field(default_factory=list, description="ids of the papers this relies on, if any")


class Redesign(Strict):
    """A follow-up proposal. It cannot carry acceptance criteria: those are frozen."""

    hypothesis: str = Field(min_length=1, max_length=2000)
    rationale: str = Field(max_length=4000)
    parameters: dict[str, Any]
    papers: PaperIds = Field(default_factory=list, description="ids of the papers this relies on, if any")


TrackName = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9 _-]{0,39}$")]


class TrackStep(Strict):
    """One experiment of a parallel track."""

    track: TrackName
    hypothesis: str = Field(min_length=1, max_length=2000)
    rationale: str = Field(max_length=4000)
    parameters: dict[str, Any]
    papers: PaperIds = Field(default_factory=list, description="ids of the papers this relies on, if any")


class TrackPlan(Strict):
    """The parallel lines of work for a question whose criteria are already fixed."""

    rationale: str = Field(max_length=4000)
    tracks: list[TrackStep] = Field(min_length=1, max_length=6)


class Plan(TrackPlan):
    """The same, when there is no design file: it also fixes the question and the criteria."""

    job_type: str = Field(max_length=100)
    objective_metric: str = Field(max_length=100)
    acceptance_criteria: list[Criterion] = Field(min_length=1, max_length=10)


class Help(Strict):
    """One question from a track in trouble to the one that does best, and what the first tries next."""

    question: str = Field(min_length=1, max_length=600)
    answer: str = Field(min_length=1, max_length=1000)
    hypothesis: str = Field(min_length=1, max_length=2000)
    parameters: dict[str, Any]


class StoppedTrack(Strict):
    track: TrackName
    reason: str = Field(max_length=1000)


class ExpertReview(Strict):
    """Joint review of every track. It directs the work; it never supplies a measurement."""

    summary: str = Field(max_length=4000)
    lessons: list[str] = Field(default_factory=list, max_length=10)
    decision: Literal["continue", "finish"]
    chosen_iteration: int | None = Field(
        default=None, description="finish only: the iteration to confirm on the holdout, or null for none"
    )
    stopped: list[StoppedTrack] = Field(default_factory=list, max_length=6)
    next_steps: list[TrackStep] = Field(
        default_factory=list, max_length=6, description="continue only: at most one experiment per track"
    )


class Concern(Strict):
    kind: Literal["leakage", "overfitting", "validation", "interpretation", "unsupported_claim", "other"]
    severity: Literal["minor", "blocking"]
    detail: str = Field(max_length=2000)


class Critique(Strict):
    summary: str = Field(max_length=4000)
    concerns: list[Concern] = Field(default_factory=list, max_length=20)
    next_steps: list[str] = Field(default_factory=list, max_length=20)
