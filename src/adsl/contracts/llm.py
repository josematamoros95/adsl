"""Schemas for everything a model may return. Models propose; they never supply measurements."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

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


Short = Annotated[str, Field(min_length=1, max_length=600)]
Notes = Annotated[list[Short], Field(max_length=8)]


class TableJoin(Strict):
    """One more table for every row of train and test, by columns with the same name."""

    table: Annotated[str, Field(min_length=1, max_length=200)]
    table_for_test: str | None = Field(
        default=None, max_length=200, description="when test rows have a table of their own; null: the same"
    )
    on: list[Annotated[str, Field(min_length=1, max_length=200)]] = Field(min_length=1, max_length=4)
    reason: str = Field(default="", max_length=400)


class JoinPlan(Strict):
    """How the tables of a competition become one. Joins run in order: one may use columns of the earlier."""

    joins: list[TableJoin] = Field(max_length=8)
    left_out: Notes = Field(default_factory=list, description="tables that are not joined, and why")


class DataQuestion(Strict):
    """A measurement that a researcher asks for, from a fixed list. Calendar parts count as columns:
    hour, weekday, weekend, month."""

    kind: Literal["target_by", "correlation", "interaction", "flat_runs", "missing"] = Field(
        description="target_by: mean target per level or range of column, within by if given; correlation: "
        "of column so many rows (lag) before with the target, per group of by; interaction: what column and "
        "by explain together; flat_runs: long runs of one target value per group of column; missing: gaps of "
        "column in time and per group of by"
    )
    column: str = Field(min_length=1, max_length=200)
    by: str | None = Field(default=None, max_length=200)
    lag: int = Field(default=0, ge=0, le=500)
    why: str = Field(default="", max_length=300)

    @model_validator(mode="after")
    def _complete(self):
        if self.kind == "interaction" and not self.by:
            raise ValueError("an interaction needs by")
        return self


class DataFinding(Strict):
    text: Short
    evidence: str = Field(min_length=1, max_length=400, description="the measurement that supports it")
    use: str = Field(
        max_length=400, description="what to do about it when cleaning, building features or modelling"
    )


class DataFindings(Strict):
    """What one researcher sees in the measurements of a table."""

    findings: list[DataFinding] = Field(min_length=1, max_length=6)
    questions: list[DataQuestion] = Field(default_factory=list, max_length=4)


class DataDoubts(Strict):
    doubts: Notes = Field(default_factory=list)


class DataBrief(Strict):
    """What the team agrees on before planning."""

    summary: str = Field(min_length=1, max_length=1500)
    cleaning: Notes = Field(description="what to drop or impute, with which option and why")
    relations: Notes = Field(description="the relations that matter, strongest first, with their measurement")
    features: Notes = Field(description="sets of features worth trying and the reason in the process")
    models: Notes = Field(description="which models suit this and which hyperparameters to search")
    risks: Notes = Field(default_factory=list, description="leakage, changes of period, doubts still open")


class Retrospective(Strict):
    """What the expert proposes when the criteria were not met."""

    restart: bool = Field(default=True, description="whether another cycle can really find something new")
    reason: str = Field(default="", max_length=600)
    learned: Notes = Field(default_factory=list, description="what the measurements support, with the number")
    refuted: Notes = Field(default_factory=list, description="ideas that failed: do not repeat them")
    open_questions: Notes = Field(default_factory=list, description="what to look at in the data next time")
    next_directions: Notes = Field(default_factory=list, description="what to try, most promising first")


class Objections(Strict):
    """The critic on starting again."""

    agrees: bool = Field(description="with the decision to start again or to stop")
    objections: Notes = Field(default_factory=list)


class Focus(Strict):
    """How triage frames the next cycle. The question, the data and the criteria stay as they are."""

    focus: Short
    look_first: Notes = Field(default_factory=list, description="what the researchers should measure first")
    leave_out: Notes = Field(default_factory=list, description="what is not worth another experiment")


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
Column = Annotated[str, Field(min_length=1, max_length=200)]


class FeatureStep(Strict):
    """One operation of a closed list. ADSL runs it inside each series, looking only at the past."""

    op: Literal["lag", "rolling_mean", "rolling_std", "diff", "ratio", "impute", "clip"] = Field(
        description="clip and impute change the columns, in that order; the others then add new ones. lag: "
        "the value so many rows before; rolling_*: over the last rows, the current one included; diff: "
        "minus the value so many rows before; ratio: each column divided by `by`"
    )
    columns: list[Column] = Field(min_length=1, max_length=20, description="columns of the table")
    rows: int | None = Field(default=None, ge=1, le=500, description="lag, rolling_* (from 2) and diff")
    by: Column | None = Field(default=None, description="ratio: the column that divides")
    how: Literal["median", "series_median", "forward_fill"] | None = Field(
        default=None, description="impute: medians come from training; forward_fill uses the past"
    )
    low: float | None = Field(default=None, ge=0, le=0.25, description="clip: quantile of training")
    high: float | None = Field(default=None, ge=0.75, le=1, description="clip: quantile of training")

    @model_validator(mode="after")
    def _complete(self):
        timed = self.op in ("lag", "rolling_mean", "rolling_std", "diff")
        if timed and self.rows is None:
            raise ValueError(f"{self.op} needs rows")
        if self.op.startswith("rolling") and self.rows < 2:
            raise ValueError(f"{self.op} needs at least 2 rows")
        if self.op == "ratio" and not self.by:
            raise ValueError("ratio needs by")
        # Fields of another operation say nothing: without them, equal steps compare as equal.
        self.rows = self.rows if timed else None
        self.by = self.by if self.op == "ratio" else None
        self.how = (self.how or "median") if self.op == "impute" else None
        clip = self.op == "clip"
        self.low = (0.01 if self.low is None else self.low) if clip else None
        self.high = (0.99 if self.high is None else self.high) if clip else None
        return self

    def inputs(self) -> list[str]:
        return [*self.columns, *([self.by] if self.by else [])]

    @property
    def label(self) -> str:
        detail = {"ratio": f" by {self.by}", "impute": f" with {self.how}"}.get(self.op, "")
        if self.rows:
            detail = f" {self.rows}"
        elif self.op == "clip":
            detail = f" to quantiles {self.low:g}-{self.high:g}"
        return f"{self.op}{detail}: {', '.join(self.columns)}"


Finding = Literal[
    "missing",
    "frozen",
    "outliers",
    "ahead",
    "leakage",
    "moved",
    "nearly_identical",
    "relations",
    "team_answer",
]


class PlannedStep(FeatureStep):
    """A step and the finding of the exploratory analysis behind it."""

    finding: Finding = Field(description="it must be about every one of the columns of the step")
    reason: str = Field(min_length=1, max_length=400, description="what was measured and why this helps")

    def step(self) -> dict[str, Any]:
        return self.model_dump(exclude={"finding", "reason"}, exclude_none=True)


class PlannedExclusion(Strict):
    column: Column
    finding: Finding
    reason: str = Field(min_length=1, max_length=400)


class FeatureVariation(Strict):
    """What one track changes of the common base."""

    name: TrackName
    hypothesis: Short
    without: list[int] = Field(
        default_factory=list, max_length=12, description="numbers of the base steps to leave out, from 1"
    )
    add: list[PlannedStep] = Field(default_factory=list, max_length=8)


class FeaturePlan(Strict):
    """Features and preprocessing as data: a model never brings code."""

    summary: str = Field(min_length=1, max_length=1500)
    exclude: list[PlannedExclusion] = Field(
        default_factory=list, max_length=40, description="columns no experiment may use; frozen from then on"
    )
    base: list[PlannedStep] = Field(max_length=12, description="common to every track")
    variations: list[FeatureVariation] = Field(default_factory=list, max_length=6)
    risks: Notes = Field(default_factory=list)

    def sets(self) -> dict[str, list[dict[str, Any]]]:
        """The steps behind each name that a proposal may give."""
        found = {"base": [s.step() for s in self.base]}
        for one in self.variations:
            kept = [s for n, s in enumerate(self.base, 1) if n not in one.without]
            found[one.name] = [s.step() for s in (*kept, *one.add)]
        return found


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


class ResearcherNote(Strict):
    """What the researcher of a track tells the others after a round. Guidance, never evidence."""

    finding: str = Field(min_length=1, max_length=700, description="what your result says about the data")
    lesson: str = Field(min_length=1, max_length=500, description="reusable, with the number behind it")
    to: str | None = Field(default=None, max_length=100, description="the track of the colleague you answer")
    reply: str = Field(default="", max_length=600, description="what you take from it, doubt or ask")
    proposal: str = Field(min_length=1, max_length=700, description="the next experiment you would run")
    papers: PaperIds = Field(default_factory=list, description="ids of the papers behind it, if any")
    search: str | None = Field(
        default=None, max_length=100, description="a search of papers you need, in general words, or null"
    )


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
