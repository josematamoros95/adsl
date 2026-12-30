from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import Field

from adsl.contracts.base import Strict


class ExperimentResult(Strict):
    experiment_id: UUID
    status: Literal["succeeded", "failed", "rejected"]
    started_at: datetime
    finished_at: datetime
    parameters: dict = Field(default_factory=dict)
    random_seed: int
    metrics: dict[str, float] = Field(default_factory=dict)
    artifacts: dict[str, str] = Field(default_factory=dict)  # path relative to work_dir -> sha256
    work_dir: str
    dataset_hash: str | None = None
    code_revision: str
    environment_info: dict[str, str] = Field(default_factory=dict)
    peak_memory_mb: float = 0
    error_kind: Literal["timeout", "memory", "resources", "policy", "crash", "invalid_output"] | None = None
    error: str | None = None
    summary: str = ""
    holdout_measured: bool = True

    @property
    def duration_seconds(self) -> float:
        return (self.finished_at - self.started_at).total_seconds()


class FeatureImportance(Strict):
    feature: str
    importance: float  # fall in validation r2 when the column is shuffled


class Diagnostics(Strict):
    """Optional diagnostics.json of a job: shown to people, never used for the verdict."""

    importance: list[FeatureImportance] = Field(default_factory=list, max_length=30)
    warnings: list[str] = Field(default_factory=list, max_length=30)


class Evaluation(Strict):
    decision: Literal["accepted", "rejected", "inconclusive", "needs_review", "passed_validation"]
    rationale: str
    checks: dict[str, bool] = Field(default_factory=dict)
    evidence_refs: list[str] = Field(default_factory=list)
