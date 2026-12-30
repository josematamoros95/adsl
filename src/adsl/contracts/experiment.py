from __future__ import annotations

from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import Field

from adsl.contracts.base import Strict


class ExperimentJob(Strict):
    """A unit of work for the executor. There is deliberately no command or code field."""

    experiment_id: UUID = Field(default_factory=uuid4)
    investigation_id: UUID
    job_type: str
    hypothesis: str
    objective_metric: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    datasets: list[str] = Field(default_factory=list)
    timeout_seconds: float = Field(gt=0)
    memory_limit_mb: int = Field(gt=0)
    random_seed: int = Field(ge=0, lt=2**32)
    read_only_inputs: Literal[True] = True
    score_holdout: bool = True
