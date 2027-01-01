"""What the team is told about a table before it plans: measurements, never rows.

Only training rows are measured: validation and the holdout are cut off first, exactly where the job cuts
them. The second time it runs, it answers the questions that the researchers asked, each from a fixed list of
measurements. The engine starts it; no model can propose it.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from adsl.contracts.base import Strict
from adsl.contracts.llm import DataQuestion
from adsl.execution.job_types import JobContext, JobOutput, JobType, MetricSpec

FACTS = "facts.json"


class Params(Strict):
    target: str
    time_column: str | None = None
    group_column: str | None = None
    exclude: list[str] = Field(default_factory=list)
    validation_fraction: float = Field(default=0.2, ge=0.05, le=0.4)
    holdout_fraction: float = Field(default=0.2, ge=0.05, le=0.4)
    split: Literal["time", "weeks"] = "time"
    validation_periods: int = Field(default=1, ge=1, le=5)
    target_transform: Literal["none", "log1p"] = "none"
    series: list[str] = Field(default_factory=list)
    # any: by the target, a number or a class
    task: Literal["any", "regression", "classification"] = "regression"
    questions: list[DataQuestion] = Field(default_factory=list, max_length=20)


def run(ctx: JobContext) -> JobOutput:
    from adsl.jobs._table_profile import measure  # pandas loads only in the job's own process

    return measure(ctx)


JOB = JobType(
    name="table_profile",
    description="Measures a table for the team that explores it.",
    params_model=Params,
    metrics={"rows": MetricSpec("maximize")},
    run=run,
    requires_data=True,
)
