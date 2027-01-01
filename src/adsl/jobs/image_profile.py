"""What the team is told about labelled images before it plans: measurements, never pixels or file names.

Each image is described by a few numbers (brightness, slant, symmetry...) and those are studied like the
columns of a table. The holdout is set apart before anything is measured.
"""

from __future__ import annotations

from pydantic import Field

from adsl.contracts.base import Strict
from adsl.contracts.llm import DataQuestion
from adsl.execution.job_types import JobContext, JobOutput, JobType, MetricSpec


class Params(Strict):
    image_size: int | None = None
    validation_fraction: float = Field(default=0.15, ge=0.05, le=0.4)
    holdout_fraction: float = Field(default=0.15, ge=0.05, le=0.4)
    validation_periods: int = 1
    questions: list[DataQuestion] = Field(default_factory=list, max_length=20)


def run(ctx: JobContext) -> JobOutput:
    from adsl.jobs._image_profile import measure

    return measure(ctx)


JOB = JobType(
    name="image_profile",
    description="Measures labelled images for the team that explores them.",
    params_model=Params,
    metrics={"rows": MetricSpec("maximize")},
    run=run,
    requires_data=True,
)
