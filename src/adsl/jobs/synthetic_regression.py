"""Reproducible synthetic regression: train / validation / holdout with a mean baseline."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from adsl.contracts.base import Strict
from adsl.execution.job_types import JobContext, JobOutput, JobType, MetricSpec


class Params(Strict):
    """Bounds keep every accepted configuration small enough for a workstation."""

    n_samples: int = Field(default=1000, ge=100, le=50_000)
    n_features: int = Field(default=10, ge=2, le=100)
    n_informative: int = Field(default=5, ge=1, le=100)
    noise: float = Field(default=10.0, ge=0, le=1000)
    model: Literal["hist_gradient_boosting", "random_forest"] = "hist_gradient_boosting"
    n_estimators: int = Field(default=100, ge=5, le=500)
    max_depth: int | None = Field(default=None, ge=1, le=30)
    learning_rate: float = Field(default=0.1, gt=0, le=1, description="gradient boosting only")


def run(ctx: JobContext) -> JobOutput:
    from adsl.jobs._synthetic_fit import fit  # scikit-learn loads only in the job's own process

    return fit(ctx)


def _specs() -> dict[str, MetricSpec]:
    specs = {}
    for name, direction in (("rmse", "minimize"), ("mae", "minimize"), ("r2", "maximize")):
        specs[name] = MetricSpec(
            direction, baseline=f"baseline_{name}", holdout=f"holdout_{name}", train=f"train_{name}"
        )
        specs[f"train_{name}"] = MetricSpec(direction)
        specs[f"baseline_{name}"] = MetricSpec(direction)
        specs[f"holdout_{name}"] = MetricSpec(direction)
    return specs


JOB = JobType(
    name="synthetic_regression",
    description="Train a tree ensemble on data from sklearn.make_regression and score it.",
    params_model=Params,
    metrics=_specs(),
    run=run,
    question_params=("n_samples", "n_features", "n_informative", "noise"),
)
