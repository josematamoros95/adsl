"""Regression on time-stamped parquet tables, split in time order: train, then validation, then holdout.

A table is given as one or more parquet part files. Every numeric column other than the target is a
feature unless it matches an `exclude` pattern, so columns derived from the target must be listed there.
Lagged and rolling features only look back in time, and never at the target itself.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from adsl.contracts.base import Strict
from adsl.execution.job_types import JobContext, JobOutput, JobType, MetricSpec

Rows = Annotated[int, Field(ge=1, le=500)]


class Params(Strict):
    target: str = Field(min_length=1, max_length=200)
    time_column: str = Field(min_length=1, max_length=200)
    exclude: list[str] = Field(default_factory=list, max_length=100, description="column name patterns")
    validation_fraction: float = Field(default=0.2, ge=0.05, le=0.4)
    holdout_fraction: float = Field(default=0.2, ge=0.05, le=0.4)
    previous_value_known: bool = Field(
        default=True,
        description="false: the target is not measured in operation, so its last value is no baseline",
    )
    model: Literal["hist_gradient_boosting", "random_forest", "ridge"] = "hist_gradient_boosting"
    n_estimators: int = Field(default=100, ge=5, le=500)
    max_depth: int | None = Field(default=None, ge=1, le=30)
    learning_rate: float = Field(default=0.1, gt=0, le=1, description="gradient boosting only")
    ridge_alpha: float = Field(default=1.0, gt=0, le=1e6, description="ridge only: regularization strength")
    lags: list[Rows] = Field(
        default_factory=list,
        max_length=8,
        description="adds the value of the top features so many rows before",
    )
    rolling_windows: list[Rows] = Field(
        default_factory=list,
        max_length=4,
        description="adds trailing means of the top features over these rows",
    )
    top_features: int = Field(
        default=20, ge=1, le=60, description="features most correlated with the target in training, for lags"
    )
    max_missing: float = Field(
        default=1.0, gt=0, le=1, description="drops features with a larger missing share in training"
    )
    recent_fraction: float = Field(
        default=1.0, ge=0.1, le=1, description="trains only on this latest share of the training period"
    )


def run(ctx: JobContext) -> JobOutput:
    from adsl.jobs._tabular_fit import fit  # pandas and scikit-learn load only in the job's own process

    return fit(ctx)


def _specs() -> dict[str, MetricSpec]:
    specs = {}
    for name, direction in (("rmse", "minimize"), ("mae", "minimize"), ("r2", "maximize")):
        specs[name] = MetricSpec(
            direction, baseline=f"baseline_{name}", holdout=f"holdout_{name}", train=f"train_{name}"
        )
        specs[f"baseline_{name}"] = MetricSpec(direction)
        specs[f"train_{name}"] = MetricSpec(direction)
        specs[f"holdout_{name}"] = MetricSpec(direction)
    return specs


JOB = JobType(
    name="tabular_regression",
    description="Predict one numeric column of a time-stamped table from its other numeric columns.",
    params_model=Params,
    metrics=_specs(),
    run=run,
    requires_data=True,
    frozen_params=("target", "time_column", "exclude", "validation_fraction", "holdout_fraction"),
    question_params=(
        "target",
        "time_column",
        "validation_fraction",
        "holdout_fraction",
        "previous_value_known",
    ),
    user_params=("previous_value_known",),
)
JOB_TYPES = [JOB]
