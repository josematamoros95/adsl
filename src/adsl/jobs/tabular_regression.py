"""Regression on parquet tables, split in time order: train, then validation, then holdout.

Without a time column the rows get a random order that is the same for every experiment.

A table is given as one or more parquet part files. Every numeric column other than the target is a
feature unless it matches an `exclude` pattern, so columns derived from the target must be listed there.
Lagged and rolling features only look back in time, and never at the target itself. Cleaning, imputing, the
other features and the grid search are described in _tabular_features.py and _tabular_fit.py.
"""

from __future__ import annotations

from itertools import product
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from adsl.contracts.base import Strict
from adsl.contracts.llm import FeatureStep
from adsl.execution.job_types import JobContext, JobOutput, JobType, MetricSpec
from adsl.jobs._steps import coherent, step_problems
from adsl.jobs.table_profile import JOB as TABLE_PROFILE

Rows = Annotated[int, Field(ge=1, le=500)]
Name = Annotated[str, Field(min_length=1, max_length=200)]
MAX_GRID = 12
# What a grid search may tune in each model.
TUNABLE = {
    "hist_gradient_boosting": ("learning_rate", "n_estimators", "max_depth", "min_samples_leaf", "l2"),
    "random_forest": ("n_estimators", "max_depth", "min_samples_leaf", "max_features"),
    "extra_trees": ("n_estimators", "max_depth", "min_samples_leaf", "max_features"),
    "ridge": ("ridge_alpha",),
}


class History(Strict):
    """A statistic of the target in the groups of a row, learned from training."""

    by: list[Name] = Field(
        default_factory=list,
        max_length=3,
        description="columns or calendar parts (hour, weekday, weekend, month); numbers are cut in deciles",
    )
    per_series: bool = Field(default=True, description="separately for each series")
    stat: Literal["mean", "median", "std", "zero_share"] = "mean"

    @model_validator(mode="after")
    def _something_to_group_by(self):
        if not self.by and not self.per_series:
            raise ValueError("a history needs columns in by, per_series or both")
        return self


class Params(Strict):
    target: str = Field(min_length=1, max_length=200)
    time_column: str | None = Field(
        default=None, max_length=200, description="null: rows without an order, split at random"
    )
    exclude: list[str] = Field(default_factory=list, max_length=100, description="column name patterns")
    validation_fraction: float = Field(default=0.2, ge=0.05, le=0.4)
    holdout_fraction: float = Field(default=0.2, ge=0.05, le=0.4)
    split: Literal["time", "weeks"] = Field(
        default="time",
        description="time: validation and holdout are the last rows; weeks: whole weeks of every season",
    )
    validation_periods: int = Field(
        default=1,
        ge=1,
        le=5,
        description="validates also on earlier periods of the same length, each one trained only on what "
        "came before it, while there is enough; the metrics are the mean of the periods",
    )
    previous_value_known: bool = Field(
        default=True,
        description="false: the target is not measured in operation, so its last value is no baseline",
    )
    target_transform: Literal["none", "log1p"] = Field(
        default="none", description="log1p: models and metrics use log(1 + target), so rmse is the RMSLE"
    )
    series: list[Name] = Field(
        default_factory=list,
        max_length=4,
        description="columns that tell apart the series of a table with several (machine, building, shop); "
        "cleaning, imputing, history, lags and windows then work inside each one",
    )
    drop_zero_runs: int | None = Field(
        default=None, ge=2, le=100000, description="cleaning: drops training rows in runs of this many zeros"
    )
    drop_flat_runs: int | None = Field(
        default=None, ge=2, le=100000, description="cleaning: the same for runs of any repeated target value"
    )
    drop_outliers: float | None = Field(
        default=None,
        ge=3,
        le=100,
        description="cleaning: drops training rows further from the series median, in robust deviations",
    )
    impute: Literal["none", "median", "series_median", "forward_fill"] = Field(
        default="none", description="gaps in the inputs; forward_fill uses the past only"
    )
    calendar: list[Literal["hour", "weekday", "weekend", "month", "day_of_year"]] = Field(
        default_factory=list, max_length=5, description="parts of the time column to add as features"
    )
    categorical: list[Name] = Field(
        default_factory=list,
        max_length=10,
        description="text or code columns to use as categories; other text columns are ignored",
    )
    history: list[History] = Field(
        default_factory=list,
        max_length=8,
        description="usual level of the target in a group, from training and without the row's own period",
    )
    log_features: list[Name] = Field(default_factory=list, max_length=10, description="adds log(1 + column)")
    interactions: list[Annotated[list[Name], Field(min_length=2, max_length=2)]] = Field(
        default_factory=list, max_length=10, description="adds the product of two columns"
    )
    separate_by: Name | None = Field(
        default=None,
        description="trains one model per level of this column (up to 12), for groups that differ",
    )
    steps: list[FeatureStep] = Field(
        default_factory=list,
        max_length=20,
        description="features and preprocessing from a closed list: causal, and learned from training only",
    )
    features: list[Name] = Field(
        default_factory=list,
        max_length=60,
        description="patterns of features to keep, also created ones ('history *', 'calendar *'); empty: all",
    )
    model: Literal["hist_gradient_boosting", "random_forest", "extra_trees", "ridge"] = (
        "hist_gradient_boosting"
    )
    n_estimators: int = Field(default=100, ge=5, le=500)
    max_depth: int | None = Field(default=None, ge=1, le=30)
    learning_rate: float = Field(default=0.1, gt=0, le=1, description="gradient boosting only")
    min_samples_leaf: int | None = Field(
        default=None, ge=1, le=5000, description="not for ridge; null: 20 in boosting, 1 in forests"
    )
    l2: float = Field(default=0.0, ge=0, le=1000, description="gradient boosting only")
    max_features: float = Field(default=1.0, gt=0, le=1, description="random_forest and extra_trees only")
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
    past_of: list[Name] = Field(
        default_factory=list, max_length=20, description="columns for lags and windows; empty: top_features"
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
    grid: dict[str, Annotated[list[Any], Field(min_length=1, max_length=6)]] = Field(
        default_factory=dict,
        description=f"grid search: lists of values, at most {MAX_GRID} combinations, chosen on the end of "
        f"the training period, never on validation. By model: {TUNABLE}",
    )

    @model_validator(mode="after")
    def _grid_is_possible(self):
        ordered = (self.calendar, self.lags, self.rolling_windows, self.drop_zero_runs, self.drop_flat_runs)
        if self.time_column is None and (any(ordered) or self.impute == "forward_fill"):
            raise ValueError("calendar, lags, windows, runs and forward_fill need a time_column")
        coherent(self)
        if self.split == "weeks" and (self.time_column is None or self.validation_periods > 1):
            raise ValueError("split=weeks needs a time_column and a single validation period")
        if wrong := sorted(set(self.grid) - set(TUNABLE[self.model])):
            raise ValueError(
                f"grid: {self.model} cannot tune {wrong}; it can tune {list(TUNABLE[self.model])}"
            )
        found = self.combinations()
        if len(found) > MAX_GRID:
            raise ValueError(f"grid: {len(found)} combinations, at most {MAX_GRID}")
        for values in found:  # each one must be valid by itself
            type(self).model_validate(self.model_dump(exclude={"grid"}) | values)
        return self

    def combinations(self) -> list[dict[str, Any]]:
        if not self.grid:
            return []
        return [dict(zip(self.grid, values, strict=True)) for values in product(*self.grid.values())]


def check(params: Params, columns: list[str], facts: dict | None = None) -> list[str]:
    """What an explored table lets us ask of a model's proposal."""
    from adsl.jobs._tabular_features import unknown_columns

    problems = []
    if unknown := unknown_columns(params, columns):
        problems.append(f"the table has no columns {unknown}")
    if any(params.target in names for names in (params.series, params.categorical, params.log_features)):
        problems.append("the target cannot be one of its own features")
    if any(params.target in names for names in (*(h.by for h in params.history), *params.interactions)):
        problems.append("the target cannot be one of its own features")
    problems += [text for text in step_problems(params, columns, facts) if "has no columns" not in text]
    if len(params.combinations()) < 2:
        problems.append(f"give a grid of 2 to {MAX_GRID} combinations for {list(TUNABLE[params.model])}")
    return problems


def stricter(parameters: dict[str, Any]) -> dict[str, Any]:
    if parameters.get("split") == "weeks":  # they already come from the whole period
        return parameters
    return parameters | {"validation_periods": max(3, parameters.get("validation_periods", 1))}


def run(ctx: JobContext) -> JobOutput:
    from adsl.jobs._tabular_fit import fit  # pandas and scikit-learn load only in the job's own process

    return fit(ctx)


def _specs() -> dict[str, MetricSpec]:
    specs = {}
    for name, direction in (("rmse", "minimize"), ("mae", "minimize"), ("r2", "maximize")):
        specs[name] = MetricSpec(
            direction,
            baseline=f"baseline_{name}",
            holdout=f"holdout_{name}",
            train=f"train_{name}",
            holdout_baseline=f"holdout_baseline_{name}",
        )
        specs[f"baseline_{name}"] = MetricSpec(direction)
        specs[f"train_{name}"] = MetricSpec(direction)
        specs[f"holdout_{name}"] = MetricSpec(direction)
        specs[f"holdout_baseline_{name}"] = MetricSpec(direction)
    return specs


JOB = JobType(
    name="tabular_regression",
    description="Predict one numeric column of a table, dated or not: cleaning, features, grid, model.",
    params_model=Params,
    metrics=_specs(),
    run=run,
    requires_data=True,
    frozen_params=(
        "target",
        "time_column",
        "exclude",
        "validation_fraction",
        "holdout_fraction",
        "split",
        "target_transform",
        "validation_periods",
    ),
    question_params=(
        "target",
        "time_column",
        "validation_fraction",
        "holdout_fraction",
        "split",
        "previous_value_known",
        "target_transform",
        "validation_periods",
    ),
    explorer=TABLE_PROFILE,
    check=check,
    stricter=stricter,
    user_params=("previous_value_known", "history"),  # history reads the target of other periods
)
JOB_TYPES = [JOB]
