"""Classification on parquet tables: which of a few classes each row belongs to.

With a time column the split is in time order: train, then validation, then holdout. Without one it is random,
with the shares of the classes kept and the same for every experiment; `group_column` keeps rows that belong
together (a patient, a machine) in one part. The catalogue of cleaning and features is in the parameters.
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
TUNABLE = {
    "hist_gradient_boosting": ("learning_rate", "n_estimators", "max_depth", "min_samples_leaf", "l2"),
    "random_forest": ("n_estimators", "max_depth", "min_samples_leaf", "max_features"),
    "extra_trees": ("n_estimators", "max_depth", "min_samples_leaf", "max_features"),
    "logistic": ("c",),
}


class Params(Strict):
    target: str = Field(min_length=1, max_length=200, description="column with the class, numbers or texts")
    time_column: str | None = Field(default=None, max_length=200, description="null: the split is random")
    group_column: str | None = Field(
        default=None, max_length=200, description="without time: rows of one group never straddle two parts"
    )
    exclude: list[str] = Field(default_factory=list, max_length=100, description="column name patterns")
    validation_fraction: float = Field(default=0.2, ge=0.05, le=0.4)
    holdout_fraction: float = Field(default=0.2, ge=0.05, le=0.4)
    validation_periods: int = Field(
        default=1,
        ge=1,
        le=4,
        description="validates on so many parts, each with its own training; the metrics are their mean. In "
        "time order they are earlier periods, trained only on what came before",
    )
    series: list[Name] = Field(
        default_factory=list,
        max_length=4,
        description="with time: columns that tell apart several series; lags, windows and gaps stay inside",
    )
    drop_duplicates: bool = Field(default=False, description="cleaning: identical training rows count once")
    drop_conflicts: bool = Field(
        default=False, description="cleaning: drops identical training rows that have different classes"
    )
    impute: Literal["none", "median", "series_median", "forward_fill"] = Field(
        default="none", description="gaps in the inputs; forward_fill uses the past only"
    )
    missing_flags: bool = Field(default=False, description="adds whether each input with gaps was missing")
    calendar: list[Literal["hour", "weekday", "weekend", "month", "day_of_year"]] = Field(
        default_factory=list, max_length=5, description="parts of the time column to add as features"
    )
    categorical: list[Name] = Field(
        default_factory=list,
        max_length=20,
        description="text or code columns to use as categories; other text columns are ignored",
    )
    log_features: list[Name] = Field(default_factory=list, max_length=20, description="adds log(1 + column)")
    interactions: list[Annotated[list[Name], Field(min_length=2, max_length=2)]] = Field(
        default_factory=list, max_length=10, description="adds the product of two columns"
    )
    ratios: list[Annotated[list[Name], Field(min_length=2, max_length=2)]] = Field(
        default_factory=list, max_length=10, description="adds the first column divided by the second"
    )
    past_of: list[Name] = Field(
        default_factory=list, max_length=20, description="with time: columns for lags and windows"
    )
    lags: list[Rows] = Field(default_factory=list, max_length=8, description="past_of so many rows before")
    rolling_windows: list[Rows] = Field(
        default_factory=list, max_length=4, description="trailing means of past_of over these rows"
    )
    steps: list[FeatureStep] = Field(
        default_factory=list,
        max_length=20,
        description="features and preprocessing from a closed list: causal, and learned from training only",
    )
    features: list[Name] = Field(
        default_factory=list,
        max_length=60,
        description="patterns of features to keep, also created ones ('calendar *'); empty: all",
    )
    max_missing: float = Field(
        default=1.0, gt=0, le=1, description="drops features with a larger missing share in training"
    )
    model: Literal["hist_gradient_boosting", "random_forest", "extra_trees", "logistic"] = (
        "hist_gradient_boosting"
    )
    balanced: bool = Field(default=False, description="weighs every class the same, for rare classes")
    n_estimators: int = Field(default=100, ge=5, le=500, description="per class in gradient boosting")
    max_depth: int | None = Field(default=None, ge=1, le=30)
    learning_rate: float = Field(default=0.1, gt=0, le=1, description="gradient boosting only")
    min_samples_leaf: int | None = Field(
        default=None, ge=1, le=5000, description="not for logistic; null: 20 in boosting, 1 in forests"
    )
    l2: float = Field(default=0.0, ge=0, le=1000, description="gradient boosting only")
    max_features: float | None = Field(
        default=None, gt=0, le=1, description="forests only; null: the square root of their number"
    )
    c: float = Field(default=1.0, gt=0, le=1e4, description="logistic only: smaller regularizes more")
    grid: dict[str, Annotated[list[Any], Field(min_length=1, max_length=6)]] = Field(
        default_factory=dict,
        description=f"grid search by log loss: lists of values, at most {MAX_GRID} combinations, chosen on "
        f"part of the training data, never on validation. By model: {TUNABLE}",
    )

    @model_validator(mode="after")
    def _coherent(self):
        if self.time_column is None and (self.calendar or self.lags or self.rolling_windows or self.series):
            raise ValueError("calendar, lags, rolling_windows and series need a time_column")
        if self.time_column is None and self.impute in ("series_median", "forward_fill"):
            raise ValueError(f"impute {self.impute} needs a time_column")
        if self.time_column and self.group_column:
            raise ValueError("group_column is for tables without a time_column")
        if (self.lags or self.rolling_windows) and not self.past_of:
            raise ValueError("lags and rolling_windows need past_of")
        coherent(self)
        if wrong := sorted(set(self.grid) - set(TUNABLE[self.model])):
            raise ValueError(
                f"grid: {self.model} cannot tune {wrong}; it can tune {list(TUNABLE[self.model])}"
            )
        found = self.combinations()
        if len(found) > MAX_GRID:
            raise ValueError(f"grid: {len(found)} combinations, at most {MAX_GRID}")
        for values in found:
            type(self).model_validate(self.model_dump(exclude={"grid"}) | values)
        return self

    def combinations(self) -> list[dict[str, Any]]:
        if not self.grid:
            return []
        return [dict(zip(self.grid, values, strict=True)) for values in product(*self.grid.values())]

    def named(self) -> set[str]:
        """Columns that the features ask for."""
        pairs = (name for pair in (*self.interactions, *self.ratios) for name in pair)
        return {*self.series, *self.categorical, *self.log_features, *self.past_of, *pairs}


def check(params: Params, columns: list[str], facts: dict | None = None) -> list[str]:
    problems = []
    if unknown := sorted(params.named() - set(columns)):
        problems.append(f"the table has no columns {unknown}")
    if params.target in params.named():
        problems.append("the target cannot be one of its own features")
    problems += step_problems(params, columns, facts)
    if len(params.combinations()) < 2:
        problems.append(f"give a grid of 2 to {MAX_GRID} combinations for {list(TUNABLE[params.model])}")
    return problems


def stricter(parameters: dict[str, Any]) -> dict[str, Any]:
    """Three parts, or as many as leave something to train on."""
    probe = Params.model_validate(parameters)
    room = (0.8 - probe.holdout_fraction) / probe.validation_fraction
    return parameters | {"validation_periods": max(min(3, int(room)), probe.validation_periods)}


def specs() -> dict[str, MetricSpec]:
    found = {}
    names = {"accuracy": "maximize", "balanced_accuracy": "maximize", "macro_f1": "maximize"}
    for name, direction in (names | {"log_loss": "minimize"}).items():
        found[name] = MetricSpec(
            direction,
            baseline=f"baseline_{name}",
            holdout=f"holdout_{name}",
            train=f"train_{name}",
            holdout_baseline=f"holdout_baseline_{name}",
        )
        kinds = ("baseline", "train", "holdout", "holdout_baseline")
        found |= {f"{kind}_{name}": MetricSpec(direction) for kind in kinds}
    return found


def run(ctx: JobContext) -> JobOutput:
    from adsl.jobs._tabular_classes import fit  # scikit-learn loads only in the job's own process

    return fit(ctx)


QUESTION = (
    "target",
    "time_column",
    "group_column",
    "validation_fraction",
    "holdout_fraction",
    "validation_periods",
)
JOB = JobType(
    name="tabular_classification",
    description="Predict the class of each row of a table, dated or not: cleaning, features, grid, model.",
    params_model=Params,
    metrics=specs(),
    run=run,
    requires_data=True,
    frozen_params=(*QUESTION, "exclude"),
    question_params=QUESTION,
    explorer=TABLE_PROFILE,
    explorer_params={"task": "classification"},
    check=check,
    stricter=stricter,
)
JOB_TYPES = [JOB]
