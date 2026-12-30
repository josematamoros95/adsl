"""The plugin interface. A plugin exposes JobType objects; nothing else runs in ADSL."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel


@dataclass(frozen=True)
class MetricSpec:
    """How the evaluator interprets a metric.

    baseline: name of the metric holding the naive baseline's value.
    holdout: name of the same quantity measured on data not used for iteration.
    train: name of the same quantity measured on the training data, to tell overfitting from a hard problem.
    """

    direction: Literal["minimize", "maximize"]
    baseline: str | None = None
    holdout: str | None = None
    train: str | None = None


@dataclass(frozen=True)
class JobContext:
    params: BaseModel
    seed: int
    work_dir: Path
    datasets: tuple[Path, ...] = ()
    score_holdout: bool = True  # if False, neither compute nor return the holdout metrics


@dataclass(frozen=True)
class JobOutput:
    metrics: dict[str, float]
    artifacts: list[str] = field(default_factory=list)  # relative to work_dir
    dataset_hash: str | None = None
    summary: str = ""


@dataclass(frozen=True)
class JobType:
    """run must be a module-level function: the child process imports it by name."""

    name: str
    description: str
    params_model: type[BaseModel]
    metrics: dict[str, MetricSpec]
    run: Callable[[JobContext], JobOutput]
    requires_data: bool = False
    frozen_params: tuple[str, ...] = ()  # what defines the question: a redesign cannot change it
    requires_approval: bool = False
    question_params: tuple[str, ...] = ()  # data, target and split: variants of a sweep cannot change them
    user_params: tuple[str, ...] = ()  # only a design file may set them, never a model

    @property
    def holdout_metrics(self) -> set[str]:
        return {spec.holdout for spec in self.metrics.values() if spec.holdout}

    @property
    def reference_metrics(self) -> set[str]:
        """Context for other metrics: they cannot be an objective or a criterion."""
        refs = (ref for m in self.metrics.values() for ref in (m.baseline, m.holdout, m.train))
        return {ref for ref in refs if ref}
