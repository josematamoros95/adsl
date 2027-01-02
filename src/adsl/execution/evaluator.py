"""Deterministic verdict on an experiment, from measurements only."""

from __future__ import annotations

import math

from adsl.contracts.llm import Criterion, ExperimentDesign
from adsl.contracts.result import Evaluation, ExperimentResult
from adsl.execution.job_types import JobType


def design_problems(design: ExperimentDesign, job_type: JobType) -> list[str]:
    """Reasons why a design cannot be judged fairly. Empty means it can."""
    usable = sorted(set(job_type.metrics) - job_type.reference_metrics)
    problems = []
    for metric in {design.objective_metric, *(c.metric for c in design.acceptance_criteria)}:
        if metric not in usable:
            problems.append(f"metric {metric!r} cannot be used; choose from {usable}")
    for c in design.acceptance_criteria:
        if c.metric in usable:
            wanted = "<=" if job_type.metrics[c.metric].direction == "minimize" else ">="
            if c.op != wanted:
                problems.append(f"criterion on {c.metric!r} must use {wanted}")
    if design.objective_metric not in {c.metric for c in design.acceptance_criteria}:
        problems.append("the objective metric needs an acceptance criterion")
    return problems


def _meets(value: float, criterion: Criterion) -> bool:
    return value <= criterion.threshold if criterion.op == "<=" else value >= criterion.threshold


def _beats(value: float, reference: float, direction: str) -> bool:
    return value < reference if direction == "minimize" else value > reference


def evaluate(
    design: ExperimentDesign, result: ExperimentResult, job_type: JobType, *, holdout: bool = True
) -> Evaluation:
    evidence = [f"{result.work_dir}/{name}" for name in result.artifacts]
    if result.status != "succeeded":
        return Evaluation(
            decision="inconclusive",
            rationale=f"experiment {result.status} ({result.error_kind}): {result.error}",
            checks={"executed": False},
            evidence_refs=evidence,
        )
    checks = {"executed": True}
    for c in design.acceptance_criteria:
        checks[f"{c.metric} {c.op} {c.threshold:g}"] = _meets(result.metrics[c.metric], c)
    spec = job_type.metrics[design.objective_metric]
    if spec.baseline:
        value, reference = result.metrics[design.objective_metric], result.metrics[spec.baseline]
        checks["beats_baseline"] = _beats(value, reference, spec.direction)
    if not all(checks.values()):
        failed = [name for name, ok in checks.items() if not ok]
        return Evaluation(
            decision="rejected",
            rationale=f"not met on validation data: {', '.join(failed)}",
            checks=checks,
            evidence_refs=evidence,
        )
    if not holdout:
        return Evaluation(
            decision="passed_validation",
            rationale="criteria were met on validation data; the holdout was not measured",
            checks=checks,
            evidence_refs=evidence,
        )
    for c in design.acceptance_criteria:
        name = job_type.metrics[c.metric].holdout
        if name:
            checks[f"{name} {c.op} {c.threshold:g}"] = _meets(result.metrics[name], c)
    if spec.holdout and spec.holdout_baseline:
        value, reference = result.metrics[spec.holdout], result.metrics[spec.holdout_baseline]
        checks["beats_baseline_on_holdout"] = _beats(value, reference, spec.direction)
    if not all(checks.values()):
        return Evaluation(
            decision="inconclusive",
            rationale="criteria were met on validation data but not on the holdout",
            checks=checks,
            evidence_refs=evidence,
        )
    return Evaluation(
        decision="accepted",
        rationale="all acceptance criteria were met on validation and holdout data",
        checks=checks,
        evidence_refs=evidence,
    )


def reproduced(first: ExperimentResult, second: ExperimentResult, rel_tolerance: float) -> bool:
    return (
        second.status == "succeeded"
        and first.dataset_hash == second.dataset_hash
        and first.metrics.keys() == second.metrics.keys()
        and all(
            math.isclose(v, second.metrics[k], rel_tol=rel_tolerance, abs_tol=1e-12)
            for k, v in first.metrics.items()
        )
    )
