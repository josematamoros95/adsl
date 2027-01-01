"""Checks of the declarative feature steps, for every tabular job. Light: the parent process loads it."""

from __future__ import annotations

from fnmatch import fnmatchcase

ORDERED = ("lag", "rolling_mean", "rolling_std", "diff")


def coherent(params) -> None:
    """What no design may ask for, not even the person's."""
    target, time_column = params.target, params.time_column
    if params.steps and (params.lags or params.rolling_windows):
        raise ValueError("steps: give steps or lags and rolling_windows, not both")
    for step in params.steps:
        if target in step.inputs():
            raise ValueError("steps: the target is never an input")
        if time_column is None and (step.op in ORDERED or step.how in ("forward_fill", "series_median")):
            raise ValueError(f"steps: {step.label} needs a time_column")


def step_problems(params, columns: list[str], facts: dict | None) -> list[str]:
    """What a measured table says about the steps of a model's proposal."""
    texts = {c["name"] for c in (facts or {}).get("columns", []) if c.get("kind") == "text"}
    used = {name for step in params.steps for name in step.inputs()}
    found = []
    if unknown := sorted(used - set(columns)):
        found.append(f"the table has no columns {unknown}")
    if words := sorted(used & texts):
        found.append(f"steps need numbers, not the texts of {words}")
    banned = sorted(n for n in used if any(n == x or fnmatchcase(n, x) for x in params.exclude))
    if banned:
        found.append(f"steps cannot use the excluded columns {banned}")
    if both := sorted(used & set(params.categorical)):
        found.append(f"{both} cannot be categorical and an input of steps")
    return found
