"""The search of hyperparameters that the table jobs share.

A track gives lists of values, or asks for the standard grid of its model when it only wants to compare
sets of features. If the best value is the last of its list, the search may go on past it. Everything is
fitted and judged inside training, and the limits count trees and rows, never seconds: the same job
always searches alike.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from itertools import product
from typing import Any

from pydantic import ValidationError

FORESTS = ("random_forest", "extra_trees")
_BOOSTING = (
    "learning_rate",
    "n_estimators",
    "max_leaf_nodes",
    "max_depth",
    "min_samples_leaf",
    "l2",
    "max_features",
)
_FOREST = ("n_estimators", "max_depth", "min_samples_leaf", "max_features")
# What a grid search may tune in each model.
TUNABLE = {
    "hist_gradient_boosting": _BOOSTING,
    "random_forest": _FOREST,
    "extra_trees": _FOREST,
    "ridge": ("ridge_alpha",),
    "logistic": ("c",),
}
STANDARD = {
    "hist_gradient_boosting": {
        "learning_rate": [0.03, 0.1],
        "n_estimators": [200, 500],
        "max_leaf_nodes": [15, 31],
        "min_samples_leaf": [10, 30],
    },
    "random_forest": {"min_samples_leaf": [1, 4], "max_features": [0.4, 0.8]},
    "extra_trees": {"min_samples_leaf": [1, 4], "max_features": [0.5, 1.0]},
    "ridge": {"ridge_alpha": [0.1, 1, 10, 100]},
    "logistic": {"c": [0.01, 0.1, 1, 10]},
}
MAX_GRID = {name: 12 if name in FORESTS else 24 for name in TUNABLE}
MAX_EXTRA = 8  # fits past the edges of the grid
GAIN = 0.001  # a smaller relative improvement is no reason to go on
WORK = {"forest": 40e6, "boosting": 1.5e9}  # trees x rows from which the search does not go on
MANY_TREES = 500  # more are only for boosting, and for tables of up to MANY_TREES_ROWS rows
MANY_TREES_ROWS = 150_000

EFFECTS = {  # what each model may tune, and what that does
    "hist_gradient_boosting": "boosting tunes learning_rate with n_estimators (half the rate needs about "
    "twice the trees), max_leaf_nodes and max_depth (larger: finer interactions, overfits sooner), "
    "min_samples_leaf and l2 (larger: smoother, for noise or few rows), max_features (below 1: less "
    "overfitting)",
    "random_forest": "forests tune min_samples_leaf and max_depth (against overfitting), max_features "
    "(lower: trees more different) and n_estimators (only less noise: do not search it)",
    "ridge": "ridge tunes ridge_alpha (larger shrinks more, for many or correlated inputs)",
    "logistic": "logistic tunes c (smaller shrinks more)",
}


def describe(models: tuple[str, ...], judged_by: str) -> str:
    return (
        f"search by {judged_by} inside training, never on validation. standard: the usual grid of the model, "
        "past its edges if needed; for a track that only compares features. Or your own lists, up to "
        f"{MAX_GRID['ridge']} combinations ({MAX_GRID['random_forest']} in forests): "
        + "; ".join(EFFECTS[name] for name in models if name in EFFECTS)
    )


def combinations(model: str, grid: dict[str, list] | str) -> list[dict[str, Any]]:
    grid = STANDARD[model] if grid == "standard" else grid
    return [dict(zip(grid, values, strict=True)) for values in product(*grid.values())] if grid else []


def validate(params) -> None:
    """ValueError if the grid is not one that the model can search."""
    if params.grid == "standard":
        return
    model = params.model
    if wrong := sorted(set(params.grid) - set(TUNABLE[model])):
        raise ValueError(f"grid: {model} cannot tune {wrong}; it can tune {list(TUNABLE[model])}")
    found = params.combinations()
    if len(found) > MAX_GRID[model]:
        raise ValueError(f"grid: {len(found)} combinations, at most {MAX_GRID[model]}")
    for values in found:  # each one must be valid by itself
        type(params).model_validate(params.model_dump(exclude={"grid"}) | values)


def missing(params) -> list[str]:
    """What to tell a model whose proposal has nothing to search."""
    if len(params.combinations()) >= 2:
        return []
    most, can = MAX_GRID[params.model], list(TUNABLE[params.model])
    return [f"give a grid of 2 to {most} combinations for {can}, or the standard one"]


def trees(asked: int, rows: int) -> int:
    """The trees that boosting really grows: many, on a large table, would not fit the time of a job."""
    return asked if rows <= MANY_TREES_ROWS else min(asked, MANY_TREES)


def _next(values: list, best) -> float | int | None:
    """The value past the edge where the best one is, as far as the one before it; None if it is inside."""
    known = sorted({v for v in values if v is not None})
    if best is None or len(known) < 2 or best not in (known[0], known[-1]):
        return None
    if best == known[-1] and None in values:  # no limit at all was already tried
        return None
    near = known[1] if best == known[0] else known[-2]
    if not best:
        return None
    new = best * (best / near if near else 3)
    if all(isinstance(v, int) for v in known) and best > 1:
        return round(new) if round(new) != best else None
    return float(f"{new:.3g}")


def search(
    p, rows: int, total: int, fit: Callable[[Any], float], where: str, name: str, copies: int = 1
) -> tuple[Any, str]:
    """The best parameters, and what was tried. `fit` gives the error of a candidate.

    Each fit sees `rows` of the `total` training rows, and makes `copies` models.
    """
    grid = STANDARD[p.model] if p.grid == "standard" else p.grid
    fields = p.model_dump(exclude={"grid", "expand_grid"})
    tried: list[tuple[float, Any, dict]] = []

    def attempt(values: dict) -> float:
        candidate = type(p).model_validate(fields | values)
        tried.append((fit(candidate), candidate, values))
        return tried[-1][0]

    def work(candidate) -> float:
        grown = candidate.n_estimators if "n_estimators" in TUNABLE[p.model] else 0
        return grown * rows * copies

    for values in p.combinations():
        if "n_estimators" in values and p.model not in FORESTS:  # as many as the final model will have
            values["n_estimators"] = trees(values["n_estimators"], total)
        if values not in [t[2] for t in tried]:
            attempt(values)
    asked = len(tried)
    best = min(tried, key=lambda t: t[0])
    limit = WORK["forest" if p.model in FORESTS else "boosting"]
    spent = sum(work(t[1]) for t in tried)

    values_of = {key: list(dict.fromkeys(t[2][key] for t in tried)) for key in grid}
    going = p.expand_grid or p.grid == "standard"
    while going and len(tried) - asked < MAX_EXTRA:
        going = False
        for key, known in values_of.items():
            new = _next(known, best[2][key])
            if new is None or len(tried) - asked >= MAX_EXTRA:
                continue
            if key == "n_estimators" and new > MANY_TREES and trees(new, total) < new:
                continue
            try:
                candidate = type(p).model_validate(fields | best[2] | {key: new})
            except ValidationError:  # past what the parameter allows
                continue
            if spent + work(candidate) > limit:
                continue
            spent += work(candidate)
            known.append(new)
            if attempt(best[2] | {key: new}) < best[0] * (1 - GAIN):
                best, going = tried[-1], True

    text = f"; grid search of {asked} on {where} of training: best {json.dumps(best[2])} {name} {best[0]:.4g}"
    if extra := len(tried) - asked:
        text += f"; {extra} more past the edges of the grid"
    told = []
    for key, known in values_of.items():
        if len(known) > 1:
            ordered = sorted(known, key=lambda v: (v is None, v or 0))
            lowest = [min(t[0] for t in tried if t[2][key] == v) for v in ordered]
            told.append(f"{key} " + ", ".join(f"{v}: {e:.4g}" for v, e in zip(ordered, lowest, strict=True)))
    if told:
        text += "; lowest with each value: " + "; ".join(told)

    def possible(key: str, new) -> bool:
        try:
            type(p).model_validate(fields | best[2] | {key: new})
        except ValidationError:
            return False
        return key != "n_estimators" or trees(new, total) == new

    further = {key: _next(known, best[2][key]) for key, known in values_of.items()}
    edge = [key for key, new in further.items() if new is not None and possible(key, new)]
    if edge:
        text += f"; still best at the edge of the grid: {', '.join(edge)}"
    return best[1], text
