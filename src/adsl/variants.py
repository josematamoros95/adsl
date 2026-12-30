"""Expands the `variants` block of a design file into the configurations of a sweep.

variants:
  grid:                        # every combination of these values
    model: [hist_gradient_boosting, random_forest]
    max_depth: [3, 6]
  sets:                        # named groups of parameters, each crossed with the grid
    all: {}
    no_setpoints: {exclude: ["*.SP*"]}

A list given in a set is added to the list of the design, so that its exclusions always apply.
"""

from __future__ import annotations

from itertools import product
from math import prod
from typing import Any

from pydantic import Field

from adsl.contracts.base import Strict
from adsl.contracts.investigation import Variant

MAX_VARIANTS = 100


class VariantSpec(Strict):
    grid: dict[str, list[Any]] = Field(default_factory=dict)
    sets: dict[str, dict[str, Any]] = Field(default_factory=dict)


def expand(spec: VariantSpec, base: dict[str, Any]) -> list[Variant]:
    empty = [name for name, values in spec.grid.items() if not values]
    if empty:
        raise ValueError(f"no values given for {', '.join(empty)}")
    total = max(len(spec.sets), 1) * prod(len(values) for values in spec.grid.values())
    if total > MAX_VARIANTS:
        raise ValueError(f"{total} variants; the limit is {MAX_VARIANTS}")
    if total < 2:
        raise ValueError("a sweep needs at least two variants")
    variants = []
    for set_name, changes in spec.sets.items() or [("", {})]:
        grouped = dict(base)
        for key, value in changes.items():
            if key in spec.grid:
                raise ValueError(f"{key} is given both in the grid and in set {set_name!r}")
            if isinstance(value, list):
                grouped[key] = list(dict.fromkeys([*grouped.get(key, []), *value]))
            else:
                grouped[key] = value
        for values in product(*spec.grid.values()):
            chosen = dict(zip(spec.grid, values, strict=True))
            parts = [set_name] + [f"{key}={value}" for key, value in chosen.items()]
            name = ", ".join(part for part in parts if part)
            variants.append(Variant(name=name, parameters=grouped | chosen))
    return variants
