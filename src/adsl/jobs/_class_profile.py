"""The measurements for a target that is a class: of a table, or of images described by a few numbers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from adsl.contracts.llm import DataQuestion
from adsl.execution.job_types import JobContext, JobOutput
from adsl.jobs import _classes as classes
from adsl.jobs import _eda_findings as eda
from adsl.jobs import _tabular_features as build
from adsl.jobs._table_profile import (
    FEW,
    MAX_COLUMNS,
    MAX_GROUPS,
    MAX_RELATED,
    MEASURED_ON,
    PARTS,
    _columns,
    _moved,
    _round,
    _save,
    _twins,
    early_rows,
    group_codes,
)
from adsl.jobs.data_quality import quality_warnings

SHOWN_CLASSES = 20
EXTREMES = 4


def separation(column: pd.Series, y: np.ndarray) -> float | None:
    """Share of the variance of a column that is between classes: 0 says nothing about them, 1 everything."""
    known = column.notna().to_numpy()
    values, codes = column[known], y[known]
    total = ((values - values.mean()) ** 2).sum()
    if not total:
        return None
    inside = ((values - values.groupby(codes).transform("mean")) ** 2).sum()
    return _round(1 - inside / total)


def _by_guessing(codes: np.ndarray, y: np.ndarray) -> float:
    """Accuracy of guessing the most frequent class of each group, each row judged without itself."""
    table = pd.crosstab(codes, y).to_numpy()
    row = pd.factorize(codes, sort=True)[0]
    counts = table[row].astype("float64")
    counts[np.arange(len(y)), pd.factorize(y, sort=True)[0]] -= 1
    return _round((pd.factorize(y, sort=True)[0] == counts.argmax(axis=1)).mean())


def class_facts(
    y: np.ndarray, names: list[str], train: np.ndarray, labels: tuple[str, str] = ("training", "validation")
) -> dict:
    share = np.bincount(y[train], minlength=len(names)) / train.sum()
    later = np.bincount(y[~train], minlength=len(names)) / max((~train).sum(), 1)
    listed = [
        {"class": names[c], labels[0]: _round(share[c]), labels[1]: _round(later[c])}
        for c in range(min(len(names), SHOWN_CLASSES))
    ]
    return {
        "classes": len(names),
        "most_frequent_first": listed,
        "smallest_class_training_rows": int(np.bincount(y[train], minlength=len(names)).min()),
        "accuracy_of_always_saying_the_most_frequent": _round(later[0]),
    }


def relations(x: pd.DataFrame, y: np.ndarray, names: list[str]) -> list[dict]:
    found = []
    for name in x.columns:
        value = separation(x[name], y)
        if value is None:
            continue
        means = x[name].groupby(y).mean().sort_values()
        item = {"column": name, "separation": value}
        ends = means if len(means) <= 2 * EXTREMES else pd.concat([means[:EXTREMES], means[-EXTREMES:]])
        item["mean_by_class"] = {names[c]: _round(v) for c, v in ends.items()}
        found.append(item)
    return sorted(found, key=lambda item: -item["separation"])[:MAX_RELATED]


def hard_pairs(x: pd.DataFrame, y: np.ndarray, names: list[str]) -> list[dict]:
    """Classes whose means are closest, in deviations inside the classes over all the inputs."""
    if len(names) < 3 or x.empty:
        return []
    inside = x.groupby(y).transform("mean")
    spread = (x - inside).std()
    usable = spread[spread > 0].index
    means = (x[usable].groupby(y).mean() / spread[usable]).fillna(0)
    apart = np.sqrt(((means.to_numpy()[:, None] - means.to_numpy()[None]) ** 2).mean(axis=2))
    first, second = np.triu_indices(len(means), 1)
    order = np.argsort(apart[first, second])[:6]
    return [
        {
            "classes": [names[means.index[first[i]]], names[means.index[second[i]]]],
            "distance": _round(apart[first[i], second[i]]),
        }
        for i in order
    ]


def answer(q: DataQuestion, table: pd.DataFrame, dates: dict, y: np.ndarray, names, early) -> dict:
    """A question of a researcher, for a class. Texts are never named."""
    if q.kind == "flat_runs" or q.lag:
        return {"not_measured": "runs and delays of a class are not measured"}
    if q.kind == "missing":
        empty = table[q.column].isna()
        found = dict(zip(PARTS, (_round(empty[early].mean()), _round(empty[~early].mean())), strict=True))
        if q.by:
            codes, groups = group_codes(q.by, table, dates)
            found |= {
                f"{q.by}: {n}": _round(empty[codes == i].mean()) for i, n in enumerate(groups[:MAX_GROUPS])
            }
        else:
            found["by_class"] = {
                names[c]: _round(v) for c, v in empty.groupby(y).mean().nlargest(MAX_GROUPS).items()
            }
        return found
    if q.kind == "correlation":
        if not pd.api.types.is_numeric_dtype(table[q.column]):
            return {"not_measured": f"{q.column} is not a number"}
        found = {"separation": separation(table[q.column], y)}
        if q.by:
            codes, groups = group_codes(q.by, table, dates)
            for number, name in enumerate(groups[:MAX_GROUPS]):
                rows = codes == number
                found[f"{q.by}: {name}"] = separation(table[q.column][rows], y[rows])
        else:
            means = table[q.column].groupby(y).agg(["mean", "std"])
            found["by_class"] = {
                names[c]: {"mean": _round(r["mean"]), "std": _round(r["std"])}
                for c, r in means.head(SHOWN_CLASSES).iterrows()
            }
        return found
    codes, groups = group_codes(q.column, table, dates)
    if q.kind == "interaction":
        others, _ = group_codes(q.by, table, dates)
        joint = pd.DataFrame({"a": codes, "b": others}).groupby(["a", "b"]).ngroup().to_numpy()
        return {
            f"accuracy guessing by {q.column}": _by_guessing(codes, y),
            f"accuracy guessing by {q.by}": _by_guessing(others, y),
            "accuracy guessing by both together": _by_guessing(joint, y),
        }

    def shares(rows: np.ndarray) -> dict:
        common = pd.Series(y[rows]).value_counts(normalize=True).head(3)
        return {"rows": _round(rows.mean()), "classes": {names[c]: _round(v) for c, v in common.items()}}

    found = {}
    if q.by:
        others, seconds = group_codes(q.by, table, dates)
        for i, one in enumerate(groups[:6]):
            for j, two in enumerate(seconds[:4]):
                rows = (codes == i) & (others == j)
                if rows.sum() >= 20:
                    found[f"{one}, {q.by} {two}"] = shares(rows)
    else:
        found = {name: shares(codes == i) for i, name in enumerate(groups[:24]) if (codes == i).any()}
    return found | {"accuracy_guessing_by_it": _by_guessing(codes, y)}


def repeated(same: np.ndarray, y: np.ndarray, train: np.ndarray) -> dict:
    """`same`: a number per row, equal for identical inputs."""
    rows = pd.DataFrame({"same": same, "y": y})
    known = set(same[train])
    return {
        "training_rows_identical_to_another": int(rows[train].duplicated("same", keep=False).sum()),
        "of_them_with_different_classes": int(
            (rows[train].groupby("same")["y"].transform("nunique") > 1).sum()
        ),
        "validation_rows_identical_to_a_training_row": int(sum(v in known for v in same[~train])),
    }


def measure_table(ctx: JobContext, table: pd.DataFrame, warnings: list[str]) -> JobOutput:
    from adsl.jobs._tabular_classes import _parts
    from adsl.jobs.tabular_classification import Params

    p = ctx.params
    own = Params.model_validate({k: v for k, v in p.model_dump().items() if k in Params.model_fields})
    if p.group_column and p.group_column not in table.columns:
        raise ValueError(f"columns not in the table: {[p.group_column]}")
    table = table.dropna(subset=[c for c in (p.target, p.time_column) if c])
    if p.time_column:
        table = table.sort_values(p.time_column, kind="stable")
    table = table.reset_index(drop=True)
    times = table[p.time_column] if p.time_column else None
    parts, _ = _parts(own, table, times)

    # Nothing below ever sees validation, of any part, or the holdout.
    training = np.logical_and.reduce([one[0] for one in parts])
    table = table[training].reset_index(drop=True)
    times = times[training].reset_index(drop=True) if p.time_column else None
    rows, everything = len(table), np.ones(len(table), dtype=bool)
    if rows < build.MIN_ROWS_PER_SPLIT:
        raise ValueError(f"only {rows} training rows; {build.MIN_ROWS_PER_SPLIT} are needed")
    early = early_rows(rows)
    y, names = classes.encode(table[p.target], everything)
    fixed = (p.target, p.time_column, p.group_column)
    table = table[[c for c in table.columns if c not in fixed and not build.matches(c, p.exclude)]]
    numeric = list(table.select_dtypes(include=["number", "bool"]).columns)
    text = build.text_columns(table)
    x = table[numeric].astype("float64").replace([np.inf, -np.inf], np.nan)
    table = table.assign(**{c: x[c] for c in numeric})
    dates = build.calendar(times, build.CALENDAR) if p.time_column else {}
    if p.questions:
        return _answers(ctx, table, dates, y, names, early, rows)
    few = [c for c in [*numeric, *text] if 1 < table[c].nunique() <= FEW]
    guesses = [{"group": c, "accuracy": _by_guessing(pd.factorize(table[c])[0], y)} for c in few]
    guesses += [
        {"group": n.split()[1], "accuracy": _by_guessing(v.astype(int), y)} for n, v in dates.items()
    ][:4]
    same = pd.util.hash_pandas_object(table, index=False).to_numpy()
    one_series, related = np.zeros(rows, dtype="int64"), relations(x, y, names)
    copies = repeated(same, y, everything)
    del copies["validation_rows_identical_to_a_training_row"]  # validation is not looked at
    facts = {
        "measured_on": MEASURED_ON,
        "task": "classification",
        "rows": rows,
        "split": "in time order" if p.time_column else "at random, with the shares of the classes kept",
        "time_column": p.time_column,
        "columns": _columns(table, numeric, text),
        "other_columns": [*text, *numeric][MAX_COLUMNS:],
        "warnings": warnings + quality_warnings(table),
        "inputs_that_moved_in_the_last_quarter_in_deviations": _moved(x, early) if p.time_column else {},
        "frozen_inputs": eda.frozen(x, times, one_series, False) if p.time_column else [],
        "outliers_in_inputs": eda.outliers(x, one_series),
        "nearly_identical_inputs": _twins(x),
        "repeated_rows": copies,
        "target": {"name": p.target}
        | class_facts(y, names, early, PARTS)
        | {"smallest_class_training_rows": int(np.bincount(y).min())},
        "accuracy_guessing_by_one_group": sorted(guesses, key=lambda g: -g["accuracy"])[:20],
        "relations_with_the_target": related,
        "possible_leakage": eda.leakage(
            p.target, [*numeric, *text], {r["column"]: r["separation"] for r in related}
        ),
        "classes_hardest_to_tell_apart": hard_pairs(x, y, names),
    }
    return _save(ctx, facts, rows, f"{len(numeric) + len(text)} columns measured")


def _answers(ctx, table, dates, y, names, early, rows) -> JobOutput:
    found = []
    for q in ctx.params.questions:
        try:
            value = answer(q, table, dates, y, names, early)
        except (KeyError, ValueError) as exc:  # a calendar part of a table without dates
            value = {"not_measured": f"{type(exc).__name__}: {exc}"[:200]}
        found.append({"question": q.model_dump(exclude_none=True), "answer": value})
    return _save(ctx, found, rows, f"{len(found)} questions answered")
