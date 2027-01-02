"""The measurements behind table_profile: training rows only, cut exactly where the job cuts."""

from __future__ import annotations

import json
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict

from adsl.contracts.llm import DataQuestion
from adsl.execution.job_types import JobContext, JobOutput
from adsl.jobs import _eda_findings as eda
from adsl.jobs import _tabular_features as build
from adsl.jobs.data_quality import quality_warnings
from adsl.jobs.table_profile import FACTS, Params

MAX_COLUMNS = 60  # described one by one
MAX_RELATED = 25
FEW = 30  # distinct values up to which a column makes groups
MAX_KEYS = 3
MAX_GROUPS = 8  # of an answer
RUN = 24  # rows with the same value that count as a flat run
LATE = 0.25  # of the training period, its end: what changes inside training is told by comparing it
PARTS = ("first_three_quarters_of_training", "last_quarter_of_training")
TREND_ROWS = 20_000  # evenly spaced, for the models that look for a trend
MEASURED_ON = "training rows only; validation and holdout were not looked at"


def early_rows(rows: int) -> np.ndarray:
    return np.arange(rows) < int(rows * (1 - LATE))


def _round(value) -> float | None:
    return float(f"{float(value):.4g}") if pd.notna(value) and np.isfinite(value) else None


def _time_column(table: pd.DataFrame) -> str | None:
    return next((c for c in table.columns if pd.api.types.is_datetime64_any_dtype(table[c])), None)


def _columns(table: pd.DataFrame, numeric: list[str], text: list[str]) -> list[dict]:
    found = []
    for name in [*text, *numeric][:MAX_COLUMNS]:
        values = table[name]
        item = {"name": name, "missing": _round(values.isna().mean()), "distinct": int(values.nunique())}
        if name in numeric:
            low, middle, high = values.quantile([0.01, 0.5, 0.99])
            item |= {"p01": _round(low), "median": _round(middle), "p99": _round(high)}
            item |= {"min": _round(values.min()), "max": _round(values.max())}
            item["zeros"] = _round((values == 0).mean())
        else:
            item["kind"] = "text"
        found.append(item)
    return found


def _series_key(table: pd.DataFrame, time: str, candidates: list[str]) -> list[str]:
    """The fewest columns that, with the time, identify a row. Empty if the time is enough or nothing does."""
    if not table[time].duplicated().any():
        return []
    # Something that identifies a series repeats at many instants; measurements hardly ever do.
    rows = len(table)
    usable = [c for c in candidates if 1 < table[c].nunique() <= min(rows // 20, 100_000)]
    usable = [c for c in usable if not table[c].isna().any()]
    usable.sort(key=lambda c: -table[c].nunique())
    for size in range(1, MAX_KEYS + 1):
        for names in combinations(usable[:8], size):
            if not table.duplicated([time, *names]).any():
                return list(names)
    return []


def _explained(y: pd.Series, codes) -> float | None:
    """Share of the variance of y between groups."""
    total = ((y - y.mean()) ** 2).sum()
    if not total:
        return None
    return _round(1 - ((y - y.groupby(np.asarray(codes)).transform("mean")) ** 2).sum() / total)


def _correlation(a: pd.Series, b: pd.Series) -> float | None:
    with np.errstate(invalid="ignore", divide="ignore"):
        return _round(a.corr(b))


def _target_facts(name: str, raw: pd.Series, series: np.ndarray, early: np.ndarray) -> dict:
    values = raw.to_numpy("float64")
    length = build.flat_runs(values, series)
    quantiles = raw.quantile([0, 0.01, 0.25, 0.5, 0.75, 0.99, 1])
    found = {
        "name": name,
        "quantiles": {f"p{int(q * 100)}": _round(v) for q, v in quantiles.items()},
        "skewness": _round(raw.skew()),
        "negative": _round((raw < 0).mean()),
    }
    if (raw >= 0).all():
        found["skewness_of_log1p"] = _round(np.log1p(raw).skew())
    everything = np.ones(len(raw), dtype=bool)
    far = build.robust_distance(values, series, everything) > 10
    for label, part in (("training", everything), *zip(PARTS, (early, ~early), strict=True)):
        found[label] = {
            "mean": _round(raw[part].mean()),
            "std": _round(raw[part].std()),
            "zeros": _round((raw[part] == 0).mean()),
            f"in_runs_of_{RUN}_or_more_zeros": _round(((values == 0) & (length >= RUN))[part].mean()),
            f"in_runs_of_{RUN}_or_more_equal_nonzero_values": _round(
                ((values != 0) & (length >= RUN))[part].mean()
            ),
            "far_from_the_median_of_its_series": _round(far[part].mean()),
        }
    return found


def _relations(
    x: pd.DataFrame, y: pd.Series, series: np.ndarray, groups: pd.DataFrame, several: bool
) -> list:
    """Correlation of each input with the target: overall, inside the series and by groups."""
    inside_y = y - y.groupby(series).transform("mean")
    found = []
    for name in x.columns:
        item = {"column": name, "overall": _correlation(x[name], y)}
        if several:
            item["inside_series"] = _correlation(
                x[name] - x[name].groupby(series).transform("mean"), inside_y
            )
        base = inside_y if several else y
        for group in groups.columns:
            if group == name or groups[group].nunique() > 12:
                continue
            by = [
                _correlation(x[name][rows], base[rows])
                for _, rows in groups.groupby(group).groups.items()
                if len(rows) >= 200
            ]
            by = [v for v in by if v is not None]
            if len(by) > 1 and max(by) - min(by) >= 0.2:
                item.setdefault("changes_with", {})[group] = {"from": min(by), "to": max(by)}
        found.append(item)

    def strength(item: dict) -> float:
        spread = [abs(v) for g in item.get("changes_with", {}).values() for v in g.values()]
        return max([abs(item["overall"] or 0), abs(item.get("inside_series") or 0), *spread])

    return sorted(found, key=strength, reverse=True)[:MAX_RELATED]


def _twins(x: pd.DataFrame) -> list[dict]:
    with np.errstate(invalid="ignore", divide="ignore"):
        table = x.iloc[:: max(1, len(x) // 50_000)].corr().abs().to_numpy()
    pairs = [(table[i, j], i, j) for i, j in combinations(range(x.shape[1]), 2) if table[i, j] > 0.95]
    names = list(x.columns)
    return [
        {"columns": [names[i], names[j]], "correlation": _round(v)} for v, i, j in sorted(pairs)[::-1][:10]
    ]


def _moved(x: pd.DataFrame, train: np.ndarray) -> dict[str, float]:
    spread = x[train].std()
    shift = ((x[~train].mean() - x[train].mean()) / spread.where(spread > 0)).dropna()
    shift = shift[shift.abs() >= 0.5]
    return {name: _round(v) for name, v in shift[shift.abs().sort_values(ascending=False).index][:10].items()}


def _trend(x: pd.DataFrame, y: pd.Series, times: pd.Series, dates: dict, series: np.ndarray) -> dict:
    """Whether the target goes up or down as days go by, also within a series, month and hour.

    Other inputs often hide it, so it is also looked for in what they leave unexplained. The month stays out
    of them: in less than a year it is the same as the days.
    """
    days = pd.Series(build.calendar(times, (build.ELAPSED,))[f"calendar {build.ELAPSED}"], index=y.index)
    alike = [series, dates["calendar month"], dates["calendar hour"]]
    inside = [v - v.groupby(alike).transform("mean") for v in (y, days)]

    def correlation(a: pd.Series, b: pd.Series) -> float | None:
        return _round(a.corr(b)) if min(a.std(), b.std()) > 1e-9 else None

    some = np.unique(np.linspace(0, len(y) - 1, min(len(y), TREND_ROWS)).astype(int))
    known = x.assign(series=series, hour=dates["calendar hour"], weekday=dates["calendar weekday"]).iloc[some]
    goal, gone = y.iloc[some], days.iloc[some]

    def errors(inputs: pd.DataFrame) -> pd.Series:
        """Of rows that the model did not see, all of them of training."""
        model = HistGradientBoostingRegressor(max_iter=60, early_stopping=False, random_state=0)
        folds = KFold(3, shuffle=True, random_state=0)
        return goal - cross_val_predict(model, inputs.to_numpy("float64"), goal, cv=folds)

    left = errors(known)
    return {
        "overall": correlation(y, days),
        "same_series_month_and_hour": correlation(*inside),
        "beyond_other_inputs": correlation(left, gone),
        "rmse_without_and_with_days": [
            _round((e**2).mean() ** 0.5) for e in (left, errors(known.assign(days=gone)))
        ],
    }


def group_codes(name: str, table: pd.DataFrame, dates: dict) -> tuple[np.ndarray, list[str]]:
    """The groups of a column for an answer, and how they are called. Texts are never named."""
    if name in build.CALENDAR:
        values = pd.Series(dates[f"calendar {name}"])
        levels = np.sort(values.unique())
        return pd.Index(levels).get_indexer(values), [f"{name} {v:.0f}" for v in levels]
    column = table[name]
    if pd.api.types.is_numeric_dtype(column) and column.nunique() > FEW:
        cut = pd.qcut(column, MAX_GROUPS, duplicates="drop")
        return cut.cat.codes.to_numpy(), [f"{i.left:.4g} to {i.right:.4g}" for i in cut.cat.categories]
    levels = column.value_counts().index
    numbers = pd.api.types.is_numeric_dtype(column)
    names = [f"{v:g}" if numbers else f"level {n + 1}" for n, v in enumerate(levels)]
    return pd.Index(levels).get_indexer(column), names


def _answer(q: DataQuestion, table, dates, y: pd.Series, raw, series, several, early) -> dict:
    """One measurement. Text levels are never named: only their size and what the target does in them."""

    def codes(name: str) -> tuple[np.ndarray, list[str]]:
        return group_codes(name, table, dates)

    if q.kind == "target_by":
        first, names = codes(q.column)
        found = {}
        if q.by:
            second, others = codes(q.by)
            for number, other in enumerate(others[:MAX_GROUPS]):
                rows = second == number
                means = y[rows].groupby(first[rows]).mean()
                found[f"{q.by}: {other}"] = {names[i]: _round(v) for i, v in means.items() if i >= 0}
        else:
            for number, name in enumerate(names):
                rows = first == number
                if rows.any():
                    found[name] = {"rows": _round(rows.mean()), "mean": _round(y[rows].mean())}
        return dict(list(found.items())[:24]) | {"variance_explained": _explained(y, first)}
    if q.kind == "correlation":
        column = table[q.column].astype("float64")
        if q.lag:
            column = column.groupby(series).shift(q.lag)
        base = y
        if several:
            column = column - column.groupby(series).transform("mean")
            base = y - y.groupby(series).transform("mean")
        found = {"all": _correlation(column, base)}
        if q.by:
            groups, names = codes(q.by)
            for number, name in enumerate(names[:MAX_GROUPS]):
                rows = groups == number
                found[f"{q.by}: {name}"] = _correlation(column[rows], base[rows])
        return found | {"measured": "inside each series" if several else "on all rows"}
    if q.kind == "flat_runs":
        length = build.flat_runs(raw.to_numpy("float64"), series)
        groups, names = codes(q.column)
        found = {}
        for number, name in enumerate(names[:MAX_GROUPS]):
            rows = groups == number
            zero = raw.to_numpy()[rows] == 0
            long = length[rows] >= RUN
            found[name] = {
                "zero_runs": _round((zero & long).mean()),
                "other_runs": _round((~zero & long).mean()),
            }
        return found
    if q.kind == "missing":
        empty = table[q.column].isna()
        found = dict(zip(PARTS, (_round(empty[early].mean()), _round(empty[~early].mean())), strict=True))
        if q.by:
            groups, names = codes(q.by)
            found |= {
                f"{q.by}: {n}": _round(empty[groups == i].mean()) for i, n in enumerate(names[:MAX_GROUPS])
            }
        return found
    first, _ = codes(q.column)  # interaction
    second, _ = codes(q.by)
    apart = pd.DataFrame({"a": first, "b": second})
    joint = apart.groupby(["a", "b"]).ngroup()
    return {
        f"variance explained by {q.column}": _explained(y, first),
        f"variance explained by {q.by}": _explained(y, second),
        "variance explained by both together": _explained(y, joint),
    }


def _unusual_series(table: pd.DataFrame, key: list[str], y: pd.Series, series: np.ndarray, early) -> dict:
    """What a series' own past level leaves unexplained at the end of training, and if few series cause it."""
    level = y.where(pd.Series(early, index=y.index)).groupby(series).transform("mean")
    error = ((y - level) ** 2)[~early].dropna()
    per = error.groupby(series[error.index]).sum().sort_values(ascending=False)
    if per.empty or not per.sum():
        return {}
    worst = max(1, len(per) // 20)
    return {
        "series": len(per),
        "rmse_in_the_last_quarter_of_predicting_the_earlier_mean_of_each_series": _round(error.mean() ** 0.5),
        "share_of_that_error_from_the_worst_5_percent": _round(per.head(worst).sum() / per.sum()),
        "worst_series": build.worst_series(
            table, key, series, y.to_numpy(), (level - y).where(~early).to_numpy(), early, PARTS
        ),
        "series_only_seen_in_the_last_quarter": int(pd.Series(series[~early]).nunique() - len(per)),
    }


def _undated(table: pd.DataFrame, time: str | None) -> list[str]:
    """Without a time column the split is random, which is optimistic for rows that have an order."""
    dates = _time_column(table) if time is None else None
    if not dates:
        return []
    return [f"{dates} holds dates, but it was not given as the time column: the split is random"]


def measure(ctx: JobContext) -> JobOutput:
    p: Params = ctx.params
    table = pd.concat([pd.read_parquet(path) for path in ctx.datasets], ignore_index=True)
    if missing := [c for c in (p.target, p.time_column) if c and c not in table.columns]:
        raise ValueError(f"columns not in the table: {missing}")
    classes = not pd.api.types.is_numeric_dtype(table[p.target]) or table[p.target].dtype == bool
    if p.task == "classification" or (p.task == "any" and classes):
        from adsl.jobs._class_profile import measure_table

        return measure_table(ctx, table, _undated(table, p.time_column))
    time, undated = p.time_column, _undated(table, p.time_column)
    dated = time is not None
    if not dated:
        table, time = build.with_order(table), build.ORDER
    given = table
    table = table.dropna(subset=[p.target, time]).sort_values(time, kind="stable").reset_index(drop=True)
    if len(table) < 100:
        raise ValueError("at least 100 rows are needed")

    # The same cuts as the job. Nothing below ever sees validation, of any period, or the holdout.
    times = table[time]
    training, validation, _ = build.split_rows(times, p)
    if p.split == "time" and len(training):
        periods = build.earlier_periods(times, len(training), len(validation), p.validation_periods)
        training = training[: periods[-1].start] if periods else training
    rows = len(training)
    if rows < build.MIN_ROWS_PER_SPLIT:
        raise ValueError(f"only {rows} training rows; {build.MIN_ROWS_PER_SPLIT} are needed")
    told = (
        given[given[time] < times.iloc[rows]]
        if p.split == "time"
        else given[given[time].isin(times[training])]
    )
    empty_target = told[p.target].isna().mean()
    table = table.iloc[training].reset_index(drop=True)
    table = table[[c for c in table.columns if c in (p.target, time) or not build.matches(c, p.exclude)]]
    times = table[time]
    early = early_rows(rows)

    numeric = [
        c for c in table.select_dtypes(include=["number", "bool"]).columns if c not in (time, p.target)
    ]
    text = [c for c in build.text_columns(table) if c != time]
    x = table[numeric].astype("float64").replace([np.inf, -np.inf], np.nan)
    table = table.assign(**{c: x[c] for c in numeric})
    key = p.series or _series_key(table, time, [*text, *numeric])
    series, several = build.series_codes(table, key), bool(key)
    dates = build.calendar(times, build.CALENDAR)

    raw = table[p.target].astype("float64")
    y = np.log1p(raw) if p.target_transform == "log1p" else raw
    if p.questions:
        facts: dict | list = [
            {
                "question": q.model_dump(exclude_none=True),
                "answer": _answer(q, table, dates, y, raw, series, several, early),
            }
            for q in p.questions
        ]
        return _save(ctx, facts, rows, f"{len(p.questions)} questions answered")

    steps = times.drop_duplicates().diff().dt.total_seconds().dropna()
    facts = {
        "measured_on": MEASURED_ON,
        "task": "regression",
        "rows": rows,
        "period": dated and [f"{times.iloc[0]:%Y-%m-%d %H:%M}", f"{times.iloc[-1]:%Y-%m-%d %H:%M}"],
        "seconds_between_instants": _round(steps.median()) if dated and len(steps) else None,
        "time_column": time if dated else None,
        "several_series_told_apart_by": key,
        "columns": _columns(table, numeric, text),
        "other_columns": [*text, *numeric][MAX_COLUMNS:],
        "warnings": undated + quality_warnings(table, p.target, time if dated else None),
        "inputs_that_moved_in_the_last_quarter_in_deviations": _moved(x, early),
        "frozen_inputs": eda.frozen(x, times, series, several) if dated else [],
        "outliers_in_inputs": eda.outliers(x, series),
        "nearly_identical_inputs": _twins(x),
    }
    if p.split == "weeks":  # the hidden weeks are not gaps of the data
        facts["warnings"] = [w for w in facts["warnings"] if "gaps in time" not in w]
    if several:
        facts["warnings"] = [w for w in facts["warnings"] if "repeat a timestamp" not in w]
        present = pd.Series(series).value_counts()
        facts["rows_per_series"] = {
            "min": int(present.min()),
            "median": int(present.median()),
            "max": int(present.max()),
        }
    few = [c for c in [*numeric, *text] if 1 < table[c].nunique() <= FEW]
    parts = {
        **{c: table[c] for c in few},
        **{n: dates[f"calendar {n}"] for n in build.CALENDAR[:4] if dated},
    }
    inside = y - y.groupby(series).transform("mean")
    levels = [
        {"group": n, "explains": _explained(y, pd.factorize(v)[0])}
        | ({"explains_inside_series": _explained(inside, pd.factorize(v)[0])} if several else {})
        for n, v in parts.items()
    ]
    if several:
        levels.append({"group": "each series", "explains": _explained(y, series)})
    facts |= {
        "target": _target_facts(p.target, raw, series, early) | {"missing": _round(empty_target)},
        "scale_of_the_relations": "log(1 + target)" if p.target_transform == "log1p" else "target",
        "share_of_target_variance": sorted(levels, key=lambda v: -(v["explains"] or 0))[:20],
        "error_of_predicting_the_mean": {
            "rmse": _round(y.std(ddof=0)),
            "mae": _round((y - y.mean()).abs().mean()),
        },
        "correlation_of_the_target_with_elapsed_days": _trend(x, y, times, dates, series) if dated else None,
        "relations_with_the_target": _relations(x, y, series, table[few], several),
    }
    if several:
        facts["usual_level_of_each_series"] = _unusual_series(table, key, y, series, early)
    related = facts["relations_with_the_target"]
    strength = {r["column"]: max(abs(r["overall"] or 0), abs(r.get("inside_series") or 0)) for r in related}
    facts["signals_ahead_of_the_target"] = eda.ahead(x, y, times, series, several) if dated else []
    facts["possible_leakage"] = eda.leakage(p.target, [*numeric, *text], strength)
    return _save(ctx, facts, rows, f"{len(numeric) + len(text)} columns measured")


def _save(ctx: JobContext, facts: dict | list, rows: int, summary: str) -> JobOutput:
    text = json.dumps(facts, indent=1, ensure_ascii=False, allow_nan=False)
    (ctx.work_dir / FACTS).write_text(text, encoding="utf-8")
    return JobOutput(metrics={"rows": rows}, artifacts=[FACTS], summary=summary)
