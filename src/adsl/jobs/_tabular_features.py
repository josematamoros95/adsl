"""Cleaning, imputing and the catalogue of features of tabular_regression.

What is learned from the data (levels, bins, medians, histories of the target) comes from training rows only.
Cleaning drops training rows; validation and holdout rows are never dropped, so every track is judged on the
same rows. A model chooses from this catalogue and can never bring code of its own.
"""

from __future__ import annotations

from fnmatch import fnmatchcase
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from adsl.jobs.tabular_regression import Params

CALENDAR = ("hour", "weekday", "weekend", "month", "day_of_year")
BLOCKS = 5  # of training time: a row never sees its own block in the history of the target
SMOOTHING = 20  # rows worth of the overall mean mixed into each group's
BINS = 10
MANY = 50  # distinct values from which a number is cut into bins to group by it
MAX_ONE_HOT = 30
MIN_ROWS_PER_SPLIT = 30


ORDER = "random order"  # stands for the time column of a table without one


def with_order(table: pd.DataFrame) -> pd.DataFrame:
    """Rows in a random order that is always the same, so that every experiment has the same split."""
    table = table.sample(frac=1, random_state=20240607).reset_index(drop=True)
    return table.assign(**{ORDER: pd.date_range("2000-01-01", periods=len(table), freq="min")})


def time_cuts(times: pd.Series, validation: float, holdout: float) -> tuple[int, int]:
    """First row of validation and of the holdout. Jobs and the EDA share it, so they never disagree.

    Cuts fall between timestamps, so that rows of one instant never straddle two splits.
    """
    ends = (1 - validation - holdout, 1 - holdout)
    first, second = (int(times.searchsorted(times.iloc[int(len(times) * c)])) for c in ends)
    return first, second


def earlier_periods(times: pd.Series, first: int, size: int, periods: int) -> list[slice]:
    """Validation periods before the main one, as long as it and with at least half as much to train on."""
    found, end = [], first
    while len(found) < periods - 1:
        start = int(times.searchsorted(times.iloc[max(end - size, 0)]))
        if start < max(size // 2, 2 * MIN_ROWS_PER_SPLIT) or end - start < MIN_ROWS_PER_SPLIT:
            break
        found.append(slice(start, end))
        end = start
    return found


def text_columns(table: pd.DataFrame) -> list[str]:
    return [c for c in table.columns if str(table[c].dtype) in ("object", "str", "string", "category")]


def calendar(times: pd.Series, parts) -> dict[str, np.ndarray]:
    found = {
        "hour": times.dt.hour,
        "weekday": times.dt.day_of_week,
        "weekend": (times.dt.day_of_week >= 5).astype(int),
        "month": times.dt.month,
        "day_of_year": times.dt.day_of_year,
    }
    return {f"calendar {name}": found[name].to_numpy(dtype="float64") for name in dict.fromkeys(parts)}


def series_codes(table: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """One number per series: rows that share the values of these columns."""
    if not columns:
        return np.zeros(len(table), dtype="int64")
    return table.groupby(columns, sort=False, dropna=False).ngroup().to_numpy()


def flat_runs(values: np.ndarray, series: np.ndarray) -> np.ndarray:
    """For each row, how many consecutive rows of its series hold the same value. Rows are in time order."""
    order = np.argsort(series, kind="stable")
    v, s = values[order], series[order]
    if not len(v):
        return np.zeros(0, dtype="int64")
    starts = np.r_[True, (v[1:] != v[:-1]) | (s[1:] != s[:-1])]
    run = np.cumsum(starts) - 1
    length = np.empty(len(v), dtype="int64")
    length[order] = np.bincount(run)[run]
    return length


def robust_distance(values: np.ndarray, series: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Distance to the median of the series, in robust deviations of its training rows."""
    known = pd.Series(np.where(train, values, np.nan))
    middle = known.groupby(series).transform("median")
    spread = (known - middle).abs().groupby(series).transform("median") * 1.4826
    return (np.abs(values - middle) / spread.where(spread > 0)).fillna(0).to_numpy()


def rows_to_drop(y: np.ndarray, series: np.ndarray, train: np.ndarray, p: Params) -> dict[str, np.ndarray]:
    """Training rows that the cleaning removes, by reason."""
    found = {}
    if p.drop_zero_runs or p.drop_flat_runs:
        # Only training rows count: what comes later must not decide what is cleaned.
        length = np.zeros(len(y), dtype="int64")
        length[train] = flat_runs(y[train], series[train])
        if p.drop_zero_runs:
            found["zero runs"] = train & (y == 0) & (length >= p.drop_zero_runs)
        if p.drop_flat_runs:
            found["flat runs"] = train & (length >= p.drop_flat_runs)
    if p.drop_outliers:
        found["outliers"] = train & (robust_distance(y, series, train) > p.drop_outliers)
    return found


def _group_key(name: str, table: pd.DataFrame, dates: dict, train: np.ndarray) -> np.ndarray:
    """Codes to group by a column: its values, or its training deciles when it has many."""
    if name in CALENDAR:
        return dates[f"calendar {name}"].astype("int64")
    column = table[name]
    if pd.api.types.is_numeric_dtype(column) and column[train].nunique() > MANY:
        edges = np.unique(
            np.nanquantile(column[train].to_numpy("float64"), np.linspace(0, 1, BINS + 1)[1:-1])
        )
        codes = np.searchsorted(edges, column.to_numpy("float64"))
        return np.where(column.isna(), -1, codes)
    return pd.factorize(column)[0]


def _encode(codes: np.ndarray, y: np.ndarray, use: np.ndarray, stat: str) -> np.ndarray:
    """The statistic of the target in the group of each row, from the rows in `use`."""
    values = pd.Series(np.where(use, (y == 0).astype(float) if stat == "zero_share" else y, np.nan))
    groups = values.groupby(codes)
    if stat in ("mean", "zero_share"):
        overall = values.mean()
        total, count = groups.transform("sum"), groups.transform("count")
        return ((total + SMOOTHING * overall) / (count + SMOOTHING)).to_numpy()
    return groups.transform(stat).to_numpy()


def history(
    p: Params,
    table: pd.DataFrame,
    dates: dict,
    series: np.ndarray,
    y: np.ndarray,
    train: np.ndarray,
    use: np.ndarray,
) -> dict[str, np.ndarray]:
    """Usual target in the groups of a row. Training rows get it from the other blocks of time."""
    found = {}
    position = np.flatnonzero(train)
    block = np.full(len(y), -1)
    block[position] = np.minimum(np.arange(len(position)) * BLOCKS // max(len(position), 1), BLOCKS - 1)
    for item in p.history:
        keys = [series] if item.per_series else []
        keys += [_group_key(name, table, dates, train) for name in item.by]
        codes = (
            pd.DataFrame(dict(enumerate(keys)))
            .groupby(list(range(len(keys))), sort=False)
            .ngroup()
            .to_numpy()
        )
        values = np.array(_encode(codes, y, use, item.stat))  # a copy that can be written
        for number in range(BLOCKS):
            here = block == number
            values[here] = _encode(codes, y, use & ~here, item.stat)[here]
        where = " x ".join((["series"] if item.per_series else []) + item.by)
        found[f"history {item.stat} by {where}"] = values
    return found


def impute(x: pd.DataFrame, series: np.ndarray, train: np.ndarray, how: str) -> pd.DataFrame:
    """Fills gaps with the past of the series or with training medians, never with the future."""
    if how == "none" or not x.isna().any().any():
        return x
    gaps = [c for c in x.columns if x[c].isna().any()]
    filled = x[gaps]
    if how == "forward_fill":
        filled = filled.groupby(series).ffill()
    elif how == "series_median":
        filled = filled.fillna(
            filled.where(pd.Series(train, index=x.index)).groupby(series).transform("median")
        )
    return x.assign(**filled.fillna(x.loc[train, gaps].median()))


def with_past(
    x: pd.DataFrame, y: np.ndarray, use: np.ndarray, series: np.ndarray | None, p: Params
) -> pd.DataFrame:
    """Add past values of the features that matter most in training. Rows are already in time order."""
    if not (p.lags or p.rolling_windows):
        return x
    if p.past_of:
        top = x[[c for c in x.columns if c in p.past_of]]
    else:
        with np.errstate(invalid="ignore", divide="ignore"):
            related = x[use].corrwith(pd.Series(y, index=x.index)[use]).abs()
        top = x[related.dropna().nlargest(p.top_features).index]
    if top.empty:
        return x
    windows = dict.fromkeys(p.rolling_windows)
    if series is None:
        added = [top.shift(n).add_suffix(f" lag {n}") for n in dict.fromkeys(p.lags)]
        added += [top.rolling(n, min_periods=1).mean().add_suffix(f" mean {n}") for n in windows]
    else:
        groups = top.groupby(series)
        added = [groups.shift(n).add_suffix(f" lag {n}") for n in dict.fromkeys(p.lags)]
        for n in windows:
            mean = groups.rolling(n, min_periods=1).mean().reset_index(level=0, drop=True)
            added.append(mean.reindex(x.index).add_suffix(f" mean {n}"))
    return pd.concat([x, *added], axis=1)


def categories(
    table: pd.DataFrame, names: list[str], train: np.ndarray, one_hot: bool
) -> dict[str, np.ndarray]:
    """Codes of the levels seen in training, most frequent first; a new level is missing."""
    found = {}
    for name in names:
        levels = table.loc[train, name].value_counts().index
        codes = pd.Index(levels).get_indexer(table[name]).astype("float64")
        if one_hot and len(levels) <= MAX_ONE_HOT:
            found |= {f"{name} is level {i + 1}": (codes == i).astype("float64") for i in range(len(levels))}
        elif not one_hot:
            found[name] = np.where(codes < 0, np.nan, codes)
    return found


def level_names(column: pd.Series) -> dict:
    """How a value is called outside the data: numbers as they are, texts only by their rank in frequency."""
    if pd.api.types.is_numeric_dtype(column):
        return {v: f"{v:g}" for v in column.dropna().unique()}
    return {v: f"level {n + 1}" for n, v in enumerate(column.value_counts().index)}


def worst_series(
    table: pd.DataFrame,
    keys: list[str],
    series: np.ndarray,
    y: np.ndarray,
    error: np.ndarray,
    train: np.ndarray,
    labels: tuple[str, str] = ("training", "validation"),
) -> list[dict]:
    """The series with most of the squared error after training. `error`: nan where unused."""
    squared = pd.Series(error**2).groupby(series).sum().sort_values(ascending=False)
    total = squared.sum()
    if not total:
        return []
    names = {key: level_names(table[key]) for key in keys}
    later, found = ~np.isnan(error), []

    def facts(rows: np.ndarray) -> dict:
        values = y[rows]
        if not len(values):
            return {"rows": 0}
        return {
            "rows": len(values),
            "mean": round(float(values.mean()), 3),
            "std": round(float(values.std()), 3),
            "zeros": round(float((values == 0).mean()), 3),
        }

    for code in squared.index[:6]:
        rows = series == code
        first = int(np.flatnonzero(rows)[0])
        found.append(
            {
                "series": {key: names[key].get(table[key].iloc[first]) for key in keys},
                "share_of_squared_error": round(float(squared[code] / total), 3),
                labels[0]: facts(rows & train),
                labels[1]: facts(rows & later),
                "bias": round(float(np.nanmean(error[rows & later])), 3),
            }
        )
    return found


def matches(name: str, patterns: list[str]) -> bool:
    return any(name == x or fnmatchcase(name, x) for x in patterns)


def unknown_columns(p: Params, columns: list[str]) -> list[str]:
    """Names in the parameters that the table does not have."""
    asked = [
        *([p.separate_by] if p.separate_by else []),
        *p.series,
        *p.categorical,
        *p.log_features,
        *p.past_of,
    ]
    asked += [name for item in p.history for name in item.by if name not in CALENDAR]
    asked += [name for pair in p.interactions for name in pair]
    known = {*columns, *(f"calendar {name}" for name in p.calendar)}
    return sorted({name for name in asked if name not in known})
