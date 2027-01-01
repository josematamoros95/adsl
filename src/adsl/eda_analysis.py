"""Builds the exploration of a table. Apart from eda.py so that the dashboard does not load pandas."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from adsl.eda import (
    MAX_LAG,
    SERIES_POINTS,
    SPLITS,
    TOP,
    Column,
    Drift,
    EdaReport,
    Exclusion,
    Lead,
    Point,
)
from adsl.jobs._tabular_features import time_cuts
from adsl.jobs.data_quality import quality_warnings


def _number(value) -> float | None:
    return float(value) if pd.notna(value) and np.isfinite(value) else None


def _frozen_since(times: pd.Series, values: pd.Series) -> str | None:
    """Date from which a column has not changed, if that covers a relevant part of the table."""
    present = values.dropna()
    if present.empty:
        return None
    different = np.flatnonzero(present.to_numpy() != present.iloc[-1])
    start = int(different[-1]) + 1 if len(different) else 0
    if len(present) - start < max(24, len(values) // 20):
        return None
    return f"{times[present.index[start]]:%Y-%m-%d}"


def _columns(table: pd.DataFrame, times: pd.Series, numeric: list[str]) -> list[Column]:
    return [
        Column(
            name=name,
            missing=float(table[name].isna().mean()),
            minimum=_number(table[name].min()),
            median=_number(table[name].median()),
            maximum=_number(table[name].max()),
            distinct=int(table[name].nunique()),
            frozen_since=_frozen_since(times, table[name]),
        )
        for name in numeric
    ]


def _series(times: pd.Series, values: pd.Series) -> list[Point]:
    """The target in equal time buckets; a bucket without data stays empty, so gaps show."""
    seconds = (times - times.iloc[0]).dt.total_seconds()
    width = max(seconds.iloc[-1] / SERIES_POINTS, 1.0)
    bucket = (seconds // width).astype(int).clip(upper=SERIES_POINTS - 1)
    grouped = values.groupby(bucket).agg(["min", "mean", "max"]).reindex(range(int(bucket.max()) + 1))
    return [
        Point(
            at=f"{times.iloc[0] + pd.Timedelta(seconds=i * width):%Y-%m-%d %H:%M}",
            low=_number(row["min"]),
            mean=_number(row["mean"]),
            high=_number(row["max"]),
        )
        for i, row in grouped.iterrows()
    ]


def _drift(table: pd.DataFrame, numeric: list[str], cuts: list[int]) -> list[Drift]:
    parts = [table[numeric].iloc[a:b] for a, b in ((0, cuts[0]), (cuts[0], cuts[1]), (cuts[1], len(table)))]
    means = [part.mean() for part in parts]
    spread = parts[0].std()
    shift = ((means[2] - means[0]) / spread.where(spread > 0)).dropna()
    return [
        Drift(
            name=name,
            train=float(means[0][name]),
            validation=float(means[1][name]),
            holdout=float(means[2][name]),
            shift=float(shift[name]),
        )
        for name in shift.abs().sort_values(ascending=False).head(TOP).index
        if pd.notna(means[1][name])
    ]


def _leads(
    train: pd.DataFrame, times: pd.Series, features: list[str], target: str, step: float
) -> list[Lead]:
    """Correlation of each column, shifted back in time, with the target."""
    position = ((times - times.iloc[0]).dt.total_seconds() / step).round().astype(int)
    grid = train[[*features, target]].set_axis(position, axis=0)
    grid = grid[~grid.index.duplicated(keep="last")].reindex(range(position.iloc[-1] + 1))
    lags = []
    with np.errstate(invalid="ignore", divide="ignore"):  # constant columns have no correlation
        for lag in range(MAX_LAG + 1):
            lags.append(grid[features].shift(lag).corrwith(grid[target]))
    table = pd.concat(lags, axis=1).replace([np.inf, -np.inf], np.nan)
    strength = table.abs().max(axis=1).dropna().sort_values(ascending=False)
    found = []
    for name in strength.head(TOP).index:
        row = table.loc[name]
        ahead = int(row.abs().idxmax())
        found.append(
            Lead(name=name, now=float(np.nan_to_num(row[0])), best=float(row[ahead]), steps_ahead=ahead)
        )
    return found


def _leakage(columns: list[Column], leads: list[Lead], target: str) -> list[Exclusion]:
    """Columns that should not be features unless they are known before the target."""
    reasons = {
        c.name: "named after the target" for c in columns if c.name != target and c.name.startswith(target)
    }
    for lead in leads:
        if abs(lead.now) > 0.98:
            reasons.setdefault(lead.name, "follows the target at the same instant (possible leakage)")
    return [Exclusion(name=name, reason=reason) for name, reason in reasons.items()]


def _unused(table: pd.DataFrame, columns: list[Column], target: str, cut: int) -> list[Exclusion]:
    """Columns that say little. Harmless to leave in, so they are not part of the suggested list."""
    found = []
    for column in columns:
        if column.name == target or column.name.startswith(target):
            continue
        if column.missing > 0.5:
            found.append(Exclusion(name=column.name, reason="more than half empty"))
        elif table[column.name].iloc[cut:].nunique() <= 1:
            found.append(Exclusion(name=column.name, reason="does not change after the training period"))
    return found


def analyze(table: pd.DataFrame, target: str, time_column: str, created: datetime) -> EdaReport:
    missing = [c for c in (target, time_column) if c not in table.columns]
    if missing:
        raise ValueError(f"columns not in the table: {missing}")
    warnings = quality_warnings(table, target, time_column)
    table = table.assign(**{time_column: pd.to_datetime(table[time_column], errors="coerce")})
    table = table.dropna(subset=[time_column]).sort_values(time_column, kind="stable").reset_index(drop=True)
    numeric = [c for c in table.select_dtypes(include=["number", "bool"]).columns if c != time_column]
    if target not in numeric:
        raise ValueError(f"{target} is not numeric")
    if len(table) < 100:
        raise ValueError("at least 100 rows are needed")
    table = table[[time_column, *numeric]].astype({c: "float64" for c in numeric})
    table[numeric] = table[numeric].replace([np.inf, -np.inf], np.nan)
    times = table[time_column]
    known = times[table[target].notna()]  # the job only splits the rows that have a target
    cuts = [int(times.searchsorted(known.iloc[c])) for c in time_cuts(known.reset_index(drop=True), *SPLITS)]
    steps = times.drop_duplicates().diff().dt.total_seconds().dropna()
    step = float(steps.median())
    features = [c for c in numeric if c != target]
    leads = _leads(table.iloc[: cuts[0]], times.iloc[: cuts[0]], features, target, step)
    columns = _columns(table, times, numeric)
    with np.errstate(invalid="ignore", divide="ignore"):
        previous = table[target].corr(table[target].shift(1))
    return EdaReport(
        created=created.isoformat(timespec="seconds"),
        target=target,
        time_column=time_column,
        rows=len(table),
        columns_total=len(numeric),
        start=f"{times.iloc[0]:%Y-%m-%d %H:%M}",
        end=f"{times.iloc[-1]:%Y-%m-%d %H:%M}",
        step_seconds=step,
        splits=[f"{times.iloc[c]:%Y-%m-%d %H:%M}" for c in cuts],
        previous_value_correlation=_number(previous),
        warnings=warnings,
        series=_series(times, table[target]),
        drift=_drift(table, numeric, cuts),
        leads=leads,
        exclude=_leakage(columns, leads, target),
        unused=_unused(table, columns, target, cuts[0]),
        columns=columns,
    )
