"""Plain-language warnings about a time-stamped table, before or while it is modelled."""

from __future__ import annotations

import numpy as np
import pandas as pd

MAX_NAMES = 5


def _names(names: list[str]) -> str:
    more = f" and {len(names) - MAX_NAMES} more" if len(names) > MAX_NAMES else ""
    return ", ".join(names[:MAX_NAMES]) + more


def quality_warnings(
    table: pd.DataFrame, target: str | None = None, time_column: str | None = None
) -> list[str]:
    warnings = []
    if time_column:
        times = pd.to_datetime(table[time_column], errors="coerce")
        table = table.assign(**{time_column: times}).dropna(subset=[time_column])
        table = table.sort_values(time_column, kind="stable").reset_index(drop=True)
        repeated = int(table[time_column].duplicated().sum())
        if repeated:
            warnings.append(f"{repeated} rows repeat a timestamp")
        steps = table[time_column].drop_duplicates().diff().dropna()
        if len(steps):
            gaps = steps[steps > 5 * steps.median()]
            if len(gaps):
                warnings.append(f"{len(gaps)} gaps in time; the longest lasts {gaps.max()}")
    if target:
        warnings += _target_warnings(table, target, time_column)

    numeric = table.select_dtypes("number").drop(columns=[c for c in (target,) if c], errors="ignore")
    if len(numeric):
        sparse = [c for c in numeric if numeric[c].isna().mean() > 0.5]
        if sparse:
            warnings.append(f"{len(sparse)} columns are more than half empty: {_names(sparse)}")
        tail = numeric.iloc[int(len(numeric) * 0.6) :]
        frozen = [c for c in numeric if c not in sparse and tail[c].nunique() <= 1]
        if frozen:
            warnings.append(f"{len(frozen)} columns never change in the last 40% of rows: {_names(frozen)}")
    return warnings


def _target_warnings(table: pd.DataFrame, target: str, time_column: str | None) -> list[str]:
    warnings = []
    missing = table[target].isna().mean()
    if missing > 0.05:
        warnings.append(f"{target} is empty in {missing:.0%} of rows")
    values = table.dropna(subset=[target])
    if values.empty:
        return warnings
    series = values[target]
    run = series.ne(series.shift()).cumsum()
    longest = run.value_counts()
    if longest.iloc[0] >= max(24, len(series) // 20):
        stretch = values[run == longest.index[0]]
        when = ""
        if time_column:
            first, last = stretch[time_column].iloc[0], stretch[time_column].iloc[-1]
            when = f" from {first:%Y-%m-%d} to {last:%Y-%m-%d}"
        warnings.append(
            f"{target} keeps the value {series[stretch.index[0]]:.6g} for {len(stretch)} rows{when} "
            "(frozen sensor or stopped process?)"
        )
    if pd.api.types.is_numeric_dtype(series):
        spread = (series - series.median()).abs().median() * 1.4826
        if spread > 0:
            odd = int((np.abs(series - series.median()) > 10 * spread).sum())
            if odd:
                warnings.append(f"{target} has {odd} values far outside its usual range")
    return warnings
