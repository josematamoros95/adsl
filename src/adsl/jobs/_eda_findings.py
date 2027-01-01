"""What the EDA points out about the inputs: frozen signals, outliers, signals ahead and possible leakage.

Every function receives training rows only, in time order; table_profile cuts the rest off before.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from adsl.eda import MAX_LAG, TOP, Lead
from adsl.eda_analysis import _leads
from adsl.jobs import _tabular_features as build

MAX_INPUTS = 60  # looked at one by one
LEAD_ROWS = 200_000  # the latest ones, to look for delays
FAR = 10  # robust deviations from which a value is an outlier
CLEARLY = 0.05  # how much a delay must add to the correlation to be worth telling
SAME = 0.98  # correlation from which an input may be the target itself


def _short(value: float) -> float:
    return float(f"{value:.4g}")


def frozen(x: pd.DataFrame, times: pd.Series, series: np.ndarray, several: bool) -> list[dict]:
    """Inputs that stop changing and stay so until the end of training, in some series at least."""
    found = []
    for name in x.columns[:MAX_INPUTS]:
        present = np.flatnonzero(x[name].notna())
        if not len(present):
            continue
        codes = pd.factorize(series[present])[0]
        length = build.flat_runs(x[name].to_numpy()[present], codes)
        last = pd.Series(np.arange(len(codes))).groupby(codes).last().to_numpy()
        size = np.bincount(codes)
        # An attribute of a series never changes at all: that is not a sensor that stopped.
        stuck = (length[last] >= np.maximum(24, size // 20)) & (length[last] < size)
        if not stuck.any():
            continue
        if several:
            found.append({"column": name, "series_affected": int(stuck.sum()), "of": len(size)})
        else:
            start = present[len(present) - length[last[0]]]
            found.append({"column": name, "since": f"{times.iloc[start]:%Y-%m-%d %H:%M}"})
    return found[:TOP]


def outliers(x: pd.DataFrame, series: np.ndarray) -> list[dict]:
    """Inputs with values very far from the median of their series."""
    everything, found = np.ones(len(x), dtype=bool), []
    for name in x.columns[:MAX_INPUTS]:
        share = float((build.robust_distance(x[name].to_numpy(), series, everything) > FAR).mean())
        if share:
            found.append({"column": name, "share_of_rows": _short(share)})
    return sorted(found, key=lambda item: -item["share_of_rows"])[:TOP]


def _leads_by_rows(x: pd.DataFrame, y: pd.Series, series: np.ndarray) -> list[Lead]:
    """The same as _leads inside each series, where a step is a row."""
    inside = x - x.groupby(series).transform("mean")
    base = y - y.groupby(series).transform("mean")
    with np.errstate(invalid="ignore", divide="ignore"):
        lags = [inside.groupby(series).shift(n).corrwith(base) for n in range(MAX_LAG + 1)]
    table = pd.concat(lags, axis=1).dropna(how="all")
    return [
        Lead(name=name, now=float(np.nan_to_num(row[0])), best=float(row[n]), steps_ahead=int(n))
        for name, row in table.iterrows()
        for n in [row.abs().idxmax()]
    ]


def ahead(x: pd.DataFrame, y: pd.Series, times: pd.Series, series: np.ndarray, several: bool) -> list[dict]:
    """Inputs that follow the target better some steps before it than at the same instant."""
    x, y, times = (v.iloc[-LEAD_ROWS:].reset_index(drop=True) for v in (x.iloc[:, :MAX_INPUTS], y, times))
    steps = times.drop_duplicates().diff().dt.total_seconds().dropna()
    if x.empty or steps.empty:
        return []
    step, span = float(steps.median()), (times.iloc[-1] - times.iloc[0]).total_seconds()
    if several or span / step > 5 * len(x):  # with such gaps, a regular grid would be mostly empty
        leads = _leads_by_rows(x, y, series[-LEAD_ROWS:])
    else:
        leads = _leads(x.assign(**{y.name: y}), times, list(x.columns), y.name, step)
    chance = 4 / len(x) ** 0.5  # what the best of many delays of pure noise may reach
    clear = [v for v in leads if v.steps_ahead and abs(v.best) > max(chance, abs(v.now) + CLEARLY)]
    return [
        {
            "column": v.name,
            "same_instant": _short(v.now),
            "best": _short(v.best),
            "steps_before": v.steps_ahead,
        }
        for v in sorted(clear, key=lambda v: -abs(v.best))[:TOP]
    ]


def leakage(target: str, names: list[str], strength: dict[str, float]) -> list[dict]:
    """Inputs that may not be known before the target, or may be the target itself."""
    found = {n: "named after the target" for n in names if n.startswith(target)}
    for name, value in strength.items():
        if value > SAME:
            found.setdefault(name, f"alone it follows the target ({value:.3f})")
    return [{"column": n, "reason": reason} for n, reason in found.items()][:TOP]
