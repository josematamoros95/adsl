"""The training behind tabular_regression, apart so that listing the job does not load scikit-learn."""

from __future__ import annotations

import json
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from adsl.contracts.result import Diagnostics, FeatureImportance
from adsl.execution.job_types import JobContext, JobOutput
from adsl.jobs.data_quality import quality_warnings

if TYPE_CHECKING:
    from adsl.jobs.tabular_regression import Params

MIN_ROWS_PER_SPLIT = 30
MAX_PERMUTED = 200  # features examined for importance
SHOWN = 15


def _scores(y, predicted) -> dict[str, float]:
    return {
        "rmse": float(root_mean_squared_error(y, predicted)),
        "mae": float(mean_absolute_error(y, predicted)),
        "r2": float(r2_score(y, predicted)),
    }


def _load(ctx: JobContext) -> pd.DataFrame:
    if not ctx.datasets:
        raise ValueError("no dataset given")
    return pd.concat([pd.read_parquet(path) for path in ctx.datasets], ignore_index=True)


def _with_history(x: pd.DataFrame, y: np.ndarray, train: slice, p: Params) -> pd.DataFrame:
    """Add past values of the features that matter most in training. Rows are already in time order."""
    if not (p.lags or p.rolling_windows):
        return x
    with np.errstate(invalid="ignore", divide="ignore"):
        related = x.iloc[train].corrwith(pd.Series(y[train], index=x.index[train])).abs()
    top = x[related.dropna().nlargest(p.top_features).index]
    added = [top.shift(n).add_suffix(f" lag {n}") for n in dict.fromkeys(p.lags)]
    windows = dict.fromkeys(p.rolling_windows)
    added += [top.rolling(n, min_periods=1).mean().add_suffix(f" mean {n}") for n in windows]
    return pd.concat([x, *added], axis=1)


def _model(p: Params, seed: int):
    if p.model == "random_forest":
        return RandomForestRegressor(
            n_estimators=p.n_estimators, max_depth=p.max_depth, random_state=seed, n_jobs=1
        )
    if p.model == "ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=p.ridge_alpha))
    return HistGradientBoostingRegressor(
        max_iter=p.n_estimators,
        max_depth=p.max_depth,
        learning_rate=p.learning_rate,
        early_stopping=False,
        random_state=seed,
    )


def _importance(
    model, x: pd.DataFrame, y: np.ndarray, names: list[str], seed: int
) -> list[tuple[str, float]]:
    """How much r2 falls when one column is shuffled, largest first."""
    rng = np.random.default_rng(seed)
    base = r2_score(y, model.predict(x))
    shuffled, found = x.copy(), []
    for name in names:
        shuffled[name] = rng.permutation(x[name].to_numpy())
        found.append((name, float(base - r2_score(y, model.predict(shuffled)))))
        shuffled[name] = x[name]
    return sorted(found, key=lambda item: -item[1])


def _leakage_warnings(
    x: pd.DataFrame, y: np.ndarray, ranked: list[tuple[str, float]], target: str
) -> list[str]:
    warnings = []
    # Set points, limits and filtered copies of a tag are usually named after it.
    named = [name for name in x.columns if name.startswith(target)]
    if named:
        warnings.append(
            f"possible leakage: {', '.join(named[:5])}, named after the target; "
            "exclude unless known before it"
        )
    together = x.corrwith(pd.Series(y, index=x.index)).abs()
    for name in together[together > 0.98].index[:5]:
        warnings.append(
            f"possible leakage: {name} alone follows the target (correlation {together[name]:.3f})"
        )
    total = sum(max(drop, 0) for _, drop in ranked)
    if ranked and ranked[0][1] > 0.2 and ranked[0][1] > 0.5 * total:
        warnings.append(
            f"possible leakage: the model rests on {ranked[0][0]}; check it is known before the target"
        )
    return warnings


def _error_analysis(x: pd.DataFrame, y: np.ndarray, predicted: np.ndarray, train: slice, part: slice) -> str:
    """Where the model fails on validation data: when, at which level, by an offset, and what moved."""
    actual, error = y[part], predicted - y[part]
    quarters = [np.abs(chunk).mean() for chunk in np.array_split(error, 4)]
    levels = np.array_split(np.abs(error)[np.argsort(actual, kind="stable")], 3)
    offset = float(error.mean())
    found = (
        "mean absolute error by quarter of the validation period "
        + ", ".join(f"{q:.3g}" for q in quarters)
        + ", "
        + ", ".join(
            f"{k} target {v.mean():.3g}" for k, v in zip(("low", "middle", "high"), levels, strict=True)
        )
        + f"; on average it predicts {abs(offset):.3g} too {'high' if offset > 0 else 'low'}"
        + f", r2 would be {r2_score(actual, predicted - offset):.3g} without that offset"
    )
    spread = x.iloc[train].std()
    moved = ((x.iloc[part].mean() - x.iloc[train].mean()) / spread.where(spread > 0)).dropna()
    top = moved[moved.abs().sort_values(ascending=False).index][:5]
    top = top[top.abs() >= 1]
    if len(top):
        listed = ", ".join(f"{name} {shift:+.1f}" for name, shift in top.items())
        found += f"; inputs that moved most since training, in standard deviations: {listed}"
    return found


def fit(ctx: JobContext) -> JobOutput:
    p = ctx.params
    table = _load(ctx)
    missing = [name for name in (p.target, p.time_column) if name not in table.columns]
    if missing:
        raise ValueError(f"columns not in the table: {missing}")
    warnings = quality_warnings(table, p.target, p.time_column)
    table = table.dropna(subset=[p.target, p.time_column])
    table = table.sort_values(p.time_column, kind="stable").reset_index(drop=True)

    features = [
        name
        for name in table.select_dtypes(include=["number", "bool"]).columns
        if name not in (p.target, p.time_column) and not any(fnmatchcase(name, x) for x in p.exclude)
    ]
    x = table[features].astype("float64").replace([np.inf, -np.inf], np.nan)
    y = table[p.target].to_numpy(dtype="float64")

    # Cuts fall between timestamps, so that rows of one instant never straddle two splits.
    times = table[p.time_column]
    cuts = [1 - p.validation_fraction - p.holdout_fraction, 1 - p.holdout_fraction]
    first, second = (int(times.searchsorted(times.iloc[int(len(table) * c)])) for c in cuts)
    train, validation, holdout = slice(0, first), slice(first, second), slice(second, len(table))
    sizes = [first, second - first, len(table) - second]
    if min(sizes) < MIN_ROWS_PER_SPLIT:
        raise ValueError(f"too few rows per split {sizes}; each needs {MIN_ROWS_PER_SPLIT}")
    for label, part in (("validation", validation), ("holdout", holdout)):
        if np.ptp(y[part]) == 0:  # a frozen sensor: r2 and the verdict would mean nothing
            raise ValueError(f"{p.target} is constant in the {label} period")
    train = slice(first - max(MIN_ROWS_PER_SPLIT, int(first * p.recent_fraction)), first)
    missing_share = x.iloc[train].isna().mean()
    features = [name for name in features if missing_share[name] < 1 and missing_share[name] <= p.max_missing]
    if not features:
        raise ValueError("no usable numeric feature columns")
    x = _with_history(x[features], y, train, p)
    x = x.loc[:, x.iloc[train].notna().any()]

    model = _model(p, ctx.seed)
    model.fit(x.iloc[train], y[train])

    # Process data is autocorrelated: repeating the last value is often far better than the mean.
    baselines = {
        "training mean": np.full(len(y), y[train].mean()),
        "previous value": np.concatenate([y[:1], y[:-1]]),
    }
    if not p.previous_value_known:
        del baselines["previous value"]
    best = min(baselines, key=lambda k: root_mean_squared_error(y[validation], baselines[k][validation]))

    predicted = model.predict(x.iloc[validation])
    metrics = _scores(y[validation], predicted)
    metrics |= {f"baseline_{k}": v for k, v in _scores(y[validation], baselines[best][validation]).items()}
    metrics |= {f"train_{k}": v for k, v in _scores(y[train], model.predict(x.iloc[train])).items()}
    if ctx.score_holdout:
        scores = _scores(y[holdout], model.predict(x.iloc[holdout]))
        metrics |= {f"holdout_{k}": v for k, v in scores.items()}

    pd.DataFrame(
        {p.time_column: times.iloc[validation], "actual": y[validation], "predicted": predicted}
    ).to_csv(ctx.work_dir / "validation_predictions.csv", index=False)
    (ctx.work_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with np.errstate(invalid="ignore", divide="ignore"):  # constant columns have no correlation
        examined = (
            x.iloc[train]
            .corrwith(pd.Series(y[train], index=x.index[train]))
            .abs()
            .fillna(0)
            .nlargest(MAX_PERMUTED)
            .index
        )
        ranked = _importance(model, x.iloc[validation], y[validation], list(examined), ctx.seed)
        warnings = _leakage_warnings(x.iloc[validation], y[validation], ranked, p.target) + warnings
    diagnostics = Diagnostics(
        importance=[FeatureImportance(feature=n, importance=d) for n, d in ranked[:SHOWN]],
        warnings=warnings[:30],
    )
    (ctx.work_dir / "diagnostics.json").write_text(diagnostics.model_dump_json(indent=2), encoding="utf-8")
    return JobOutput(
        metrics=metrics,
        artifacts=["validation_predictions.csv", "metrics.json", "diagnostics.json"],
        summary=(
            f"{p.model} on {train.stop - train.start} train / {sizes[1]} validation / "
            f"{sizes[2]} holdout rows, "
            f"{x.shape[1]} features; baseline: {best}; error analysis: "
            + _error_analysis(x, y, predicted, train, validation)
            + "".join(f"; warning: {w}" for w in warnings)
        ),
    )
