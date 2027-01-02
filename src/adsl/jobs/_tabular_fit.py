"""The training behind tabular_regression, apart so that listing the job does not load scikit-learn."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from adsl.contracts.result import Diagnostics, FeatureImportance
from adsl.execution.job_types import JobContext, JobOutput
from adsl.jobs import _tabular_features as build
from adsl.jobs._tabular_features import MIN_ROWS_PER_SPLIT
from adsl.jobs.data_quality import quality_warnings

if TYPE_CHECKING:
    from adsl.jobs.tabular_regression import Params

MAX_PERMUTED = 200  # features examined for importance
SHOWN = 15
MAX_GROUPS = 12  # models of separate_by
IMPORTANCE_ROWS = 20000  # validation rows used to rank the features
FOREST_ROWS = 50000  # each tree of a forest sees at most this many
GRID_ROWS = 60000  # rows to fit, and to judge, each combination of a grid
INNER_SHARE = 0.25  # of the training period, its end, to choose hyperparameters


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


def _model(p: Params, seed: int, rows: int, categorical: list[bool] | None = None):
    if p.model in ("random_forest", "extra_trees"):
        kind = RandomForestRegressor if p.model == "random_forest" else ExtraTreesRegressor
        return kind(
            n_estimators=p.n_estimators,
            max_depth=p.max_depth,
            min_samples_leaf=p.min_samples_leaf or 1,
            max_features=p.max_features,
            bootstrap=True,
            max_samples=FOREST_ROWS if rows > FOREST_ROWS else None,
            random_state=seed,
            n_jobs=int(os.environ.get("OMP_NUM_THREADS", "1")),
        )
    if p.model == "ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=p.ridge_alpha))
    return HistGradientBoostingRegressor(
        max_iter=p.n_estimators,
        max_depth=p.max_depth,
        learning_rate=p.learning_rate,
        min_samples_leaf=p.min_samples_leaf or 20,
        l2_regularization=p.l2,
        categorical_features=categorical if categorical and any(categorical) else None,
        early_stopping=False,
        random_state=seed,
    )


class _PerGroup:
    """One model per group, and a common one for the groups with too few training rows."""

    def __init__(self, groups: np.ndarray, common, models: dict) -> None:
        self.groups, self.common, self.models = groups, common, models

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        groups, found = self.groups[x.index], np.empty(len(x))
        for group in np.unique(groups):
            rows = groups == group
            found[rows] = self.models.get(group, self.common).predict(x[rows])
        return found


def _fitted(p: Params, seed: int, x: pd.DataFrame, y: np.ndarray, rows, categorical, groups):
    """`x` keeps the row number as its index: that is how a row finds its group."""

    def one(some: np.ndarray):
        return _model(p, seed, len(some), categorical).fit(x.iloc[some], y[some])

    if groups is None:
        return one(rows)
    models = {
        group: one(rows[groups[rows] == group])
        for group in np.unique(groups[rows])
        if group >= 0 and (groups[rows] == group).sum() >= MIN_ROWS_PER_SPLIT
    }
    return _PerGroup(groups, one(rows), models)


def _search(p: Params, x: pd.DataFrame, y: np.ndarray, use, seed: int, categorical, groups, weeks=None):
    """Grid search inside training, on its end or on some of its weeks: validation only compares tracks."""
    options = p.combinations()
    if not options:
        return p, ""
    rows = np.flatnonzero(use)
    cut = int(len(rows) * (1 - INNER_SHARE))
    parts = [rows[:cut], rows[cut:]]
    if weeks is not None:
        judged = np.isin(weeks[rows], np.unique(weeks[rows])[:: int(1 / INNER_SHARE)])
        parts = [rows[~judged], rows[judged]]
    if min(map(len, parts)) < MIN_ROWS_PER_SPLIT:
        return p, "; grid search skipped: too few training rows"
    rng = np.random.default_rng(seed)
    fitted, judged = (
        np.sort(rng.choice(r, GRID_ROWS, replace=False)) if len(r) > GRID_ROWS else r for r in parts
    )
    fields = p.model_dump(exclude={"grid"})
    tried = []
    for values in options:
        candidate = type(p).model_validate(fields | values)
        model = _fitted(candidate, seed, x, y, fitted, categorical, groups)
        error = float(root_mean_squared_error(y[judged], model.predict(x.iloc[judged])))
        tried.append((error, len(tried), candidate, values))
    tried.sort(key=lambda t: t[:2])
    best, worst = tried[0], tried[-1]
    where = "the end" if weeks is None else "some weeks"
    return best[2], (
        f"; grid search of {len(tried)} on {where} of training: best {json.dumps(best[3])} "
        f"rmse {best[0]:.4g}, worst {json.dumps(worst[3])} rmse {worst[0]:.4g}"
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
    ours = ranked and ranked[0][0].startswith("history ")  # learned from training rows only
    if ranked and not ours and ranked[0][1] > 0.2 and ranked[0][1] > 0.5 * total:
        warnings.append(
            f"possible leakage: the model rests on {ranked[0][0]}; check it is known before the target"
        )
    return warnings


def _error_analysis(
    x: pd.DataFrame, y: np.ndarray, predicted: np.ndarray, train: np.ndarray, part: np.ndarray
) -> str:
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
    known = x[train]
    spread = known.std()
    moved = ((x.iloc[part].mean() - known.mean()) / spread.where(spread > 0)).dropna()
    top = moved[moved.abs().sort_values(ascending=False).index][:5]
    top = top[top.abs() >= 1]
    if len(top):
        listed = ", ".join(f"{name} {shift:+.1f}" for name, shift in top.items())
        found += f"; inputs that moved most since training, in standard deviations: {listed}"
    return found


def _concentration(p: Params, table: pd.DataFrame, error: np.ndarray, part, series: np.ndarray) -> str:
    """How unevenly the squared error falls on the series and on the groups of each category."""
    squared = pd.Series(error**2)
    total, found = squared.sum(), []
    if not total:
        return ""
    if p.series:
        per = squared.groupby(series[part]).sum().sort_values(ascending=False)
        worst = max(1, len(per) // 20)
        found.append(
            f"{per.head(worst).sum() / total:.0%} of the squared error is in {worst} of {len(per)} series"
        )
    for name in dict.fromkeys(n for n in (*p.categorical, *p.series) if table[n].nunique() <= 30):
        groups = squared.groupby(table[name].iloc[part].to_numpy()).agg(["sum", "size"])
        top = groups["sum"].idxmax()
        found.append(
            f"by {name}, one of {len(groups)} groups, {groups['size'][top] / len(squared):.0%} of the rows, "
            f"holds {groups['sum'][top] / total:.0%} of it"
        )
    return "".join(f"; {text}" for text in found[:4])


@dataclass
class _Trained:
    x: pd.DataFrame
    model: object
    use: np.ndarray
    train: np.ndarray
    cleaned: str
    searched: str


def train_on(p: Params, seed: int, table, x: pd.DataFrame, y, series, dates, rows) -> _Trained:
    """Clean, build the features, search and fit with these training rows, in time order, and no other."""
    kept = max(MIN_ROWS_PER_SPLIT, int(len(rows) * p.recent_fraction))
    features = list(x.columns)
    train = np.zeros(len(table), dtype=bool)
    train[rows[-kept:]] = True

    # Cleaning: training rows only.
    dropped = build.rows_to_drop(y, series, train, p)
    use = train.copy()
    for rows in dropped.values():
        use &= ~rows
    if use.sum() < MIN_ROWS_PER_SPLIT:
        raise ValueError(f"the cleaning leaves {int(use.sum())} training rows")
    cleaned = ", ".join(f"{int(rows.sum())} in {reason}" for reason, rows in dropped.items())

    # Features.
    missing_share = x[train].isna().mean()
    features = [name for name in features if missing_share[name] < 1 and missing_share[name] <= p.max_missing]
    x = build.impute(x[features], series, train, p.impute)
    x = build.apply_steps(x, series, train, p.steps)
    x = x.assign(**{name: dates[name] for name in (f"calendar {part}" for part in p.calendar)})
    created = {f"log {c}": np.log1p(x[c].clip(lower=0)) for c in p.log_features if c in x}
    created |= {f"{a} x {b}": x[a] * x[b] for a, b in p.interactions if a in x and b in x}
    x = x.assign(**created)
    x = build.with_past(x, y, use, series if p.series else None, p)
    coded = build.categories(table, p.categorical, train, one_hot=p.model == "ridge")
    x = x.assign(**coded, **build.history(p, table, dates, series, y, train, use))
    if p.features:
        x = x[[name for name in x.columns if build.matches(name, p.features)]]
    x = x.loc[:, x[use].notna().any()] if x.shape[1] else x
    if not x.shape[1]:
        raise ValueError("no usable numeric feature columns")
    # Boosting takes up to 255 levels as categories; with more, their codes are plain numbers.
    levels = [name in p.categorical and x.loc[use, name].nunique() <= 250 for name in x.columns]
    for name, is_category in zip(x.columns, levels, strict=True):
        if is_category:
            x[name] = x[name].where(x[name] < 250)

    groups = None
    if p.separate_by:
        groups = build.categories(table, [p.separate_by], train, one_hot=False)[p.separate_by]
        if np.nanmax(groups) >= MAX_GROUPS:
            raise ValueError(f"separate_by: {p.separate_by} has more than {MAX_GROUPS} levels")
        groups = np.where(np.isnan(groups), -1, groups).astype("int64")
    weeks = build.weeks(table[p.time_column]) if p.split == "weeks" else None
    chosen, searched = _search(p, x, y, use, seed, levels, groups, weeks)
    model = _fitted(chosen, seed, x, y, np.flatnonzero(use), levels, groups)
    return _Trained(x, model, use, train, cleaned, searched)


def _where_it_fails(
    p: Params, table: pd.DataFrame, y, predicted, series, main: _Trained, part, holdout
) -> dict:
    """Facts about the errors for the next proposals. Texts of the table are never named."""
    error = np.full(len(y), np.nan)
    error[part] = predicted - y[part]
    known = np.ones(len(y), dtype=bool)
    known[holdout] = False
    seen = table[known]
    frame = pd.DataFrame(
        {"e": error[part] ** 2, "month": table[p.time_column].iloc[part].dt.month.to_numpy()}
    )
    found = (
        {}
        if p.time_column == build.ORDER
        else {
            "rmse_by_month": {
                f"{m}": round(float(v**0.5), 3) for m, v in frame.groupby("month")["e"].mean().items()
            }
        }
    )
    for name in dict.fromkeys(n for n in (*p.categorical, *p.series) if seen[n].nunique() <= 30):
        labels = table[name].iloc[part].map(build.level_names(seen[name])).to_numpy()
        grouped = frame["e"].groupby(labels)
        found[f"by_{name}"] = {
            str(k): {
                "rmse": round(float(v**0.5), 3),
                "share_of_squared_error": round(float(t / frame["e"].sum()), 3),
            }
            for k, v, t in zip(grouped.mean().index, grouped.mean(), grouped.sum(), strict=True)
        }
    if p.series:
        found["worst_series"] = build.worst_series(
            seen, p.series, series[known], y[known], error[known], main.train[known]
        )
    return found


def inputs(p: Params, table: pd.DataFrame) -> pd.DataFrame:
    """The numeric columns that the parameters let a model see. ValueError if they ask for something else."""
    missing = [name for name in (p.target, p.time_column) if name not in table.columns]
    if missing:
        raise ValueError(f"columns not in the table: {missing}")
    if unknown := build.unknown_columns(p, list(table.columns)):
        raise ValueError(f"columns not in the table: {unknown}")

    def excluded(name: str) -> bool:
        return name in (p.target, p.time_column) or build.matches(name, p.exclude)

    if banned := [n for n in (*p.categorical, *(b for h in p.history for b in h.by)) if excluded(n)]:
        raise ValueError(f"excluded columns cannot be used: {banned}")
    features = [
        name
        for name in table.select_dtypes(include=["number", "bool"]).columns
        if not excluded(name) and name not in p.categorical
    ]
    if wrong := build.not_numeric(p.steps, features):
        raise ValueError(f"steps need numeric columns that are neither excluded nor categorical: {wrong}")
    return table[features].astype("float64").replace([np.inf, -np.inf], np.nan)


def target(p: Params, table: pd.DataFrame) -> np.ndarray:
    """In the scale of the models."""
    y = table[p.target].to_numpy(dtype="float64")
    if p.target_transform == "log1p":
        if (y < 0).any():
            raise ValueError(f"{p.target} has negative values: log1p does not apply")
        y = np.log1p(y)
    return y


def fit(ctx: JobContext) -> JobOutput:
    p = ctx.params
    given = _load(ctx)
    if p.time_column is None:
        given = build.with_order(given)
        p = p.model_copy(update={"time_column": build.ORDER, "previous_value_known": False})
    if missing := [name for name in (p.target, p.time_column) if name not in given.columns]:
        raise ValueError(f"columns not in the table: {missing}")
    table = given.dropna(subset=[p.target, p.time_column])
    table = table.sort_values(p.time_column, kind="stable").reset_index(drop=True)
    raw, y = inputs(p, table), target(p, table)

    times = table[p.time_column]
    training, validation, holdout = build.split_rows(times, p)
    sizes = [len(training), len(validation), len(holdout)]
    if min(sizes) < MIN_ROWS_PER_SPLIT:
        raise ValueError(f"too few rows per split {sizes}; each needs {MIN_ROWS_PER_SPLIT}")
    # The planner and the expert read these warnings, so they only speak of the training period.
    told = table.iloc[training] if p.split == "weeks" else given[given[p.time_column] < times[validation[0]]]
    warnings = quality_warnings(told, p.target, p.time_column)
    if p.split == "weeks":  # the hidden weeks are not gaps of the data
        warnings = [w for w in warnings if "gaps in time" not in w]
    for label, part in (("validation", validation), ("holdout", holdout)):
        if np.ptp(y[part]) == 0:  # a frozen sensor: r2 and the verdict would mean nothing
            raise ValueError(f"{p.target} is constant in the {label} period")
    series = build.series_codes(table, p.series)
    dates = build.calendar(times, build.CALENDAR) if p.calendar or p.history else {}

    def trained(rows: np.ndarray) -> _Trained:
        return train_on(p, ctx.seed, table, raw, y, series, dates, rows)

    main = trained(training)
    x, model, use, train = main.x, main.model, main.use, main.train

    # Process data is autocorrelated: repeating the last value is often far better than the mean.
    baselines = {"training mean": np.full(len(y), y[train].mean())}
    known_before = p.previous_value_known and p.split == "time"  # other weeks lie in between
    if known_before:
        previous = pd.Series(y).groupby(series).shift(1)
        baselines["previous value"] = previous.fillna(pd.Series(y)).to_numpy()
    best = min(baselines, key=lambda k: root_mean_squared_error(y[validation], baselines[k][validation]))

    predicted = model.predict(x.iloc[validation])
    metrics = _scores(y[validation], predicted)
    metrics |= {f"baseline_{k}": v for k, v in _scores(y[validation], baselines[best][validation]).items()}
    metrics |= {f"train_{k}": v for k, v in _scores(y[use], model.predict(x[use])).items()}
    periods = [metrics["rmse"]]
    for period in build.earlier_periods(times, sizes[0], sizes[1], p.validation_periods):
        before = trained(np.arange(period.start))
        truth = y[period]
        found = _scores(truth, before.model.predict(before.x.iloc[period]))
        mean = np.full(len(truth), y[before.train].mean())
        options = [mean] if not known_before else [mean, baselines["previous value"][period]]
        naive = min(options, key=lambda b: root_mean_squared_error(truth, b))
        found |= {f"baseline_{k}": v for k, v in _scores(truth, naive).items()}
        periods.append(found["rmse"])
        weight = 1 / len(periods)
        metrics |= {k: metrics[k] * (1 - weight) + v * weight for k, v in found.items()}
    by_period = ""
    if len(periods) > 1:
        listed = ", ".join(f"{v:.4g}" for v in periods)
        by_period = f"; mean of {len(periods)} validation periods, rmse from the latest back: {listed}"
    if ctx.score_holdout:
        scores = _scores(y[holdout], model.predict(x.iloc[holdout]))
        metrics |= {f"holdout_{k}": v for k, v in scores.items()}
        naive = _scores(y[holdout], baselines[best][holdout])
        metrics |= {f"holdout_baseline_{k}": v for k, v in naive.items()}

    pd.DataFrame(
        {p.time_column: times.iloc[validation], "actual": y[validation], "predicted": predicted}
    ).to_csv(ctx.work_dir / "validation_predictions.csv", index=False)
    errors = _where_it_fails(p, table, y, predicted, series, main, validation, holdout)
    errors |= {"rmse_by_validation_period_latest_first": [round(v, 3) for v in periods]}
    (ctx.work_dir / "errors.json").write_text(json.dumps(errors, indent=1), encoding="utf-8")
    (ctx.work_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    seen = validation
    if len(seen) > IMPORTANCE_ROWS:
        seen = np.sort(np.random.default_rng(ctx.seed).choice(seen, IMPORTANCE_ROWS, replace=False))
    with np.errstate(invalid="ignore", divide="ignore"):  # constant columns have no correlation
        related = x[use].corrwith(pd.Series(y, index=x.index)[use]).abs()
        examined = related.fillna(0).nlargest(MAX_PERMUTED).index
        ranked = _importance(model, x.iloc[seen], y[seen], list(examined), ctx.seed)
        warnings = _leakage_warnings(x.iloc[validation], y[validation], ranked, p.target) + warnings
    diagnostics = Diagnostics(
        importance=[FeatureImportance(feature=n, importance=d) for n, d in ranked[:SHOWN]],
        warnings=warnings[:30],
    )
    (ctx.work_dir / "diagnostics.json").write_text(diagnostics.model_dump_json(indent=2), encoding="utf-8")
    return JobOutput(
        metrics=metrics,
        artifacts=["validation_predictions.csv", "metrics.json", "diagnostics.json", "errors.json"],
        summary=(
            f"{p.model} on {int(use.sum())} train / {sizes[1]} validation / "
            f"{sizes[2]} holdout rows, "
            f"{x.shape[1]} features; baseline: {best}"
            + (f"; training rows cleaned: {main.cleaned}" if main.cleaned else "")
            + main.searched
            + by_period
            + "; error analysis: "
            + _error_analysis(x, y, predicted, use, validation)
            + _concentration(p, table, predicted - y[validation], validation, series)
            + "".join(f"; warning: {w}" for w in warnings)
        ),
    )
