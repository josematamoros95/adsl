"""The training behind tabular_classification."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from adsl.contracts.result import Diagnostics, FeatureImportance
from adsl.execution.job_types import JobContext, JobOutput
from adsl.jobs import _classes as classes
from adsl.jobs import _tabular_features as build
from adsl.jobs._tabular_fit import FOREST_ROWS, GRID_ROWS, INNER_SHARE, SHOWN
from adsl.jobs.data_quality import quality_warnings
from adsl.jobs.tabular_classification import Params

MIN_ROWS = classes.MIN_PER_SPLIT
RANKED = 60  # features whose importance is measured
RANK_ROWS = 5000


def _model(p: Params, seed: int, rows: int, categorical: list[bool]):
    weight = "balanced" if p.balanced else None
    if p.model in ("random_forest", "extra_trees"):
        kind = RandomForestClassifier if p.model == "random_forest" else ExtraTreesClassifier
        return kind(
            n_estimators=p.n_estimators,
            max_depth=p.max_depth,
            min_samples_leaf=p.min_samples_leaf or 1,
            max_features=p.max_features or "sqrt",
            bootstrap=True,
            max_samples=FOREST_ROWS if rows > FOREST_ROWS else None,
            class_weight=weight,
            random_state=seed,
            n_jobs=int(os.environ.get("OMP_NUM_THREADS", "1")),
        )
    if p.model == "logistic":
        # scikit-learn 1.10 gave this parameter another name and scale.
        renamed = "alpha" in LogisticRegression().get_params()
        strength = {"alpha": 1 / p.c} if renamed else {"C": p.c}
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(**strength, class_weight=weight, max_iter=500),
        )
    return HistGradientBoostingClassifier(
        max_iter=p.n_estimators,
        max_depth=p.max_depth,
        learning_rate=p.learning_rate,
        min_samples_leaf=p.min_samples_leaf or 20,
        l2_regularization=p.l2,
        class_weight=weight,
        categorical_features=categorical if any(categorical) else None,
        early_stopping=False,
        random_state=seed,
    )


def _chances(model, x: pd.DataFrame, count: int) -> np.ndarray:
    """One column per class of the problem, also for those the model never saw."""
    found = np.zeros((len(x), count))
    found[:, model.classes_.astype(int)] = model.predict_proba(x)
    return found


def _search(p: Params, x, y, use, seed, categorical, count, ordered) -> tuple[Params, str]:
    options = p.combinations()
    if not options:
        return p, ""
    rows, rng = np.flatnonzero(use), np.random.default_rng(seed)
    if not ordered:
        rows = rng.permutation(rows)
    cut = int(len(rows) * (1 - INNER_SHARE))
    parts = [rows[:cut], rows[cut:]]
    if min(map(len, parts)) < MIN_ROWS or len(np.unique(y[parts[0]])) < 2:
        return p, "; grid search skipped: too few training rows"
    fitted, judged = (
        np.sort(rng.choice(r, GRID_ROWS, replace=False)) if len(r) > GRID_ROWS else np.sort(r) for r in parts
    )
    tried = []
    for values in options:
        candidate = Params.model_validate(p.model_dump(exclude={"grid"}) | values)
        model = _model(candidate, seed, len(fitted), categorical).fit(x.iloc[fitted], y[fitted])
        loss = classes.scores(y[judged], _chances(model, x.iloc[judged], count))["log_loss"]
        tried.append((loss, len(tried), candidate, values))
    tried.sort(key=lambda t: t[:2])
    best, worst = tried[0], tried[-1]
    return best[2], (
        f"; grid search of {len(tried)} inside training: best {json.dumps(best[3])} log loss {best[0]:.4g}, "
        f"worst {json.dumps(worst[3])} log loss {worst[0]:.4g}"
    )


def _clean(p: Params, x: pd.DataFrame, table: pd.DataFrame, y: np.ndarray, train: np.ndarray):
    """Training rows to use. Rows are the same when all their inputs, texts included, are."""
    use, said = train.copy(), []
    if p.drop_duplicates or p.drop_conflicts:
        inputs = x.assign(**{f"text {c}": table[c] for c in p.categorical})
        same = pd.util.hash_pandas_object(inputs, index=False).to_numpy()
        rows = pd.DataFrame({"same": same[train], "y": y[train]}, index=np.flatnonzero(train))
        if p.drop_conflicts:
            bad = rows.index[rows.groupby("same")["y"].transform("nunique") > 1]
            use[bad] = False
            said.append(f"{len(bad)} identical with different classes")
        if p.drop_duplicates:
            bad = rows.index[rows.duplicated()]
            said.append(f"{int(use[bad].sum())} repeated")
            use[bad] = False
    if use.sum() < MIN_ROWS or len(np.unique(y[use])) < 2:
        raise ValueError(f"the cleaning leaves {int(use.sum())} training rows or a single class")
    return use, ", ".join(said)


def _train(p: Params, seed, table, raw, y, count, times, train):
    use, cleaned = _clean(p, raw, table, y, train)
    share = raw[train].isna().mean()
    x = raw[[c for c in raw.columns if share[c] < 1 and share[c] <= p.max_missing]]
    flags = {f"{c} is missing": x[c].isna().astype("float64") for c in x if p.missing_flags and share[c] > 0}
    series = build.series_codes(table, p.series)
    x = build.apply_steps(build.impute(x, series, train, p.impute), series, train, p.steps)
    created = {f"log {c}": np.log1p(x[c].clip(lower=0)) for c in p.log_features if c in x}
    created |= {f"{a} x {b}": x[a] * x[b] for a, b in p.interactions if a in x and b in x}
    created |= {f"{a} / {b}": x[a] / x[b].where(x[b] != 0) for a, b in p.ratios if a in x and b in x}
    if p.calendar:
        created |= build.calendar(times, p.calendar)
    past = x.assign(**flags, **created)
    if p.lags or p.rolling_windows:
        # The columns are named, so the target plays no part here.
        blank = p.model_copy(update={"past_of": [c for c in p.past_of if c in past]})
        past = build.with_past(past, y, use, series if p.series else None, blank) if blank.past_of else past
    x = past.assign(**build.categories(table, p.categorical, train, one_hot=p.model == "logistic"))
    if p.features:
        x = x[[c for c in x.columns if build.matches(c, p.features)]]
    x = x.loc[:, x[use].notna().any()] if x.shape[1] else x
    if not x.shape[1]:
        raise ValueError("no usable feature columns; list text columns in categorical")
    levels = [c in p.categorical and x.loc[use, c].nunique() <= 250 for c in x.columns]
    for name, is_category in zip(x.columns, levels, strict=True):
        if is_category:
            x[name] = x[name].where(x[name] < 250)
    chosen, searched = _search(p, x, y, use, seed, levels, count, times is not None)
    model = _model(chosen, seed, int(use.sum()), levels).fit(x[use], y[use])
    return x, model, use, cleaned, searched


def _parts(p: Params, table: pd.DataFrame, times) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """(training, validation) masks, the main one first, and the holdout."""
    if times is None:
        groups = pd.factorize(table[p.group_column])[0] if p.group_column else None
        valid, holdout = classes.random_parts(pd.factorize(table[p.target])[0], None, p, groups)
        found = [(~v & ~holdout, v) for v in valid]
    else:
        rows = np.arange(len(table))
        first, second = build.time_cuts(times, p.validation_fraction, p.holdout_fraction)
        holdout, size, found = (
            rows >= second,
            second - first,
            [(rows < first, (rows >= first) & (rows < second))],
        )
        end = first
        while len(found) < p.validation_periods:
            start = int(times.searchsorted(times.iloc[max(end - size, 0)]))
            if start < max(size // 2, 2 * MIN_ROWS):
                break
            found.append((rows < start, (rows >= start) & (rows < end)))
            end = start
    sizes = [int(m.sum()) for m in (*found[0], holdout)] if found else [0]
    if min(sizes) < MIN_ROWS:
        raise ValueError(f"too few rows per split {sizes}; each needs {MIN_ROWS}")
    return found, holdout


def _importance(model, x: pd.DataFrame, y: np.ndarray, count: int, seed: int) -> list[tuple[str, float]]:
    """How much the log loss grows when one column is shuffled, largest first."""
    rng = np.random.default_rng(seed)
    if len(x) > RANK_ROWS:
        rows = np.sort(rng.choice(len(x), RANK_ROWS, replace=False))
        x, y = x.iloc[rows], y[rows]
    base = classes.scores(y, _chances(model, x, count))["log_loss"]
    spread, found = x.std().fillna(0), []
    for name in spread[spread > 0].index[:RANKED]:
        shuffled = x.assign(**{name: rng.permutation(x[name].to_numpy())})
        found.append((name, float(classes.scores(y, _chances(model, shuffled, count))["log_loss"] - base)))
    return sorted(found, key=lambda item: -item[1])


def fit(ctx: JobContext) -> JobOutput:
    p: Params = ctx.params
    if not ctx.datasets:
        raise ValueError("no dataset given")
    table = pd.concat([pd.read_parquet(path) for path in ctx.datasets], ignore_index=True)
    asked = {p.target, *p.named(), *(c for c in (p.time_column, p.group_column) if c)}
    if missing := sorted(asked - set(table.columns)):
        raise ValueError(f"columns not in the table: {missing}")
    table = table.dropna(subset=[c for c in (p.target, p.time_column) if c])
    times = None
    if p.time_column:
        table = table.sort_values(p.time_column, kind="stable")
    table = table.reset_index(drop=True)
    if p.time_column:
        times = table[p.time_column]

    def excluded(name: str) -> bool:
        return name in (p.target, p.time_column, p.group_column) or build.matches(name, p.exclude)

    if banned := sorted(n for n in p.named() - {*p.series} if excluded(n)):
        raise ValueError(f"excluded columns cannot be used: {banned}")
    numeric = [
        c
        for c in table.select_dtypes(include=["number", "bool"]).columns
        if not excluded(c) and c not in p.categorical
    ]
    if wrong := build.not_numeric(p.steps, numeric):
        raise ValueError(f"steps need numeric columns that are neither excluded nor categorical: {wrong}")
    raw = table[numeric].astype("float64").replace([np.inf, -np.inf], np.nan)

    parts, holdout = _parts(p, table, times)
    # Later proposals read the summary: nothing in it may come from the holdout, not even a warning.
    warnings = quality_warnings(table[parts[0][0]], None, p.time_column)
    held_out, only_for_the_person = int(holdout.sum()), []
    y, names = classes.encode(table[p.target], ~holdout)
    if ctx.score_holdout and (unseen := int((y[holdout] < 0).sum())):
        only_for_the_person.append(
            f"{unseen} holdout rows have a class that was never seen before; they are left out"
        )
    holdout &= y >= 0
    count, found, main = len(names), [], None
    for train, valid in parts:
        x, model, use, cleaned, searched = _train(p, ctx.seed, table, raw, y, count, times, train)
        chances = _chances(model, x[valid], count)
        scored = classes.scores(y[valid], chances)
        naive = classes.usual(y[use], int(valid.sum()), count)
        scored |= {f"baseline_{k}": v for k, v in classes.scores(y[valid], naive).items()}
        found.append(scored)
        main = main or (x, model, use, valid, chances, cleaned, searched)
    x, model, use, valid, chances, cleaned, searched = main
    metrics = {k: float(np.mean([one[k] for one in found])) for k in found[0]}
    metrics |= {f"train_{k}": v for k, v in classes.scores(y[use], _chances(model, x[use], count)).items()}
    if ctx.score_holdout:
        scored = classes.scores(y[holdout], _chances(model, x[holdout], count))
        metrics |= {f"holdout_{k}": v for k, v in scored.items()}
        naive = classes.usual(y[use], int(holdout.sum()), count)
        metrics |= {f"holdout_baseline_{k}": v for k, v in classes.scores(y[holdout], naive).items()}

    shown = table.loc[valid, [c for c in table.columns if not excluded(c)]]
    errors = classes.where_it_fails(y[valid], chances, names, shown)
    errors["log_loss_by_validation_part"] = [round(one["log_loss"], 4) for one in found]
    ranked = _importance(model, x[valid], y[valid], count, ctx.seed)
    total = sum(max(drop, 0) for _, drop in ranked)
    if ranked and metrics["accuracy"] > 0.98 and ranked[0][1] > 0.7 * total:
        warnings.insert(0, f"possible leakage: the model rests on {ranked[0][0]}; check it is known in time")
    diagnostics = Diagnostics(
        importance=[FeatureImportance(feature=n, importance=d) for n, d in ranked[:SHOWN]],
        warnings=[*only_for_the_person, *warnings][:30],
    )
    files = {
        "metrics.json": json.dumps(metrics, indent=2),
        "errors.json": json.dumps(errors, indent=1),
        "diagnostics.json": diagnostics.model_dump_json(indent=2),
    }
    for name, text in files.items():
        (ctx.work_dir / name).write_text(text, encoding="utf-8")
    pd.DataFrame(
        {"actual": y[valid], "predicted": chances.argmax(axis=1), "chance": chances.max(axis=1)}
    ).to_csv(ctx.work_dir / "class_predictions.csv", index=False)
    return JobOutput(
        metrics=metrics,
        artifacts=[*files, "class_predictions.csv"],
        summary=(
            f"{p.model}, {count} classes, on {int(use.sum())} train / {int(valid.sum())} validation / "
            f"{held_out} holdout rows, {x.shape[1]} features, split "
            + ("in time order" if p.time_column else "at random")
            + (f"; training rows cleaned: {cleaned}" if cleaned else "")
            + searched
            + (f"; mean of {len(found)} validation parts" if len(found) > 1 else "")
            + f"; error analysis: {classes.summary_of_errors(errors)}"
            + "".join(f"; warning: {w}" for w in warnings)
        ),
    )
