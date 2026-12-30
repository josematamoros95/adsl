"""The training behind synthetic_regression, apart so that listing the job does not load scikit-learn."""

from __future__ import annotations

import hashlib
import json

import numpy as np
from sklearn.datasets import make_regression
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from adsl.execution.job_types import JobContext, JobOutput


def _scores(y, predicted) -> dict[str, float]:
    return {
        "rmse": float(root_mean_squared_error(y, predicted)),
        "mae": float(mean_absolute_error(y, predicted)),
        "r2": float(r2_score(y, predicted)),
    }


def fit(ctx: JobContext) -> JobOutput:
    p = ctx.params
    x, y = make_regression(
        n_samples=p.n_samples,
        n_features=p.n_features,
        n_informative=min(p.n_informative, p.n_features),
        noise=p.noise,
        random_state=ctx.seed,
    )
    x_rest, x_hold, y_rest, y_hold = train_test_split(x, y, test_size=0.2, random_state=ctx.seed)
    x_train, x_val, y_train, y_val = train_test_split(x_rest, y_rest, test_size=0.25, random_state=ctx.seed)

    if p.model == "random_forest":
        model = RandomForestRegressor(
            n_estimators=p.n_estimators, max_depth=p.max_depth, random_state=ctx.seed, n_jobs=1
        )
    else:
        model = HistGradientBoostingRegressor(
            max_iter=p.n_estimators,
            max_depth=p.max_depth,
            learning_rate=p.learning_rate,
            random_state=ctx.seed,
        )
    model.fit(x_train, y_train)
    baseline = DummyRegressor().fit(x_train, y_train)

    predicted = model.predict(x_val)
    metrics = _scores(y_val, predicted)
    metrics |= {f"baseline_{k}": v for k, v in _scores(y_val, baseline.predict(x_val)).items()}
    metrics |= {f"train_{k}": v for k, v in _scores(y_train, model.predict(x_train)).items()}
    if ctx.score_holdout:
        metrics |= {f"holdout_{k}": v for k, v in _scores(y_hold, model.predict(x_hold)).items()}

    np.savetxt(
        ctx.work_dir / "validation_predictions.csv",
        np.column_stack([y_val, predicted, y_val - predicted]),
        delimiter=",",
        header="actual,predicted,residual",
        comments="",
    )
    (ctx.work_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return JobOutput(
        metrics=metrics,
        artifacts=["validation_predictions.csv", "metrics.json"],
        dataset_hash=hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest(),
        summary=f"{p.model} on {len(x_train)} train / {len(x_val)} validation / {len(x_hold)} holdout rows",
    )
