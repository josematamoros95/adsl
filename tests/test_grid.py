"""The search of hyperparameters: what it may try, when it goes on past the grid, and what it tells."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from adsl.execution.job_types import JobContext
from adsl.jobs import _grid, tabular_classification, tabular_regression
from adsl.jobs.tabular_regression import Params
from adsl.reporting.language import translate

BASE = {"target": "y", "time_column": "ts"}


def look(error, rows=1000, total=None, **params):
    """A search over an error that is known, without training anything."""
    seen = []

    def fit(candidate):
        seen.append(candidate)
        return error(candidate)

    best, text = _grid.search(Params(**BASE, **params), rows, total or rows, fit, "the end", "rmse")
    return best, text, seen


def rate(p):  # the best is 0.01
    return 1 + abs(np.log(p.learning_rate / 0.01))


def test_it_goes_past_the_edge_only_if_asked():
    grid = {"learning_rate": [0.04, 0.08]}
    best, text, seen = look(rate, grid=grid)
    assert best.learning_rate == 0.04 and len(seen) == 2
    assert "at the edge of the grid: learning_rate" in text
    best, text, seen = look(rate, grid=grid, expand_grid=True)
    assert best.learning_rate == 0.01 and [p.learning_rate for p in seen] == [0.04, 0.08, 0.02, 0.01, 0.005]
    assert "3 more past the edges" in text and "at the edge" not in text
    assert "learning_rate 0.005: 1.693, 0.01: 1, 0.02: 1.693" in text


def test_a_best_value_inside_the_grid_ends_the_search():
    _, text, seen = look(rate, grid={"learning_rate": [0.005, 0.01, 0.1]}, expand_grid=True)
    assert len(seen) == 3 and "past the edges" not in text


@pytest.mark.parametrize("model", tabular_regression.MODELS)
def test_the_standard_grid_serves_any_model(model):
    p = Params(**BASE, model=model, grid="standard")
    assert 2 <= len(p.combinations()) <= _grid.MAX_GRID[model]
    assert set(_grid.STANDARD[model]) <= set(_grid.TUNABLE[model])
    assert tabular_regression.check(p, ["y", "ts"]) == []
    assert "or the standard one" in tabular_regression.check(Params(**BASE, model=model), ["y", "ts"])[0]


def test_the_search_has_limits():
    def more(p):  # never enough trees, never a rate low enough
        return 1 / p.n_estimators + p.learning_rate

    _, _, seen = look(more, grid="standard")
    assert len(seen) == 16 + _grid.MAX_EXTRA and max(p.n_estimators for p in seen) <= 2000
    _, _, seen = look(more, rows=60_000, total=900_000, grid="standard")  # no time for more trees
    assert max(p.n_estimators for p in seen) == 500
    own = {"n_estimators": [500, 1000, 2000]}
    _, _, seen = look(more, rows=60_000, total=900_000, grid=own)
    assert [p.n_estimators for p in seen] == [500]
    forest = {"model": "random_forest", "n_estimators": 300, "expand_grid": True}
    _, _, seen = look(lambda p: p.max_features, rows=60_000, grid={"max_features": [0.4, 0.8]}, **forest)
    assert len(seen) == 2  # a forest on many rows is slow


def test_values_that_a_parameter_does_not_allow_are_not_tried():
    _, text, seen = look(lambda p: -p.max_features, grid={"max_features": [0.5, 1.0]}, expand_grid=True)
    assert len(seen) == 2 and "at the edge" not in text
    _, _, seen = look(
        lambda p: 1 if p.max_depth is None else 2, grid={"max_depth": [3, None]}, expand_grid=True
    )
    assert len(seen) == 2


def test_what_is_not_allowed():
    for params, message in (
        ({"model": "random_forest", "n_estimators": 600}, "at most 500 trees"),
        ({"model": "random_forest", "grid": {"max_leaf_nodes": [7, 15]}}, "cannot tune"),
        ({"grid": "other"}, "standard"),
        ({"grid": {"max_depth": [1, 2, 3, 4, 5], "l2": [0, 1, 2, 3, 4]}}, "25 combinations"),
    ):
        with pytest.raises(ValidationError, match=message):
            Params(**BASE, **params)


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_a_track_can_leave_the_search_to_the_lab(tmp_path, task):
    rng = np.random.default_rng(0)
    x = rng.normal(size=600)
    y = x + rng.normal(0, 0.2, 600)
    times = pd.date_range("2026-01-01", periods=600, freq="h")
    table = pd.DataFrame({"ts": times, "x": x, "y": y if task == "regression" else np.where(y > 0, "a", "b")})
    path = tmp_path / "t.parquet"
    table.to_parquet(path)
    job = (tabular_regression if task == "regression" else tabular_classification).JOB
    model = "ridge" if task == "regression" else "logistic"
    params = job.params_model(**BASE, model=model, grid="standard")
    told = [job.run(JobContext(params, 1, tmp_path, (path,), False)).summary for _ in range(2)]
    assert told[0] == told[1]  # the same job searches alike
    assert "with each value" in told[0]
    spanish = translate(told[0], "es")
    assert "búsqueda en grilla de 4 en el final del entrenamiento" in spanish and "con cada valor" in spanish
