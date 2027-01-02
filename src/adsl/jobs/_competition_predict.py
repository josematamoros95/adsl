"""The last two jobs of a competition: predict the test rows with the winner, and write the submission.

The winner is trained as in the search, but with every row that has a target: there is nothing left to hide.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as csv
import pyarrow.parquet as pq

from adsl.execution.job_types import JobContext, JobOutput
from adsl.jobs import _tabular_features as build
from adsl.jobs._tabular_fit import inputs, target, train_on
from adsl.jobs.competition import POSITION, PREDICTIONS, SUBMISSION, role
from adsl.jobs.tabular_regression import Params

ROWS_AT_ONCE = 500_000


def predict_part(ctx: JobContext) -> JobOutput:
    p = Params.model_validate(ctx.params.parameters)
    train, test = (pd.read_parquet(path) for path in ctx.datasets)
    train = train.dropna(subset=[p.target])
    if not len(test):
        raise ValueError("no test rows")
    table = pd.concat([train, test.assign(**{p.target: np.nan})], ignore_index=True)
    sizes = len(train), len(test)
    del train, test
    if p.time_column is None:
        order = pd.date_range("2000-01-01", periods=len(table), freq="min")
        table = table.assign(**{build.ORDER: order})
        p = p.model_copy(update={"time_column": build.ORDER})
    else:
        if table[p.time_column].isna().any():
            raise ValueError(f"{p.time_column} has gaps")
        table = table.sort_values(p.time_column, kind="stable").reset_index(drop=True)
    position = table.pop(POSITION).to_numpy()
    wanted = np.flatnonzero(~np.isnan(position))

    raw, y = inputs(p, table), target(p, table)
    lowest = np.nanmin(table[p.target])
    series = build.series_codes(table, p.series)
    dates = build.calendar(table[p.time_column], build.DATE_PARTS) if p.calendar or p.history else {}
    done = train_on(p, ctx.seed, table, raw, y, series, dates, np.flatnonzero(~np.isnan(y)))
    del raw, table
    blocks = [wanted[i : i + ROWS_AT_ONCE] for i in range(0, len(wanted), ROWS_AT_ONCE)]
    predicted = np.concatenate([done.model.predict(done.x.iloc[block]) for block in blocks])
    if p.target_transform == "log1p":
        predicted = np.expm1(predicted)
    if lowest >= 0:
        predicted = predicted.clip(min=0)
    found = pa.table({"position": position[wanted].astype("int64"), "prediction": predicted})
    pq.write_table(found, ctx.work_dir / PREDICTIONS)
    return JobOutput(
        {"rows": len(predicted)},
        [PREDICTIONS],
        summary=f"{p.model} on {int(done.use.sum())} of {sizes[0]} rows, {sizes[1]} predicted{done.searched}",
    )


def _places(sample: pa.ChunkedArray, test: pa.ChunkedArray) -> np.ndarray | None:
    """Where each id of the sample is in the test table; None if it is the same order."""
    if sample.type == test.type and sample.equals(test):
        return None
    wanted, known = pd.Index(sample.to_pandas()), pd.Index(test.to_pandas())
    if not known.is_unique or len(wanted) != len(known):
        raise ValueError("the ids of test and of the sample submission are not the same")
    places = known.get_indexer(wanted)
    if (places < 0).any() or len(np.unique(places)) < len(places):
        raise ValueError("the ids of test and of the sample submission are not the same")
    return places


def write_submission(ctx: JobContext) -> JobOutput:
    """Every id of the sample once, in its order, with a finite prediction. Otherwise, no file."""
    p = ctx.params
    sample, test = (next(d for d in ctx.datasets if role(d) == r) for r in ("sample_submission", "test"))
    ids = pq.read_table(sample, columns=[p.id_column])[p.id_column]
    places = _places(ids, pq.read_table(test, columns=[p.id_column])[p.id_column])
    values, times = np.full(len(ids), np.nan), np.zeros(len(ids), dtype="int64")
    for path in ctx.datasets:
        if path in (sample, test):
            continue
        part = pq.read_table(path)
        where = part["position"].to_numpy()
        values[where] = part["prediction"].to_numpy()
        times += np.bincount(where, minlength=len(ids))  # += on positions would miss a repeated one
    if (times != 1).any():
        raise ValueError(f"{int((times != 1).sum())} test rows do not have exactly one prediction")
    if not np.isfinite(values).all():
        raise ValueError(f"{int((~np.isfinite(values)).sum())} predictions are not finite numbers")
    values = values if places is None else values[places]
    schema = pa.schema({p.id_column: ids.type, p.prediction_column: pa.float32()})
    with csv.CSVWriter(ctx.work_dir / SUBMISSION, schema) as out:
        for start in range(0, len(ids), ROWS_AT_ONCE):
            block = pa.array(values[start : start + ROWS_AT_ONCE], pa.float32())
            out.write_table(pa.table([ids.slice(start, ROWS_AT_ONCE), block], schema=schema))
    low, middle, high = np.quantile(values, [0, 0.5, 1])
    return JobOutput(
        {"rows": len(ids)},
        [SUBMISSION],
        summary=f"{len(ids)} rows; lowest {low:.4g}, median {middle:.4g}, highest {high:.4g}",
    )
