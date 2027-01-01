"""The jobs around a competition: read its CSV files, join them, and predict the test rows of the winner.

Only the engine starts them; no model can propose one. The data is cut in parts that keep every group (a
building, a shop) whole. The search works on the first part; then the winner is trained again on every part,
each in a job of its own, so that a large competition needs no more memory than one experiment.

Columns that the test table lacks are left out from the start: nothing that could not be computed when
predicting ever reaches an experiment. See _competition.py and _competition_predict.py.
"""

from __future__ import annotations

from pathlib import PurePath
from typing import Annotated, Any, Literal

from pydantic import Field

from adsl.contracts.base import Strict
from adsl.contracts.llm import TableJoin
from adsl.execution.job_types import JobContext, JobOutput, JobType, MetricSpec

TABLES = "tables.json"  # what read says of each file
PREPARED = "prepared.json"  # what join did
PREDICTIONS = "predictions.parquet"
SUBMISSION = "submission.csv"
POSITION = "adsl position"  # of a row in the test table
ROWS_PER_PART = 1_000_000

Role = Literal["train", "test", "sample_submission", "extra"]


def role(path: str | PurePath) -> Role:
    name = PurePath(path).stem.lower()
    if "submission" in name:
        return "sample_submission"
    return name if name in ("train", "test") else "extra"


def files_problem(names: list[str]) -> str | None:
    """What a folder needs to be a competition."""
    roles = [role(n) for n in names]
    if len({PurePath(n).stem.lower() for n in names}) < len(names):
        return "two files have the same name"
    for needed in ("train", "test", "sample_submission"):
        if roles.count(needed) != 1:
            wanted = "a sample submission" if needed == "sample_submission" else f"{needed}.csv"
            return f"the folder needs exactly one file for {wanted}; it has {roles.count(needed)}"
    return None


class ReadParams(Strict):
    pass


class JoinParams(Strict):
    target: str = Field(min_length=1, max_length=200)
    time_column: str | None = Field(default=None, max_length=200)
    joins: list[TableJoin] = Field(default_factory=list, max_length=8)
    rows_per_part: int = Field(default=ROWS_PER_PART, ge=100)


class PredictParams(Strict):
    """The parameters of the winner. The data is one training part and its test part."""

    parameters: dict[Annotated[str, Field(max_length=100)], Any]


class WriteParams(Strict):
    id_column: str
    prediction_column: str


def read(ctx: JobContext) -> JobOutput:
    from adsl.jobs._competition import read_tables  # pandas loads only in the job's own process

    return read_tables(ctx)


def join(ctx: JobContext) -> JobOutput:
    from adsl.jobs._competition import join_tables

    return join_tables(ctx)


def predict(ctx: JobContext) -> JobOutput:
    from adsl.jobs._competition_predict import predict_part

    return predict_part(ctx)


def write(ctx: JobContext) -> JobOutput:
    from adsl.jobs._competition_predict import write_submission

    return write_submission(ctx)


def _job(name: str, description: str, params: type[Strict], run) -> JobType:
    metrics = {"rows": MetricSpec("maximize")}
    return JobType(name, description, params, metrics, run, requires_data=True)


READ = _job("competition_read", "Reads the CSV files of a competition.", ReadParams, read)
JOIN = _job("competition_join", "Joins the tables and cuts them in parts.", JoinParams, join)
PREDICT = _job("competition_predict", "Trains the winner on a part and predicts.", PredictParams, predict)
WRITE = _job("competition_write", "Writes and checks the submission.", WriteParams, write)
