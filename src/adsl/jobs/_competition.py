"""Reading and joining the tables of a competition, a block at a time."""

from __future__ import annotations

import heapq
import json
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
import pyarrow.parquet as pq

from adsl.execution.job_types import JobContext, JobOutput
from adsl.jobs.competition import POSITION, PREPARED, TABLES, JoinParams, role

BLOCK_BYTES = 8 * 1024 * 1024
BLOCK_ROWS = 1_000_000
MAX_KEYS = 3
EXACT = 2**24  # whole numbers that fit in a float32
TIME = pa.timestamp("ms")
MIN_WEEKS = 10  # of training, to hide whole weeks of it
SHARE_TO_MATCH = 0.01  # a join that finds almost nothing is a mistake


# Reading -----------------------------------------------------------------------


def _wider(kind: pa.DataType) -> pa.DataType | None:
    """The next type to try when a later value does not fit the one guessed from the first block."""
    if pa.types.is_integer(kind):
        return pa.float64()
    return None if pa.types.is_string(kind) else pa.string()


def _convert(source: Path, target: Path) -> None:
    """CSV to parquet without ever holding the file."""
    read = csv.ReadOptions(block_size=BLOCK_BYTES)
    with csv.open_csv(source, read_options=read) as first:
        kinds = {f.name: f.type for f in first.schema}
    if len(kinds) < len(pa.schema(list(kinds.items())).names) or "" in kinds:
        kinds = {name or "unnamed": kind for name, kind in kinds.items()}
        read = csv.ReadOptions(block_size=BLOCK_BYTES, column_names=list(kinds), skip_rows=1)
    for name, kind in kinds.items():
        if pa.types.is_null(kind):
            kinds[name] = pa.float64()
        elif pa.types.is_date(kind) or pa.types.is_timestamp(kind):
            kinds[name] = TIME
    while True:
        options = csv.ConvertOptions(column_types=kinds, strings_can_be_null=True)
        try:
            with csv.open_csv(source, read_options=read, convert_options=options) as blocks:
                with pq.ParquetWriter(target, blocks.schema) as out:
                    for block in blocks:
                        out.write_batch(block)
            return
        except pa.ArrowInvalid as exc:
            found = re.search(r"In CSV column #(\d+)", str(exc))
            name = list(kinds)[int(found[1])] if found else None
            wider = _wider(kinds[name]) if name else None
            if wider is None:
                raise ValueError(f"{source.name} cannot be read: {exc}") from None
            kinds[name] = wider


def _kind(column: pa.DataType) -> str:
    if pa.types.is_timestamp(column):
        return "time"
    if pa.types.is_boolean(column):
        return "yes_or_no"
    if pa.types.is_integer(column):
        return "whole_number"
    return "number" if pa.types.is_floating(column) else "text"


def _distinct(path: Path, name: str) -> int:
    """Sorting needs a fraction of the memory that hashing millions of different numbers does."""
    values = pq.read_table(path, columns=[name])[name].drop_null()
    if pa.types.is_string(values.type):
        return pc.count_distinct(values).as_py()
    numbers = np.sort(values.to_numpy())
    return int((numbers[1:] != numbers[:-1]).sum()) + bool(len(numbers))


def _unique_keys(path: Path, names: list[str], rows: int) -> list[list[str]]:
    """The smallest sets of these columns that never repeat in the table."""
    found: list[list[str]] = []
    for size in range(1, MAX_KEYS + 1):
        for keys in combinations(names[:8], size):
            if any(set(known) <= set(keys) for known in found):
                continue
            table = pq.read_table(path, columns=list(keys))
            if table.group_by(list(keys)).aggregate([([], "count_all")]).num_rows == rows:
                found.append(list(keys))
    return found


def read_tables(ctx: JobContext) -> JobOutput:
    """Every CSV as parquet, and what a model may know of it: names, kinds and counts."""
    described, paths = [], {}
    for source in ctx.datasets:
        paths[source.stem] = target = ctx.work_dir / f"{source.stem}.parquet"
        _convert(source, target)
        file = pq.ParquetFile(target)
        columns = []
        for field in file.schema_arrow:
            values = pq.read_table(target, columns=[field.name])[field.name]
            item = {"name": field.name, "kind": _kind(field.type)}
            item["missing"] = round(values.null_count / max(len(values), 1), 4)
            if role(source) in ("train", "extra") and not pa.types.is_floating(field.type):
                item["distinct"] = _distinct(target, field.name)
            if pa.types.is_timestamp(field.type) and values.null_count < len(values):
                ends = pc.min_max(values).as_py()
                item |= {"from": f"{ends['min']:%Y-%m-%d %H:%M}", "to": f"{ends['max']:%Y-%m-%d %H:%M}"}
            columns.append(item)
            del values
            pa.default_memory_pool().release_unused()
        described.append(
            {
                "name": source.stem,
                "role": role(source),
                "rows": file.metadata.num_rows,
                "columns": columns,
            }
        )
    for table in described:
        if table["role"] == "extra":
            others = {c["name"] for t in described if t is not table for c in t["columns"]}
            shared = [c["name"] for c in table["columns"] if c["name"] in others and c["kind"] != "number"]
            table["unique_keys"] = _unique_keys(paths[table["name"]], shared, table["rows"])
    (ctx.work_dir / TABLES).write_text(json.dumps(described, indent=1), encoding="utf-8")
    return JobOutput(
        {"rows": sum(t["rows"] for t in described)},
        [TABLES, *(p.name for p in paths.values())],
        summary=", ".join(f"{t['name']}: {t['rows']} rows" for t in described),
    )


# Joining -----------------------------------------------------------------------


def _small(path: Path, name: str, kind: pa.DataType) -> pa.DataType:
    """The smallest type for a column of train and test, which share it: numbers may gain gaps."""
    if pa.types.is_boolean(kind) or pa.types.is_floating(kind):
        return pa.float32()
    if not pa.types.is_integer(kind):
        return kind
    column = pq.read_table(path, columns=[name])[name]
    ends = pc.min_max(column).as_py()
    largest = max(abs(ends["min"] or 0), abs(ends["max"] or 0))
    if column.null_count:
        return pa.float32() if largest <= EXACT else pa.float64()
    return next(
        t for t in (pa.int8(), pa.int16(), pa.int32(), pa.int64()) if largest < 2 ** (t.bit_width - 1)
    )


def _widest(a: pa.DataType, b: pa.DataType) -> pa.DataType:
    if a == b:
        return a
    numbers = [pa.int8(), pa.int16(), pa.int32(), pa.float32(), pa.int64(), pa.float64()]
    if a in numbers and b in numbers:
        if {a, b} in ({pa.int32(), pa.float32()}, {pa.int64(), pa.float32()}, {pa.int64(), pa.float64()}):
            return pa.float64()
        return max(a, b, key=numbers.index)
    return pa.string()


class _Extra:
    """A table to join, as the train or the test rows see it."""

    def __init__(self, path: Path, join, taken: set[str]) -> None:
        self.on, self.name = list(join.on), join.table
        table = pq.read_table(path)
        if missing := [k for k in self.on if k not in table.column_names]:
            raise ValueError(f"{path.stem} has no columns {missing}")
        if table.group_by(self.on).aggregate([([], "count_all")]).num_rows != len(table):
            raise ValueError(f"{path.stem}: {self.on} repeats, so the join would duplicate rows")
        self.kinds, arrays, names = {}, [], []
        for field in table.schema:
            name = field.name
            if name not in self.on:
                name = f"{join.table}.{name}" if name in taken else name
                kind = _small(path, field.name, field.type)
                # A row without a match has a gap, which a whole number cannot hold.
                if pa.types.is_integer(kind):
                    kind = pa.float64() if kind.bit_width > 16 else pa.float32()
                self.kinds[name] = kind
                arrays.append(table[field.name].cast(kind, safe=False))
            else:
                arrays.append(table[name])
            names.append(name)
        self.frame = pa.table(arrays, names=names).to_pandas()
        self.frame["adsl found"] = True
        self.found = self.seen = 0

    def add(self, frame: pd.DataFrame) -> pd.DataFrame:
        joined = frame.merge(self.frame, how="left", on=self.on, validate="many_to_one")
        if len(joined) != len(frame):
            raise ValueError(f"joining {self.name} changed the number of rows")
        self.found += int(joined["adsl found"].notna().sum())
        self.seen += len(frame)
        return joined.drop(columns="adsl found")


def _extras(paths: dict[str, Path], joins, base: list[str], test: bool) -> list[_Extra]:
    found, taken = [], set(base)
    for join in joins:
        name = join.table_for_test if test and join.table_for_test else join.table
        if missing := [k for k in join.on if k not in taken]:
            raise ValueError(f"before joining {join.table} the rows have no columns {missing}")
        extra = _Extra(paths[name], join, taken)
        taken |= {*extra.kinds}
        found.append(extra)
    return found


def _groups(path: Path, kinds: dict, joins, time: str | None, rows: int, parts: int) -> str | None:
    """The column that says what stays together: a key of the joins first, then the one with most values."""
    best = (False, 0, None)
    keys = {k for j in joins for k in j.on}
    for name, kind in kinds.items():
        if name == time or not (pa.types.is_integer(kind) or pa.types.is_string(kind)):
            continue
        distinct = _distinct(path, name)
        if 5 * parts <= distinct <= rows // 50:
            best = max(best, (name in keys, distinct, name), key=lambda b: b[:2])
    return best[2]


def _assign(path: Path, name: str, parts: int) -> pd.Series:
    """The part of each group: the next one of a fixed random order goes to the emptiest part."""
    sizes = pq.read_table(path, columns=[name])[name].value_counts().to_pandas()
    sizes = pd.Series({v["values"]: v["counts"] for v in sizes}).sort_index()
    sizes = sizes.sample(frac=1, random_state=20240607)
    heap, where = [(0, n) for n in range(parts)], {}
    for value, size in sizes.items():
        rows, part = heapq.heappop(heap)
        where[value] = part
        heapq.heappush(heap, (rows + int(size), part))
    return pd.Series(where)


def _split(path: Path, test: Path, time: str | None) -> str:
    """Hide whole weeks when the test rows reach seasons that the end of training would not show.

    If they only follow training for a short while, the end of training is the fairer examination.
    """
    if not time:
        return "time"
    ends = [pc.min_max(pq.read_table(p, columns=[time])[time]).as_py() for p in (path, test)]
    (first, last), (start, end) = ((e["min"], e["max"]) for e in ends)
    enough = (last - first).days >= 7 * MIN_WEEKS
    return "weeks" if enough and (start <= last or (end - last) > (last - first) / 4) else "time"


def join_tables(ctx: JobContext) -> JobOutput:
    p: JoinParams = ctx.params
    paths = {path.stem: path for path in ctx.datasets}
    train, test = (next(v for v in ctx.datasets if role(v) == r) for r in ("train", "test"))
    sample = pq.read_schema(next(v for v in ctx.datasets if role(v) == "sample_submission"))
    kinds = {path: {f.name: f.type for f in pq.read_schema(path)} for path in (train, test)}
    if p.target not in kinds[train]:
        raise ValueError(f"train has no column {p.target}")
    if not pa.types.is_integer(kinds[train][p.target]) and not pa.types.is_floating(kinds[train][p.target]):
        raise ValueError(f"{p.target} is not a number")
    if len(sample.names) != 2:
        raise ValueError(f"the sample submission must have an id and a prediction, not {sample.names}")
    identifier, prediction = sample.names
    if identifier not in kinds[test]:
        raise ValueError(f"test has no column {identifier}, the id of the sample submission")

    shared = [n for n in kinds[train] if n in kinds[test] and n not in (identifier, p.target)]
    dropped = [n for n in kinds[train] if n not in shared and n not in (identifier, p.target)]
    if p.time_column and p.time_column not in shared:
        raise ValueError(f"{p.time_column} must be in train and in test")
    if p.time_column and not pa.types.is_timestamp(kinds[train][p.time_column]):
        raise ValueError(f"{p.time_column} does not hold dates")
    base = {n: _widest(_small(train, n, kinds[train][n]), _small(test, n, kinds[test][n])) for n in shared}
    extras = {path: _extras(paths, p.joins, shared, path is test) for path in (train, test)}
    for one, other in zip(extras[train], extras[test], strict=True):
        if {*one.kinds} != {*other.kinds}:
            odd = sorted({*one.kinds} ^ {*other.kinds})
            raise ValueError(f"{one.name}: the tables for train and test differ in {odd}")
    added = {
        name: _widest(kind, other.kinds[name])
        for one, other in zip(extras[train], extras[test], strict=True)
        for name, kind in one.kinds.items()
    }

    rows = {path: pq.ParquetFile(path).metadata.num_rows for path in (train, test)}
    parts = max(1, -(-rows[train] // p.rows_per_part))
    group = _groups(train, base, p.joins, p.time_column, rows[train], parts) if parts > 1 else None
    where = _assign(train, group, parts) if group else None

    for path, label in ((train, "train"), (test, "test")):
        own = {p.target: pa.float64()} if path is train else {POSITION: pa.int64()}
        schema = pa.schema([*(base | added | own).items()])
        names = [*shared, p.target] if path is train else shared
        writers = [pq.ParquetWriter(ctx.work_dir / f"{label}-{n:03d}.parquet", schema) for n in range(parts)]
        written = 0
        for batch in pq.ParquetFile(path).iter_batches(BLOCK_ROWS, columns=names):
            frame = batch.to_pandas()
            position = np.arange(written, written + len(frame))
            written += len(frame)
            if group:
                part = frame[group].map(where)
                other = pd.util.hash_array(frame[group].to_numpy()) % parts  # a group only in test
                part = part.fillna(pd.Series(other, index=frame.index)).to_numpy("int64")
            else:
                part = position % parts
            for extra in extras[path]:
                frame = extra.add(frame)
            if path is test:
                frame[POSITION] = position
            for number in np.unique(part):
                block = frame[part == number]
                writers[number].write_table(pa.Table.from_pandas(block, schema, False, safe=False))
        for writer in writers:
            writer.close()

    matched = {}
    for label, path in (("train", train), ("test", test)):
        for extra in extras[path]:
            share = extra.found / max(extra.seen, 1)
            if share < SHARE_TO_MATCH:
                raise ValueError(f"{extra.name}: almost no {label} row finds its match by {extra.on}")
            matched.setdefault(extra.name, {})[label] = round(share, 4)
    done = {
        "parts": parts,
        "kept_together": group,
        "rows": {"train": rows[train], "test": rows[test]},
        "columns": [*base, *added],
        "left_out_because_test_lacks_them": dropped,
        "share_of_rows_matched": matched,
        "split": _split(train, test, p.time_column),
        "id_column": identifier,
        "prediction_column": prediction,
    }
    (ctx.work_dir / PREPARED).write_text(json.dumps(done, indent=1), encoding="utf-8")
    made = [f"{label}-{n:03d}.parquet" for label in ("train", "test") for n in range(parts)]
    return JobOutput({"rows": rows[train]}, [PREPARED, *made], summary=f"{parts} parts, by {group}")
