"""SQLite ledger of model calls and run time, which enforces the nightly caps."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from datetime import time as time_of_day
from pathlib import Path
from zoneinfo import ZoneInfo

from adsl.config import Quota
from adsl.llm.base import CapReached, NightUsedUp

_SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY,
    night TEXT NOT NULL,
    investigation_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    backend TEXT NOT NULL,
    alias TEXT NOT NULL,
    model TEXT NOT NULL,
    reason TEXT NOT NULL,
    prompt_sha256 TEXT NOT NULL,
    started_at TEXT NOT NULL,
    duration_seconds REAL,
    status TEXT NOT NULL,
    error TEXT,
    reported_model TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER
);
CREATE INDEX IF NOT EXISTS llm_calls_night ON llm_calls (night, backend);
CREATE TABLE IF NOT EXISTS run_sessions (
    id INTEGER PRIMARY KEY,
    night TEXT NOT NULL,
    investigation_id TEXT NOT NULL,
    backend TEXT NOT NULL,
    started_at TEXT NOT NULL,
    elapsed_seconds REAL NOT NULL DEFAULT 0
);
"""


def night_of(moment: datetime, timezone: str) -> str:
    """Date on which the night began. Noon to noon, so that midnight does not reset the caps."""
    zone = None if timezone == "local" else ZoneInfo(timezone)
    return (moment.astimezone(zone) - timedelta(hours=12)).date().isoformat()


def next_night(moment: datetime, timezone: str) -> datetime:
    """The next noon, when the caps start again."""
    zone = None if timezone == "local" else ZoneInfo(timezone)
    day = (moment.astimezone(zone) + timedelta(hours=12)).date()
    noon = datetime.combine(day, time_of_day(12))
    return (noon.replace(tzinfo=zone) if zone else noon).astimezone(UTC)


@contextmanager
def connect(path: Path) -> Iterator[sqlite3.Connection]:
    """One transaction per block; the connection is always closed."""
    connection = sqlite3.connect(path, timeout=10, isolation_level=None)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("BEGIN IMMEDIATE")
        yield connection
        connection.execute("COMMIT")
    except BaseException:
        if connection.in_transaction:
            connection.execute("ROLLBACK")
        raise
    finally:
        connection.close()


class Ledger:
    def __init__(
        self,
        path: Path,
        quota: Quota,
        timezone: str,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.path = path
        self.quota = quota
        self.timezone = timezone
        self._now = now
        self._monotonic = monotonic
        path.parent.mkdir(parents=True, exist_ok=True)
        with connect(path) as db:
            for statement in filter(str.strip, _SCHEMA.split(";")):
                db.execute(statement)

    @property
    def night(self) -> str:
        return night_of(self._now(), self.timezone)

    def now(self) -> datetime:
        return self._now()

    def next_night(self) -> datetime:
        return next_night(self._now(), self.timezone)

    # Calls -----------------------------------------------------------------

    def reserve(self, *, investigation_id: str, budget: int, backend: str, **call: str) -> int:
        """Check the caps and record the call before it is made, so that a crash still counts."""
        night = self.night
        with connect(self.path) as db:
            tonight, mine = self._counts(db, night, investigation_id, backend)
            if tonight >= self.quota.max_calls_per_night:
                raise NightUsedUp(f"nightly cap reached: {tonight} calls")
            if mine >= budget:
                raise CapReached(f"investigation call budget reached: {mine} calls")
            row = {
                "night": night,
                "investigation_id": investigation_id,
                "backend": backend,
                "started_at": self._now().isoformat(),
                "status": "started",
                **call,
            }
            columns = ", ".join(row)
            marks = ", ".join("?" for _ in row)
            cursor = db.execute(f"INSERT INTO llm_calls ({columns}) VALUES ({marks})", tuple(row.values()))
            return cursor.lastrowid

    def finish(self, call_id: int, *, status: str, duration: float, error: str | None = None,
               reported_model: str | None = None, input_tokens: int | None = None,
               output_tokens: int | None = None) -> None:  # fmt: skip
        with connect(self.path) as db:
            db.execute(
                "UPDATE llm_calls SET status=?, duration_seconds=?, error=?, reported_model=?,"
                " input_tokens=?, output_tokens=? WHERE id=?",
                (status, duration, error, reported_model, input_tokens, output_tokens, call_id),
            )

    def remaining_calls(self, investigation_id: str, budget: int, backend: str) -> int:
        with connect(self.path) as db:
            tonight, mine = self._counts(db, self.night, investigation_id, backend)
        return max(0, min(self.quota.max_calls_per_night - tonight, budget - mine))

    def budget_left(self, investigation_id: str, budget: int, backend: str) -> int:
        """Whatever tonight allows: for a run that waits for the next night."""
        with connect(self.path) as db:
            _, mine = self._counts(db, self.night, investigation_id, backend)
        return max(0, budget - mine)

    def last_status(self, backend: str, within_minutes: float = 60) -> str | None:
        """How the latest recent call ended. Older failures say nothing about now."""
        since = (self._now() - timedelta(minutes=within_minutes)).isoformat()
        with connect(self.path) as db:
            row = db.execute(
                "SELECT status FROM llm_calls WHERE backend=? AND started_at>=? ORDER BY id DESC LIMIT 1",
                (backend, since),
            ).fetchone()
        return row and row["status"]

    @staticmethod
    def _counts(db, night: str, investigation_id: str, backend: str) -> tuple[int, int]:
        tonight = db.execute(
            "SELECT COUNT(*) FROM llm_calls WHERE night=? AND backend=?", (night, backend)
        ).fetchone()[0]
        mine = db.execute(
            "SELECT COUNT(*) FROM llm_calls WHERE investigation_id=?", (investigation_id,)
        ).fetchone()[0]
        return tonight, mine

    def calls(self, investigation_id: str) -> list[dict]:
        with connect(self.path) as db:
            rows = db.execute(
                "SELECT * FROM llm_calls WHERE investigation_id=? ORDER BY id", (investigation_id,)
            ).fetchall()
        return [dict(row) for row in rows]

    # Wall clock ------------------------------------------------------------

    def open_session(self, investigation_id: str, backend: str) -> Session:
        night = self.night
        with connect(self.path) as db:
            cursor = db.execute(
                "INSERT INTO run_sessions (night, investigation_id, backend, started_at) VALUES (?, ?, ?, ?)",
                (night, investigation_id, backend, self._now().isoformat()),
            )
        return Session(self, cursor.lastrowid, night, backend, self._monotonic())

    def seconds_used(self, night: str, backend: str, excluding: int = -1) -> float:
        with connect(self.path) as db:
            return db.execute(
                "SELECT COALESCE(SUM(elapsed_seconds), 0) FROM run_sessions"
                " WHERE night=? AND backend=? AND id<>?",
                (night, backend, excluding),
            ).fetchone()[0]

    def nightly_summary(self) -> dict:
        night = self.night
        with connect(self.path) as db:
            rows = db.execute(
                "SELECT backend, model, status, COUNT(*) AS calls,"
                " COALESCE(SUM(duration_seconds), 0) AS seconds"
                " FROM llm_calls WHERE night=? GROUP BY backend, model, status ORDER BY 1, 2, 3",
                (night,),
            ).fetchall()
            runs = db.execute(
                "SELECT backend, SUM(elapsed_seconds) AS seconds FROM run_sessions WHERE night=? GROUP BY 1",
                (night,),
            ).fetchall()
        return {
            "night": night,
            "calls": [dict(r) for r in rows],
            "run_seconds": {r["backend"]: r["seconds"] for r in runs},
        }


class Session:
    """Wall-clock accounting for one process working on one investigation."""

    def __init__(self, ledger: Ledger, session_id: int, night: str, backend: str, started: float) -> None:
        self._ledger = ledger
        self._id = session_id
        self._started = started
        self._others = ledger.seconds_used(night, backend, excluding=session_id)

    @property
    def elapsed(self) -> float:
        return self._ledger._monotonic() - self._started

    def beat(self) -> None:
        with connect(self._ledger.path) as db:
            db.execute("UPDATE run_sessions SET elapsed_seconds=? WHERE id=?", (self.elapsed, self._id))

    def remaining_seconds(self) -> float:
        cap = self._ledger.quota.max_wall_clock_minutes_per_night * 60
        return cap - self._others - self.elapsed
