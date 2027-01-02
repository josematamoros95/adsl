"""Requests waiting for `adsl work`, which runs them one after another without anyone present."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import Field

from adsl.contracts.base import Strict
from adsl.contracts.investigation import EarlierWork, InvestigationRequest, Variant
from adsl.contracts.llm import ExperimentDesign
from adsl.llm.ledger import connect


class RunItem(Strict):
    kind: Literal["run"] = "run"
    request: InvestigationRequest
    manual: ExperimentDesign | None = None
    variants: list[Variant] = Field(default_factory=list)
    earlier: EarlierWork | None = None
    offline: bool = False


class ApproveItem(Strict):
    kind: Literal["approve"] = "approve"
    investigation_id: str
    title: str
    profile: str
    note: str | None = None
    papers: bool = True
    seen: str | None = None  # the version of the investigation that the person approved
    offline: bool = False


Item = RunItem | ApproveItem


class Queue:
    """States: pending, running, done, failed, cancelled, interrupted."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with connect(path) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS queue (id INTEGER PRIMARY KEY, created_at TEXT NOT NULL,"
                " title TEXT NOT NULL, kind TEXT NOT NULL, status TEXT NOT NULL, item TEXT NOT NULL,"
                " investigation_id TEXT, message TEXT)"
            )

    def add(self, item: Item) -> int:
        run = isinstance(item, RunItem)
        title = item.request.title if run else item.title
        key = str(item.request.investigation_id) if run else item.investigation_id
        with connect(self.path) as db:
            return db.execute(
                "INSERT INTO queue (created_at, title, kind, status, item, investigation_id)"
                " VALUES (?, ?, ?, 'pending', ?, ?)",
                (datetime.now(UTC).isoformat(), title, item.kind, item.model_dump_json(), key),
            ).lastrowid

    def add_approval(self, item: ApproveItem) -> int | None:
        """None if one is already on its way: a double click must not approve what comes next."""
        with connect(self.path) as db:
            if db.execute(
                "SELECT 1 FROM queue WHERE kind='approve' AND investigation_id=?"
                " AND status IN ('pending', 'running')",
                (item.investigation_id,),
            ).fetchone():
                return None
            return db.execute(
                "INSERT INTO queue (created_at, title, kind, status, item, investigation_id)"
                " VALUES (?, ?, 'approve', 'pending', ?, ?)",
                (datetime.now(UTC).isoformat(), item.title, item.model_dump_json(), item.investigation_id),
            ).lastrowid

    def claim(self) -> tuple[int, Item] | None:
        """The oldest pending item, approvals first: somebody already waited for them."""
        with connect(self.path) as db:
            row = db.execute(
                "SELECT id, kind, item FROM queue WHERE status='pending' ORDER BY kind<>'approve', id LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            db.execute("UPDATE queue SET status='running' WHERE id=?", (row["id"],))
        return self._read(row)

    @staticmethod
    def _read(row) -> tuple[int, Item]:
        model = ApproveItem if row["kind"] == "approve" else RunItem
        return row["id"], model.model_validate_json(row["item"])

    def finish(self, item_id: int, status: str, message: str = "") -> None:
        with connect(self.path) as db:
            db.execute("UPDATE queue SET status=?, message=? WHERE id=?", (status, message[:500], item_id))

    def cancel(self, item_id: int) -> bool:
        with connect(self.path) as db:
            found = db.execute(
                "UPDATE queue SET status='cancelled' WHERE id=? AND status='pending'", (item_id,)
            )
            return found.rowcount == 1

    def cut_short(self) -> list[tuple[int, Item]]:
        """What a worker that died was running. Call only while holding the worker lock."""
        with connect(self.path) as db:
            rows = db.execute(
                "SELECT id, kind, item FROM queue WHERE status='running' ORDER BY id"
            ).fetchall()
        return [self._read(row) for row in rows]

    def claimed(self) -> set[str]:
        """Investigations that a worker runs, or goes on with when it is back."""
        with connect(self.path) as db:
            rows = db.execute("SELECT investigation_id FROM queue WHERE status='running'").fetchall()
        return {row["investigation_id"] for row in rows}

    def rows(self, limit: int = 50) -> list[dict]:
        with connect(self.path) as db:
            found = db.execute(
                "SELECT id, created_at, title, kind, status, investigation_id, message FROM queue"
                " ORDER BY status NOT IN ('pending', 'running'), id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in found]
