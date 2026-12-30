"""SQLite persistence for investigation state and its stage timeline."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from adsl.contracts.investigation import InvestigationState, Status
from adsl.llm.ledger import connect

# Every experiment that measured a holdout. Same input files and target means the same held-out rows.
HOLDOUT_LOOKS = (
    "SELECT investigations.id AS investigation_id,"
    " json_extract(i.value, '$.result.dataset_hash') AS dataset_hash,"
    " json_extract(i.value, '$.result.parameters.target') AS target"
    " FROM investigations, json_each(investigations.state, '$.iterations') AS i"
    " WHERE json_extract(i.value, '$.result.status') = 'succeeded'"
    " AND json_extract(i.value, '$.result.holdout_measured') IS NOT 0"  # absent in older records
)


def holdout_uses(looks: list[dict], dataset_hash: str | None, target: str | None) -> dict:
    same = [r for r in looks if (r["dataset_hash"], r["target"]) == (dataset_hash, target)]
    return {"experiments": len(same), "investigations": len({r["investigation_id"] for r in same})}


class Store:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with connect(path) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS investigations (id TEXT PRIMARY KEY, status TEXT NOT NULL,"
                " created_at TEXT NOT NULL, updated_at TEXT NOT NULL, state TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, investigation_id TEXT NOT NULL,"
                " at TEXT NOT NULL, stage TEXT NOT NULL, message TEXT NOT NULL)"
            )

    def save(self, state: InvestigationState, message: str | None) -> None:
        """Persist the state and, if there is a message, one timeline event in a single transaction."""
        key, now = str(state.request.investigation_id), datetime.now(UTC).isoformat()
        with connect(self.path) as db:
            db.execute(
                "INSERT INTO investigations VALUES (?, ?, ?, ?, ?) ON CONFLICT (id) DO UPDATE"
                " SET status=excluded.status, updated_at=excluded.updated_at, state=excluded.state",
                (key, state.status, state.request.created_at.isoformat(), now, state.model_dump_json()),
            )
            if message is not None:
                db.execute(
                    "INSERT INTO events (investigation_id, at, stage, message) VALUES (?, ?, ?, ?)",
                    (key, now, state.stage, message),
                )

    def load(self, investigation_id: str) -> InvestigationState:
        with connect(self.path) as db:
            row = db.execute("SELECT state FROM investigations WHERE id=?", (investigation_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown investigation: {investigation_id}")
        return InvestigationState.model_validate_json(row["state"])

    def updated_at(self, investigation_id: str) -> str | None:
        with connect(self.path) as db:
            row = db.execute(
                "SELECT updated_at FROM investigations WHERE id=?", (investigation_id,)
            ).fetchone()
        return row and row["updated_at"]

    def running(self) -> list[InvestigationState]:
        with connect(self.path) as db:
            rows = db.execute("SELECT state FROM investigations WHERE status=?", (Status.RUNNING,)).fetchall()
        return [InvestigationState.model_validate_json(row["state"]) for row in rows]

    def finished_in_project(
        self, project: str, profile: str, offline: bool, limit: int
    ) -> list[InvestigationState]:
        """The latest ones that got to the end, oldest first."""
        with connect(self.path) as db:
            rows = db.execute(
                "SELECT state FROM investigations WHERE json_extract(state, '$.request.project')=?"
                " AND json_extract(state, '$.request.profile')=? AND json_extract(state, '$.offline')=?"
                " AND json_extract(state, '$.stage')='done' ORDER BY updated_at DESC, rowid DESC LIMIT ?",
                (project, profile, int(offline), limit),
            ).fetchall()
        return [InvestigationState.model_validate_json(row["state"]) for row in reversed(rows)]

    def recent(self, limit: int = 20) -> list[dict]:
        with connect(self.path) as db:
            rows = db.execute(
                "SELECT id, status, updated_at FROM investigations"
                " ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def holdout_looks(self) -> list[dict]:
        with connect(self.path) as db:
            return [dict(row) for row in db.execute(HOLDOUT_LOOKS).fetchall()]

    def events(self, investigation_id: str) -> list[dict]:
        with connect(self.path) as db:
            rows = db.execute(
                "SELECT at, stage, message FROM events WHERE investigation_id=? ORDER BY id",
                (investigation_id,),
            ).fetchall()
        return [dict(row) for row in rows]
