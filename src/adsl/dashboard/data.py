"""Read-only views for the dashboard.

Store and Ledger are not used here: they create tables and take write locks, which would interfere with
a live run. Every read opens the database with mode=ro, fetches everything and closes it at once.
"""

from __future__ import annotations

import re
import socket
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

from adsl.config import Lab
from adsl.contracts.investigation import InvestigationState, Iteration, Stage, Status
from adsl.contracts.result import Diagnostics
from adsl.eda import ID_PATTERN, EdaReport
from adsl.execution.registry import JobRegistry
from adsl.llm.ledger import night_of
from adsl.orchestration.explore import analysts
from adsl.orchestration.store import HOLDOUT_LOOKS, holdout_uses
from adsl.orchestration.talk import TalkFlow
from adsl.reporting.language import speaker, translate

BUSY_TIMEOUT_SECONDS = 1.0
RECENT_LIMIT = 50
COMPARE_LIMIT = 500
STAFF = 3  # scientists in the live office, even with nothing to do
LINGER_SECONDS = 12
MLFLOW_CHECK_SECONDS = 15
_mlflow_seen: dict[str, tuple[float, bool]] = {}
DIAGNOSTICS_LIMIT_BYTES = 200_000
_STAGES = [s for s in Stage if s is not Stage.DONE]
_UNFINISHED = (Status.RUNNING, Status.AWAITING_APPROVAL)
# "unknown" calls ended without saying what they used, so they may have used more than the sums show.
_TOKENS = (
    "COUNT(*) AS calls, COALESCE(SUM(input_tokens), 0) AS input, COALESCE(SUM(output_tokens), 0) AS output,"
    " COALESCE(SUM(input_tokens IS NULL OR output_tokens IS NULL), 0) AS unknown"
)
_MOST_FIRST = "SUM(COALESCE(input_tokens, 0) + COALESCE(output_tokens, 0)) DESC, 1"
TOKEN_GROUPS = {
    "night": ("night", "1 DESC"),
    "investigation": ("investigation_id", _MOST_FIRST),
    "stage": ("stage", _MOST_FIRST),
    "model": ("COALESCE(reported_model, model)", _MOST_FIRST),
}
_CALLERS = {"triage": "triage", "design": "planner", "plan": "planner", "redesign": "planner"}
_CALLERS |= {"features": "planner", "doubts": "critic", "brief": "expert", "retrospective": "expert"}
_CALLERS |= {"joins": "planner", "objections": "critic", "focus": "triage"}
_CALLERS |= {"queries": "librarian", "papers": "librarian", "expert": "expert", "critic": "critic"}


@contextmanager
def _read(path: Path) -> Iterator[tuple[Callable[..., list[dict]], set[str]]]:
    """Yield a query function and the existing tables. A missing database has no tables."""
    if not path.is_file():
        yield (lambda *_: []), set()
        return
    db = sqlite3.connect(
        f"{path.as_uri()}?mode=ro", uri=True, timeout=BUSY_TIMEOUT_SECONDS, isolation_level=None
    )
    db.row_factory = sqlite3.Row
    try:

        def query(sql: str, *args: object) -> list[dict]:
            return [dict(row) for row in db.execute(sql, args).fetchall()]

        db.execute("BEGIN")  # one consistent snapshot; a deferred transaction takes no write lock
        yield query, {row["name"] for row in query("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        db.close()


def investigations(lab: Lab) -> dict:
    with _read(lab.db_path) as (query, tables):
        rows = []
        if "investigations" in tables:
            rows = query(
                "SELECT id, status, json_extract(state, '$.request.title') AS title,"
                " json_extract(state, '$.stage') AS stage,"
                " json_extract(state, '$.request.profile') AS profile,"
                " json_extract(state, '$.offline') AS offline,"
                " created_at AS created, updated_at AS updated"
                " FROM investigations ORDER BY created_at DESC, rowid DESC LIMIT ?",
                RECENT_LIMIT,
            )
    for row in rows:
        row["offline"] = bool(row["offline"])
    return {"investigations": rows, "language": lab.settings.language}


def queue(lab: Lab) -> dict:
    with _read(lab.db_path) as (query, tables):
        rows = []
        if "queue" in tables:
            rows = query(
                "SELECT id, title, kind, status, investigation_id, message FROM queue"
                " WHERE status IN ('pending', 'running', 'failed', 'interrupted')"
                " ORDER BY status NOT IN ('running', 'pending'), id LIMIT ?",
                RECENT_LIMIT,
            )
    return {"queue": rows}


def quota(lab: Lab) -> dict:
    caps = lab.llm.quota
    night = night_of(datetime.now(UTC), lab.settings.timezone)
    used = {lab.llm.backend: [0, 0.0, 0, 0]}
    with _read(lab.db_path) as (query, tables):
        if "llm_calls" in tables:
            for row in query(f"SELECT backend, {_TOKENS} FROM llm_calls WHERE night=? GROUP BY 1", night):
                used[row["backend"]] = [row["calls"], 0.0, row["input"], row["output"]]
        if "run_sessions" in tables:
            for row in query(
                "SELECT backend, SUM(elapsed_seconds) AS s FROM run_sessions WHERE night=? GROUP BY 1", night
            ):
                used.setdefault(row["backend"], [0, 0.0, 0, 0])[1] = row["s"]
    return {
        "night": night,
        "max_calls": caps.max_calls_per_night,
        "max_seconds": caps.max_wall_clock_minutes_per_night * 60,
        "backends": [
            {"backend": name, "calls": calls, "seconds": seconds, "input": sent, "output": received}
            for name, (calls, seconds, sent, received) in sorted(used.items())
        ],
    }


def tokens(lab: Lab, nights: int = 30) -> dict:
    """What the real model calls of the last nights used. Canned offline replies use nothing."""
    tonight = date.fromisoformat(night_of(datetime.now(UTC), lab.settings.timezone))
    since = (tonight - timedelta(days=nights - 1)).isoformat()
    source = "FROM llm_calls WHERE backend<>'fake' AND night>=?"
    found = {"nights": nights, "since": since, "total": None, "by": {name: [] for name in TOKEN_GROUPS}}
    with _read(lab.db_path) as (query, tables):
        if "llm_calls" not in tables:
            return found
        found["total"] = query(f"SELECT {_TOKENS} {source}", since)[0]
        for name, (column, order) in TOKEN_GROUPS.items():
            found["by"][name] = query(
                f"SELECT {column} AS name, {_TOKENS} {source} GROUP BY 1 ORDER BY {order}", since
            )
        titles = {}
        if "investigations" in tables:
            rows = query("SELECT id, json_extract(state, '$.request.title') AS title FROM investigations")
            titles = {row["id"]: row["title"] for row in rows}
    for row in found["by"]["investigation"]:
        row["id"], row["name"] = row["name"], titles.get(row["name"]) or row["name"]
    return found


def token_calls(lab: Lab, nights: int = 30) -> list[dict]:
    """One row per real call, for an audit in a spreadsheet."""
    since = tokens(lab, nights)["since"]
    with _read(lab.db_path) as (query, tables):
        if "llm_calls" not in tables:
            return []
        return query(
            "SELECT started_at, night, investigation_id, stage, COALESCE(reported_model, model) AS model,"
            " reason, status, duration_seconds, input_tokens, output_tokens"
            " FROM llm_calls WHERE backend<>'fake' AND night>=? ORDER BY id",
            since,
        )


def report_path(lab: Lab, investigation_id: str) -> Path:
    """investigation_id must already be a validated, canonical UUID."""
    return lab.reports / investigation_id / "report.md"


def detail(lab: Lab, investigation_id: str, *, full: bool = True) -> dict | None:
    with _read(lab.db_path) as (query, tables):
        if "investigations" not in tables:
            return None
        found = query("SELECT state, updated_at FROM investigations WHERE id=?", investigation_id)
        if not found:
            return None
        events, calls = [], []
        looks = query(HOLDOUT_LOOKS)
        if "events" in tables:
            events = query(
                "SELECT at, stage, message FROM events WHERE investigation_id=? ORDER BY id", investigation_id
            )
        if "llm_calls" in tables:
            calls = query(
                "SELECT stage, backend, model, reported_model, reason, status, error, started_at,"
                " duration_seconds, input_tokens, output_tokens"
                " FROM llm_calls WHERE investigation_id=? ORDER BY id",
                investigation_id,
            )
    state = InvestigationState.model_validate_json(found[0]["state"])
    registry = _registry(lab, state.request.profile)
    request = state.request
    tracking_uri = lab.tracking_uri
    planned = len(state.variants) + 1 if state.variants else request.max_iterations
    current_iteration = len(state.iterations)
    if request.tracks:
        planned = request.max_rounds
        current_iteration = max((i.round for i in state.iterations), default=0)
    elif state.status is Status.RUNNING and state.stage is Stage.DESIGN:
        current_iteration += 1  # the next iteration is being designed and is not stored yet
    last = next((i.result for i in reversed(state.iterations) if i.result), None)
    iterations = _iterations(state, registry) if full else []
    for item in iterations:
        item["diagnostics"] = _diagnostics(lab, investigation_id, item["number"])
    return {
        "holdout": last and holdout_uses(looks, last.dataset_hash, last.parameters.get("target")),
        "state": {
            "id": str(request.investigation_id),
            "title": request.title,
            "objective": request.objective,
            "profile": request.profile,
            "mode": request.mode,
            "status": state.status,
            "stage": state.stage,
            "verdict": state.verdict,
            "reason": state.reason,
            "waiting": state.waiting,
            "offline": state.offline,
            "created": request.created_at.isoformat(),
            "updated": found[0]["updated_at"],
            "max_iterations": planned,
            "call_budget": min(request.max_llm_calls, lab.llm.quota.max_calls_per_investigation),
            "iteration": current_iteration,
            "tracks": request.tracks,
            "project": request.project,
            "logged": sum(1 for i in state.iterations if i.evaluation) if _tracked(state) else 0,
            "learned_from": state.earlier.investigations if state.earlier else [],
            "library": state.library
            and state.library.model_dump(
                mode="json", exclude={"papers": {"__all__": {"excerpt", "abstract"}}}
            ),
            "cycle": request.cycle,
            "cycles": request.cycles,
            "retrospective": state.retrospective
            and state.retrospective.model_dump()
            | {"objections": state.objections, "focus": state.focus and state.focus.focus},
            "inherited": state.earlier
            and state.earlier.model_dump(
                include={"outcome", "retrospective", "objections", "focus"}, exclude_none=True
            ),
            "exploration": _exploration(state),
            "features": _features(state),
            "competition": _competition(state),
            "follows": request.follows and str(request.follows),
            "notes": state.notes,
            "triage": state.triage and state.triage.model_dump(),
            "critique": state.critique and state.critique.model_dump(),
            "critic_note": state.critic_note,
            "errors": state.errors,
            "mlflow_run_id": state.mlflow_run_id,
        },
        "stages": stage_progress(state, events),
        "iterations": iterations,
        "sweep": _sweep(state),
        "consultations": [c.model_dump() for c in state.consultations],
        "talk": [n.model_dump() for n in state.talk],
        "reviews": [r.model_dump() for r in state.reviews],
        "office": office(state, calls),
        "benches": _benches(state, lab.settings.language),
        "chart": _chart(state, registry),
        "events": events,
        "calls": calls,
        "report": report_path(lab, investigation_id).is_file(),
        "mlflow_url": tracking_uri if tracking_uri.startswith("http://") else None,
        "job_timeout_seconds": lab.execution.default_timeout_seconds,
    }


def office(state: InvestigationState, calls: list[dict]) -> list[dict]:
    """Who is doing what right now, from recorded facts only: open model calls and jobs without a result.

    doing: thinking, working, waiting, queued, done, stopped, failed or idle.
    """
    live = state.status is Status.RUNNING
    asked = next((c for c in reversed(calls) if c["status"] == "started"), None) if live else None
    thinking = asked and _CALLERS.get(asked["stage"])
    if live and state.stage is Stage.LIBRARY:
        thinking = "librarian"  # also while ADSL searches and reads for it
    ran = {_CALLERS.get(c["stage"]) for c in calls if c["status"] == "ok"}

    def model(role: str, name: str, says: str | None) -> dict:
        doing = "thinking" if thinking == role else "done" if role in ran else "idle"
        since = asked["started_at"] if asked and thinking == role else None
        return {"id": role, "role": role, "name": name, "doing": doing, "says": says, "since": since}

    design = state.iterations[0].design if state.iterations else None
    review = state.reviews[-1].review if state.reviews else None
    people = [
        model("triage", "Triage", state.triage and state.triage.analysis_type),
        model("planner", "Planner", design and design.rationale),
    ]
    if state.request.papers:
        found = state.library and state.library.review
        people.insert(1, model("librarian", "Librarian", found and found.summary))
    for number, facts in enumerate(_analysts(state)):
        people.append(facts | {"id": f"scientist-{number}", "name": facts["track"]})
    latest: dict[str, Iteration] = {}
    for iteration in state.iterations:
        latest[iteration.track or "Scientist"] = iteration
    for number, (track, iteration) in enumerate(latest.items()):
        people.append(_scientist(state, iteration) | {"id": f"scientist-{number}", "name": track})
    if state.request.tracks:
        people.append(model("expert", "Expert", review and review.summary))
    people.append(model("critic", "Critic", state.critique and state.critique.summary))
    if state.status is Status.AWAITING_APPROVAL:
        about = {Stage.EXPERT: "the expert's decision", Stage.LIBRARY: "the searches"}.get(
            state.stage, "the plan"
        )
        says = f"Your approval is needed for {about}"
        people.append(
            {"id": "you", "role": "you", "name": "You", "doing": "waiting", "says": says, "since": None}
        )
    return people


def _tracked(state: InvestigationState) -> bool:
    return not any("MLflow tracking" in error for error in state.errors)


def _scientist(state: InvestigationState, iteration: Iteration) -> dict:
    """The person running this experiment."""
    result, evaluation = iteration.result, iteration.evaluation
    current = max(i.round or 0 for i in state.iterations)
    dropped = {s.track for r in state.reviews for s in r.review.stopped}
    if iteration.track in dropped and (iteration.round or 0) < current:
        doing = "stopped"
    elif result:
        doing = "done" if result.status == "succeeded" else "failed"
    elif state.status is Status.RUNNING and iteration.started_at and state.stage is Stage.EXECUTE:
        doing = "working"
    else:
        doing = "queued" if state.status in _UNFINISHED else "idle"
    metric = iteration.design.objective_metric
    value = result.metrics.get(metric) if result else None
    asked = next(
        (c for c in state.consultations if (c.round, c.track) == (iteration.round, iteration.track)), None
    )
    said = {n.track: n for n in state.talk if n.round == iteration.round}
    note, helper = said.get(iteration.track), asked and asked.helper
    if _next_to_talk(state) == iteration.track:
        doing = "thinking"
    if note:
        helper = note.to or helper
    return {
        "role": "scientist",
        "helper": helper,
        "doing": doing,
        "says": f"{note.finding} {note.reply}".strip() if note else iteration.design.hypothesis,
        "since": iteration.started_at.isoformat() if doing == "working" else None,
        "result": f"{metric} {value:.3g}" if value is not None else None,
        "decision": evaluation and evaluation.decision,
        # The engine records each experiment in MLflow as soon as it is evaluated.
        "tracked": bool(evaluation) and _tracked(state),
        "final": iteration.final,
        "track": iteration.track or iteration.variant,
        "round": iteration.round or iteration.number,
        "task": f"{state.request.investigation_id}/{iteration.number}",
    }


def _next_to_talk(state: InvestigationState) -> str | None:
    """The track whose researcher is writing to the others. They speak in the order of the round."""
    if not state.request.talk or state.status is not Status.RUNNING or state.stage is not Stage.EXPERT:
        return None
    current = state.iterations[-1].round
    if any(r.round == current for r in state.reviews):
        return None
    said = {n.track for n in state.talk if n.round == current}
    return next((i.track for i in TalkFlow.speakers(state, current) if i.track not in said), None)


def _benches(state: InvestigationState | None, language: str) -> list[dict]:
    """The permanent scientists. A track keeps its scientist; a new one goes to whoever is free."""
    size = max(STAFF, state.request.tracks if state else 0)
    taken: list[Iteration | None] = [None] * size
    if state and state.request.tracks:
        for number in sorted({i.round for i in state.iterations}):
            group = [i for i in state.iterations if i.round == number]
            names = {i.track for i in group}
            for iteration in group:
                same = next((n for n, i in enumerate(taken) if i and i.track == iteration.track), None)
                free = (n for n, i in enumerate(taken) if i is None or i.track not in names)
                taken[same if same is not None else next(free)] = iteration
    elif state and state.iterations:
        taken[0] = state.iterations[-1]
    say = speaker(language)
    people = []
    studying = dict(enumerate(_analysts(state)))
    hands = _own_work(state, say)
    winner = hands and next((n for n, i in enumerate(taken) if i and i.track == hands["track"]), 0)
    for number, iteration in enumerate(taken):
        facts = _scientist(state, iteration) if iteration else studying.get(number) or _idle("scientist")
        if hands and number == winner:
            facts = hands
        title = say("Investigadora" if number % 2 else "Investigador", "Researcher")  # as they are drawn
        people.append(facts | {"id": f"scientist-{number}", "name": f"{title} {number + 1}"})
    return people


def _competition(state: InvestigationState) -> dict | None:
    """From the files to the submission, as a person follows it."""
    work = state.competition
    if not work or not state.request.competition:
        return None
    return {
        **state.request.competition.model_dump(include={"metric", "goal"}),
        "tables": [{k: t[k] for k in ("name", "role", "rows")} for t in work.tables],
        "joins": [j.model_dump() for j in work.plan.joins] if work.plan else [],
        "left_out": work.plan.left_out if work.plan else [],
        "prepared": work.prepared,
        "iteration": work.iteration,
        "parts_done": work.parts_done,
        "submission": work.submission,
        "problems": work.problems,
    }


def _own_work(state: InvestigationState | None, say) -> dict | None:
    """Who does the jobs that are not experiments: measuring, joining tables, predicting the test rows."""
    if not state or state.status is not Status.RUNNING:
        return None
    work, track = state.competition, None
    if state.stage is Stage.EDA:
        says = say("midiendo las filas de entrenamiento", "measuring the training rows")
    elif state.stage is Stage.PREPARE:
        joining = work and work.plan
        says = (
            say("uniendo las tablas", "joining the tables")
            if joining
            else say("leyendo los archivos", "reading the files")
        )
    elif state.stage is Stage.SUBMISSION and work and work.prepared:
        parts = work.prepared["parts"]
        track = next((i.track for i in state.iterations if i.number == work.iteration), None)
        says = say(
            f"prediciendo las filas de test: {work.parts_done} de {parts} partes",
            f"predicting the test rows: {work.parts_done} of {parts} parts",
        )
    else:
        return None
    return {
        "role": "scientist",
        "helper": None,
        "doing": "working",
        "says": says,
        "since": None,
        "result": None,
        "decision": None,
        "tracked": False,
        "final": False,
        "track": track or says,
        "round": 0,
        "task": f"{state.request.investigation_id}/{state.stage}",
    }


def _features(state: InvestigationState) -> dict | None:
    """The feature plan as a person reads it before approving the design."""
    work = state.features
    if not work:
        return None

    def steps(planned) -> list[dict]:
        return [{"label": s.label, "finding": s.finding, "reason": s.reason} for s in planned]

    plan = work.plan
    return {
        "problems": work.problems,
        "plan": plan
        and {
            "summary": plan.summary,
            "base": steps(plan.base),
            "variations": [
                {"name": v.name, "hypothesis": v.hypothesis, "without": v.without, "add": steps(v.add)}
                for v in plan.variations
            ],
            "exclude": [e.model_dump() for e in plan.exclude],
            "risks": plan.risks,
        },
    }


# Of the EDA, what the page shows. An investigation made before it existed has only some.
_PROFILE = (
    "measured_on",
    "rows",
    "period",
    "columns",
    "warnings",
    "frozen_inputs",
    "outliers_in_inputs",
    "signals_ahead_of_the_target",
    "possible_leakage",
    "relations_with_the_target",
)


def _exploration(state: InvestigationState) -> dict | None:
    found = state.exploration
    if not found:
        return None
    return found.model_dump(mode="json", exclude={"facts", "answers"}) | {
        "measured": found.facts is not None,
        "profile": {k: v for k, v in (found.facts or {}).items() if k in _PROFILE},
        "answers": len(found.answers),
    }


def _analysts(state: InvestigationState | None) -> list[dict]:
    """The researchers while they study the table, before there are experiments."""
    if not state or state.iterations or not (state.exploration or state.stage is Stage.EXPLORE):
        return []
    done = state.exploration.analysts if state.exploration else []
    studying = state.status is Status.RUNNING and state.stage is Stage.EXPLORE
    people = []
    for number, name in enumerate(analysts(state.request)):
        found = done[number] if number < len(done) else None
        doing = "done" if found else "thinking" if studying and number == len(done) else "queued"
        says = " ".join(f.text for f in found.findings) if found else f"{name}: studying the table"
        people.append(
            {
                "role": "scientist",
                "helper": None,
                "doing": doing if found or studying else "idle",
                "says": says,
                "since": None,
                "result": f"{len(found.findings)} findings" if found else None,
                "decision": None,
                "tracked": False,
                "final": False,
                "track": name,
                "round": 0,
                "task": f"{state.request.investigation_id}/{name}",
            }
        )
    return people


def _idle(role: str) -> dict:
    return {"id": role, "role": role, "name": role.title(), "doing": "idle", "says": None, "since": None}


def _mlflow_answers(uri: str) -> bool:
    """Whether a local MLflow server is up. Looked at now and then, because the page asks every second."""
    if not uri.startswith("http://"):
        return False
    checked, found = _mlflow_seen.get(uri, (0.0, False))
    if checked and time.monotonic() - checked < MLFLOW_CHECK_SECONDS:
        return found
    parts = urlsplit(uri)
    try:
        socket.create_connection((parts.hostname, parts.port or 80), timeout=0.5).close()
        found = True
    except OSError:
        found = False
    _mlflow_seen[uri] = (time.monotonic(), found)
    return found


def live(lab: Lab) -> dict:
    """The whole lab right now: its permanent staff, the active investigation, the queue and the results."""
    now = datetime.now(UTC)
    language = lab.settings.language
    say = speaker(language)
    # A run whose process died stays "running" in the database: stop believing it after a while.
    limit = lab.execution.default_timeout_seconds + lab.llm.call_timeout_seconds
    with _read(lab.db_path) as (query, tables):
        if "investigations" not in tables:
            recent = []
        else:
            recent = query(
                "SELECT id, status, updated_at AS updated, json_extract(state, '$.request.title') AS title,"
                " json_extract(state, '$.offline') AS offline, json_extract(state, '$.reason') AS reason,"
                " json_extract(state, '$.stage') AS stage"
                " FROM investigations ORDER BY updated_at DESC, rowid DESC LIMIT ?",
                RECENT_LIMIT,
            )
    for row in recent:
        row["offline"] = bool(row["offline"])
        row["reason"] = translate(row["reason"] or "", language)

    def age(row: dict) -> float:
        return (now - datetime.fromisoformat(row["updated"])).total_seconds()

    waiting = [r for r in recent if r["status"] == Status.AWAITING_APPROVAL]
    ended = [r for r in recent if r["status"] not in _UNFINISHED]
    active = next((r for r in recent if r["status"] == Status.RUNNING and age(r) < limit), None)
    # Leave the outcome on display for a moment before everyone goes back to waiting.
    shown = active or next((r for r in ended[:1] if age(r) < LINGER_SECONDS), None)
    current = shown and detail(lab, shown["id"], full=False)
    if current:
        people = [p for p in current["office"] if p["role"] not in ("scientist", "you")]
        if not any(p["role"] == "expert" for p in people):
            people.insert(-1, _idle("expert"))
        if not any(p["role"] == "librarian" for p in people):
            people.insert(1, _idle("librarian"))
        people += current["benches"]
    else:
        people = [_idle(role) for role in ("triage", "librarian", "planner", "expert", "critic")] + _benches(
            None, language
        )
    if waiting:
        says = say(f"{len(waiting)} por aprobar", f"{len(waiting)} to approve")
        people.append(_idle("you") | {"name": say("Tú", "You"), "doing": "waiting", "says": says})
    return {
        "live": True,
        "language": language,
        "active": current and current["state"] | {"chart": current["chart"]},
        "mlflow": _mlflow_answers(lab.tracking_uri),
        "people": people,
        "queue": queue(lab)["queue"],
        "waiting": waiting,
        "ended": ended[:6],
    }


def _sweep(state: InvestigationState) -> dict | None:
    """Every planned variant, run or not, best validation value first."""
    if not state.variants:
        return None
    design = state.manual_design
    metric = design.objective_metric
    higher = any(c.metric == metric and c.op == ">=" for c in design.acceptance_criteria)
    done = {i.variant: i for i in state.iterations if not i.final}
    rows = []
    for variant in state.variants:
        iteration = done.get(variant.name)
        result = iteration and iteration.result
        rows.append(
            {
                "name": variant.name,
                "number": iteration and iteration.number,
                "value": result and result.metrics.get(metric),
                "decision": iteration and iteration.evaluation and iteration.evaluation.decision,
                "warnings": result.summary.count("; warning: ") if result else 0,
            }
        )
    sign = -1 if higher else 1
    rows.sort(key=lambda r: (r["value"] is None, sign * (r["value"] or 0)))
    winner = next((i.variant for i in state.iterations if i.final), None)
    return {"metric": metric, "rows": rows, "winner": winner}


def _diagnostics(lab: Lab, investigation_id: str, number: int) -> dict | None:
    """Located from the validated id and the iteration number, never from a stored or requested path."""
    path = lab.workspaces / investigation_id / f"iteration-{number:02d}" / "diagnostics.json"
    try:
        if path.stat().st_size > DIAGNOSTICS_LIMIT_BYTES:
            return None
        return Diagnostics.model_validate_json(path.read_bytes()).model_dump()
    except (OSError, ValueError):
        return None


def explorations(lab: Lab) -> dict:
    found = []
    for path in sorted((lab.reports / "eda").glob("*/eda.json"), reverse=True)[:RECENT_LIMIT]:
        report = exploration(lab, path.parent.name)
        if report:
            keys = ("target", "created", "rows", "start", "end")
            found.append({"id": path.parent.name} | {k: report[k] for k in keys})
    return {"explorations": found}


def exploration(lab: Lab, identifier: str) -> dict | None:
    """identifier must match ID_PATTERN, so it cannot name anything but a folder under reports/eda."""
    if not re.fullmatch(ID_PATTERN, identifier):
        return None
    try:
        path = lab.reports / "eda" / identifier / "eda.json"
        return EdaReport.model_validate_json(path.read_bytes()).model_dump()
    except (OSError, ValueError):
        return None


def compare(lab: Lab) -> dict:
    """One row per investigation, its best experiment, grouped by what was being predicted."""
    with _read(lab.db_path) as (query, tables):
        if "investigations" not in tables:
            return {"runs": []}
        found = query(
            "SELECT state FROM investigations ORDER BY created_at DESC, rowid DESC LIMIT ?", COMPARE_LIMIT
        )
        looks = query(HOLDOUT_LOOKS)
    registries: dict[str, JobRegistry | None] = {}
    runs = []
    for row in found:
        try:
            state = InvestigationState.model_validate_json(row["state"])
        except ValueError:
            continue  # one unreadable state must not empty the table
        done = [i for i in state.iterations if i.result and i.result.status == "succeeded"]
        if not done:
            continue
        profile = state.request.profile
        if profile not in registries:
            registries[profile] = _registry(lab, profile)
        design = state.iterations[0].design
        metric = design.objective_metric
        higher = _higher_is_better(registries[profile], design.job_type, metric)
        measured = [i for i in done if i.result.holdout_measured] or done  # a sweep's final run
        best = (max if higher else min)(measured, key=lambda i: i.result.metrics.get(metric, 0))
        baseline, holdout = _related_metrics(registries[profile], design.job_type, metric)
        result = best.result
        target = result.parameters.get("target")
        runs.append(
            {
                "id": str(state.request.investigation_id),
                "title": state.request.title,
                "status": state.status,
                "created": state.request.created_at.isoformat(),
                "target": target or design.job_type,
                "dataset": (result.dataset_hash or "")[:8],
                "metric": metric,
                "higher": higher,
                "model": result.parameters.get("model"),
                "iterations": sum(1 for i in state.iterations if not i.final),
                "validation": result.metrics.get(metric),
                "holdout": result.metrics.get(holdout),
                "baseline": result.metrics.get(baseline),
                "looks": holdout_uses(looks, result.dataset_hash, target)["experiments"],
            }
        )
    return {"runs": runs}


def _higher_is_better(registry: JobRegistry | None, job_type: str, metric: str) -> bool:
    try:
        return registry.get(job_type).metrics[metric].direction == "maximize"
    except Exception:
        return metric not in ("rmse", "mae")


def stage_progress(state: InvestigationState, events: list[dict]) -> list[dict]:
    """done, current, pending, skipped or stopped (the stage that ended the run without a result)."""
    # A stage ran when the event after it moved on to another stage.
    ran = {a["stage"] for a, b in zip(events, events[1:], strict=False) if a["stage"] != b["stage"]}
    unfinished = state.status in _UNFINISHED
    position = len(_STAGES) if state.stage is Stage.DONE else _STAGES.index(state.stage)
    no_output = {
        Stage.TRIAGE: state.triage is None,
        Stage.LIBRARY: not (state.library and state.library.review),
        Stage.EDA: not (state.exploration and state.exploration.facts),
        Stage.EXPLORE: not (state.exploration and state.exploration.facts),
        Stage.FEATURES: not (state.features and state.features.plan),
        Stage.DESIGN: not state.iterations,
        Stage.CRITIC: state.critique is None,
        Stage.PREPARE: not (state.competition and state.competition.prepared),
        Stage.SUBMISSION: not (state.competition and state.competition.submission),
    }
    progress = []
    for index, stage in enumerate(_STAGES):
        if stage is Stage.EXPERT and not state.request.tracks:
            continue
        if stage is Stage.LIBRARY and not state.request.papers:
            continue
        if stage in (Stage.PREPARE, Stage.SUBMISSION) and not state.request.competition:
            continue
        if stage is Stage.RETROSPECTIVE and not state.retrospective and state.stage is not stage:
            continue
        if (
            stage in (Stage.EDA, Stage.EXPLORE, Stage.FEATURES)
            and stage not in ran
            and state.stage is not stage
        ):
            continue
        if index == position:
            status = "current" if unfinished else "stopped"
        elif index > position:
            status = "pending" if unfinished else "skipped"
        elif stage not in ran and not (stage is Stage.REPORT and state.stage is Stage.DONE):
            status = "skipped"
        elif stage is Stage.APPROVAL and state.approved_at is None:
            status = "skipped"
        else:
            status = "stopped" if no_output.get(stage) else "done"
        progress.append({"stage": stage, "status": status})
    return progress


def _registry(lab: Lab, profile: str) -> JobRegistry | None:
    """Plugins only refine what is shown, so a broken one must not break the page."""
    try:
        return JobRegistry.for_profile(lab.profile(profile))
    except Exception:
        return None


def _parameters(iteration: Iteration, registry: JobRegistry | None) -> dict:
    """The full parameter set where possible, so that iterations compare like with like."""
    if iteration.result and iteration.result.parameters:
        return iteration.result.parameters
    try:
        return registry.validate_params(iteration.design.job_type, iteration.design.parameters).model_dump()
    except Exception:
        return iteration.design.parameters


def _iterations(state: InvestigationState, registry: JobRegistry | None) -> list[dict]:
    items, previous, by_track = [], {}, {}
    for iteration in state.iterations:
        design, result, evaluation = iteration.design, iteration.result, iteration.evaluation
        parameters = _parameters(iteration, registry)
        if iteration.variant and not items:
            previous = parameters  # variants are compared with the first one, not with each other
        if iteration.track:  # and tracks with their own last experiment
            previous = by_track.get(iteration.track, {})
            by_track[iteration.track] = parameters
        items.append(
            {
                "number": iteration.number,
                "variant": iteration.variant,
                "track": iteration.track,
                "round": iteration.round,
                "final": iteration.final,
                "hypothesis": design.hypothesis,
                "rationale": design.rationale,
                "job_type": design.job_type,
                "objective_metric": design.objective_metric,
                "parameters": parameters,
                "changed": {k: v for k, v in previous.items() if k in parameters and parameters[k] != v},
                "result": result
                and {
                    "status": result.status,
                    "metrics": result.metrics,
                    "error_kind": result.error_kind,
                    "error": result.error,
                    "summary": result.summary,
                    "duration_seconds": result.duration_seconds,
                    "peak_memory_mb": result.peak_memory_mb,
                },
                "evaluation": evaluation
                and {
                    "decision": evaluation.decision,
                    "rationale": evaluation.rationale,
                    "checks": evaluation.checks,
                },
            }
        )
        if not iteration.variant:
            previous = parameters
    return items


def _related_metrics(registry: JobRegistry | None, job_type: str, metric: str) -> tuple[str, str]:
    try:
        spec = registry.get(job_type).metrics[metric]
        return spec.baseline or "", spec.holdout or ""
    except Exception:
        return f"baseline_{metric}", f"holdout_{metric}"


def _chart(state: InvestigationState, registry: JobRegistry | None) -> dict | None:
    if not state.iterations:
        return None
    first = state.iterations[0].design  # acceptance criteria are frozen by the first design
    metric = first.objective_metric
    baseline, holdout = _related_metrics(registry, first.job_type, metric)
    criterion = next((c for c in first.acceptance_criteria if c.metric == metric), None)
    points = []
    for iteration in state.iterations:
        metrics = iteration.result.metrics if iteration.result else {}
        points.append(
            {
                "number": iteration.number,
                "validation": metrics.get(metric),
                "holdout": metrics.get(holdout),
                "baseline": metrics.get(baseline),
            }
        )
    return {
        "metric": metric,
        "criterion": criterion and criterion.model_dump(),
        "points": points,
        "tracks": [i.track for i in state.iterations] if state.request.tracks else None,
    }
