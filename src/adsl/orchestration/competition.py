"""A competition from its CSV files to a submission, around the usual investigation.

triage -> prepare_tables -> eda -> ... -> critic -> submission -> report

prepare_tables reads the files and joins them: a model says by which columns, from names, kinds and counts,
and ADSL checks that no row would be duplicated. The search then runs as always, on the first part of the
data. After the verdict, the best experiment is trained again on every part, without hiding anything, and the
test rows are predicted. Nothing leaves this machine: the person uploads the file.

Starting a competition approves its plan, and lets a model use the history of the target. Frozen criteria, the
hidden holdout and the limits of calls, memory and time stay as in any investigation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel

from adsl.contracts.experiment import ExperimentJob
from adsl.contracts.investigation import (
    CompetitionWork,
    InvestigationState,
    Iteration,
    Stage,
    Status,
)
from adsl.contracts.llm import JoinPlan
from adsl.execution.job_types import JobType
from adsl.execution.registry import JobRegistry
from adsl.execution.runner import JobRunner
from adsl.jobs import competition as jobs
from adsl.llm import prompts
from adsl.llm.base import LLMError
from adsl.llm.gateway import Section
from adsl.redaction import redact

if TYPE_CHECKING:
    from adsl.orchestration.engine import Engine

METRICS = {"rmsle": "rmse", "rmse": "rmse", "mae": "mae"}  # of the competition -> of the job
MODEL_MAY_SET = ("history",)  # of what is otherwise only for the person's design file


class CompetitionFlow:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    # What the rest of the engine asks ----------------------------------------

    def next_stage(self, state: InvestigationState) -> Stage | None:
        pending = state.request.competition and not (state.competition and state.competition.prepared)
        return Stage.PREPARE if pending else None

    def pending_submission(self, state: InvestigationState) -> bool:
        work = state.competition
        return bool(work and work.prepared and not work.attempted and self.best(state))

    def question(self, state: InvestigationState) -> dict:
        """What the competition decides about the job, besides the target and the time column."""
        asked, work = state.request.competition, state.competition
        if not asked or not work or not work.prepared:
            return {}
        return {
            "split": work.prepared["split"],
            "target_transform": "log1p" if asked.metric == "rmsle" else "none",
            "previous_value_known": False,  # the test rows have no target to look back at
        }

    def judged_by(self, state: InvestigationState) -> dict:
        """The metric of the competition and the goal. Nobody else may fix the criteria."""
        asked = state.request.competition
        if not asked:
            return {}
        metric, goal = METRICS[asked.metric], asked.goal
        if goal is None:
            goal = state.exploration.facts["error_of_predicting_the_mean"][metric]
        criterion = {"metric": metric, "op": "<=", "threshold": goal}
        return {"objective_metric": metric, "acceptance_criteria": [criterion]}

    def allowed(self, state: InvestigationState) -> tuple[str, ...]:
        return MODEL_MAY_SET if state.request.competition else ()

    def section(self, state: InvestigationState) -> list[Section]:
        asked, work = state.request.competition, state.competition
        if not asked or not work or not work.prepared:
            return []
        done = work.prepared
        data = {
            "metric": asked.metric,
            # the librarian comes before the EDA, which measures the default goal
            "fixed_by_the_competition": self.judged_by(state) if state.exploration else None,
            "the_criterion_is": "only a minimum: the aim is the lowest error, so use the rounds left while "
            "they still improve it",
            "rows": done["rows"],
            "the_search_uses": f"1 of {done['parts']} parts, with every {done['kept_together']} whole"
            if done["kept_together"]
            else f"1 of {done['parts']} parts",
            "validation": "whole weeks of every season" if done["split"] == "weeks" else "the last rows",
            "test_rows": "come without the target: history is learned from training, never from test",
            "table_joins": [j.model_dump(exclude={"reason"}, exclude_none=True) for j in work.plan.joins],
        }
        return [Section("metrics", "competition", data)]

    # Before the search --------------------------------------------------------

    def prepare(self, state: InvestigationState) -> tuple[Stage, str]:
        work = state.competition = CompetitionWork()
        sources = list(state.request.datasets)
        folder = self._run(state, jobs.READ, {}, sources, "tables")
        if not folder:
            return self._stopped(state, "the files could not be read")
        work.tables = json.loads((folder / jobs.TABLES).read_text(encoding="utf-8"))
        problem = self._find_time(state)
        if problem:
            return self._stopped(state, problem)
        self.engine.store.save(state, f"{len(work.tables)} tables were read")
        try:
            work.plan = self._ask_joins(state)
        except LLMError as exc:
            return self.engine._llm_stopped(state, exc)
        self.engine.store.save(state, f"{len(work.plan.joins)} tables to join")

        asked = state.request
        params = {"target": asked.target, "time_column": asked.time_column, "joins": work.plan.joins}
        if asked.competition.rows_per_part:
            params["rows_per_part"] = asked.competition.rows_per_part
        tables = [folder / f"{t['name']}.parquet" for t in work.tables]
        folder = self._run(state, jobs.JOIN, params, tables, "parts")
        if not folder:
            return self._stopped(state, "the tables could not be joined")
        work.prepared = json.loads((folder / jobs.PREPARED).read_text(encoding="utf-8"))
        # From here on, the investigation is about this table.
        state.request.datasets = [str(folder / "train-000.parquet")]
        stage = self.engine._before_design(state)
        return (
            stage,
            f"tables joined, in {work.prepared['parts']} parts; validation by {work.prepared['split']}",
        )

    def _stopped(self, state: InvestigationState, reason: str) -> tuple[Stage, str]:
        if state.competition.problems:
            reason = f"{reason}: {state.competition.problems[-1]}"
        return self.engine._conclude(state, Status.NEEDS_REVIEW, reason, critic=False)

    def _find_time(self, state: InvestigationState) -> str | None:
        """The only column with dates of both train and test, unless the person named it."""
        tables = {t["role"]: t["columns"] for t in state.competition.tables}
        dates = [{c["name"] for c in tables[r] if c["kind"] == "time"} for r in ("train", "test")]
        common, named = sorted(dates[0] & dates[1]), state.request.time_column
        if named:
            return None if named in common else f"{named} does not hold dates in train and test"
        if len(common) > 1:
            return f"several columns hold dates, say which one with --time-column: {', '.join(common)}"
        state.request.time_column = common[0] if common else None
        return None

    def _ask_joins(self, state: InvestigationState) -> JoinPlan:
        tables = state.competition.tables
        if not any(t.get("unique_keys") for t in tables):  # nothing could be joined without repeating rows
            return JoinPlan(joins=[])
        shown = [t for t in tables if t["role"] != "sample_submission"]
        return self.engine._gateway.ask(
            "joins",
            prompts.JOINS,
            [self.engine._request_section(state), Section("metadata", "tables", shown)],
            JoinPlan,
            problems=lambda plan: join_problems(plan, tables),
        )

    # After the verdict --------------------------------------------------------

    def best(self, state: InvestigationState) -> Iteration | None:
        """What the holdout confirmed or, if nothing got there, the best experiment on validation data."""
        done = [i for i in state.iterations if i.result and i.result.status == "succeeded"]
        final = [i for i in done if i.final]
        if final or not done:
            return final[-1] if final else None
        metric = state.iterations[0].design.objective_metric
        return min(done, key=lambda i: i.result.metrics[metric])

    def submit(self, state: InvestigationState) -> tuple[Stage, str]:
        """A failure here is told in the report and does not change the verdict."""
        work, chosen = state.competition, self.best(state)
        work.attempted, work.iteration = True, chosen.number
        self.engine.store.save(state, None)
        root = self._root(state)
        parts, found = work.prepared["parts"], []
        for number in range(parts):
            if number < work.parts_done:  # by a process that was cut short later
                found.append(root / f"predict-{number:03d}" / jobs.PREDICTIONS)
                continue
            self.engine.make_time(state)
            if self.engine._remaining() <= 0:
                work.problems.append(f"no time left after {number} of {parts} parts")
                return Stage.REPORT, f"there is no submission: {work.problems[-1]}"
            pair = [root / "parts" / f"{name}-{number:03d}.parquet" for name in ("train", "test")]
            params = {"parameters": chosen.result.parameters}
            folder = self._run(state, jobs.PREDICT, params, pair, f"predict-{number:03d}")
            if not folder:
                return Stage.REPORT, f"there is no submission: {work.problems[-1]}"
            found.append(folder / jobs.PREDICTIONS)
            work.parts_done = number + 1
            self.engine.store.save(state, f"part {number + 1} of {parts} trained and predicted")
        sources = {t["role"]: root / "tables" / f"{t['name']}.parquet" for t in work.tables}
        params = {k: work.prepared[k] for k in ("id_column", "prediction_column")}
        data = [sources["sample_submission"], sources["test"], *found]
        folder = self._run(state, jobs.WRITE, params, data, "submission")
        if not folder:
            return Stage.REPORT, f"there is no submission: {work.problems[-1]}"
        work.submission = str(folder / jobs.SUBMISSION)
        return Stage.REPORT, f"submission written with iteration {chosen.number}"

    # Helpers ------------------------------------------------------------------

    def _root(self, state: InvestigationState) -> Path:
        return self.engine.lab.workspaces / str(state.request.investigation_id)

    def _run(self, state, job_type: JobType, params: dict, data: list, name: str) -> Path | None:
        """One job of ours in its own process, with the limits of any experiment."""
        engine, limits = self.engine, self.engine.lab.execution
        plain = {k: [v.model_dump() if isinstance(v, BaseModel) else v for v in value]
                 if isinstance(value, list) else value for k, value in params.items()}  # fmt: skip
        job = ExperimentJob(
            investigation_id=state.request.investigation_id,
            job_type=job_type.name,
            hypothesis=job_type.description,
            objective_metric="rows",
            parameters=plain,
            datasets=[str(path) for path in data],
            timeout_seconds=max(1.0, min(limits.default_timeout_seconds, engine._remaining())),
            memory_limit_mb=limits.memory_limit_mb,
            random_seed=limits.default_seed,
            score_holdout=False,
        )
        folder = self._root(state) / name
        result = JobRunner(
            JobRegistry([job_type]), limits, engine.data_roots(state.request), again=engine.again
        ).run(job, folder)
        if result.status != "succeeded":
            state.competition.problems.append(redact(f"{result.error_kind}: {result.error}", 500))
            return None
        state.competition.notes.append(f"{name}: {result.summary}"[:500])
        return folder


def join_problems(plan: JoinPlan, tables: list[dict]) -> list[str]:
    """What the counts already say about a plan. The job checks the rows again."""
    known = {t["name"]: t for t in tables if t["role"] == "extra"}
    sides = {
        side: {c["name"] for t in tables if t["role"] == side for c in t["columns"]}
        for side in ("train", "test")
    }
    found, used = [], set()
    for join in plan.joins:
        names = {"train": join.table, "test": join.table_for_test or join.table}
        if unknown := sorted({*names.values()} - {*known}):
            found.append(f"these tables cannot be joined: {unknown}; choose from {sorted(known)}")
            continue
        if join.table in used:
            found.append(f"{join.table} is joined twice")
        used.add(join.table)
        for side, name in names.items():
            table = known[name]
            if missing := [k for k in join.on if k not in sides[side]]:
                found.append(f"{name}: the {side} rows have no columns {missing} at that point")
            if not any(set(keys) <= set(join.on) for keys in table["unique_keys"]):
                found.append(
                    f"{name}: {join.on} repeats, so rows would be duplicated; "
                    f"what does not repeat is {table['unique_keys'] or 'nothing'}"
                )
            sides[side] |= {c["name"] for c in table["columns"]}
    return list(dict.fromkeys(found))
