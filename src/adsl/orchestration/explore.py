"""The team studies the data before anyone plans: measure -> researchers -> answers -> critic -> agreement.

The engine measures the training and validation periods. Three researchers read those measurements one after
another, each with what the earlier ones found, and may ask for more from a fixed list. The critic questions
the findings with the answers at hand, and the expert writes what the team agrees on: what to clean, which
relations matter and which features to try. The planner, the expert and later rounds receive that agreement.

It guides proposals and is never evidence: a failure here is recorded and the investigation goes on.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from adsl.contracts.experiment import ExperimentJob
from adsl.contracts.investigation import Analyst, Exploration, InvestigationState, Stage
from adsl.contracts.llm import DataBrief, DataDoubts, DataFindings
from adsl.execution.job_types import JobType
from adsl.execution.registry import JobRegistry
from adsl.execution.runner import JobRunner
from adsl.jobs.table_profile import FACTS
from adsl.llm import prompts
from adsl.llm.base import LLMError, QuotaExhausted
from adsl.llm.gateway import Section
from adsl.redaction import redact

if TYPE_CHECKING:
    from adsl.orchestration.engine import Engine

ANALYSTS = {
    "Data quality": prompts.EXPLORE_QUALITY,
    "Relations": prompts.EXPLORE_RELATIONS,
    "Process": prompts.EXPLORE_PROCESS,
}
ALWAYS_TOLD = (
    "what_this_is",
    "time_column",
    "split",
    "seconds_between_instants",
    "several_series_told_apart_by",
    "images",
    "training_cost",
)
CALLS = len(ANALYSTS) + 2  # and the critic and the expert
CALLS_FOR_THE_REST = 4  # a plan, an expert review, the final critic and one repair


class ExploreFlow:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def _studied(self, state: InvestigationState) -> JobType | None:
        """The job type whose data is studied: that of the design, or the first one that knows how."""
        registry = self.engine.registry
        names = [state.manual_design.job_type] if state.manual_design else registry.names
        return next((t for t in map(registry.get, names) if t.explorer), None)

    def wanted(self, state: InvestigationState) -> bool:
        return state.request.explore and bool(state.request.datasets) and self._studied(state) is not None

    def step(self, state: InvestigationState) -> tuple[Stage, str]:
        found = state.exploration = Exploration()
        found.facts = self._measure(state, "exploration", [])
        if found.facts is None:
            return Stage.DESIGN, f"the table could not be explored: {found.problems[-1]}"
        self.engine.store.save(state, "the table was measured")
        if state.variants or not self.engine.profile.data_policy.llm_enabled:
            return Stage.DESIGN, "the table was measured; nobody else plans this investigation"
        if self.engine._gateway.remaining_calls() < CALLS + CALLS_FOR_THE_REST:
            found.problems.append("not enough calls for the team to study the table")
            return Stage.DESIGN, found.problems[-1]
        try:
            self._study(state, found)
        except LLMError as exc:
            if isinstance(exc, QuotaExhausted):
                return self.engine._llm_stopped(state, exc)
            found.problems.append(redact(f"the study was cut short: {exc}", 500))
            return Stage.DESIGN, found.problems[-1]
        return Stage.DESIGN, f"{sum(len(a.findings) for a in found.analysts)} findings, agreed by the team"

    def _study(self, state: InvestigationState, found: Exploration) -> None:
        engine, gateway = self.engine, self.engine._gateway
        columns = self.columns(state)

        def problems(answer: DataFindings) -> list[str]:
            known = {*columns, "hour", "weekday", "weekend", "month", "day_of_year"}
            asked = {name for q in answer.questions for name in (q.column, q.by) if name}
            unknown = sorted(asked - known)
            return [f"questions about columns that do not exist: {unknown}"] if unknown else []

        shared = [
            engine._request_section(state),
            Section("metrics", "table", found.facts),
            *engine.tracks.context(state, brief=False),
        ]
        for name, instructions in ANALYSTS.items():
            sections = [*shared, Section("metrics", "colleagues_so_far", self._talk(found))]
            answer = gateway.ask("explore", instructions, sections, DataFindings, problems=problems)
            found.analysts.append(Analyst(name=name, **answer.model_dump()))
            engine.store.save(
                state, f"{name}: {len(answer.findings)} findings, {len(answer.questions)} questions"
            )

        questions = list(
            {q.model_dump_json(exclude={"why"}): q for a in found.analysts for q in a.questions}.values()
        )
        if questions and state.manual_design:
            found.answers = self._measure(state, "exploration-answers", questions) or []
            engine.store.save(state, f"{len(found.answers)} of {len(questions)} questions were measured")

        talk = Section("metrics", "team", self._talk(found) | {"answers": found.answers})
        doubts = gateway.ask("doubts", prompts.EXPLORE_DOUBTS, [*shared, talk], DataDoubts)
        found.doubts = doubts.doubts
        engine.store.save(state, f"the critic raised {len(found.doubts)} doubts")

        talk = Section("metrics", "team", talk.data | {"doubts_of_the_critic": found.doubts})
        found.brief = gateway.ask("brief", prompts.EXPLORE_BRIEF, [*shared, talk], DataBrief)

    @staticmethod
    def _talk(found: Exploration) -> dict:
        return {
            a.name: a.model_dump(include={"findings", "questions"}, exclude_none=True) for a in found.analysts
        }

    def _measure(self, state: InvestigationState, folder: str, questions: list) -> dict | list | None:
        engine, request = self.engine, state.request
        limits, design = engine.lab.execution, state.manual_design
        studied = self._studied(state)
        job_type = studied.explorer
        params = studied.explorer_params | {"questions": [q.model_dump() for q in questions]}
        if design:
            own = engine.registry.validate_params(design.job_type, design.parameters).model_dump()
            names = {*job_type.params_model.model_fields} - {*params}
            params |= {k: v for k, v in own.items() if k in names}
        elif found := state.exploration.facts:
            params["time_column"] = found["time_column"]
        job = ExperimentJob(
            investigation_id=request.investigation_id,
            job_type=job_type.name,
            hypothesis="Measures the table for the team",
            objective_metric="rows",
            parameters=job_type.params_model.model_validate(params).model_dump(),
            datasets=request.datasets,
            timeout_seconds=max(1.0, min(limits.default_timeout_seconds, engine._remaining())),
            memory_limit_mb=limits.memory_limit_mb,
            random_seed=limits.default_seed,
            score_holdout=False,
        )
        # A plan can be asked for again, never the exploration, so these folders are new.
        directory = engine.lab.workspaces / str(request.investigation_id) / folder
        runner = JobRunner(JobRegistry([job_type]), limits, engine.profile.data_roots)
        result = runner.run(job, directory)
        if result.status != "succeeded":
            state.exploration.problems.append(redact(f"{result.error_kind}: {result.error}", 500))
            return None
        return json.loads((directory / FACTS).read_text(encoding="utf-8"))

    @staticmethod
    def columns(state: InvestigationState) -> list[str]:
        """Every column of the table, or none if it was not explored."""
        found = state.exploration
        if not found or not found.facts:
            return []
        return [*(c["name"] for c in found.facts["columns"]), *found.facts["other_columns"]]

    @staticmethod
    def section(state: InvestigationState) -> list[Section]:
        """What later proposals receive: the agreement, and the table itself in few words."""
        found = state.exploration
        if not found or not found.facts:
            return []
        facts = found.facts
        table = {
            "columns": [
                {k: c[k] for k in ("name", "kind", "missing", "distinct") if k in c} for c in facts["columns"]
            ],
            "other_columns": facts["other_columns"],
        } | {k: facts[k] for k in ALWAYS_TOLD if k in facts}
        if not found.brief:  # nobody summarized the measurements
            keys = ("relations_with_the_target", "target", "warnings")
            table |= {k: facts[k] for k in keys if k in facts}
            return [Section("metrics", "table", table)]
        return [
            Section("metrics", "table", table),
            Section("metrics", "team_brief", found.brief.model_dump()),
        ]
