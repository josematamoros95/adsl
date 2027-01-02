"""The data is studied before anyone plans: EDA -> researchers -> answers -> critic -> agreement.

The EDA is a stage of its own for tables: the engine measures the training rows, with no model call, and the
planner always receives that profile. It needs to know the target, the time column and the split first, from
the design file or from the request, because they say which rows are for training.

Then the team studies it, unless the request says no. With a feature plan (features.py), that plan is the
agreement and there is no other. Three researchers, or one per track if they talk, read those measurements
one after another, each with what the earlier ones found, and may ask for more from a fixed list. The
critic questions
the findings with the answers at hand, and the expert writes what the team agrees on: what to clean, which
relations matter and which features to try. The planner, the expert and later rounds receive that agreement.

It guides proposals and is never evidence: a failure here is recorded and the investigation goes on.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from adsl.contracts.experiment import ExperimentJob
from adsl.contracts.investigation import (
    Analyst,
    Exploration,
    InvestigationRequest,
    InvestigationState,
    Stage,
    Status,
)
from adsl.contracts.llm import DataBrief, DataDoubts, DataFindings
from adsl.execution.job_types import JobType
from adsl.execution.registry import JobRegistry
from adsl.execution.runner import JobRunner
from adsl.jobs.table_profile import FACTS
from adsl.jobs.table_profile import JOB as TABLE_PROFILE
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
    "Stability": prompts.EXPLORE_STABILITY,
    "Features": prompts.EXPLORE_FEATURES,
    "Signal": prompts.EXPLORE_SIGNAL,
}
USUAL_TEAM = 3  # the first ones; when the tracks talk, one for each track
SAID_IN_A_LARGE_TEAM = {"findings": 3, "questions": 2}  # of each, so that all of it fits in a prompt
# What decides which rows are for training: nobody may change it once the EDA has looked at them.
SPLIT_PARAMS = (
    "target",
    "time_column",
    "group_column",
    "validation_fraction",
    "holdout_fraction",
    "split",
    "validation_periods",
)
ALWAYS_TOLD = (
    "measured_on",
    "what_this_is",
    "time_column",
    "split",
    "seconds_between_instants",
    "several_series_told_apart_by",
    "images",
    "training_cost",
    "target",
    "warnings",
    "frozen_inputs",
    "outliers_in_inputs",
    "signals_ahead_of_the_target",
    "possible_leakage",
    "inputs_that_moved_in_the_last_quarter_in_deviations",
    "nearly_identical_inputs",
    "correlation_of_the_target_with_elapsed_days",
)
RELATIONS = "relations_with_the_target"
RELATIONS_WITH_A_BRIEF = 10  # the agreement already tells the ones that matter
CALLS_FOR_THE_REST = 4  # a plan, an expert review, the final critic and one repair


def analysts(request: InvestigationRequest) -> list[str]:
    return list(ANALYSTS)[: max(USUAL_TEAM, request.tracks if request.talk else 0)]


def _task(job_type: JobType) -> str:
    return job_type.explorer_params.get("task", "regression")


class ExploreFlow:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def _tabular(self) -> list[JobType]:
        registry = self.engine.registry
        return [t for t in map(registry.get, registry.names) if t.explorer is TABLE_PROFILE]

    def _studied(self, state: InvestigationState) -> JobType | None:
        """The job type whose data is studied: that of the design, or the first one that knows how."""
        registry = self.engine.registry
        names = [state.manual_design.job_type] if state.manual_design else registry.names
        return next((t for t in map(registry.get, names) if t.explorer), None)

    def request_problem(self, request: InvestigationRequest) -> str | None:
        """A table needs a target before the EDA: without it nobody knows which rows are for training."""
        registry = self.engine.registry
        readers = [t for t in map(registry.get, registry.names) if t.requires_data]
        if not request.datasets or request.target or not readers:
            return None
        if all(t.explorer is TABLE_PROFILE for t in readers):
            return "say what to predict: --target and --time-column, or a design file with --design"
        return None

    def next_stage(self, state: InvestigationState) -> Stage | None:
        """What has to run before the design, wherever the design comes from."""
        studied = self._studied(state)
        if state.exploration or not state.request.datasets or not studied:
            return None
        if studied.explorer is TABLE_PROFILE:
            return Stage.EDA if state.manual_design or state.request.target else None
        return Stage.EXPLORE if state.request.explore else None

    def question(self, state: InvestigationState) -> dict:
        """The split parameters that the request fixed. A design file fixes its own."""
        if state.manual_design or not state.request.target:
            return {}
        job_type = self.job_type(state) or next(iter(self._tabular()), None)
        if not job_type:
            return {}
        given = {"target": state.request.target, "time_column": state.request.time_column}
        defaults = job_type.params_model.model_validate(given).model_dump()
        fixed = {k: v for k, v in defaults.items() if k in SPLIT_PARAMS}
        return fixed | self.engine.competition.question(state) | self.engine.features.exclusions(state)

    def job_type(self, state: InvestigationState) -> JobType | None:
        """The only one a plan may use: each kind of target has its own split."""
        facts = state.exploration.facts if state.exploration else None
        if state.manual_design or not state.request.target or not facts:
            return None
        return next((t for t in self._tabular() if _task(t) == facts["task"]), None)

    def may_send(self) -> bool:
        policy = self.engine.profile.data_policy
        return policy.llm_enabled and "metrics" in policy.allowed_payload

    def eda(self, state: InvestigationState) -> tuple[Stage, str]:
        """Measured by the engine, in its own process. No model takes part."""
        found = state.exploration = Exploration()
        found.facts = self._measure(state, "eda", [])
        if found.facts is None:
            message = f"the table could not be measured: {found.problems[-1]}"
            if state.manual_design:
                return Stage.DESIGN, message
            return self.engine._conclude(state, Status.NEEDS_REVIEW, message, critic=False)
        if not state.manual_design and not self.job_type(state):
            reason = f"the profile has no job type for a {found.facts['task']} target"
            return self.engine._conclude(state, Status.NEEDS_REVIEW, reason, critic=False)
        team = state.request.explore and not state.variants and self.may_send()
        message = f"{found.facts['rows']} training rows measured; validation and holdout were not read"
        return (Stage.EXPLORE if team else Stage.DESIGN), message

    def step(self, state: InvestigationState) -> tuple[Stage, str]:
        if state.exploration is None:  # not a table: the data is measured here
            state.exploration = Exploration()
            state.exploration.facts = self._measure(state, "exploration", [])
        found = state.exploration
        if found.facts is None:
            return Stage.DESIGN, f"the data could not be explored: {found.problems[-1]}"
        self.engine.store.save(state, "the data was measured")
        if state.variants or not self.may_send():
            return Stage.DESIGN, "the data was measured; nobody else plans this investigation"
        if self.engine._gateway.remaining_calls() < len(analysts(state.request)) + 2 + CALLS_FOR_THE_REST:
            found.problems.append("not enough calls for the team to study the table")
            return Stage.DESIGN, found.problems[-1]
        try:
            self._study(state, found)
        except LLMError as exc:
            if isinstance(exc, QuotaExhausted):
                return self.engine._llm_stopped(state, exc)
            found.problems.append(redact(f"the study was cut short: {exc}", 500))
            return Stage.DESIGN, found.problems[-1]
        return Stage.DESIGN, f"{sum(len(a.findings) for a in found.analysts)} findings of the team"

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
        team = analysts(state.request)
        for name in team:
            if any(a.name == name for a in found.analysts):
                continue  # the study was cut short after this one
            sections = [*shared, Section("metrics", "colleagues_so_far", self.talk(found))]
            answer = gateway.ask("explore", ANALYSTS[name], sections, DataFindings, problems=problems)
            said = answer.model_dump()
            if len(team) > USUAL_TEAM:
                said = {k: v[: SAID_IN_A_LARGE_TEAM[k]] for k, v in said.items()}
            found.analysts.append(Analyst(name=name, **said))
            engine.store.save(
                state, f"{name}: {len(said['findings'])} findings, {len(said['questions'])} questions"
            )

        questions = list(
            {q.model_dump_json(exclude={"why"}): q for a in found.analysts for q in a.questions}.values()
        )
        if questions and not found.answers and (state.manual_design or state.request.target):
            found.answers = self._measure(state, "exploration-answers", questions) or []
            engine.store.save(state, f"{len(found.answers)} of {len(questions)} questions were measured")

        talk = Section("metrics", "team", self.talk(found))
        if not found.doubts:
            doubts = gateway.ask("doubts", prompts.EXPLORE_DOUBTS, [*shared, talk], DataDoubts)
            found.doubts = doubts.doubts
            engine.store.save(state, f"the critic raised {len(found.doubts)} doubts")

        if engine.features.wanted(state):
            return  # the feature plan closes the study: it is what the team agrees on
        talk = Section("metrics", "team", self.talk(found))
        found.brief = gateway.ask("brief", prompts.EXPLORE_BRIEF, [*shared, talk], DataBrief)

    @staticmethod
    def talk(found: Exploration) -> dict:
        """What the team has said so far."""
        said = {
            a.name: a.model_dump(include={"findings", "questions"}, exclude_none=True) for a in found.analysts
        }
        said |= {"answers": found.answers} if found.answers else {}
        return said | ({"doubts_of_the_critic": found.doubts} if found.doubts else {})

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
        elif request.target:
            names = job_type.params_model.model_fields
            params |= {k: v for k, v in self.question(state).items() if k in names}
            kind = "regression" if request.competition else "any"
            params["task"] = (state.exploration.facts or {"task": kind})["task"]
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
        runner = JobRunner(JobRegistry([job_type]), limits, engine.data_roots(request), again=engine.again)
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

    def section(self, state: InvestigationState) -> list[Section]:
        """What later proposals receive: the profile of the EDA and the agreement, if the team wrote one."""
        found = state.exploration
        if not found or not found.facts or not self.may_send():
            return []
        facts = found.facts
        table = {
            "columns": [
                {k: c[k] for k in ("name", "kind", "missing", "distinct") if k in c} for c in facts["columns"]
            ],
            "other_columns": facts["other_columns"],
        } | {k: facts[k] for k in ALWAYS_TOLD if k in facts}
        if RELATIONS in facts:
            table[RELATIONS] = facts[RELATIONS][: RELATIONS_WITH_A_BRIEF if found.brief else None]
        if not found.brief:
            return [Section("metrics", "table", table)]
        return [
            Section("metrics", "table", table),
            Section("metrics", "team_brief", found.brief.model_dump()),
        ]
