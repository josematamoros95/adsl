"""The feature plan: one model call turns the findings of the EDA into declarative steps.

eda -> (team) -> features -> design -> approval

The plan has a base that every track shares and a variation for each one. Every step cites a finding of the
EDA, and ADSL checks that the finding exists and is about those columns. A proposal then names one of the sets
of the plan and the engine writes its steps, so that the base cannot drift between tracks. After a round,
steps can be adjusted one by one; the exclusions are frozen with the question.

The person approves it together with the design. If it fails, the investigation goes on without it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import ValidationError

from adsl.contracts.investigation import FeatureWork, InvestigationState, Stage
from adsl.contracts.llm import FeaturePlan
from adsl.llm import prompts
from adsl.llm.base import LLMError, QuotaExhausted
from adsl.llm.gateway import Section
from adsl.redaction import redact

if TYPE_CHECKING:
    from adsl.orchestration.engine import Engine

CALLS_NEEDED = 4  # this one, a plan, a review or redesign, and the critic
SET = "feature_set"  # how a proposal names one of the sets of the plan
# What the steps replace. With a plan, a model cannot also ask for features this way.
REPLACED = ("lags", "rolling_windows", "past_of", "top_features", "impute", "ratios", "history")


# Where the context shows what each finding is about.
WHERE = {
    "missing": "columns whose missing is over 0, in table.columns",
    "frozen": "table.frozen_inputs",
    "outliers": "table.outliers_in_inputs",
    "ahead": "table.signals_ahead_of_the_target",
    "leakage": "table.possible_leakage",
    "moved": "table.inputs_that_moved_in_the_last_quarter_in_deviations",
    "nearly_identical": "table.nearly_identical_inputs",
    "relations": "table.relations_with_the_target",
    "team_answer": "the columns asked about in team.answers",
}


def findings(facts: dict, answers: list[dict] = ()) -> dict[str, list[str]]:
    """The columns that each finding of the EDA is about: what a step may cite."""

    def names(key: str) -> list[str]:
        return [item["column"] for item in facts.get(key) or []]

    asked = [a["question"] for a in answers]
    found = {
        "missing": [c["name"] for c in facts["columns"] if c.get("missing")],
        "frozen": names("frozen_inputs"),
        "outliers": names("outliers_in_inputs"),
        "ahead": names("signals_ahead_of_the_target"),
        "leakage": names("possible_leakage"),
        "moved": list(facts.get("inputs_that_moved_in_the_last_quarter_in_deviations") or {}),
        "nearly_identical": [
            n for pair in facts.get("nearly_identical_inputs") or [] for n in pair["columns"]
        ],
        "relations": names("relations_with_the_target"),
        "team_answer": [q[k] for q in asked for k in ("column", "by") if q.get(k)],
    }
    return {name: list(dict.fromkeys(columns)) for name, columns in found.items() if columns}


class FeatureFlow:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def wanted(self, state: InvestigationState) -> bool:
        """Only with the EDA of a table, and if a model is going to propose something."""
        request, found = state.request, state.exploration
        alone = state.manual_design and not request.tracks and request.max_iterations == 1
        return bool(
            request.features
            and not state.variants
            and not alone
            and found
            and found.facts
            and "task" in found.facts  # an EDA of training rows; older studies also measured validation
            and self.engine.explore.may_send()
        )

    def next_stage(self, state: InvestigationState) -> Stage | None:
        pending = state.features is None and not state.iterations
        return Stage.FEATURES if pending and self.wanted(state) else None

    def step(self, state: InvestigationState) -> tuple[Stage, str]:
        work = state.features = FeatureWork()
        if self.engine._gateway.remaining_calls() < CALLS_NEEDED:
            work.problems.append("not enough calls for a feature plan")
            return Stage.DESIGN, work.problems[-1]
        try:
            work.plan = self._ask(state)
        except LLMError as exc:
            if isinstance(exc, QuotaExhausted):
                return self.engine._llm_stopped(state, exc)
            work.problems.append(redact(f"there is no feature plan: {exc}", 500))
            return Stage.DESIGN, work.problems[-1]
        plan = work.plan
        return Stage.DESIGN, f"{len(plan.base)} common steps and {len(plan.variations)} variations"

    def _ask(self, state: InvestigationState) -> FeaturePlan:
        engine, explore, found = self.engine, self.engine.explore, state.exploration
        known = findings(found.facts, found.answers)
        question, excluded = self._question(state)
        purpose = {
            "number_of_tracks": max(1, state.request.tracks - bool(state.manual_design)),
            "question": question,
            "frozen_exclusions": excluded if state.manual_design else "you decide them, in exclude",
            "where_each_finding_is": {k: v for k, v in WHERE.items() if k in known},
        }
        sections = [
            engine._request_section(state),
            *explore.section(state),
            Section("metrics", "plan_for", purpose),
            *([Section("metrics", "team", explore.talk(found))] if found.analysts else []),
            *engine.tracks.context(state, brief=False),
        ]
        return engine._gateway.ask(
            "features",
            prompts.FEATURES,
            sections,
            FeaturePlan,
            problems=lambda plan: self._problems(state, plan, known),
        )

    def _question(self, state: InvestigationState) -> tuple[dict, list[str]]:
        """What decides which columns and operations are possible, and what the person excluded."""
        design = state.manual_design
        if not design:
            return self.engine.explore.question(state), []
        params = self.engine.registry.validate_params(design.job_type, design.parameters)
        return {"target": params.target, "time_column": params.time_column}, params.exclude

    def _problems(self, state: InvestigationState, plan: FeaturePlan, known: dict) -> list[str]:
        question, excluded = self._question(state)
        design = state.manual_design
        found = []
        if design and plan.exclude:
            found.append("the design file already froze the exclusions: leave exclude empty")
        for item in plan.exclude:
            if item.column not in known.get(item.finding, []):
                found.append(f"exclude {item.column}: {item.finding} says nothing about it")
        for step in (*plan.base, *(s for v in plan.variations for s in v.add)):
            if silent := [c for c in step.columns if c not in known.get(step.finding, [])]:
                found.append(f"{step.label}: {step.finding} says nothing about {silent}")
        names = [v.name.lower() for v in plan.variations]
        if len({*names, "base"}) <= len(names):
            found.append("every variation needs its own name, and base is taken")
        for one in plan.variations:
            if wrong := [n for n in one.without if not 1 <= n <= len(plan.base)]:
                found.append(f"{one.name}: the base has no steps {wrong}")
            if not one.without and not one.add:
                found.append(f"{one.name} changes nothing of the base")
        if found:
            return found[:12]
        job = design.job_type if design else self.engine.explore.job_type(state).name
        job_type = self.engine.registry.get(job)
        question = {k: v for k, v in question.items() if k in job_type.params_model.model_fields}
        exclude = excluded or [item.column for item in plan.exclude]
        columns = self.engine.explore.columns(state)
        for name, steps in plan.sets().items():
            try:
                params = job_type.params_model.model_validate(question | {"exclude": exclude, "steps": steps})
            except ValidationError as exc:
                found += [f"{name}: {e['msg']}" for e in exc.errors()[:3]]
                continue
            found += [f"{name}: {text}" for text in job_type.check(params, columns, state.exploration.facts)]
        return list(dict.fromkeys(text for text in found if "give a grid" not in text))

    # What proposals do with it -----------------------------------------------

    @staticmethod
    def plan(state: InvestigationState) -> FeaturePlan | None:
        return state.features.plan if state.features else None

    def exclusions(self, state: InvestigationState) -> dict:
        """They join the question, which no proposal can change. A design file brings its own."""
        plan = self.plan(state)
        return {"exclude": [e.column for e in plan.exclude]} if plan and not state.manual_design else {}

    def resolve(self, state: InvestigationState, parameters: dict) -> dict:
        """The parameters of a proposal, with the steps of the set it names. ValueError if they are wrong."""
        plan, own = self.plan(state), dict(parameters)
        name = own.pop(SET, None)
        if not plan:
            if name:
                raise ValueError(f"there is no feature plan: leave out {SET}")
            return own
        if asked := [k for k in self.replaced(state) if k in own]:
            raise ValueError(f"the feature plan decides the features: leave out {asked} and give {SET}")
        if "steps" in own:
            if name:
                raise ValueError(f"give {SET} or steps, not both")
            if not state.iterations:
                raise ValueError(f"the first experiments use the plan: give {SET}, not steps")
            return own
        sets = plan.sets()
        if (name or "base") not in sets:
            raise ValueError(f"{SET} must be one of {list(sets)}")
        return own | {"steps": sets[name or "base"]}

    def replaced(self, state: InvestigationState) -> tuple[str, ...]:
        allowed = self.engine.competition.allowed(state)
        return tuple(name for name in REPLACED if name not in allowed)

    def hidden(self, state: InvestigationState) -> tuple[str, ...]:
        """Parameters that are not offered, so that nobody proposes them."""
        if not self.plan(state):
            return ()
        replaced = self.replaced(state)
        return replaced if state.iterations else (*replaced, "steps")

    def section(self, state: InvestigationState) -> list[Section]:
        plan = self.plan(state)
        if not plan or not self.engine.explore.may_send():
            return []
        how = f"in every proposal, give parameters.{SET} the name of a variation, or base (the default)"
        if state.iterations:
            how += "; or give parameters.steps, the complete list, to adjust them"
        data = {"how_to_use_it": how} | plan.model_dump(exclude_none=True)
        return [Section("metrics", "feature_plan", data)]
