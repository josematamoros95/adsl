"""Parallel tracks: several lines of work at once, judged together by one expert.

plan -> approval -> run every track -> evaluate -> expert -+-> confirm the chosen one on the holdout
                         ^                                 |
                         +------- next round --------------+

Tracks are scored on validation data only. The expert decides where to spend the next round and which
experiment deserves confirmation, but can only choose among those that met the frozen criteria, and only
the measurement on the holdout can accept it.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from pydantic import ValidationError

from adsl.contracts.investigation import (
    Consultation,
    EarlierWork,
    ExpertRecord,
    InvestigationState,
    Iteration,
    Stage,
    Status,
)
from adsl.contracts.llm import ExperimentDesign, ExpertReview, Help, Plan, TrackPlan, TrackStep
from adsl.contracts.result import Diagnostics
from adsl.execution.evaluator import evaluate
from adsl.execution.job_types import JobType
from adsl.llm import prompts
from adsl.llm.base import LLMError, PromptTooLong
from adsl.llm.gateway import Section
from adsl.orchestration.library import LibraryFlow

if TYPE_CHECKING:
    from adsl.orchestration.engine import Engine

REFERENCE = "Reference"  # the experiment of the user's design file
CALLS_FOR_EXPERT_AND_CRITIC = 2
FAR_BEHIND = 0.25  # of the best value: a track this much worse may ask for help
MAX_LESSONS = 30
MAX_EARLIER_EXPERIMENTS = 40


class TrackFlow:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    # Stages ----------------------------------------------------------------

    def plan(self, state: InvestigationState) -> tuple[Stage, str]:
        """The first round. Later ones come from the expert."""
        try:
            designs = self._plan_with_design(state) if state.manual_design else self._plan_openly(state)
        except LLMError as exc:
            return self.engine._llm_stopped(state, exc)
        self._append(state, designs, 1)
        return Stage.APPROVAL, f"round 1: {', '.join(track for track, _ in designs)}"

    def evaluate(self, state: InvestigationState) -> tuple[Stage, str]:
        engine, job_type = self.engine, self.engine._job_type(state)
        fresh = [i for i in state.iterations if i.result and not i.evaluation]
        for iteration in fresh:
            found = evaluate(iteration.design, iteration.result, job_type, holdout=iteration.final)
            if found.decision == "accepted":
                found = engine._check_reproducibility(state, iteration, found)
            iteration.evaluation = found
            engine._track(state, lambda i=iteration: engine.tracker.log_iteration(state, i))
        last = state.iterations[-1]
        self._note_failures(state)
        if last.final:
            reason = f"{last.track}, iteration {self._source(state, last)}: {last.evaluation.rationale}"
            if last.result.status != "succeeded":
                return engine._conclude(state, Status.NEEDS_REVIEW, reason, critic=False)
            return engine._conclude(state, Status(last.evaluation.decision), reason, critic=True)
        group = [i for i in state.iterations if i.round == last.round]
        if all(i.result.status == "rejected" for i in group):
            return engine._conclude(state, Status.NEEDS_REVIEW, last.evaluation.rationale, critic=False)
        passed = sum(i.evaluation.decision == "passed_validation" for i in group)
        outcome = f"round {last.round}: {passed} of {len(group)} experiments met the criteria"
        if asked := self._ask_for_help(state, group):
            return Stage.APPROVAL, f"{outcome}; {asked}"
        return Stage.EXPERT, outcome

    def _ask_for_help(self, state: InvestigationState, group: list[Iteration]) -> str | None:
        """At most once a round, a track in trouble asks the best one and tries again. Never the holdout."""
        engine, current = self.engine, group[0].round
        calls = CALLS_FOR_EXPERT_AND_CRITIC + state.request.max_rounds - current + 1
        if (
            not state.request.consult
            or any(c.round == current for c in state.consultations)
            or engine._gateway.remaining_calls() < calls
            or engine._remaining() <= 0
        ):
            return None
        metric = state.iterations[0].design.objective_metric
        measured = [i for i in group if i.result.status == "succeeded" and metric in i.result.metrics]
        if not measured:
            return None
        best = self._best(state, measured)
        value = best.result.metrics[metric]

        def gap(iteration: Iteration) -> float:
            return abs(iteration.result.metrics[metric] - value) / (abs(value) or 1)

        failed = next((i for i in group if i.result.status == "failed"), None)
        behind = max(measured, key=gap)
        if failed:
            asker, reason = failed, f"its experiment failed ({failed.result.error_kind})"
        elif gap(behind) > FAR_BEHIND:
            asker, reason = behind, f"its {metric} is {gap(behind):.0%} behind"
        else:
            return None
        record = Consultation(round=current, track=asker.track, helper=best.track, reason=reason)
        state.consultations.append(record)
        engine.store.save(state, None)
        try:
            answer = self._ask_colleague(state, asker, best, reason)
        except LLMError:  # the expert reviews the round as it is
            return None
        record.question, record.answer = answer.question, answer.answer
        step = TrackStep(
            track=asker.track,
            hypothesis=answer.hypothesis,
            rationale=answer.answer,
            parameters=answer.parameters,
            papers=asker.design.papers,
        )
        design = self._design(state, state.iterations[0].design, step, self._fixed(state))
        self._append(state, [(asker.track, design)], current)
        return f"{asker.track} asked {best.track} for help"

    def review(self, state: InvestigationState) -> tuple[Stage, str]:
        current = state.iterations[-1].round
        if not state.reviews or state.reviews[-1].round != current:
            if (
                self.engine._gateway.remaining_calls() < CALLS_FOR_EXPERT_AND_CRITIC
                or self.engine._remaining() <= 0
            ):
                return self._without_expert(state)
            if papers := self.engine.talk.step(state, current):
                return papers
            try:
                answer = self._ask_expert(state, current)
            except PromptTooLong:  # what was measured is still good
                return self._without_expert(state, "the experiments no longer fit in an expert review")
            except LLMError as exc:
                return self.engine._llm_stopped(state, exc)
            note = state.notes[-1] if state.notes else None
            state.reviews.append(ExpertRecord(round=current, review=answer, note=note))
            if state.request.pause_after_review:
                state.status = Status.AWAITING_APPROVAL
                return Stage.EXPERT, f"round {current}: the expert's decision waits for a person"
        return self._apply(state, state.reviews[-1].review, current)

    def _apply(self, state: InvestigationState, review: ExpertReview, current: int) -> tuple[Stage, str]:
        if review.decision == "continue":
            first = state.iterations[0].design
            designs = [
                (step.track, self._design(state, first, step, self._fixed(state)))
                for step in review.next_steps
            ]
            self._append(state, designs, current + 1)
            return Stage.APPROVAL, f"round {current + 1}: {', '.join(track for track, _ in designs)}"
        if review.chosen_iteration is not None:
            chosen = next(i for i in state.iterations if i.number == review.chosen_iteration)
            return self._confirm(state, chosen, "chosen by the expert")
        if self._passed(state):
            reason = "tracks met the criteria on validation data, but the expert trusts none of them"
            return self.engine._conclude(state, Status.NEEDS_REVIEW, reason, critic=True)
        return self._nothing_passed(state, f"no track met the criteria in {current} round(s)")

    def _without_expert(
        self, state: InvestigationState, limit: str = "no calls or time left for another expert review"
    ) -> tuple[Stage, str]:
        passed = self._passed(state)
        if not passed:
            return self._nothing_passed(state, f"{limit}; no track met the criteria")
        return self._confirm(state, self._best(state, passed), f"best on validation data; {limit}")

    def _nothing_passed(self, state: InvestigationState, reason: str) -> tuple[Stage, str]:
        measured = any(i.result.status == "succeeded" for i in state.iterations)
        verdict = Status.REJECTED if measured else Status.FAILED
        return self.engine._conclude(state, verdict, reason, critic=measured)

    def _confirm(self, state: InvestigationState, chosen: Iteration, why: str) -> tuple[Stage, str]:
        update = {"hypothesis": f"Confirms iteration {chosen.number} ({chosen.track}) on the holdout"}
        state.iterations.append(
            Iteration(
                number=len(state.iterations) + 1,
                design=chosen.design.model_copy(update=update),
                track=chosen.track,
                round=chosen.round,
                final=True,
            )
        )
        return Stage.EXECUTE, f"iteration {chosen.number} ({chosen.track}), {why}, goes to the holdout"

    # Model calls -----------------------------------------------------------

    def _plan_with_design(self, state: InvestigationState) -> list[tuple[str, ExperimentDesign]]:
        engine, manual = self.engine, state.manual_design
        job_type = engine.registry.get(manual.job_type)
        fixed = self._fixed(state)
        reference = engine.registry.validate_params(manual.job_type, manual.parameters)
        wanted = state.request.tracks - 1

        def problems(answer: TrackPlan) -> list[str]:
            found = self._step_problems(state, answer.tracks, wanted, job_type, fixed, [reference])
            if any(step.track.lower() == REFERENCE.lower() for step in answer.tracks):
                found.append(f"the name {REFERENCE} is taken")
            return found

        sections = [
            engine._request_section(state),
            Section(
                "metadata",
                "plan_for",
                {
                    "number_of_tracks": wanted,
                    "job_type": engine._describe(job_type, state),
                    "fixed_parameters": fixed,
                    "reference_experiment": reference.model_dump(),
                    "acceptance_criteria": [c.model_dump() for c in manual.acceptance_criteria],
                },
            ),
            *self.context(state),
        ]
        answer = engine._gateway.ask("plan", prompts.PLAN_TRACKS, sections, TrackPlan, problems=problems)
        return [(REFERENCE, manual)] + [
            (s.track, self._design(state, manual, s, fixed)) for s in answer.tracks
        ]

    def _plan_openly(self, state: InvestigationState) -> list[tuple[str, ExperimentDesign]]:
        engine = self.engine
        question, names = engine.explore.question(state), engine.job_names(state)

        def designs(answer: Plan) -> list[tuple[str, ExperimentDesign]]:
            shared = answer.model_dump(include={"job_type", "objective_metric", "acceptance_criteria"})
            shared |= engine.competition.judged_by(state)
            found = []
            for step in answer.tracks:
                own = step.model_dump(exclude={"track"})
                own["parameters"] = question | engine.features.resolve(state, own["parameters"])
                found.append((step.track, ExperimentDesign.model_validate(shared | own)))
            return found

        def problems(answer: Plan) -> list[str]:
            if answer.job_type not in names:
                return [f"job_type must be one of {names}"]
            job_type = engine.registry.get(answer.job_type)
            try:
                planned = [design for _, design in designs(answer)]
            except ValueError as exc:
                return [str(exc)]
            found = [p for design in planned for p in engine._model_design_problems(state, design)]
            if found:
                return list(dict.fromkeys(found))
            first = engine.registry.validate_params(answer.job_type, planned[0].parameters)
            fixed = self._fixed_of(state, job_type, first.model_dump())
            for step, design in zip(answer.tracks, planned, strict=True):
                params = engine.registry.validate_params(answer.job_type, design.parameters)
                if self._fixed_of(state, job_type, params.model_dump()) != fixed:
                    found.append(f"track {step.track!r} changes a fixed parameter: {', '.join(fixed)}")
            return found + self._step_problems(
                state, answer.tracks, state.request.tracks, job_type, question, []
            )

        catalog = [
            engine._describe(job_type, state) | {"fixed_parameters": self._fixed_names(state, job_type)}
            for job_type in map(engine.registry.get, names)
        ]
        sections = [
            engine._request_section(state),
            Section(
                "metadata",
                "plan_for",
                {"number_of_tracks": state.request.tracks, "available_job_types": catalog},
            ),
            *engine.question_section(state),
            *([Section("metadata", "triage", state.triage.model_dump())] if state.triage else []),
            *self.context(state),
        ]
        return designs(engine._gateway.ask("plan", prompts.PLAN, sections, Plan, problems=problems))

    def _ask_expert(self, state: InvestigationState, current: int) -> ExpertReview:
        engine, job_type = self.engine, self.engine._job_type(state)
        fixed = self._fixed(state)
        tried = [
            engine.registry.validate_params(i.design.job_type, i.design.parameters) for i in state.iterations
        ]
        rounds_left = state.request.max_rounds - current
        active = {i.track for i in state.iterations if i.round == current}
        passed = [i.number for i in self._passed(state)]

        def problems(answer: ExpertReview) -> list[str]:
            if answer.decision == "finish":
                found = ["finish takes no next_steps"] if answer.next_steps else []
                if answer.chosen_iteration is not None and answer.chosen_iteration not in passed:
                    found.append(f"chosen_iteration must be null or one that passed validation: {passed}")
                return found
            if rounds_left <= 0:
                return ["no rounds are left: decide finish"]
            found = ["continue takes no chosen_iteration"] if answer.chosen_iteration is not None else []
            going, dropped = {s.track for s in answer.next_steps}, {s.track for s in answer.stopped}
            if missing := active - going - dropped:
                found.append(f"say what happens to every active track: {sorted(missing)}")
            if both := going & dropped:
                found.append(f"tracks both stopped and continued: {sorted(both)}")
            if unknown := dropped - active:
                found.append(f"stopped tracks that are not active: {sorted(unknown)}")
            return found + self._step_problems(
                state, answer.next_steps, state.request.tracks, job_type, fixed, tried
            )

        sections = [
            engine._request_section(state),
            Section(
                "metadata",
                "situation",
                {
                    "round": current,
                    "rounds_left": rounds_left,
                    "max_tracks": state.request.tracks,
                    "active_tracks": sorted(active),
                    "iterations_that_passed_validation": passed,
                    "fixed_parameters": fixed,
                    "job_type": engine._describe(job_type, state, fixed),
                    "consultations": [c.model_dump() for c in state.consultations],
                },
            ),
            engine._history_section(state, holdout=False),
            self.reviews_section(state),
            *engine.talk.section(state, current),
            *self.failures_section(state),
            *self.context(state),
        ]
        return engine._gateway.ask("expert", prompts.EXPERT, sections, ExpertReview, problems=problems)

    def _ask_colleague(
        self, state: InvestigationState, asker: Iteration, helper: Iteration, reason: str
    ) -> Help:
        engine, job_type = self.engine, self.engine._job_type(state)
        fixed, hidden = self._fixed(state), job_type.holdout_metrics
        tried = [
            engine.registry.validate_params(i.design.job_type, i.design.parameters) for i in state.iterations
        ]

        def problems(answer: Help) -> list[str]:
            step = TrackStep(
                track=asker.track, hypothesis=answer.hypothesis, rationale="", parameters=answer.parameters
            )
            return self._step_problems(state, [step], 1, job_type, fixed, tried)

        def facts(iteration: Iteration) -> dict:
            result = iteration.result
            return {
                "track": iteration.track,
                "hypothesis": iteration.design.hypothesis,
                "parameters": iteration.design.parameters,
                "metrics": {k: v for k, v in result.metrics.items() if k not in hidden},
                "summary": result.summary,
                "error": result.error_kind,
            }

        sections = [
            engine._request_section(state),
            Section(
                "metadata", "job_type", engine._describe(job_type, state, fixed) | {"fixed_parameters": fixed}
            ),
            Section(
                "metrics",
                "consultation",
                {"asks": facts(asker), "why": reason, "colleague": facts(helper)},
            ),
            *engine.features.section(state),
        ]
        return engine._gateway.ask("help", prompts.HELP, sections, Help, problems=problems)

    # Context ---------------------------------------------------------------

    def context(self, state: InvestigationState, brief: bool = True) -> list[Section]:
        """What the person said, what earlier investigations found and what papers say, if anything."""
        found = []
        if state.notes:
            found.append(Section("metadata", "guidance_from_the_person", state.notes))
        if state.earlier:
            data = state.earlier.model_dump(exclude={"investigations"}, exclude_none=True)
            data |= without_repeating(data["experiments"], "experiments")
            found.append(
                Section(
                    "metrics",
                    "earlier_investigations",
                    data,
                )
            )
        found += LibraryFlow.section(state) + self.engine.competition.section(state)
        if brief:
            found += self.engine.explore.section(state) + self.engine.features.section(state)
        return found

    @staticmethod
    def reviews_section(state: InvestigationState) -> Section:
        fields = {"summary", "lessons", "decision", "chosen_iteration", "stopped"}
        reviews = [{"round": r.round} | r.review.model_dump(include=fields) for r in state.reviews]
        return Section("metrics", "expert_reviews_so_far", reviews)

    def _note_failures(self, state: InvestigationState) -> None:
        """Keep where the best experiment so far fails, for the expert and for the next cycle."""
        metric = state.iterations[0].design.objective_metric
        done = [i for i in state.iterations if not i.final and i.result and metric in i.result.metrics]
        if not done:
            return
        best = self._best(state, done)
        folder = self.engine.lab.workspaces / str(state.request.investigation_id)
        try:
            text = (folder / f"iteration-{best.number:02d}" / "errors.json").read_text(encoding="utf-8")
            state.failures = {"experiment": f"{best.track}, iteration {best.number}"} | json.loads(text)
        except (OSError, ValueError):
            state.failures = None  # this job type does not say

    @staticmethod
    def failures_section(state: InvestigationState) -> list[Section]:
        return [Section("metrics", "where_the_best_fails", state.failures)] if state.failures else []

    def relies_on(self, state: InvestigationState, iteration: Iteration) -> dict[str, float]:
        """The columns a model leans on most: names and importances, never values."""
        folder = f"iteration-{iteration.number:02d}"
        directory = self.engine.lab.workspaces / str(state.request.investigation_id) / folder
        try:
            found = Diagnostics.model_validate_json((directory / "diagnostics.json").read_bytes())
        except (OSError, ValueError):
            return {}
        return {i.feature: round(i.importance, 4) for i in found.importance[:8]}

    # Helpers ---------------------------------------------------------------

    @staticmethod
    def _append(state: InvestigationState, designs: list[tuple[str, ExperimentDesign]], number: int) -> None:
        for track, design in designs:
            state.iterations.append(
                Iteration(number=len(state.iterations) + 1, design=design, track=track, round=number)
            )

    def _design(
        self, state: InvestigationState, first: ExperimentDesign, step: TrackStep, fixed: dict
    ) -> ExperimentDesign:
        update = {
            "hypothesis": step.hypothesis,
            "rationale": step.rationale,
            "parameters": self.engine.features.resolve(state, step.parameters) | fixed,
            "papers": step.papers,
        }
        return first.model_copy(update=update)

    def _fixed_names(self, state: InvestigationState, job_type: JobType) -> list[str]:
        reserved = self.engine.reserved(state, job_type)
        names = (*job_type.question_params, *job_type.frozen_params, *reserved)
        return list(dict.fromkeys(names))

    def _fixed_of(self, state: InvestigationState, job_type: JobType, params: dict) -> dict:
        return {name: params[name] for name in self._fixed_names(state, job_type)}

    def _fixed(self, state: InvestigationState) -> dict:
        design = state.manual_design or state.iterations[0].design
        params = self.engine.registry.validate_params(design.job_type, design.parameters).model_dump()
        return self._fixed_of(state, self.engine.registry.get(design.job_type), params)

    def _step_problems(
        self, state: InvestigationState, steps, limit: int, job_type: JobType, fixed: dict, tried
    ) -> list[str]:
        found = LibraryFlow.citation_problems(state, [i for step in steps for i in step.papers])
        if not 1 <= len(steps) <= limit:
            found.append(f"give between 1 and {limit} tracks, not {len(steps)}")
        names = [step.track.lower() for step in steps]
        if len(set(names)) < len(names):
            found.append("every track needs a different name")
        seen = list(tried)
        for step in steps:
            try:
                own = self.engine.features.resolve(state, step.parameters)
                params = self.engine.registry.validate_params(job_type.name, own | fixed)
            except ValidationError as exc:
                errors = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:5]]
                found.append(f"track {step.track!r}: {'; '.join(errors)}")
                continue
            except ValueError as exc:
                found.append(f"track {step.track!r}: {exc}")
                continue
            problems = self.engine.data_problems(state, job_type, params)
            found += [f"track {step.track!r}: {text}" for text in problems]
            if params in seen:
                found.append(f"track {step.track!r} repeats an experiment that was already tried or planned")
            seen.append(params)
        return found

    @staticmethod
    def _passed(state: InvestigationState) -> list[Iteration]:
        return [i for i in state.iterations if i.evaluation and i.evaluation.decision == "passed_validation"]

    def _best(self, state: InvestigationState, among: list[Iteration]) -> Iteration:
        return best_iteration(among, self.engine._job_type(state), state.iterations[0].design)

    @staticmethod
    def _source(state: InvestigationState, final: Iteration) -> int:
        """The iteration that the final run repeats."""
        same = (i for i in state.iterations if not i.final and i.track == final.track)
        return next(i.number for i in same if i.design.parameters == final.design.parameters)


def without_repeating(records: list[dict], name: str) -> dict:
    """Records with `parameters` and `metrics`: what is the same in all is said once, and equal ones too."""
    records = [r for n, r in enumerate(records) if r not in records[:n]]
    if len(records) < 2:
        return {name: records}
    told = {}
    for part in ("parameters", "metrics"):
        given = [r.get(part) or {} for r in records]
        same = {k: v for k, v in given[0].items() if all(k in one and one[k] == v for one in given)}
        if same:
            told[f"{part}_of_all_{name}"] = same
            records = [r | {part: {k: v for k, v in r[part].items() if k not in same}} for r in records]
    return told | {name: records}


def best_iteration(among: list[Iteration], job_type: JobType, design: ExperimentDesign) -> Iteration:
    metric = design.objective_metric
    higher = job_type.metrics[metric].direction == "maximize"
    return (max if higher else min)(among, key=lambda i: i.result.metrics[metric])


def continue_from(
    earlier: InvestigationState, job_type: JobType | None, *, offline: bool
) -> tuple[ExperimentDesign | None, EarlierWork]:
    """The starting design and the memory of a follow-up.

    The critic's review is left out on purpose: the critic sees holdout values, so handing its advice to a
    planner would leak them. Lessons come from the expert, who never does. Canned lessons of an offline run
    are not passed on to a real one.
    """
    inherited = earlier.earlier or EarlierWork(objective="")
    done = [i for i in earlier.iterations if not i.final and i.result and i.result.status == "succeeded"]
    lessons, experiments, design = [], [], None
    if earlier.offline == offline:
        lessons = [*inherited.lessons, *(x for r in earlier.reviews for x in r.review.lessons)]
    if job_type:
        hidden = job_type.holdout_metrics
        experiments = [
            {
                "track": i.label,
                "parameters": i.result.parameters,
                "metrics": {k: v for k, v in i.result.metrics.items() if k not in hidden},
            }
            for i in done
        ]
    if done and job_type:
        first = earlier.iterations[0].design
        best = best_iteration(done, job_type, first)
        update = {
            "parameters": best.design.parameters,
            "hypothesis": f"Starting point: {best.design.hypothesis}"[:2000],
            "rationale": f"Best experiment on validation data of investigation "
            f"{earlier.request.investigation_id} (iteration {best.number}).",
            "papers": [],  # their ids belong to the other investigation
        }
        design = first.model_copy(update=update)
    return design, EarlierWork(
        objective=earlier.request.objective,
        lessons=list(dict.fromkeys(lessons))[-MAX_LESSONS:],
        experiments=[*inherited.experiments, *experiments][-MAX_EARLIER_EXPERIMENTS:],
    )
