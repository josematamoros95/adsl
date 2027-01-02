"""The investigation state machine. State is saved after every stage.

validate -> triage -> eda -> features -> design -> approval -> execute -> evaluate -+-> critic -> report
                                           ^                                        |
                                           +------------- redesign -----------------+

In a sweep the loop runs the user's variants instead, scored on validation data only. The best one is then
run once more with the holdout, and only that run can be accepted.

When the request asks for papers, the librarian (library.py) works after triage. With a table, the
engine measures its training rows (eda) and then the team may study them (explore.py); a plan of features
follows from it (features.py). Before the report, the team writes what the next
cycle should know, if there is one (cycles.py).

With parallel tracks (tracks.py) every pass of the loop runs several experiments at once and an expert
review of all of them, between evaluate and the next pass, takes the place of redesign.

Only measurements can lead to `accepted`; model failures and critic concerns can only downgrade it.
"""

from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import UTC, datetime, timedelta
from pathlib import Path

from adsl.config import Lab
from adsl.contracts.experiment import ExperimentJob
from adsl.contracts.investigation import (
    EarlierWork,
    InvestigationRequest,
    InvestigationState,
    Iteration,
    Stage,
    Status,
    Variant,
)
from adsl.contracts.llm import Critique, ExperimentDesign, Redesign, Triage
from adsl.execution import awake
from adsl.execution.evaluator import design_problems, evaluate, reproduced
from adsl.execution.job_types import JobType
from adsl.execution.paths import resolve_dataset
from adsl.execution.registry import JobRegistry, RegistryError
from adsl.execution.runner import JobRunner
from adsl.jobs.competition import files_problem
from adsl.llm import prompts
from adsl.llm.base import LLMBackend, LLMError, NightUsedUp, StopRun
from adsl.llm.gateway import Gateway, Section, make_backend
from adsl.llm.ledger import Ledger
from adsl.orchestration import cycles
from adsl.orchestration.approval import answer_problem
from adsl.orchestration.competition import CompetitionFlow
from adsl.orchestration.explore import ExploreFlow
from adsl.orchestration.features import FeatureFlow
from adsl.orchestration.library import LibraryFlow
from adsl.orchestration.lock import investigation_lock
from adsl.orchestration.memory import MAX_INVESTIGATIONS, join, recall
from adsl.orchestration.queue import Queue
from adsl.orchestration.store import Store, holdout_uses
from adsl.orchestration.talk import TalkFlow
from adsl.orchestration.tracks import TrackFlow, without_repeating
from adsl.redaction import redact
from adsl.reporting.technical_report import write_report
from adsl.tracking.mlflow_client import Tracker

# With fewer calls left than this, the loop ends so that the critic can still run.
CALLS_FOR_REDESIGN_AND_CRITIC = 2
# A patient run starts nothing with less of the night left than this many experiments at their limit.
EXPERIMENTS_AHEAD = 3
MAX_RESUMES = 3  # a run that keeps dying must not do it forever
POLL_SECONDS = 5
SIGN_OF_LIFE_SECONDS = 240  # the page stops believing a run that saves nothing for long
MAX_LOOP_ITERATIONS = 30  # model-designed iterations; a sweep is bounded by its variants


class RequestError(Exception):
    """The request is not acceptable; nothing was persisted or run."""


class Engine:
    def __init__(
        self, lab: Lab, profile_name: str, backend: LLMBackend | None = None, *, patient: bool = False
    ) -> None:
        """patient: wait for the next night, or for the subscription, instead of stopping without quota."""
        lab.make_dirs()
        self.lab = lab
        self.patient = patient
        self.sleep = time.sleep
        self.again = False  # going on with a run whose process died
        self.profile = lab.profile(profile_name)
        self.registry = JobRegistry.for_profile(self.profile)
        self.backend = backend or make_backend(lab.llm, lab.runtime)
        self.store = Store(lab.db_path)
        self.ledger = Ledger(lab.db_path, lab.llm.quota, lab.settings.timezone)
        self.runner = JobRunner(self.registry, lab.execution, self.profile.data_roots)
        self.tracker = Tracker(lab)
        self.tracks = TrackFlow(self)
        self.talk = TalkFlow(self)
        self.library = LibraryFlow(self)
        self.explore = ExploreFlow(self)
        self.features = FeatureFlow(self)
        self.competition = CompetitionFlow(self)

    def data_roots(self, request: InvestigationRequest) -> list[str]:
        """Where its data may be. The table of a competition is made in its own workspace."""
        own = [str(self.lab.workspaces / str(request.investigation_id))] if request.competition else []
        return [*self.profile.data_roots, *own]

    # Public API ------------------------------------------------------------

    def start(
        self,
        request: InvestigationRequest,
        manual_design: ExperimentDesign | None = None,
        variants: list[Variant] | None = None,
        earlier: EarlierWork | None = None,
    ) -> InvestigationState:
        with investigation_lock(self.lab.runtime):
            recover_interrupted(self.store)
            self._check_request(request, manual_design, variants or [])
            state = InvestigationState(
                request=request,
                manual_design=manual_design,
                variants=variants or [],
                earlier=join(self._project_memory(request), earlier),
                offline=self.backend.name == "fake",
            )
            self.store.save(state, "created")
            return self._drive(state)

    def _project_memory(self, request: InvestigationRequest) -> EarlierWork | None:
        """Read when the run starts, so that a queued request learns from the ones before it."""
        if not request.project:
            return None
        offline = self.backend.name == "fake"  # canned lessons never reach a real run
        done = self.store.finished_in_project(request.project, request.profile, offline, MAX_INVESTIGATIONS)
        return recall([s for s in done if s.request.investigation_id != request.follows], self.registry)

    def resume(self, investigation_id: str) -> InvestigationState:
        """Go on with a run whose process died, from the start of the stage that it was in.

        What is saved stays: no finished experiment runs twice. The calls of that stage may be made again,
        and count.
        """
        with investigation_lock(self.lab.runtime):
            state = self.store.load(investigation_id)
            if state.status is not Status.RUNNING:
                raise RequestError(f"investigation is {state.status}, not cut short")
            if state.resumed >= MAX_RESUMES:
                reason = f"process ended unexpectedly during {state.stage}, {state.resumed + 1} times"
                self._abort(state, Status.NEEDS_REVIEW, reason)
                return state
            state.resumed += 1
            self.again = self.runner.again = True
            self.store.save(state, f"the process had ended during {state.stage}: the work goes on from there")
            return self._drive(state)

    def approve(
        self, investigation_id: str, note: str | None = None, papers: bool = True, seen: str | None = None
    ) -> InvestigationState:
        """Continue a paused run. With a note, what was proposed is made again first.

        `seen`: when the version that the person looked at was saved. Another one needs another look.
        """
        with investigation_lock(self.lab.runtime):
            recover_interrupted(self.store)
            state = self.store.load(investigation_id)
            if problem := answer_problem(state, note, papers):
                raise RequestError(problem)
            if seen is not None and seen != self.store.updated_at(investigation_id):
                raise RequestError("it changed after you looked at it; review it again")
            if state.request.profile != self.profile.name:
                raise RequestError(f"investigation belongs to profile {state.request.profile}")
            if state.offline != (self.backend.name == "fake"):
                raise RequestError("approve must use the same offline mode as the original run")
            message = "approved by the user"
            if not papers:
                state.library.problems.append("the person declined the search")
                state.stage, message = LibraryFlow.after(state), "the user declined the search of papers"
            elif note:
                self._take_note(state, note)
                message = f"the user asked for changes: {redact(note, 400)}"
            elif state.stage is Stage.APPROVAL:
                state.approved_at = datetime.now(UTC)
            elif state.stage is Stage.LIBRARY:
                state.library.approved_at = datetime.now(UTC)
            state.status = Status.RUNNING
            self.store.save(state, message)
            return self._drive(state)

    @staticmethod
    def _take_note(state: InvestigationState, note: str) -> None:
        state.notes.append(note)
        if state.stage is Stage.LIBRARY and state.library.asked_in is not None:
            state.stage = LibraryFlow.after(state)  # the note guides the expert, without that search
        elif state.stage is Stage.LIBRARY:
            state.library = None  # nothing was searched yet: write the searches again
        elif state.stage is Stage.APPROVAL:
            # Nothing has run yet: plan again, the features too, because they were approved together.
            state.iterations, state.features, state.stage = [], None, Stage.DESIGN
        else:
            state.reviews.pop()

    # Driver ----------------------------------------------------------------

    def _check_request(
        self, request: InvestigationRequest, manual: ExperimentDesign | None, variants: list[Variant]
    ) -> None:
        if request.profile != self.profile.name:
            raise RequestError(f"request is for profile {request.profile}, engine uses {self.profile.name}")
        try:
            for dataset in request.datasets:
                resolve_dataset(dataset, self.profile.data_roots)
            if request.papers and (variants or not self.profile.data_policy.llm_enabled):
                raise ValueError("a search of papers needs an LLM and a design to guide, not fixed variants")
            if not manual and (problem := self.explore.request_problem(request)):
                raise ValueError(problem)
            if request.competition:
                self._check_competition(request, manual)
            if request.tracks:
                self._check_tracks(request, variants)
            if variants:
                self._check_variants(request, manual, variants)
            elif request.max_iterations > MAX_LOOP_ITERATIONS:
                raise ValueError(f"max_iterations is limited to {MAX_LOOP_ITERATIONS}")
            if manual:
                if problems := self._design_problems(manual):
                    raise ValueError("; ".join(problems))
            elif not self.profile.data_policy.llm_enabled:
                raise ValueError(f"profile {self.profile.name} disables LLM calls: provide a design file")
            if self.profile.data_policy.llm_enabled:
                self.backend.check_ready()
            self.tracker.check()
        except Exception as exc:
            if isinstance(exc, NotImplementedError):
                raise
            raise RequestError(str(exc)) from exc

    @staticmethod
    def _check_competition(request: InvestigationRequest, manual: ExperimentDesign | None) -> None:
        if manual or request.cycles > 1:
            raise ValueError("a competition takes neither a design file nor cycles")
        if problem := files_problem(request.datasets):
            raise ValueError(problem)

    def _check_tracks(self, request: InvestigationRequest, variants: list[Variant]) -> None:
        if request.tracks < 2:
            raise ValueError("parallel work needs at least 2 tracks")
        if variants:
            raise ValueError("a design file with variants cannot be combined with tracks")
        if not self.profile.data_policy.llm_enabled:
            raise ValueError(f"tracks need an LLM, which profile {self.profile.name} disables")

    def _check_variants(
        self, request: InvestigationRequest, manual: ExperimentDesign | None, variants: list[Variant]
    ) -> None:
        if not manual:
            raise ValueError("variants need a design file")
        if request.max_iterations != len(variants):
            raise ValueError("max_iterations must equal the number of variants")
        job_type = self.registry.get(manual.job_type)
        question, seen = set(), []
        for variant in variants:
            design = manual.model_copy(update={"parameters": variant.parameters})
            if problems := self._design_problems(design):
                raise ValueError(f"variant {variant.name!r}: {'; '.join(problems)}")
            params = self.registry.validate_params(manual.job_type, variant.parameters)
            if params in seen:
                raise ValueError(f"variant {variant.name!r} repeats another one")
            seen.append(params)
            values = params.model_dump()
            question.add(repr([values[name] for name in job_type.question_params]))
        if len(question) > 1:
            names = ", ".join(job_type.question_params)
            raise ValueError(f"variants cannot change {names}: ask another question in its own run")

    def _drive(self, state: InvestigationState) -> InvestigationState:
        request = state.request
        self._session = self.ledger.open_session(str(request.investigation_id), self.backend.name)
        self._earlier, state.waiting = state.active_seconds, None

        def remaining() -> float:
            own = request.max_runtime_minutes * 60 - self._earlier - self._session.elapsed
            return min(own, self._session.remaining_seconds())

        self._remaining = remaining
        self.runner.data_roots = self.data_roots(request)
        self._gateway = Gateway(
            config=self.lab.llm,
            policy=self.profile.data_policy,
            backend=self.backend,
            ledger=self.ledger,
            investigation_id=str(request.investigation_id),
            call_budget=request.max_llm_calls,
            remaining_seconds=remaining,
            language=self.lab.settings.language,
            wait=(lambda exc, refused: self._wait(state, exc, refused)) if self.patient else None,
        )
        handlers = {
            Stage.VALIDATE: self._validate,
            Stage.TRIAGE: self._triage,
            Stage.PREPARE: self.competition.prepare,
            Stage.LIBRARY: self.library.step,
            Stage.EDA: self.explore.eda,
            Stage.EXPLORE: self.explore.step,
            Stage.FEATURES: self.features.step,
            Stage.DESIGN: self._design,
            Stage.APPROVAL: self._approval,
            Stage.EXECUTE: self._execute,
            Stage.EVALUATE: self._evaluate,
            Stage.EXPERT: self.tracks.review,
            Stage.CRITIC: self._critic,
            Stage.SUBMISSION: self.competition.submit,
            Stage.RETROSPECTIVE: lambda state: cycles.retrospective(self, state),
            Stage.REPORT: self._report,
        }
        try:
            while state.status is Status.RUNNING and state.stage is not Stage.DONE:
                if state.stage is Stage.DESIGN and (before := self.explore.next_stage(state)):
                    state.stage = before
                    self.store.save(state, "the data is measured before anyone plans")
                if state.stage is Stage.DESIGN and (before := self.features.next_stage(state)):
                    state.stage = before
                    self.store.save(state, "the findings become a plan of features")
                if state.stage is Stage.REPORT and self.competition.pending_submission(state):
                    state.stage = Stage.SUBMISSION
                    self.store.save(state, "the best experiment goes on to the test rows")
                if state.stage is Stage.REPORT and state.retrospective is None and cycles.goes_on(state):
                    state.stage = Stage.RETROSPECTIVE
                    self.store.save(state, "the team writes what the next cycle should know")
                self.make_time(state)
                state.stage, message = handlers[state.stage](state)
                state.active_seconds = self._earlier + self._session.elapsed
                self._session.beat()
                self.store.save(state, redact(message, 500))
        except KeyboardInterrupt:
            self._abort(state, Status.NEEDS_REVIEW, f"interrupted by the user during {state.stage}")
            raise
        except Exception as exc:
            state.errors.append(redact(f"{state.stage}: {type(exc).__name__}: {exc}"))
            self._abort(state, Status.FAILED, f"internal error during {state.stage}")
        finally:
            self._session.beat()
        return state

    def make_time(self, state: InvestigationState) -> None:
        """A patient run leaves for the next night what tonight has no time to end."""
        cap = self.lab.llm.quota.max_wall_clock_minutes_per_night * 60
        needed = min(EXPERIMENTS_AHEAD * self.lab.execution.default_timeout_seconds, cap / 2)
        if self.patient and self._session.remaining_seconds() < needed:
            self._wait(state, NightUsedUp("tonight's run time is used up"), 0)

    def _wait(self, state: InvestigationState, why: StopRun, refused: int) -> None:
        """The time waited counts neither for the investigation nor for the night."""
        self._session.beat()
        self._earlier += self._session.elapsed
        state.active_seconds = self._earlier
        if isinstance(why, NightUsedUp):
            until = self.ledger.next_night()
        else:  # nobody says when the subscription is back; each try counts as a call, so ask seldom
            until = self.ledger.now() + timedelta(hours=min(refused, 2))
        state.waiting = f"{until.astimezone():%Y-%m-%d %H:%M}"
        self.store.save(state, redact(f"waiting until {state.waiting}: {why}", 500))
        polls = 0
        awake.release()  # there is nothing to do: the computer may sleep
        while self.ledger.now() < until:  # by the clock, so that a computer that slept does not wait more
            self.sleep(POLL_SECONDS)
            polls += 1
            if polls % (SIGN_OF_LIFE_SECONDS // POLL_SECONDS) == 0:
                self.store.save(state, None)
        awake.hold()
        state.waiting = None
        self._session = self.ledger.open_session(str(state.request.investigation_id), self.backend.name)
        self.store.save(state, "the wait is over: the work goes on where it was")

    def _abort(self, state: InvestigationState, status: Status, reason: str) -> None:
        state.status, state.verdict, state.reason = status, status, reason
        self.store.save(state, reason)
        if state.mlflow_run_id:
            try:
                self.tracker.finish_investigation(state, status, None)
            except Exception as exc:  # the investigation outcome is already saved
                state.errors.append(redact(f"mlflow: {exc}"))
                self.store.save(state, "could not close the MLflow run")

    @staticmethod
    def _conclude(state, verdict: Status, reason: str, *, critic: bool) -> tuple[Stage, str]:
        state.verdict, state.reason = verdict, redact(reason)
        return (Stage.CRITIC if critic else Stage.REPORT), f"{verdict}: {reason}"

    # Stages: each returns the next stage and a timeline message --------------

    def _validate(self, state: InvestigationState) -> tuple[Stage, str]:
        models = self.lab.llm.models
        tags = {"llm.backend": self.backend.name, "llm.enabled": str(self.profile.data_policy.llm_enabled)}
        if self.profile.data_policy.llm_enabled:
            tags |= {"llm.fast": models.fast, "llm.reasoning": models.reasoning}
            tags["llm.prompt_version"] = prompts.PROMPT_VERSION
        state.mlflow_run_id = self.tracker.start_investigation(state, tags)
        return (self._before_design(state) if state.manual_design else Stage.TRIAGE), "request is valid"

    def _before_design(self, state: InvestigationState) -> Stage:
        if before := self.competition.next_stage(state):
            return before
        return Stage.LIBRARY if state.request.papers else Stage.DESIGN

    def _triage(self, state: InvestigationState) -> tuple[Stage, str]:
        try:
            state.triage = self._gateway.ask(
                "triage",
                prompts.TRIAGE,
                [self._request_section(state)],
                Triage,
                unsure=lambda t: t.confidence < self.lab.llm.min_triage_confidence,
            )
        except LLMError as exc:
            return self._llm_stopped(state, exc)
        return self._before_design(state), f"classified as {state.triage.category}"

    def _design(self, state: InvestigationState) -> tuple[Stage, str]:
        number = len(state.iterations) + 1
        if state.request.tracks:
            return self.tracks.plan(state)
        if state.variants:
            return self._next_variant(state, number)
        if number == 1 and state.manual_design:
            design = state.manual_design
        else:
            try:
                design = self._ask_redesign(state) if state.iterations else self._ask_design(state)
            except LLMError as exc:
                return self._llm_stopped(state, exc)
        state.iterations.append(Iteration(number=number, design=design))
        return Stage.APPROVAL, f"iteration {number}: {design.hypothesis}"

    def _next_variant(self, state: InvestigationState, number: int) -> tuple[Stage, str]:
        if number <= len(state.variants):
            variant = state.variants[number - 1]
            update = {"parameters": variant.parameters, "hypothesis": f"Variant: {variant.name}"}
            iteration = Iteration(
                number=number, design=state.manual_design.model_copy(update=update), variant=variant.name
            )
        else:
            best = self._winner(state)
            update = {"hypothesis": f"Best variant on validation data: {best.variant}"}
            iteration = Iteration(
                number=number,
                design=best.design.model_copy(update=update),
                variant=best.variant,
                final=True,
            )
        state.iterations.append(iteration)
        return Stage.APPROVAL, f"iteration {number}: {iteration.design.hypothesis}"

    def _winner(self, state: InvestigationState) -> Iteration | None:
        """The variant to measure on the holdout, chosen on validation data only."""
        passed = [i for i in state.iterations if i.evaluation.decision == "passed_validation"]
        if not passed:
            return None
        metric = state.manual_design.objective_metric
        higher = self._job_type(state).metrics[metric].direction == "maximize"
        return (max if higher else min)(passed, key=lambda i: i.result.metrics[metric])

    def _approval(self, state: InvestigationState) -> tuple[Stage, str]:
        """One approval covers the investigation: same job type, same data, bounded parameters."""
        job_type = self._job_type(state)
        needed = (
            state.request.approval_required or self.profile.approval_required or job_type.requires_approval
        )
        if needed and state.approved_at is None and state.request.competition:
            state.approved_at = datetime.now(UTC)
            return Stage.EXECUTE, "approved by whoever started the competition"
        if needed and state.approved_at is None and state.request.approved_in:
            state.approved_at = datetime.now(UTC)
            return Stage.EXECUTE, f"covered by the approval of cycle {state.request.approved_in}"
        if needed and state.approved_at is None:
            state.status = Status.AWAITING_APPROVAL
            return Stage.APPROVAL, "waiting for human approval"
        return Stage.EXECUTE, "approved" if needed else "no approval needed"

    def _execute(self, state: InvestigationState) -> tuple[Stage, str]:
        iteration = state.iterations[-1]
        if iteration.result and not any(i.result is None for i in state.iterations):
            return Stage.EVALUATE, "the experiments had already ended"
        if self._remaining() <= 0:
            return self._conclude(state, Status.NEEDS_REVIEW, "wall-clock cap reached", critic=False)
        pending = [i for i in state.iterations if i.result is None]
        if len(pending) > 1:
            self._run_parallel(state, pending)
            return Stage.EVALUATE, f"round {iteration.round}: {len(pending)} experiments ended"
        iteration = pending[0]
        iteration.started_at = datetime.now(UTC)
        self.store.save(state, None)
        iteration.result = self._run_job(state, iteration, f"iteration-{iteration.number:02d}")
        return Stage.EVALUATE, f"iteration {iteration.number}: experiment {iteration.result.status}"

    def _run_parallel(self, state: InvestigationState, pending: list[Iteration]) -> None:
        """Only this thread touches the state and the database; the others just wait for their job."""
        limits = self.lab.execution
        width = min(len(pending), limits.max_parallel_jobs)
        threads = max(1, limits.max_cpu_threads // width)
        waiting, running = deque(pending), {}
        pool = ThreadPoolExecutor(width)
        try:
            while waiting or running:
                while waiting and len(running) < width:
                    if running and not self.runner.enough_memory():
                        break  # alone it would be refused; here one that ends makes room
                    iteration = waiting.popleft()
                    iteration.started_at = datetime.now(UTC)
                    folder = f"iteration-{iteration.number:02d}"
                    running[pool.submit(self._run_job, state, iteration, folder, threads)] = iteration
                self.store.save(state, None)
                done = set()
                while not done:  # a timeout lets Ctrl+C through on Windows
                    done, _ = wait(running, timeout=1, return_when=FIRST_COMPLETED)
                for future in done:
                    running.pop(future).result = future.result()
        except BaseException:
            self.runner.cancelled.set()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
            self.runner.cancelled.clear()

    def _evaluate(self, state: InvestigationState) -> tuple[Stage, str]:
        if state.request.tracks:
            return self.tracks.evaluate(state)
        iteration = state.iterations[-1]
        result = iteration.result
        evaluation = evaluate(
            iteration.design, result, self._job_type(state), holdout=self._scores_holdout(state, iteration)
        )
        if evaluation.decision == "accepted":
            evaluation = self._check_reproducibility(state, iteration, evaluation)
        iteration.evaluation = evaluation
        self._track(state, lambda: self.tracker.log_iteration(state, iteration))

        if result.status == "rejected":
            return self._conclude(state, Status.NEEDS_REVIEW, evaluation.rationale, critic=False)
        if state.variants:
            return self._after_variant(state, iteration)
        if result.status == "succeeded" and evaluation.decision != "rejected":
            # Holdout data has now informed the verdict, so iterating further would leak it.
            return self._conclude(state, Status(evaluation.decision), evaluation.rationale, critic=True)

        limit = None
        if iteration.number >= state.request.max_iterations:
            limit = f"iteration limit reached ({state.request.max_iterations})"
        elif not self.profile.data_policy.llm_enabled:
            limit = "redesign needs an LLM, which this profile disables"
        elif self._gateway.remaining_calls() < CALLS_FOR_REDESIGN_AND_CRITIC:
            limit = "call budget does not allow another iteration"
        if limit is None:
            return Stage.DESIGN, f"iteration {iteration.number}: {evaluation.rationale}"
        measured = any(i.evaluation.decision == "rejected" for i in state.iterations)
        verdict = Status.REJECTED if measured else Status.FAILED
        return self._conclude(state, verdict, f"{limit}; {evaluation.rationale}", critic=measured)

    def _after_variant(self, state: InvestigationState, iteration: Iteration) -> tuple[Stage, str]:
        """A failed variant does not stop the others. Only the final run decides an acceptance."""
        evaluation, total = iteration.evaluation, len(state.variants)
        if iteration.final:
            if iteration.result.status != "succeeded":
                return self._conclude(state, Status.NEEDS_REVIEW, evaluation.rationale, critic=False)
            reason = f"best of {total} variants ({iteration.variant}): {evaluation.rationale}"
            return self._conclude(state, Status(evaluation.decision), reason, critic=True)
        if iteration.number < total or self._winner(state):
            return Stage.DESIGN, f"iteration {iteration.number}: {evaluation.rationale}"
        if any(i.result.status == "succeeded" for i in state.iterations):
            reason = f"none of the {total} variants met the criteria on validation data"
            return self._conclude(state, Status.REJECTED, reason, critic=True)
        return self._conclude(state, Status.FAILED, f"all {total} variants failed to run", critic=False)

    def _critic(self, state: InvestigationState) -> tuple[Stage, str]:
        try:
            state.critique = self._gateway.ask(
                "critic",
                prompts.CRITIC,
                [
                    self._request_section(state),
                    self._history_section(state, holdout=True),
                    *([self.tracks.reviews_section(state)] if state.reviews else []),
                ],
                Critique,
            )
        except LLMError as exc:
            state.critic_note = redact(f"no critic review: {exc}", 500)
            if state.verdict is Status.ACCEPTED:
                state.verdict = Status.NEEDS_REVIEW
                state.reason = f"criteria were met, but there is {state.critic_note}"
            return Stage.REPORT, state.critic_note
        blocking = [c for c in state.critique.concerns if c.severity == "blocking"]
        if blocking and state.verdict is Status.ACCEPTED:
            state.verdict = Status.NEEDS_REVIEW
            state.reason = f"criteria were met, but the critic raised {len(blocking)} blocking concern(s)"
        return Stage.REPORT, f"{len(state.critique.concerns)} concern(s), {len(blocking)} blocking"

    def _report(self, state: InvestigationState) -> tuple[Stage, str]:
        key = str(state.request.investigation_id)
        self._require_tracking(state)
        directory = self.lab.reports / key
        state.report_path = str(directory / "report.md")

        def write() -> Path:
            return write_report(
                directory,
                state,
                self.store.events(key),
                self.ledger.calls(key),
                self._holdout_uses(state),
                self.lab.settings.language,
            )

        path = write()
        if not self._track(state, lambda: self.tracker.finish_investigation(state, state.verdict, path)):
            self._require_tracking(state)
            write()
        state.status = state.verdict
        return Stage.DONE, f"finished: {state.status}"

    # Helpers ---------------------------------------------------------------

    def _holdout_uses(self, state: InvestigationState) -> dict | None:
        result = next((i.result for i in reversed(state.iterations) if i.result), None)
        if result is None or result.status != "succeeded":
            return None
        looks = self.store.holdout_looks()
        return holdout_uses(looks, result.dataset_hash, result.parameters.get("target"))

    @staticmethod
    def _track(state: InvestigationState, action: Callable[[], None]) -> bool:
        """Losing the tracking server must not lose measured results, but it does block acceptance."""
        try:
            action()
            return True
        except Exception as exc:
            state.errors.append(redact(f"MLflow tracking is incomplete: {exc}", 500))
            return False

    @staticmethod
    def _require_tracking(state: InvestigationState) -> None:
        if state.errors and state.verdict is Status.ACCEPTED:
            state.verdict = Status.NEEDS_REVIEW
            state.reason = "criteria were met, but MLflow tracking is incomplete"

    def _llm_stopped(self, state: InvestigationState, exc: LLMError) -> tuple[Stage, str]:
        return self._conclude(
            state, Status.NEEDS_REVIEW, f"model call failed ({exc.kind}): {exc}", critic=False
        )

    def _job_type(self, state: InvestigationState) -> JobType:
        return self.registry.get(state.iterations[-1].design.job_type)

    def _run_job(
        self, state: InvestigationState, iteration: Iteration, folder: str, threads: int | None = None
    ):
        limits, design = self.lab.execution, iteration.design
        job = ExperimentJob(
            investigation_id=state.request.investigation_id,
            job_type=design.job_type,
            hypothesis=design.hypothesis,
            objective_metric=design.objective_metric,
            parameters=self.registry.validate_params(design.job_type, design.parameters).model_dump(),
            datasets=state.request.datasets,
            timeout_seconds=max(1.0, min(limits.default_timeout_seconds, self._remaining())),
            memory_limit_mb=limits.memory_limit_mb,
            random_seed=limits.default_seed,
            score_holdout=self._scores_holdout(state, iteration),
        )
        directory = self.lab.workspaces / str(state.request.investigation_id) / folder
        return self.runner.run(job, directory, threads)

    @staticmethod
    def _scores_holdout(state: InvestigationState, iteration: Iteration) -> bool:
        return iteration.final or not (state.variants or state.request.tracks)

    def _check_reproducibility(self, state, iteration, evaluation):
        rerun = self._run_job(state, iteration, f"iteration-{iteration.number:02d}-rerun")
        same = reproduced(iteration.result, rerun, self.lab.execution.reproducibility_rel_tolerance)
        update = {"checks": {**evaluation.checks, "reproducible": same}}
        if not same:
            detail = rerun.error or "metrics differ with the same seed"
            update |= {
                "decision": "needs_review",
                "rationale": f"rerun did not reproduce the result: {detail}",
            }
        return evaluation.model_copy(update=update)

    def _design_problems(self, design: ExperimentDesign) -> list[str]:
        try:
            job_type = self.registry.get(design.job_type)
            self.registry.validate_params(design.job_type, design.parameters)
        except (RegistryError, ValueError) as exc:
            return [str(exc)]
        return design_problems(design, job_type)

    def data_problems(self, state: InvestigationState, job_type: JobType, params) -> list[str]:
        """What the study of the table says about a model's proposal. The person's own design is free."""
        columns = self.explore.columns(state)
        if not job_type.check or not columns:
            return []
        return job_type.check(params, columns, state.exploration.facts)

    def _model_design_problems(self, state: InvestigationState, design: ExperimentDesign) -> list[str]:
        """The same checks, plus the choices that belong to the user."""
        if design.job_type not in (names := self.job_names(state)):
            return [f"job_type must be one of {names}"]
        question = self.explore.question(state)
        given = design.parameters
        if moved := [k for k, v in question.items() if k in given and given[k] != v]:
            return [f"the person already fixed {', '.join(moved)}: {question}"]
        if problems := self._design_problems(design):
            return problems
        job_type = self.registry.get(design.job_type)
        params = self.registry.validate_params(design.job_type, design.parameters)
        fields = job_type.params_model.model_fields
        changed = [
            n
            for n in job_type.user_params
            if n not in question
            and n not in self.competition.allowed(state)
            and getattr(params, n) != fields[n].get_default(call_default_factory=True)
        ]
        found = [f"only the user's design file can set {', '.join(changed)}"] if changed else []
        return found + self.data_problems(state, job_type, params)

    def _ask_design(self, state: InvestigationState) -> ExperimentDesign:
        question = self.explore.question(state)
        catalog = [self._describe(self.registry.get(name), state) for name in self.job_names(state)]
        sections = [
            self._request_section(state),
            Section("metadata", "triage", state.triage.model_dump()),
            Section("metadata", "available_job_types", catalog),
            *self.question_section(state),
            *self.tracks.context(state),
        ]

        def complete(answer: ExperimentDesign) -> ExperimentDesign:
            own = self.features.resolve(state, answer.parameters)
            fixed = self.competition.judged_by(state)
            return ExperimentDesign.model_validate(
                answer.model_dump() | fixed | {"parameters": question | own}
            )

        def problems(answer: ExperimentDesign) -> list[str]:
            try:
                design = complete(answer)
            except ValueError as exc:
                return [str(exc)]
            return self._model_design_problems(state, design) + self.library.citation_problems(
                state, answer.papers
            )

        answer = self._gateway.ask("design", prompts.DESIGN, sections, ExperimentDesign, problems=problems)
        return complete(answer)

    def job_names(self, state: InvestigationState) -> list[str]:
        """The job types that a plan may use."""
        measured = self.explore.job_type(state)
        return [measured.name] if measured else list(self.registry.names)

    def question_section(self, state: InvestigationState) -> list[Section]:
        fixed = self.explore.question(state)
        return [Section("metadata", "question_fixed_by_the_person", fixed)] if fixed else []

    def reserved(self, state: InvestigationState, job_type: JobType) -> tuple[str, ...]:
        """The parameters that only the person's design file may set."""
        return tuple(n for n in job_type.user_params if n not in self.competition.allowed(state))

    def _ask_redesign(self, state: InvestigationState) -> ExperimentDesign:
        first = state.iterations[0].design
        tried = [
            self.registry.validate_params(i.design.job_type, i.design.parameters) for i in state.iterations
        ]

        job_type = self.registry.get(first.job_type)
        frozen = {*job_type.frozen_params, *self.reserved(state, job_type)}
        kept = {k: v for k, v in tried[0].model_dump().items() if k in frozen}

        def problems(answer: Redesign) -> list[str]:
            try:
                own = self.features.resolve(state, answer.parameters)
                params = self.registry.validate_params(first.job_type, own | kept)
            except ValueError as exc:
                return [str(exc)]
            found = ["these parameters were already tried"] if params in tried else []
            found += self.data_problems(state, job_type, params)
            return found + self.library.citation_problems(state, answer.papers)

        sections = [
            self._request_section(state),
            Section("metadata", "job_type", self._describe(self._job_type(state), state)),
            self._history_section(state, holdout=False),
            *self.tracks.context(state),
        ]
        answer = self._gateway.ask("redesign", prompts.REDESIGN, sections, Redesign, problems=problems)
        own = self.features.resolve(state, answer.parameters)
        return first.model_copy(update=answer.model_dump() | {"parameters": own | kept})

    @staticmethod
    def _request_section(state: InvestigationState) -> Section:
        request = state.request
        return Section(
            "metadata",
            "request",
            {
                "title": request.title,
                "objective": request.objective,
                "mode": request.mode,
                "number_of_datasets": len(request.datasets),
                "max_iterations": request.max_iterations,
                **({"cycle": f"{request.cycle} of {request.cycles}"} if request.cycles > 1 else {}),
            },
        )

    def _describe(self, job_type: JobType, state: InvestigationState, fixed: Iterable[str] = ()) -> dict:
        """What a model may choose: nothing that belongs to the person or that the feature plan decides.

        `fixed`: parameters that the prompt already gives with their value.
        """
        hidden = job_type.reference_metrics
        schema = job_type.params_model.model_json_schema()
        for name in (*self.reserved(state, job_type), *self.features.hidden(state), *fixed):
            schema["properties"].pop(name, None)
        used = json.dumps(schema["properties"])
        schema["$defs"] = {k: v for k, v in schema.get("$defs", {}).items() if f"#/$defs/{k}" in used}
        return {
            "name": job_type.name,
            "description": job_type.description,
            "metrics": {k: m.direction for k, m in job_type.metrics.items() if k not in hidden},
            "parameters_schema": without_titles(schema),
        }

    def _history_section(self, state: InvestigationState, *, holdout: bool) -> Section:
        """Measurements so far. The designer never sees holdout values; the critic does."""
        hidden = set() if holdout else self._job_type(state).holdout_metrics
        criteria = [c.model_dump() for c in state.iterations[0].design.acceptance_criteria]
        if state.variants:  # a full record of every variant would not fit in a prompt
            return Section("metrics", "experiments", self._sweep_history(state, criteria))
        history = [
            {
                "iteration": i.number,
                **({"track": i.track, "round": i.round} if i.track else {}),
                **({"final": True} if i.final else {}),
                "hypothesis": i.design.hypothesis,
                "parameters": i.result.parameters,
                "status": i.result.status,
                **({"error_kind": i.result.error_kind} if i.result.error_kind else {}),
                "metrics": {k: float(f"{v:.5g}") for k, v in i.result.metrics.items() if k not in hidden},
                "summary": i.result.summary,
                "decision": i.evaluation.decision,
                "checks": i.evaluation.checks,
                "relies_on": self.tracks.relies_on(state, i),
            }
            for i in state.iterations
        ]
        return Section(
            "metrics",
            "experiments",
            {"acceptance_criteria": criteria} | without_repeating(history, "iterations"),
        )

    @staticmethod
    def _sweep_history(state: InvestigationState, criteria: list[dict]) -> dict:
        metric = state.manual_design.objective_metric
        tried = [
            {
                "variant": i.variant,
                "status": i.result.status,
                metric: i.result.metrics.get(metric),
                "decision": i.evaluation.decision,
            }
            for i in state.iterations
            if not i.final
        ]
        final = next(
            (
                {
                    "variant": i.variant,
                    "parameters": i.result.parameters,
                    "metrics": i.result.metrics,
                    "summary": i.result.summary,
                    "decision": i.evaluation.decision,
                    "checks": i.evaluation.checks,
                }
                for i in state.iterations
                if i.final
            ),
            None,
        )
        return {
            "acceptance_criteria": criteria,
            "selection": "best variant on validation data; only that one was measured on the holdout",
            "variants": tried,
            "final": final,
        }


def without_titles(schema: dict) -> dict:
    """pydantic titles every field with its own name, which only makes prompts longer."""

    def clean(node, names: bool = False):
        if isinstance(node, list):
            return [clean(item) for item in node]
        if not isinstance(node, dict):
            return node
        # Inside properties and $defs the keys are names, and one of them may be "title".
        return {
            k: clean(v, names=not names and k in ("properties", "$defs"))
            for k, v in node.items()
            if names or k != "title"
        }

    return clean(schema)


def recover_interrupted(store: Store) -> list[str]:
    """Close runs whose process died. Call only while holding the investigation lock.

    Those that a worker ran are left for it: it goes on with them.
    """
    recovered, left = [], Queue(store.path).claimed()
    for state in store.running():
        if str(state.request.investigation_id) in left:
            continue
        state.status = state.verdict = Status.NEEDS_REVIEW
        state.reason = f"process ended unexpectedly during {state.stage}"
        store.save(state, state.reason)
        recovered.append(str(state.request.investigation_id))
    return recovered
