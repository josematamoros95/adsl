"""The researchers talk after every round, before the expert decides.

experiments of a round -> each researcher, one after another -> (more papers) -> expert

Each track has a researcher, a fast model. It reads its own result, those of its colleagues and what was said
before it, and leaves a finding, a lesson, a reply to a colleague and a proposal. Once in an
investigation with papers they may ask for another search, which waits for a person like the first one.

None of it is evidence and none of it runs: the expert weighs it against the measurements, and only the
expert's lessons pass on to other investigations. Nobody here sees the holdout. A researcher that fails says
nothing and the work goes on.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from adsl.contracts.investigation import InvestigationState, Iteration, Stage, TalkNote
from adsl.contracts.llm import ResearcherNote
from adsl.library.search import query_problems
from adsl.llm import prompts
from adsl.llm.base import LLMError, QuotaExhausted
from adsl.llm.gateway import Section
from adsl.orchestration.library import LibraryFlow

if TYPE_CHECKING:
    from adsl.orchestration.engine import Engine

CALLS_KEPT = 3  # the expert, the critic and one repair
MAX_SEARCHES = 3


class TalkFlow:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def step(self, state: InvestigationState, current: int) -> tuple[Stage, str] | None:
        """Everyone who has not spoken in this round. Returns where to go if somebody needs papers."""
        if not state.request.talk:
            return None
        group = self.speakers(state, current)
        for iteration in group:
            if any((n.round, n.track) == (current, iteration.track) for n in state.talk):
                continue
            if self.engine._gateway.remaining_calls() <= CALLS_KEPT or self.engine._remaining() <= 0:
                break
            try:
                note = self._ask(state, iteration, group)
            except QuotaExhausted:
                break
            except LLMError:
                continue
            state.talk.append(note)
            self.engine.store.save(state, f"{note.track}: {note.finding}"[:400])
        return self._more_papers(state, current)

    @staticmethod
    def speakers(state: InvestigationState, current: int) -> list[Iteration]:
        """The last experiment of every track of the round."""
        group = [i for i in state.iterations if i.round == current and i.result and not i.final]
        return list({i.track: i for i in group}.values())

    def _ask(self, state: InvestigationState, own: Iteration, group: list[Iteration]) -> TalkNote:
        engine = self.engine
        hidden = engine._job_type(state).holdout_metrics

        def facts(iteration: Iteration, *more: str) -> dict:
            result = iteration.result
            told = {
                "track": iteration.track,
                "hypothesis": iteration.design.hypothesis,
                "metrics": {k: float(f"{v:.4g}") for k, v in result.metrics.items() if k not in hidden},
                "relies_on": engine.tracks.relies_on(state, iteration),
                "error": result.error_kind,
                "parameters": result.parameters,
                "summary": result.summary,
            }
            return {k: v for k, v in told.items() if v and (k in more or k not in ("parameters", "summary"))}

        study = state.exploration.analysts if state.exploration else []
        sections = [
            engine._request_section(state),
            Section(
                "metrics",
                "this_round",
                {
                    "round": own.round,
                    "rounds_left": state.request.max_rounds - own.round,
                    "objective_metric": own.design.objective_metric,
                    "you": facts(own, "parameters", "summary"),
                    "colleagues": [facts(i) for i in group if i.track != own.track],
                },
            ),
            Section("metrics", "said_so_far", self.told(state, own.round)),
            *(
                [Section("metrics", "what_the_expert_recorded", self._lessons(state))]
                if state.reviews
                else []
            ),
            *(
                [
                    Section(
                        "metrics", "study_of_the_data", {a.name: [f.text for f in a.findings] for a in study}
                    )
                ]
                if study
                else []
            ),
            *engine.tracks.failures_section(state),
            *LibraryFlow.section(state),
        ]
        answer = engine._gateway.ask("discuss", prompts.DISCUSS, sections, ResearcherNote)
        names = {i.track for i in group} - {own.track}
        known = {p.id for p in state.library.papers} if state.library else set()
        update = {
            "to": answer.to if answer.to in names else None,
            "papers": [p for p in answer.papers if p in known],  # only papers that ADSL found
        }
        return TalkNote(round=own.round, track=own.track, **(answer.model_dump() | update))

    @staticmethod
    def told(state: InvestigationState, current: int) -> list[dict]:
        notes = [n for n in state.talk if n.round == current]
        return [n.model_dump(exclude={"round", "search"}, exclude_defaults=True) for n in notes]

    @staticmethod
    def _lessons(state: InvestigationState) -> list[str]:
        return list(dict.fromkeys(x for r in state.reviews for x in r.review.lessons))[-12:]

    def section(self, state: InvestigationState, current: int) -> list[Section]:
        """For the expert: what was said in this round."""
        told = self.told(state, current)
        return [Section("metrics", "researchers_talk", told)] if told else []

    def _more_papers(self, state: InvestigationState, current: int) -> tuple[Stage, str] | None:
        library = state.library
        if (
            not state.request.papers
            or not library
            or not library.searched_at
            or library.asked_in is not None
            or current >= state.request.max_rounds
            or self.engine._gateway.remaining_calls() <= CALLS_KEPT
        ):
            return None
        private, done = [*LibraryFlow._private_names(state)], {q.lower() for q in library.queries}
        asked = dict.fromkeys(n.search.strip() for n in state.talk if n.round == current and n.search)
        fine = [
            q
            for q in asked
            if q.lower() not in done and not query_problems([q], private, [state.request.profile])
        ][:MAX_SEARCHES]
        return self.engine.library.ask_more(state, fine, current) if fine else None
