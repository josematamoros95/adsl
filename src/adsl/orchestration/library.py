"""The librarian: a short theoretical basis from published papers, before anything is planned.

ask the model for searches -> a person approves them -> ADSL searches and reads -> the model summarizes

The model never reaches the internet and may cite only papers that ADSL found. What it writes guides the
planner and the expert; it takes no part in the verdict. Without papers the investigation simply goes on.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from adsl.contracts.investigation import InvestigationState, Library, Stage, Status
from adsl.contracts.llm import PaperReview, Searches
from adsl.library import search
from adsl.llm import prompts
from adsl.llm.base import LLMError
from adsl.llm.gateway import Section
from adsl.redaction import redact

if TYPE_CHECKING:
    from adsl.orchestration.engine import Engine

MAX_PAPER_CHARS = 36_000


class LibraryFlow:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def step(self, state: InvestigationState) -> tuple[Stage, str]:
        try:
            if state.library is None:
                return self._ask_searches(state)
            if state.library.searched_at is None:
                return self._search(state)
            return self._summarize(state)
        except LLMError as exc:
            state.library = state.library or Library()
            state.library.papers = [p.model_copy(update={"excerpt": ""}) for p in state.library.papers]
            state.library.problems.append(redact(f"{exc.kind}: {exc}", 300))
            return self.after(state), f"no theoretical basis: {exc.kind}"

    def _ask_searches(self, state: InvestigationState) -> tuple[Stage, str]:
        private = [*self._private_names(state)]

        def problems(answer: Searches) -> list[str]:
            return search.query_problems(answer.queries, private, [state.request.profile])

        sections = [
            self.engine._request_section(state),
            *([Section("metadata", "triage", state.triage.model_dump())] if state.triage else []),
            *self.engine.tracks.context(state),
        ]
        answer = self.engine._gateway.ask("queries", prompts.QUERIES, sections, Searches, problems=problems)
        state.library = Library(queries=list(dict.fromkeys(answer.queries)))
        return self._wait(state)

    @staticmethod
    def after(state: InvestigationState) -> Stage:
        """Back to whoever asked: the plan, or the review of a round."""
        return Stage.EXPERT if state.library and state.library.asked_in is not None else Stage.DESIGN

    def ask_more(self, state: InvestigationState, queries: list[str], current: int) -> tuple[Stage, str]:
        """Searches that the researchers asked for after a round. They wait for a person, like the first."""
        library = state.library
        library.queries, library.asked_in = queries, current
        library.approved_at = library.searched_at = None
        return self._wait(state)

    @staticmethod
    def _wait(state: InvestigationState) -> tuple[Stage, str]:
        shown = "; ".join(state.library.queries)
        if state.offline:  # nothing leaves this machine
            return Stage.LIBRARY, f"searches: {shown}"
        state.status = Status.AWAITING_APPROVAL
        return Stage.LIBRARY, f"searches waiting for approval: {shown}"

    def _search(self, state: InvestigationState) -> tuple[Stage, str]:
        library = state.library
        if not state.offline and library.approved_at is None:
            return self._wait(state)
        find = search.demo_papers if state.offline else search.find_papers
        space = min(MAX_PAPER_CHARS, int(self.engine.profile.data_policy.max_prompt_chars * 0.6))
        found, library.problems = find(library.queries, space)
        known = {p.title.lower() for p in library.papers}
        new = [p for p in found if p.title.lower() not in known]
        if known:  # their ids go on after those of the first search
            new = [p.model_copy(update={"id": f"paper-{n}"}) for n, p in enumerate(new, len(known) + 1)]
        library.papers += new
        library.searched_at = datetime.now(UTC)
        if not new:
            return self.after(state), "no papers were found"
        return Stage.LIBRARY, f"{len(new)} papers found"

    def _summarize(self, state: InvestigationState) -> tuple[Stage, str]:
        library = state.library

        def problems(answer: PaperReview) -> list[str]:
            cited = [i for f in (*answer.findings, *answer.pitfalls) for i in f.papers]
            return self.citation_problems(state, cited)

        hidden = {"url", "arxiv_id", "full_text"}
        new = library.papers[library.summarized :]
        papers = [p.model_dump(exclude=hidden, exclude_defaults=True) for p in new]
        sections = [self.engine._request_section(state), Section("metadata", "papers", papers)]
        if library.asked_in is not None:
            asked = {"searches_of_the_researchers": library.queries}
            asked |= {"earlier_review": library.review.model_dump()} if library.review else {}
            sections.append(Section("metadata", "what_was_asked", asked))
        library.review = self.engine._gateway.ask(
            "papers", prompts.PAPERS, sections, PaperReview, problems=problems
        )
        # The text has done its work: keeping it would slow every later save of the state.
        library.papers = [
            p.model_copy(update={"full_text": bool(p.excerpt), "excerpt": ""}) for p in library.papers
        ]
        library.summarized = len(library.papers)
        return self.after(state), f"theoretical basis: {len(library.review.findings)} finding(s)"

    @staticmethod
    def citation_problems(state: InvestigationState, cited: list[str]) -> list[str]:
        known = [p.id for p in state.library.papers] if state.library else []
        unknown = sorted(set(cited) - set(known))
        return [f"unknown papers {unknown}: cite only {known}"] if unknown else []

    @staticmethod
    def section(state: InvestigationState) -> list[Section]:
        library = state.library
        if not library or not library.review:
            return []
        papers = [{"id": p.id, "title": p.title, "year": p.year} for p in library.papers]
        return [
            Section(
                "metadata", "theoretical_basis", library.review.model_dump() | {"available_papers": papers}
            )
        ]

    @staticmethod
    def _private_names(state: InvestigationState) -> Iterator[str]:
        """Column names and other texts of the design file, and the names of the data files."""

        def texts(value: Any) -> Iterator[str]:
            if isinstance(value, str):
                yield value
            elif isinstance(value, dict):
                for key, item in value.items():
                    yield from texts(key)
                    yield from texts(item)
            elif isinstance(value, list | tuple):
                for item in value:
                    yield from texts(item)

        if state.manual_design:
            yield from texts(list(state.manual_design.parameters.values()))
        for dataset in state.request.datasets:
            yield Path(dataset).stem
        if state.request.project:
            yield state.request.project
