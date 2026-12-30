"""What a person may answer to an investigation that waits, wherever the answer comes from."""

from __future__ import annotations

from adsl.contracts.investigation import InvestigationState, Stage, Status
from adsl.redaction import contains_secret

MAX_NOTE = 2000


def answer_problem(state: InvestigationState, note: str | None, papers: bool) -> str | None:
    if state.status is not Status.AWAITING_APPROVAL:
        return f"investigation is {state.status}, not awaiting approval"
    if not papers and (note or state.stage is not Stage.LIBRARY):
        return "only searches that wait for approval can be declined, without a note"
    if note and not state.request.tracks and state.stage is not Stage.LIBRARY:
        return "a note needs an investigation with parallel tracks"
    if note and (len(note) > MAX_NOTE or contains_secret(note)):
        return "the note is too long or looks like it contains a credential"
    return None
