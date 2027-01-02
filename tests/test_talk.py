"""The researchers of the tracks: they study the data, talk after every round and may ask for more papers."""

import json

import pytest

from adsl.contracts.investigation import InvestigationState, Stage, Status
from adsl.contracts.llm import ResearcherNote
from adsl.dashboard import data
from adsl.llm.base import LLMError, QuotaExhausted
from adsl.llm.fake import DEMO_REPLIES
from adsl.llm.gateway import Section
from adsl.orchestration.explore import analysts
from test_end_to_end import request
from test_library import asked, online  # noqa: F401
from test_tracks import FINISH, go  # noqa: F401

ONE_ROUND = {"talk": True, "max_rounds": 1, "max_llm_calls": 40}
NOTE = DEMO_REPLIES["discuss"][0] | {"search": None}


def context(prompt):
    return json.loads(prompt.split("<context>")[1].split("</context>")[0])


def test_every_track_speaks_before_the_expert_and_hears_the_others(go, tracked_lab):  # noqa: F811
    state = go({"discuss": [NOTE | {"to": "Shallow forest"}, NOTE]}, talk=True, max_llm_calls=40)
    assert state.status is Status.ACCEPTED, (state.reason, state.errors)
    first = [n for n in state.talk if n.round == 1]
    assert [n.track for n in first] == ["Small boosting", "Shallow forest", "Slow boosting"]
    assert first[0].to == "Shallow forest"
    stages = [r.stage for r in go.backend.requests]
    assert stages[stages.index("discuss") : stages.index("expert") + 1] == ["discuss"] * 3 + ["expert"]
    prompts = [context(p) for p in asked(go.backend, "discuss")]
    assert [len(p["said_so_far"]) for p in prompts[:3]] == [0, 1, 2]
    assert prompts[1]["this_round"]["you"]["track"] == "Shallow forest"
    told = context(asked(go.backend, "expert")[0])["researchers_talk"]
    assert [n["track"] for n in told] == [n.track for n in first]
    # Nobody hears about the holdout, and the models of the researchers are the fast ones.
    assert all("holdout_r2" not in p.split("</context>")[0] for p in asked(go.backend, "discuss"))
    assert {r.model for r in go.backend.requests if r.stage == "discuss"} == {tracked_lab.llm.models.fast}
    assert InvestigationState.model_validate_json(state.model_dump_json()) == state
    shown = data.detail(tracked_lab, str(state.request.investigation_id))
    assert len(shown["talk"]) == len(state.talk)
    report = (tracked_lab.reports / str(state.request.investigation_id) / "report.md").read_text("utf-8")
    assert "conversaron" in report


def test_without_it_nothing_changes(go):  # noqa: F811
    assert go().talk == [] and asked(go.backend, "discuss") == []


def test_a_silent_researcher_or_few_calls_do_not_stop_the_work(go):  # noqa: F811
    state = go(
        {"discuss": [LLMError("no"), NOTE], "expert": [FINISH]}, talk=True, max_rounds=1, max_llm_calls=40
    )
    assert [n.track for n in state.talk] == ["Shallow forest", "Slow boosting"] and len(state.reviews) == 1
    state = go({"expert": [FINISH]}, talk=True, max_rounds=1, max_llm_calls=6, consult=False)
    assert len(state.talk) == 1 and len(state.reviews) == 1 and state.critique
    state = go(
        {"discuss": [QuotaExhausted("no")], "expert": [FINISH]}, talk=True, max_rounds=1, max_llm_calls=40
    )
    assert state.talk == []


def test_invented_papers_and_colleagues_are_left_out(go):  # noqa: F811
    bad = NOTE | {"to": "Nobody", "papers": ["paper-9"]}
    state = go({"discuss": [bad], "expert": [FINISH]}, **ONE_ROUND)
    assert all(n.to is None and n.papers == [] for n in state.talk)


def test_replies_go_before_lessons_when_the_prompt_is_full(go):  # noqa: F811
    go({"expert": [FINISH]}, max_rounds=1)
    gateway = go.engine._gateway
    notes = [{"track": str(n), "lesson": f"keep {n}", "reply": "r" * 900, "to": "x"} for n in range(6)]
    gateway.policy = gateway.policy.model_copy(update={"max_prompt_chars": 5_000})
    prompt = gateway._render("I", [Section("metrics", "researchers_talk", notes)], ResearcherNote)
    assert "keep 5" in prompt and "rrr" not in prompt


@pytest.fixture
def searching(online):  # noqa: F811
    notes = [NOTE | {"search": s} for s in ("slow learning ensembles", "col_17 drift", None)]
    engine = online({"discuss": notes})
    state = engine.start(request(tracks=3, papers=True, talk=True, max_llm_calls=40))
    state = engine.approve(str(state.request.investigation_id))
    return engine, state


def test_more_papers_wait_for_a_person_once(searching, tracked_lab):
    engine, state = searching
    key = str(state.request.investigation_id)
    assert (state.status, state.stage) == (Status.AWAITING_APPROVAL, Stage.LIBRARY)
    assert state.library.queries == ["slow learning ensembles"]  # never the name of a column
    assert len(engine.searched) == 1 and state.reviews == []
    assert data.detail(tracked_lab, key)["office"][-1]["role"] == "you"
    spoken = len(state.talk)

    done = engine.approve(key)
    assert done.status is Status.ACCEPTED, (done.reason, done.errors)
    assert engine.searched[1] == ["slow learning ensembles"] and len(engine.searched) == 2
    assert len({p.id for p in done.library.papers}) == len(done.library.papers)
    assert done.talk[:spoken] == state.talk and [r.round for r in done.reviews] == [1, 2]


def test_more_papers_can_be_declined(searching):
    engine, state = searching
    done = engine.approve(str(state.request.investigation_id), papers=False)
    assert done.status is Status.ACCEPTED and len(engine.searched) == 1 and done.library.review


def test_a_note_instead_of_more_papers_reaches_the_expert(searching):
    engine, state = searching
    done = engine.approve(str(state.request.investigation_id), "look at the residuals")
    assert done.status is Status.ACCEPTED and len(engine.searched) == 1
    assert "look at the residuals" in asked(engine.backend, "expert")[0]


def test_new_papers_follow_the_ids_of_the_first(searching, monkeypatch):
    from adsl.contracts.investigation import Paper
    from adsl.library import search

    engine, state = searching
    before = len(state.library.papers)
    new = Paper(id="paper-1", title="Another one", abstract="A", url="u")
    monkeypatch.setattr(search, "find_papers", lambda queries, space: ([new], []))
    done = engine.approve(str(state.request.investigation_id))
    assert [p.id for p in done.library.papers][-1] == f"paper-{before + 1}"
    asked_for = context(asked(engine.backend, "papers")[-1])
    assert [p["title"] for p in asked_for["papers"]] == ["Another one"]
    assert asked_for["what_was_asked"]["earlier_review"]


def test_a_team_that_talks_has_a_researcher_per_track():
    assert len(analysts(request(tracks=6))) == 3
    assert len(analysts(request(tracks=6, talk=True))) == 6
    assert len(analysts(request(tracks=2, talk=True))) == 3
