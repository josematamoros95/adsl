"""The librarian and what a project remembers. No test uses the network."""

import json

import pytest

from adsl.contracts.investigation import InvestigationState, Paper, Stage, Status
from adsl.dashboard import data
from adsl.library import search
from adsl.library.pdf import PdfError, read_pdf
from adsl.llm.fake import DEMO_REPLIES, FakeBackend
from adsl.orchestration.engine import Engine, RequestError
from test_end_to_end import request
from test_tracks import asked

PAPERS = [
    Paper(id="paper-1", title="Boosting", abstract="A", url="https://doi.org/10.1/x", excerpt="Passage"),
    Paper(id="paper-2", title="Forests", abstract="B", url="https://arxiv.org/abs/2001.00001"),
]


class OnlineBackend(FakeBackend):
    """Canned replies, but the engine takes the run for a real one."""

    name = "scripted"


@pytest.fixture
def online(tracked_lab, monkeypatch):
    searched = []

    def find(queries, space):
        searched.append(queries)
        return [p.model_copy() for p in PAPERS], []

    monkeypatch.setattr(search, "find_papers", find)

    def engine(script=None):
        found = Engine(tracked_lab, "demo", OnlineBackend(script))
        found.searched = searched
        return found

    return engine


def test_nothing_is_searched_before_a_person_approves(online, tracked_lab):
    engine = online()
    state = engine.start(request(tracks=3, papers=True))
    assert (state.status, state.stage) == (Status.AWAITING_APPROVAL, Stage.LIBRARY)
    assert engine.searched == [] and state.library.queries == DEMO_REPLIES["queries"][0]["queries"]
    key = str(state.request.investigation_id)
    shown = data.detail(tracked_lab, key)
    assert "the searches" in next(p["says"] for p in shown["office"] if p["role"] == "you")

    again = engine.approve(key, "look for drift instead")
    assert again.status is Status.AWAITING_APPROVAL and engine.searched == []
    assert "look for drift instead" in asked(engine.backend, "queries")[-1]

    done = engine.approve(key)
    assert done.status is Status.ACCEPTED, (done.reason, done.errors)
    assert len(engine.searched) == 1
    assert "Passage" in asked(engine.backend, "papers")[0]
    assert '"theoretical_basis":' in asked(engine.backend, "plan")[0]
    assert '"theoretical_basis":' not in asked(engine.backend, "critic")[0]
    assert done.library.papers[0].full_text and not done.library.papers[0].excerpt
    report = (tracked_lab.reports / key / "report.md").read_text(encoding="utf-8")
    assert "## Base teórica" in report and "doi:10.1/x" in report and "(solo resumen)" in report
    json.dumps(data.detail(tracked_lab, key), allow_nan=False)


def test_the_search_can_be_declined(online):
    engine = online()
    state = engine.start(request(papers=True))
    key = str(state.request.investigation_id)
    done = engine.approve(key, papers=False)
    assert done.stage is Stage.DONE and engine.searched == [] and done.library.review is None
    with pytest.raises(RequestError):
        engine.approve(key, papers=False)


def test_only_found_papers_can_be_cited(online):
    invented = {"summary": "S", "findings": [{"text": "T", "papers": ["paper-9"]}]}
    engine = online({"papers": [invented]})
    state = engine.start(request(papers=True))
    done = engine.approve(str(state.request.investigation_id))
    assert done.library.review is None and "unknown papers" in done.library.problems[-1]
    assert done.stage is Stage.DONE and '"theoretical_basis":' not in asked(engine.backend, "design")[0]

    engine = online({"design": [DEMO_REPLIES["design"][0] | {"papers": ["paper-9"]}]})
    state = engine.start(request())
    assert state.status is Status.NEEDS_REVIEW and "unknown papers" in state.reason


def test_an_offline_run_never_searches(tracked_lab, monkeypatch):
    monkeypatch.setattr(search, "download", lambda *_: pytest.fail("network"))
    state = Engine(tracked_lab, "demo", FakeBackend()).start(request(papers=True))
    assert state.stage is Stage.DONE and state.library.review


@pytest.mark.parametrize(
    "query",
    [
        "flow FT_1032",
        "pump 7XY410B drift",
        "feed rate-7 model",
        'grinding "acme"',
        "acme mill model",
        "a" * 101,
    ],
)
def test_private_names_do_not_leave(query):
    assert search.query_problems([query], ["feed rate-7", "load"], ["acme"])


def test_general_queries_are_fine():
    fine = ["concept drift soft sensor regression", "SAG mill load estimation"]
    assert search.query_problems(fine, ["load", "FT_1032"], ["acme"]) == []


ATOM = b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2001.00001v2</id>
<published>2020-01-01T00:00:00Z</published><title>Soft  sensors</title><summary>About drift.</summary>
<author><name>A One</name></author></entry></feed>"""
WORKS = {
    "results": [
        {"title": "Soft Sensors", "doi": "https://doi.org/10.1/a", "abstract_inverted_index": {"Same": [0]}},
        {
            "title": "Drift of a sensor",
            "doi": "https://doi.org/10.1/b",
            "publication_year": 2021,
            "abstract_inverted_index": {"world": [1], "Hello": [0]},
            "authorships": [{"author": {"display_name": n}} for n in ("A", "B", "C")],
        },
        {"title": "Bad", "doi": "javascript:alert(1)", "abstract_inverted_index": {"x": [0]}},
        {"title": "No abstract", "doi": "https://doi.org/10.1/c", "abstract_inverted_index": None},
    ]
}


def test_catalogues_are_merged_and_failures_are_survived(monkeypatch):
    monkeypatch.setattr(search, "ARXIV_PAUSE_SECONDS", 0)

    def get(url, limit):
        if "arxiv.org/pdf" in url:
            raise OSError("no pdf today")
        return ATOM if "arxiv" in url else json.dumps(WORKS).encode()

    papers, problems = search.find_papers(["sensor drift"], 10_000, get)
    assert [(p.id, p.title) for p in papers] == [
        ("paper-1", "Soft sensors"),
        ("paper-2", "Drift of a sensor"),
    ]
    assert papers[1].abstract == "Hello world" and papers[1].authors == "A, B et al."
    assert papers[0].arxiv_id == "2001.00001" and "no pdf today" in problems[0]

    bomb = b'<!DOCTYPE x [<!ENTITY a "b">]>' + ATOM
    papers, problems = search.find_papers(["soft sensor"], 10_000, lambda *_: bomb)
    assert papers == [] and len(problems) == 2


@pytest.mark.parametrize("url", ["http://arxiv.org/x", "https://evil.org/arxiv.org", "file:///c:/x"])
def test_only_the_known_hosts_are_reached(url):
    with pytest.raises(search.SearchError):
        search.download(url, 10)


def a_pdf(text):
    stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 200] /Contents 4 0 R"
        b" /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    body = b"%PDF-1.4\n" + b"".join(b"%d 0 obj\n%s\nendobj\n" % (n, o) for n, o in enumerate(objects, 1))
    return body + b"trailer << /Root 1 0 R /Size 6 >>\n%%EOF"


def test_a_pdf_is_read_in_another_process():
    assert "Drift degrades soft sensors" in read_pdf(a_pdf("Drift degrades soft sensors"))
    for broken in (b"<html>", b"%PDF-1.4 broken"):
        with pytest.raises(PdfError):
            read_pdf(broken)


def test_passages_prefer_what_the_search_was_about():
    filler = "The weather was pleasant and nothing else happened that long afternoon in the valley. " * 8
    text = (
        filler + "Concept drift raised the error of the soft sensor. " * 12 + filler + "References [1] Drift."
    )
    found = search.passages(text, ["soft sensor drift"], 700)
    assert "Concept drift" in found and "References" not in found and len(found) <= 700
    assert search._join_lines("end\x02to-end learn-\ning ok") == "endto-end learning ok"


def test_a_project_learns_and_an_isolated_request_does_not(tracked_lab):
    def run(**changes):
        engine = Engine(tracked_lab, "demo", FakeBackend())
        return engine.start(request(**({"tracks": 3} | changes))), engine

    first, _ = run(project="pumps")
    assert first.earlier is None
    alone, engine = run()
    assert alone.earlier is None and '"earlier_investigations":' not in "".join(asked(engine.backend, "plan"))
    other, _ = run(project="fans")
    assert other.earlier is None

    second, engine = run(project="pumps")
    assert second.earlier.investigations == [str(first.request.investigation_id)]
    lesson = first.reviews[0].review.lessons[0]
    assert lesson in second.earlier.lessons and lesson in asked(engine.backend, "plan")[0]
    assert "holdout" not in json.dumps(second.earlier.experiments)
    key = str(second.request.investigation_id)
    assert data.detail(tracked_lab, key)["state"]["learned_from"] == second.earlier.investigations
    assert "pumps" in (tracked_lab.reports / key / "report.md").read_text(encoding="utf-8")


def test_older_records_still_load():
    old = InvestigationState(request=request()).model_dump(mode="json")
    del old["library"], old["request"]["papers"], old["request"]["project"]
    assert InvestigationState.model_validate(old).library is None
