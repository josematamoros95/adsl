"""Searches arXiv and OpenAlex. Only queries that a person approved leave this machine, only to HOSTS."""

from __future__ import annotations

import json
import re
import time
import unicodedata
import urllib.request
from collections.abc import Callable, Iterable
from itertools import zip_longest
from urllib.parse import quote, urlencode, urlsplit
from xml.etree import ElementTree

from adsl.contracts.investigation import Paper
from adsl.library.pdf import read_pdf
from adsl.redaction import contains_secret, printable, redact

HOSTS = ("export.arxiv.org", "arxiv.org", "api.openalex.org")
TIMEOUT_SECONDS = 25
SEARCH_LIMIT_BYTES = 4 * 2**20
PDF_LIMIT_BYTES = 25 * 2**20
ARXIV_PAUSE_SECONDS = 3  # what arXiv asks of automated clients
PER_SEARCH = 5
MAX_PAPERS = 8
MAX_FULL_TEXTS = 3
MIN_AFFINITY = 0.4
ABSTRACT_CHARS = 1000

_ATOM = "{http://www.w3.org/2005/Atom}"
_WORD = re.compile(r"[^\W_]+(?:-[^\W_]+)*")
_ARXIV_ID = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf)/|10\.48550/arxiv\.)(\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})",
    re.IGNORECASE,
)
_COMMON = {"a", "an", "and", "for", "from", "in", "of", "on", "or", "the", "to", "using", "with"}
_EVIDENCE = re.compile(
    r"\b(outperform|error|rmse|accura|result|conclu|limitation|drift|validat|we found|improve|fail|lag)",
    re.IGNORECASE,
)

Download = Callable[[str, int], bytes]


class SearchError(Exception):
    pass


def query_problems(
    queries: Iterable[str], private_names: Iterable[str], forbidden_words: Iterable[str] = ()
) -> list[str]:
    """What must not leave: the data's column names and anything that looks like a code or a credential."""
    names = {n.lower() for n in private_names if len(n) > 2 and not n.isalpha()}  # "load" is an ordinary word
    words = {w.lower() for w in forbidden_words}
    found = []
    for query in queries:
        if not re.fullmatch(r"[^\W_][\w\s-]{2,99}", query) or len(query.split()) > 12:
            found.append(f"{query!r}: use up to 12 plain words, without quotes, operators or punctuation")
        coded = [w for w in re.split(r"\s+", query) if "_" in w or _looks_coded(w)]
        if (
            words & set(query.lower().split())
            or coded
            or contains_secret(query)
            or any(name in query.lower() for name in names)
        ):
            found.append(f"{query!r}: leave out codes, tags and column names; describe the quantity instead")
    return found


def _looks_coded(word: str) -> bool:
    return len(re.findall(r"\d", word)) >= 2 and any(c.isalpha() for c in word)


class _SameHosts(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _check(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.hostname not in HOSTS:
        raise SearchError(f"address not allowed: {parts.hostname}")


def download(url: str, limit: int) -> bytes:
    _check(url)
    request = urllib.request.Request(url, headers={"User-Agent": "adsl (open source research tool)"})
    with urllib.request.build_opener(_SameHosts).open(request, timeout=TIMEOUT_SECONDS) as reply:
        body = reply.read(limit + 1)
    if len(body) > limit:
        raise SearchError("the reply is too large")
    return body


def _clean(text: str | None) -> str:
    return redact(" ".join(printable(unicodedata.normalize("NFKC", text or "")).split()), 20_000)


def _terms(query: str) -> list[str]:
    return [w for w in _WORD.findall(query.lower()) if w not in _COMMON]


def arxiv(query: str, get: Download) -> list[Paper]:
    terms = _terms(query)
    for wanted in dict.fromkeys((tuple(terms), tuple(terms[:3]))):  # every word; otherwise the main ones
        search = " AND ".join(f"all:{term}" for term in wanted)
        address = "https://export.arxiv.org/api/query?"
        body = get(
            address + urlencode({"search_query": search, "max_results": PER_SEARCH, "sortBy": "relevance"}),
            SEARCH_LIMIT_BYTES,
        )
        if b"<!DOCTYPE" in body or b"<!ENTITY" in body:
            raise SearchError("unexpected reply from arXiv")
        papers = []
        for entry in ElementTree.fromstring(body).iter(f"{_ATOM}entry"):
            found = _ARXIV_ID.search(entry.findtext(f"{_ATOM}id") or "")
            if found:
                authors = [a.findtext(f"{_ATOM}name") for a in entry.iter(f"{_ATOM}author")]
                year = (entry.findtext(f"{_ATOM}published") or "")[:4]
                papers.append(
                    _paper(
                        title=entry.findtext(f"{_ATOM}title"),
                        authors=authors,
                        year=int(year) if year.isdigit() else None,
                        abstract=entry.findtext(f"{_ATOM}summary"),
                        url=f"https://arxiv.org/abs/{found[1]}",
                        arxiv_id=found[1],
                    )
                )
        if papers:
            return papers
        time.sleep(ARXIV_PAUSE_SECONDS)
    return []


def openalex(query: str, get: Download) -> list[Paper]:
    if not _terms(query):
        return []
    fields = "id,doi,title,publication_year,abstract_inverted_index,open_access,authorships"
    options = {
        "search": " ".join(_terms(query)),
        "per-page": PER_SEARCH,
        "filter": "is_retracted:false,has_abstract:true",
        "select": fields,
    }
    body = json.loads(get("https://api.openalex.org/works?" + urlencode(options), SEARCH_LIMIT_BYTES))
    papers = []
    for work in body["results"]:
        places = {}
        for word, positions in (work.get("abstract_inverted_index") or {}).items():
            places |= dict.fromkeys(positions, word)
        address = work.get("doi") or work.get("id") or ""
        if not address.startswith(("https://doi.org/", "https://openalex.org/")):
            continue
        free = _ARXIV_ID.search(f"{address} {(work.get('open_access') or {}).get('oa_url')}")
        papers.append(
            _paper(
                title=work.get("title"),
                authors=[(a.get("author") or {}).get("display_name") for a in work.get("authorships") or []],
                year=work.get("publication_year"),
                abstract=" ".join(places[i] for i in sorted(places)),
                url=quote(address, safe=":/.()-_;"),
                arxiv_id=free and free[1],
            )
        )
    return papers


def _paper(*, title, authors, year, abstract, url, arxiv_id) -> Paper:
    names = [_clean(a)[:80] for a in authors if a]
    shown = ", ".join(names[:2]) + (" et al." if len(names) > 2 else "")
    return Paper(
        id="paper-0", title=_clean(title)[:300], authors=shown, year=year,
        abstract=_clean(abstract)[:ABSTRACT_CHARS], url=url[:500], arxiv_id=arxiv_id,
    )  # fmt: skip


def find_papers(queries: list[str], space: int, get: Download = download) -> tuple[list[Paper], list[str]]:
    """The papers, best placed first, and what went wrong. `space` is how many characters they may fill."""
    lists, problems = [], []
    for number, query in enumerate(queries):
        for source in (arxiv, openalex):
            if source is arxiv and number:
                time.sleep(ARXIV_PAUSE_SECONDS)
            try:
                lists.append(source(query, get))
            except Exception as exc:  # one catalogue that fails must not stop the others
                problems.append(f"{source.__name__}: {type(exc).__name__}: {redact(printable(exc), 200)}")
    unique: dict[str, Paper] = {}
    for paper in (p for place in zip_longest(*lists) for p in place if p):
        key = re.sub(r"\W+", "", paper.title.lower())
        if paper.title and paper.abstract:
            unique.setdefault(key, paper)
    # Every search gets its share: the closest to each one first, in turns.
    turns = [
        sorted(
            (p for p in unique.values() if _affinity(p, query) >= MIN_AFFINITY),
            key=lambda p, query=query: -_affinity(p, query),
        )
        for query in queries
    ]
    close = list({p.url: p for turn in zip_longest(*turns) for p in turn if p}.values())[:MAX_PAPERS]
    papers = [p.model_copy(update={"id": f"paper-{n}"}) for n, p in enumerate(close, 1)]
    full = [p for p in papers if p.arxiv_id][:MAX_FULL_TEXTS]
    room = (space - sum(len(p.abstract) + 400 for p in papers)) // max(1, len(full))
    for paper in full if room > 500 else []:
        try:
            time.sleep(ARXIV_PAUSE_SECONDS)
            text = read_pdf(get(f"https://arxiv.org/pdf/{paper.arxiv_id}", PDF_LIMIT_BYTES))
            paper.excerpt = redact(passages(text, queries, room), 50_000)
        except Exception as exc:  # the abstract is still there
            problems.append(f"{paper.id}: {type(exc).__name__}: {redact(printable(exc), 200)}")
    return papers, problems


def _affinity(paper: Paper, query: str) -> float:
    """How much of the search the paper is about, 0 to 1. The title counts as much as the abstract."""

    def share(text: str) -> float:
        words = {w[:6] for w in re.findall(r"[^\W_]+", text.lower())}  # drift, drifts, drifting
        return sum(part in words for part in parts) / len(parts)

    parts = [part[:6] for term in _terms(query) for part in term.split("-")]
    return (share(paper.title) + share(paper.abstract)) / 2 if parts else 0


def passages(text: str, queries: list[str], size: int) -> str:
    """The parts of a paper that say most about the queries and about results, in their original order."""
    text = _join_lines(text)
    if (end := text.lower().rfind(" references ")) > len(text) // 3:
        text = text[:end]
    chunks, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text):
        current = f"{current} {sentence}".strip()
        if len(current) > 500:
            chunks.append(current[:900])
            current = ""
    terms = {term for query in queries for term in _terms(query)}

    def value(chunk: str) -> int:
        words = set(_WORD.findall(chunk.lower()))
        return 2 * len(terms & words) + len({m.lower() for m in _EVIDENCE.findall(chunk)})

    chosen, used = [], 0
    for index in sorted(range(len(chunks)), key=lambda i: -value(chunks[i])):
        if used + len(chunks[index]) + 7 <= size:
            chosen.append(index)
            used += len(chunks[index]) + 7
    return " [...] ".join(chunks[i] for i in sorted(chosen))


def _join_lines(text: str) -> str:
    text = re.sub(
        r"(?:\x02|-)\r?\n?(?=[a-z])", lambda m: "" if len(m[0]) > 1 or m[0] == "\x02" else m[0], text
    )
    return " ".join(printable(unicodedata.normalize("NFKC", text)).split())


def demo_papers(queries: list[str], space: int) -> tuple[list[Paper], list[str]]:
    """For offline runs: invented, and they say so."""
    return [
        Paper(id="paper-1", title="Canned offline paper about boosting", authors="Nobody", year=2000,
              abstract="Invented text: more trees reduce underfitting.", url="https://example.org/1"),
        Paper(id="paper-2", title="Canned offline paper about validation", authors="Nobody", year=2001,
              abstract="Invented text: keep a holdout apart.", url="https://example.org/2"),
    ], []  # fmt: skip
