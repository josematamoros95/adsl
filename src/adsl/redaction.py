"""Makes text safe to keep and show: best-effort removal of credentials, and nothing that acts on its own."""

from __future__ import annotations

import re

_SECRETS = re.compile(
    r"sk-[A-Za-z0-9_-]{16,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|xox[abprs]-[A-Za-z0-9-]{10,}"
    r"|(?<=://)[^\s/:@]+:[^\s/@]+(?=@)"  # user:password in an address
    r"|dapi[0-9a-f]{32}"
    r"|AKIA[0-9A-Z]{16}"
    r"|eyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{5,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|(?i:bearer)\s+[\w.~+/-]{16,}=*"
    r"|(?i:api[_-]?key|auth[_-]?token|password|secret|accountkey)[\"']?\s*[=:]\s*[\"']?[^\s\"',}]{6,}"
)

# Escape sequences can rewrite what a terminal shows; the others reorder text to make it read differently.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")


def printable(text: object) -> str:
    return _CONTROL.sub("", str(text))


def inert(markdown: str) -> str:
    """Our reports have no links, images or HTML of their own, so any found came from a model or the data.

    A viewer would load an image by itself, which can send what the report says to somebody else.
    """
    text = re.sub(r"\](?=[(\[:])", r"]\\", printable(markdown))
    return re.sub(r"<(?=[A-Za-z/!?])", "&lt;", text)


def contains_secret(text: str) -> bool:
    return _SECRETS.search(text) is not None


def redact(text: str, limit: int = 2000) -> str:
    return _SECRETS.sub("[REDACTED]", text)[:limit]
