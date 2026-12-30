"""Reads the text of a PDF in a separate process: the file comes from outside and may be malformed.

pypdfium2 was chosen over pypdf and pdfminer.six, which are slower, and PyMuPDF, whose AGPL license does not
suit MIT code.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil

MAX_PAGES = 40
MAX_CHARS = 300_000
TIMEOUT_SECONDS = 60
MEMORY_LIMIT_MB = 512


class PdfError(Exception):
    pass


def read_pdf(content: bytes) -> str:
    if not content.startswith(b"%PDF"):
        raise PdfError("not a PDF")
    with tempfile.TemporaryDirectory(prefix="adsl-pdf-", ignore_cleanup_errors=True) as folder:
        source, target = Path(folder) / "paper.pdf", Path(folder) / "paper.txt"
        source.write_bytes(content)
        env = {k: os.environ[k] for k in ("SYSTEMROOT", "TEMP", "TMP") if k in os.environ}
        process = subprocess.Popen(
            [sys.executable, "-I", "-m", "adsl.library.pdf", str(source), str(target)],
            env=env, cwd=folder, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )  # fmt: skip
        try:
            _wait(process)
        finally:
            _kill(process)
        if process.returncode or not target.is_file():
            raise PdfError(f"the reader failed (exit code {process.returncode})")
        return target.read_text(encoding="utf-8")


def _wait(process: subprocess.Popen) -> None:
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while process.poll() is None:
        if time.monotonic() > deadline:
            raise PdfError("the reader took too long")
        if _used_mb(process) > MEMORY_LIMIT_MB:
            raise PdfError("the reader used too much memory")
        time.sleep(0.05)


def _family(process: subprocess.Popen) -> list[psutil.Process]:
    """On Windows the interpreter of a virtual environment starts another one."""
    try:
        root = psutil.Process(process.pid)
        return [root, *root.children(recursive=True)]
    except psutil.Error:
        return []


def _used_mb(process: subprocess.Popen) -> float:
    total = 0
    for member in _family(process):
        try:
            total += member.memory_info().rss
        except psutil.Error:
            continue
    return total / 2**20


def _kill(process: subprocess.Popen) -> None:
    if process.poll() is None:
        for member in _family(process):
            try:
                member.kill()
            except psutil.Error:
                pass
    process.wait()


def _extract(source: str, target: str) -> None:
    import pypdfium2

    text, size = [], 0
    document = pypdfium2.PdfDocument(source)
    for number in range(min(len(document), MAX_PAGES)):
        page = document[number].get_textpage().get_text_bounded()
        text.append(page)
        size += len(page)
        if size > MAX_CHARS:
            break
    Path(target).write_text("\n".join(text)[:MAX_CHARS], encoding="utf-8", errors="replace")


if __name__ == "__main__":
    _extract(*sys.argv[1:])
