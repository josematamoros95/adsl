"""Single active investigation, and a single queue worker.

The OS releases the lock if the owner dies, so it cannot go stale.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from filelock import FileLock, Timeout


class LabBusyError(Exception):
    pass


def held(runtime: Path, name: str) -> bool:
    """Whether somebody has the lock, without ever taking it. Windows refuses to read a locked file."""
    try:
        with (runtime / f"{name}.lock").open("rb") as file:
            file.read(1)
    except PermissionError:
        return True
    except OSError:
        pass
    return False


@contextmanager
def investigation_lock(runtime: Path, name: str = "investigation") -> Iterator[None]:
    runtime.mkdir(parents=True, exist_ok=True)
    lock = FileLock(runtime / f"{name}.lock")
    try:
        lock.acquire(timeout=0)
    except Timeout:
        raise LabBusyError(f"another {name} is active") from None
    try:
        yield
    finally:
        lock.release()
