"""Keeps Windows from sleeping while the lab works. The screen may still turn off."""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Iterator
from contextlib import contextmanager

CONTINUOUS, SYSTEM_REQUIRED = 0x80000000, 0x00000001


def hold() -> None:
    _set(CONTINUOUS | SYSTEM_REQUIRED)


def release() -> None:
    _set(CONTINUOUS)


@contextmanager
def awake() -> Iterator[None]:
    """For this thread, which has to be the one that works."""
    hold()
    try:
        yield
    finally:
        release()


def _set(flags: int) -> None:
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(flags))
