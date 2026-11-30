"""Real-profile preparation budget.

Resolving the real-profile CDP (lock wait, snapshot, launch) runs BEFORE the harness inside one
``browser_exec`` call, while holding the profile's in-process launch lock and, for the snapshot, the
launcher's cross-process step on the copy dir. Each step has its own cap, but the steps must also
spend from the CALL's budget: preparation that outlives the tool call leaves its thread (and the
locks) behind after the executor abandons it, and every later call queues on them. The budget
covers the in-process lock wait, the snapshot copy / cookie merge / subprocess probes and the
browser start wait; it does NOT bound the launcher's cross-process ``records_lock`` flock, which a
step waits on unbudgeted. The budget is carried in a context variable so the steps keep their plain
signatures; a scope can only narrow it, never widen it.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
import time
from collections.abc import Iterator

_DEADLINE: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "real_profile_prep_deadline", default=None)


class PreparationTimeout(TimeoutError):
    """The shared preparation budget ran out. Being a TimeoutError it is also an OSError, so a
    handler that turns OSError into a per-file failure must re-raise this ahead of it."""


class TimedOutReason(str):
    """An error message that stands for an exhausted budget. ``real_profile_cdp`` keeps its
    ``(cdp, error)`` contract and returns this as the error: a TEMPORARY refusal the budget-aware
    callers re-raise as ``PreparationTimeout`` instead of falling back to a fresh browser."""


def remaining(limit: float = math.inf) -> float:
    """Seconds a step may spend: ``limit`` capped by the active budget; raises once it is spent
    (call it bare as a checkpoint)."""
    deadline = _DEADLINE.get()
    left = limit if deadline is None else min(limit, deadline - time.monotonic())
    if left <= 0:
        raise PreparationTimeout(
            "real-profile browser preparation timed out; retry with a larger timeout_s.")
    return left


@contextlib.contextmanager
def budget(seconds: float | None = None, *, deadline: float | None = None) -> Iterator[None]:
    """Narrow the active budget to ``seconds`` from now and/or the monotonic ``deadline``."""
    bounds = [b for b in (_DEADLINE.get(), deadline,
                          None if seconds is None else time.monotonic() + seconds) if b is not None]
    token = _DEADLINE.set(min(bounds) if bounds else None)
    try:
        yield
    finally:
        _DEADLINE.reset(token)
