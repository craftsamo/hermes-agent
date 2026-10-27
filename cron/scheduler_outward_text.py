"""Text a cron run sends outward: secret redaction, the job's display name, and the thread title.

Split out of ``cron.scheduler_delivery``, which re-binds these names (leading underscore) for its
callers and tests.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

# Log-record parity with the origin module.
logger = logging.getLogger("cron.scheduler")

# A job's output may name the thread its brief opens: one ``[TITLE: …]`` line (anywhere, like
# ``[SILENT]``), stripped before delivery. Lets an event-fired job title its thread from what it
# found ("Dependabot #12 critical: lodash") rather than the job's fixed name.
_TITLE_MARKER_RE = re.compile(r"^[ \t]*\[TITLE:[ \t]*(?P<title>[^\]\n]*?)[ \t]*\][ \t]*$", re.MULTILINE)
_THREAD_TITLE_MAX = 120  # Telegram caps forum topic names at 128; leave room like the gateway's sanitizer


def redact_cron_payload(text: str, what: str) -> str:
    """Fail-closed secret redaction for anything a cron job emits outward.

    Every outward lane — chat message, session mirror, bot-chat turn — must apply the same policy,
    so the policy lives in one place. ``force=True`` because this is a safety boundary, not
    logging: the ``security.redact_secrets`` preference governs how much is scrubbed from the
    user's own logs and must not be able to turn scrubbing off on the way out to a chat (same
    reasoning as ``agent/subagents/live_log.py``). Empty input is returned as-is; any failure
    inside the redactor replaces the payload entirely rather than letting an unscanned value out.
    """
    if not text:
        return text
    try:
        from agent.redact import redact_sensitive_text
        return redact_sensitive_text(text, force=True)
    except Exception as e:
        logger.warning("Failed to redact secrets from cron %s: %s", what, e)
        return "[REDACTED - redaction failed]"


def cron_display_name(job: dict) -> str:
    """Job name/id as it appears in outward-facing text. The mirror sinks and the thread title
    splice the job *name* around the redacted payload, and the name is user-controlled config — a
    name embedding a credential would re-leak it next to the scrubbed body."""
    return redact_cron_payload(job.get("name") or job.get("id", "cron"), "job name")


def split_title_marker(content: str) -> tuple[str, Optional[str]]:
    """``(content without the first [TITLE: …] line, its title or None)``."""
    match = _TITLE_MARKER_RE.search(content or "")
    if match is None:
        return content, None
    title = match.group("title").strip()
    start, end = match.span()
    rest = (content[:start].rstrip("\n") + "\n" + content[end:].lstrip("\n")).strip("\n")
    return rest, title or None


def cron_thread_title(job: dict, run_title: Optional[str] = None) -> str:
    """Name for the thread a continuable delivery opens: the run's ``[TITLE: …]`` line
    (``run_title``), else the job's ``thread_title`` field, else ``Hermes — <job name>``. One
    line, capped, redacted like the job name (both are user- or model-authored and sit beside the
    scrubbed body)."""
    for raw in (run_title, job.get("thread_title")):
        title = " ".join(str(raw or "").split())
        if title:
            if len(title) > _THREAD_TITLE_MAX:
                title = title[:_THREAD_TITLE_MAX - 3].rstrip() + "..."
            return redact_cron_payload(title, "thread title")
    return f"Hermes — {cron_display_name(job)}"
