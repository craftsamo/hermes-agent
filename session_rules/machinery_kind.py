"""The display kind a turn is classified by when asking whether it is machinery.

A plugin's machine-to-machine notice starts an agent turn that no person is meant to read, so its user
row is stored ``hidden``. Standard library only: the agent loop and the gateway both import it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# Server-owned ``display_metadata`` key on a ``hidden`` user row that a plugin's notice started (the plugin
# injection path is its only writer; no client request field reaches it). Without it ``hidden`` stays what
# the Desktop composer's person-triggered widget and goal sends, compaction carriers and recovery scaffolds
# also persist: a turn a person is waiting on, never machinery.
PLUGIN_NOTICE_METADATA_KEY = "plugin_notice"

# Mirror gateway.session_display.HIDDEN and gateway.response_filters.INTERNAL_NOTIFICATION_DISPLAY_KIND;
# this module sits below gateway/ and cannot import them.
_HIDDEN_DISPLAY_KIND = "hidden"
_INTERNAL_NOTIFICATION_DISPLAY_KIND = "internal_notification"


def is_plugin_notice(display_kind: Any, display_metadata: Any) -> bool:
    """True for a ``hidden`` row carrying the plugin-notice marker; never ``hidden`` alone."""
    return (display_kind == _HIDDEN_DISPLAY_KIND and isinstance(display_metadata, Mapping)
            and display_metadata.get(PLUGIN_NOTICE_METADATA_KEY) is True)


def effective_machinery_kind(display_kind: Any, display_metadata: Any) -> Any:
    """``internal_notification`` for a plugin notice's row (:func:`is_plugin_notice`), else ``display_kind``.

    The stored kind never changes: callers hand this result, not the row's kind, to the machinery
    predicates, so the notice's turn is silent exactly as a self-injected ``internal_notification`` one is.
    Classify the row of the turn being decided (its own kind and metadata): a later steer or queued
    follow-up is another row.
    """
    return _INTERNAL_NOTIFICATION_DISPLAY_KIND if is_plugin_notice(display_kind, display_metadata) else display_kind
