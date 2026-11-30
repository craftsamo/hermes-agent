"""A family plan-window 429 cools down one model on any provider relaying the Claude plan headers.

A provider plugin that relays a Claude subscription forwards ``anthropic-ratelimit-unified-*``, so its
429 names the refusing window like Anthropic's own. ``seven_day_opus`` caps one model family; ``seven_day`` /
``five_hour`` bench the whole seat; a 429 without the headers stays credential-wide for this provider.

Real ``agent.credential_pool`` against a temp auth store; the 429 is a real ``anthropic`` error.
"""
import json
import time

import pytest

from tests.agent.test_anthropic_plan_window_scope import (
    RATE_LIMIT_MESSAGE, SPARE, SPENT, _isolated_home, _plan_429,
)

PROVIDER = "plan-relay-provider"
OPUS, SONNET = "claude-opus-5-5", "claude-sonnet-5-5"


@pytest.fixture
def pool(tmp_path, monkeypatch):
    root = _isolated_home(tmp_path, monkeypatch)
    seats = [("spent", SPENT), ("spare", SPARE)]
    (root / "auth.json").write_text(json.dumps({"credential_pool": {PROVIDER: [
        {"id": seat, "label": seat, "auth_type": "api_key", "priority": priority,
         "source": "manual", "access_token": key}
        for priority, (seat, key) in enumerate(seats)
    ]}}))
    from agent.credential_pool import load_pool
    return load_pool(PROVIDER)


def _rotate(pool, context):
    return pool.mark_exhausted_and_rotate(
        status_code=429, error_context=context, api_key_hint=SPENT, failure_reason="rate_limit", model=OPUS,
    )


@pytest.mark.parametrize("claim, account_wide", [
    ("seven_day", True), ("five_hour", True), ("seven_day_opus", False),
])
def test_plan_window_scope_follows_the_claim_for_any_provider(pool, claim, account_wide):
    from agent.agent_runtime_helpers import extract_api_error_context
    from agent.credential_pool import load_pool

    context = extract_api_error_context(_plan_429(claim, time.time() + 63 * 3600))

    assert _rotate(pool, context).id == "spare"
    for view in (pool, load_pool(PROVIDER)):
        assert view.select(model=OPUS).id == "spare"
        assert view.select(model=SONNET).id == ("spare" if account_wide else "spent")


def test_a_plain_429_stays_credential_wide_for_a_non_anthropic_provider(pool):
    from agent.credential_pool import load_pool

    context = {"reason": "rate_limit_error", "message": RATE_LIMIT_MESSAGE}

    assert _rotate(pool, context).id == "spare"
    for view in (pool, load_pool(PROVIDER)):
        assert view.select(model=OPUS).id == "spare"
        assert view.select(model=SONNET).id == "spare"
