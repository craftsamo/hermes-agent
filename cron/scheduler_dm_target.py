"""Whether a cron delivery target is a DM, for the thread seed's chat_type and the in_channel gate."""

from __future__ import annotations


def target_is_dm(origin: dict, platform_name: str, chat_id) -> bool:
    """Whether a delivery target is a DM, for the seed's chat_type and the in_channel gate. The
    origin's chat_type decides when there is one; an origin-less job (a manifest-defined or
    explicitly targeted one) reads the id: Slack DM ids start with "D", and a Telegram private
    chat's id is the user's, always positive (groups and channels are negative). A wrong answer
    seeds a ``group`` row a DM-topic reply never resolves to."""
    origin_chat_type = str((origin or {}).get("chat_type") or "").lower()
    if origin_chat_type:
        return origin_chat_type == "dm"
    chat = str(chat_id).strip()
    if chat.startswith("D"):
        return True
    return str(platform_name).lower() == "telegram" and chat.isdigit() and int(chat) > 0
