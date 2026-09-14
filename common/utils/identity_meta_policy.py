from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional


def count_recent_identity_meta_replies(
    *,
    messages: List[Dict[str, Any]],
    identity_matcher: Callable[[str], Optional[str]],
    user_turn_window: int = 5,
) -> int:
    """统计最近若干 user 轮次内，身份类咨询已获得的非空回复次数。"""
    if not isinstance(messages, list) or user_turn_window <= 0:
        return 0

    # 这里只保留用户与助手消息。助手内容即使为空也暂时保留，
    # 后续用于区分“本轮确实回复了”和“本轮主动静默”。
    normalized_messages: List[Dict[str, str]] = []
    for item in messages:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip().lower()
        content = str(item.get("content") or "").strip()
        if role in {"user", "assistant"}:
            normalized_messages.append({"role": role, "content": content})

    user_indexes = [
        index
        for index, item in enumerate(normalized_messages)
        if item["role"] == "user"
    ]
    if not user_indexes:
        return 0

    # “近 5 轮”按 user 消息计数，而不是简单截取最后 5 条消息，
    # 这样每个 user 轮次后面的 assistant 回复也会完整保留在窗口内。
    window_start = user_indexes[max(0, len(user_indexes) - user_turn_window)]
    recent_messages = normalized_messages[window_start:]
    reply_count = 0
    pending_identity_question = False

    for item in recent_messages:
        if item["role"] == "user":
            # 当前轮和历史轮都复用各行业现有的身份咨询规则，
            # 不额外调用大模型，也不扩大“机器人/AI”关键词的命中范围。
            pending_identity_question = bool(identity_matcher(item["content"]))
            continue
        if pending_identity_question and item["content"]:
            # 只有身份咨询后出现非空 assistant 内容才算已经回复过一次；
            # 空回复不占用近 5 轮内唯一的一次回复机会。
            reply_count += 1
            pending_identity_question = False

    return reply_count
