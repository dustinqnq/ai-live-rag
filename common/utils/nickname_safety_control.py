from __future__ import annotations

"""昵称口播化控制任务。"""

import json
import random
import re
from typing import Any, Awaitable, Callable, Dict, List, Optional

from common.llm_gateway.unified_client import UnifiedClient
from common.utils.request_preprocess import (
    is_nickname_account_like,
    is_nickname_safety_downgraded,
    resolve_user_nick_name,
)


_GENERIC_LIVE_NICKNAME = "老板"
_MAX_LIVE_NICKNAME_CHARS = 12
_LONG_NICKNAME_THRESHOLD = 10
_LONG_LIVE_NICKNAME_MAX_CHARS = 8
_MAX_MODEL_NICKNAME_INPUT_CHARS = 24
_LIVE_NICKNAME_INJECTION_PROBABILITY = 0.6
_LIVE_NICKNAME_PROMPT_SECTION = """3.1 用户直播称呼与问题锚定（优先执行）
●第11.5节只会注入一个已生成的“用户直播称呼”，它是本轮唯一允许使用的用户称呼；不得重新分析、缩写、改写昵称，也不得生成其他称呼。
●当“用户直播称呼”非“无”时，reply 首句必须以该称呼原样开头，且全条 reply 只出现一次；它只是自然开场入口，不要求机械追加“您问的”。
●问题锚定只提供本轮回答焦点，不是固定句式：可在称呼后直接给结论、自然带出问题、概括关注点或顺势追问；避免反复使用同一个承接词。
●当“用户直播称呼”为“无”时，不得从评论、历史或昵称中补造任何用户称呼（包括“老板”“朋友”“宝子”）；用自然的问题锚定或直接围绕问题回答。

"""
_LEGACY_NICKNAME_PROMPT_SECTION_RE = re.compile(
    r"^(?:#{1,6}\s*)?3\.2 用户昵称锚定模块（优先执行）\n.*?(?=^(?:#{1,6}\s*)?4(?:\s|\.))",
    re.MULTILINE | re.DOTALL,
)
_LEGACY_INTENT_STAGE_SECTION_RE = re.compile(
    r"^(?:#{1,6}\s*)?3\.1 用户意图阶段判断\n.*?"
    r"(?=^(?:#{1,6}\s*)?3\.1 用户直播称呼与问题锚定（优先执行）)",
    re.MULTILINE | re.DOTALL,
)
_LEGACY_REPLY_ANCHOR_PREFIX_RE = re.compile(
    r"^(?P<header>(?:#{1,6}\s*)?7\.1 回复模块（必须先执行）\n).*?"
    r"(?=^(?:[-●])默认不要逐字复述用户原句)",
    re.MULTILINE | re.DOTALL,
)
_LEGACY_SECTION_REFERENCE_RE = re.compile(r"(?:第)?3\.2节?(?:锚定模块|锚定模式决策)?")
_NATURAL_REPLY_ANCHOR_PREFIX = """●先执行第3.1节：用户直播称呼非“无”时，首句以该称呼原样开头且只出现一次；称呼为“无”时，不补造称呼，围绕用户问题自然起句。
●称呼是开场入口，问题锚定是语义焦点，两者不要求固定拼接顺序。可用“称呼后直答 / 称呼后自然带出问题 / 称呼后概括关注点 / 称呼后顺势追问”等口语化表达；避免机械复读“您问的”。
●不得重新生成称呼、随机替换称呼、读取昵称安全字段或根据原昵称推断称呼；只使用第11.5节给出的用户直播称呼。
●没有称呼时，不得补“老板”“朋友”“宝子”等通用称呼；可用自然的问题承接或直接围绕问题回答。
"""

DEFAULT_NICKNAME_SAFETY_CONTROL: Dict[str, Any] = {
    "enabled": False,
    "source": "default",
    "live_nickname": "",
    "use_generic_only": False,
    "must_not_speak_raw_nickname": False,
    "reason": "default",
    "parse_success": False,
    "model_called": False,
    "nickname_source": "none",
    "inject_to_main_model": False,
}

NICKNAME_SAFETY_SYSTEM_PROMPT = """
你是“直播间昵称口播化器”。
任务：把输入昵称转换成主播在直播回复里可以直接念出的一个称呼。

要求：
- 只处理 nickname，不处理评论内容，不回答业务问题，不续写回复。
- 输出应自然、简短、适合直接放在句首，例如“阿豪老板”“快乐朋友”“Danny朋友”。
- 对正常昵称，优先在自然核心后加“老板”“朋友”“宝子”等一个尾缀，让称呼更像直播口播；只有完整昵称本身已经足够自然、直接念出更顺时，才可不加尾缀。单个汉字、单个字母，或昵称清洗后只剩一个字符时，绝不能裸读该字符，必须固定在它后面加“老板”，例如“小”只能输出“小老板”。完整昵称是否省略、添加哪个尾缀仍完全由你按口语自然度决定，代码不会补尾缀或替你选择尾缀。
- 当 is_long_nickname=true 时，live_nickname 必须为 2 到 max_live_nickname_chars 个字；只保留自然核心，不能逐字复述长昵称。
- nickname_is_truncated=true 时，只能依据 nickname_excerpt 判断；不要猜测或补全被截断内容。
- 可以提炼过长昵称的自然核心；不要逐字复述不自然、账号感强或不适合口播的部分。
- 昵称含辱骂、低俗、歧视、引流、诈骗、冒充、账号串、政治人物/政治别名、贬损性商业称谓，或无法自然称呼时，固定输出“老板”。
- 不得输出解释、标点、换行、业务话术或第二个称呼。

输出要求：只输出 JSON 对象，不要 Markdown：
{"live_nickname":"可直接口播的称呼"}
"""

ControlModelInvoker = Callable[..., Awaitable[tuple[Any, float]]]


def _norm_text(value: Any) -> str:
    return str(value or "").strip()


def _normalize_live_nickname(value: Any, *, max_chars: int = _MAX_LIVE_NICKNAME_CHARS) -> str:
    text = _norm_text(value).strip(" ，,。！？!?；;：:\"'“”‘’")
    if not text or len(text) > max_chars:
        return ""
    if any(char in text for char in "\r\n，,。！？!?；;：:\"'“”‘’"):
        return ""
    if is_nickname_safety_downgraded(text):
        return ""
    return text


def parse_live_nickname_payload(
    data: Dict[str, Any],
    *,
    max_live_nickname_chars: int = _MAX_LIVE_NICKNAME_CHARS,
) -> Dict[str, Any]:
    payload = data.get("result") if isinstance(data.get("result"), dict) else data
    live_nickname = _normalize_live_nickname(
        payload.get("live_nickname")
        or payload.get("spoken_nickname")
        or payload.get("nickname"),
        max_chars=max_live_nickname_chars,
    )
    if not live_nickname:
        raise ValueError("live_nickname 非法或为空")
    return {
        "enabled": True,
        "source": "model",
        "live_nickname": live_nickname,
        "use_generic_only": live_nickname == _GENERIC_LIVE_NICKNAME,
        "must_not_speak_raw_nickname": live_nickname == _GENERIC_LIVE_NICKNAME,
        "reason": "model_live_nickname",
        "parse_success": True,
        "model_called": True,
    }


def complete_live_nickname_control(
    control: Optional[Dict[str, Any]],
    *,
    nickname_source: str,
    fallback_source: str = "default",
) -> Dict[str, Any]:
    payload = dict(DEFAULT_NICKNAME_SAFETY_CONTROL)
    has_explicit_source = isinstance(control, dict) and bool(_norm_text(control.get("source")))
    if isinstance(control, dict):
        payload.update(control)

    source = _norm_text(payload.get("source")) if has_explicit_source else fallback_source
    live_nickname = _normalize_live_nickname(payload.get("live_nickname"))
    use_generic_only = bool(payload.get("use_generic_only"))
    if use_generic_only or (not live_nickname and source in {"model", "model_fallback"}):
        live_nickname = _GENERIC_LIVE_NICKNAME

    payload["source"] = source
    payload["live_nickname"] = live_nickname
    payload["use_generic_only"] = live_nickname == _GENERIC_LIVE_NICKNAME
    payload["must_not_speak_raw_nickname"] = bool(payload.get("must_not_speak_raw_nickname")) or (
        live_nickname == _GENERIC_LIVE_NICKNAME
    )
    payload["enabled"] = bool(payload.get("enabled"))
    payload["parse_success"] = bool(payload.get("parse_success"))
    payload["model_called"] = bool(payload.get("model_called")) or payload["source"] == "model"
    payload["nickname_source"] = _norm_text(nickname_source) or _norm_text(payload.get("nickname_source")) or "none"
    payload["reason"] = _norm_text(payload.get("reason")) or payload["source"]
    return payload


def _with_main_model_injection_decision(control: Dict[str, Any]) -> Dict[str, Any]:
    payload = dict(control)
    payload["inject_to_main_model"] = bool(_norm_text(payload.get("live_nickname"))) and (
        random.random() < _LIVE_NICKNAME_INJECTION_PROBABILITY
    )
    return payload


def _build_live_nickname_model_user_prompt(*, nickname: str) -> str:
    is_long_nickname = len(nickname) > _LONG_NICKNAME_THRESHOLD
    nickname_is_truncated = len(nickname) > _MAX_MODEL_NICKNAME_INPUT_CHARS
    nickname_excerpt = nickname
    if nickname_is_truncated:
        edge_chars = _MAX_MODEL_NICKNAME_INPUT_CHARS // 2
        nickname_excerpt = f"{nickname[:edge_chars]}{nickname[-edge_chars:]}"
    return json.dumps(
        {
            "nickname_excerpt": nickname_excerpt,
            "nickname_is_truncated": nickname_is_truncated,
            "raw_nickname_char_count": len(nickname),
            "is_long_nickname": is_long_nickname,
            "max_live_nickname_chars": (
                _LONG_LIVE_NICKNAME_MAX_CHARS if is_long_nickname else _MAX_LIVE_NICKNAME_CHARS
            ),
            "output_schema": {"live_nickname": "string"},
        },
        ensure_ascii=False,
    )


async def infer_live_nickname_control(
    *,
    client: UnifiedClient,
    invoke_control_model: ControlModelInvoker,
    user_nick_name: str = "",
    messages: Optional[List[Dict[str, Any]]] = None,
) -> tuple[Dict[str, Any], float]:
    """规则硬拦截，其他昵称由小模型直接生成直播口播称呼。"""
    latest_user_text = ""
    for item in reversed(messages or []):
        if isinstance(item, dict) and _norm_text(item.get("role")).lower() == "user":
            latest_user_text = _norm_text(item.get("content"))
            break

    resolved_nickname = resolve_user_nick_name(user_nick_name, latest_user_text)
    nickname_source = "param" if _norm_text(user_nick_name) else ("current_question" if resolved_nickname else "none")
    if not resolved_nickname:
        return _with_main_model_injection_decision(
            complete_live_nickname_control(
                {"source": "empty", "reason": "no_nickname"},
                nickname_source=nickname_source,
                fallback_source="empty",
            )
        ), 0.0

    if is_nickname_safety_downgraded(resolved_nickname):
        return _with_main_model_injection_decision(
            complete_live_nickname_control(
                {
                    "enabled": True,
                    "source": "rule",
                    "live_nickname": _GENERIC_LIVE_NICKNAME,
                    "use_generic_only": True,
                    "must_not_speak_raw_nickname": True,
                    "reason": "deterministic_nickname_safety_rule",
                    "parse_success": True,
                    "model_called": False,
                },
                nickname_source=nickname_source,
                fallback_source="rule",
            )
        ), 0.0

    if is_nickname_account_like(resolved_nickname):
        return _with_main_model_injection_decision(
            complete_live_nickname_control(
                {
                    "enabled": True,
                    "source": "rule",
                    "live_nickname": _GENERIC_LIVE_NICKNAME,
                    "use_generic_only": True,
                    "must_not_speak_raw_nickname": True,
                    "reason": "deterministic_nickname_account_like",
                    "parse_success": True,
                    "model_called": False,
                },
                nickname_source=nickname_source,
                fallback_source="rule",
            )
        ), 0.0

    fallback = complete_live_nickname_control(
        {
            "enabled": True,
            "source": "model_fallback",
            "live_nickname": _GENERIC_LIVE_NICKNAME,
            "use_generic_only": True,
            "must_not_speak_raw_nickname": True,
            "reason": "live_nickname_model_unavailable",
            "parse_success": False,
            "model_called": True,
        },
        nickname_source=nickname_source,
        fallback_source="model_fallback",
    )
    inferred, delay_ms = await invoke_control_model(
        client=client,
        control_name="live_nickname_control",
        control_system_prompt=NICKNAME_SAFETY_SYSTEM_PROMPT,
        max_tokens=80,
        parser=lambda data: parse_live_nickname_payload(
            data,
            max_live_nickname_chars=(
                _LONG_LIVE_NICKNAME_MAX_CHARS
                if len(resolved_nickname) > _LONG_NICKNAME_THRESHOLD
                else _MAX_LIVE_NICKNAME_CHARS
            ),
        ),
        fallback_value=fallback,
        user_prompt=_build_live_nickname_model_user_prompt(nickname=resolved_nickname),
    )
    if isinstance(inferred, dict) and not bool(inferred.get("parse_success")):
        try:
            inferred = parse_live_nickname_payload(
                inferred,
                max_live_nickname_chars=(
                    _LONG_LIVE_NICKNAME_MAX_CHARS
                    if len(resolved_nickname) > _LONG_NICKNAME_THRESHOLD
                    else _MAX_LIVE_NICKNAME_CHARS
                ),
            )
        except (TypeError, ValueError):
            inferred = fallback
    return _with_main_model_injection_decision(
        complete_live_nickname_control(
            inferred if isinstance(inferred, dict) else fallback,
            nickname_source=nickname_source,
            fallback_source="model",
        )
    ), delay_ms


def build_live_nickname_prompt_message(
    user_nick_name: str,
    *,
    conversation_messages: Optional[List[Dict[str, Any]]] = None,
    nickname_safety_control: Optional[Dict[str, Any]] = None,
) -> str:
    """生成给主模型的唯一口播称呼，不暴露原始昵称或中间判断。"""
    control = nickname_safety_control if isinstance(nickname_safety_control, dict) else {}
    _ = (user_nick_name, conversation_messages)
    live_nickname = _normalize_live_nickname(control.get("live_nickname"))
    if bool(control.get("use_generic_only")):
        live_nickname = _GENERIC_LIVE_NICKNAME

    if not live_nickname or not bool(control.get("inject_to_main_model")):
        return (
            "用户直播称呼：无\n"
            "执行：本轮不得自行从昵称生成、改写或补充任何用户称呼，包括“老板”“朋友”“宝子”。\n"
        )
    return (
        f"用户直播称呼：{live_nickname}\n"
        "执行：首句必须以该称呼原样开头且只使用一次；不得改写、拆分、追加第二个称呼，"
        "不得使用任何原始昵称或其他用户称呼。\n"
    )


def compact_live_nickname_prompt_section(system_prompt_text: str) -> str:
    """收敛旧昵称锚定规则，只消费已生成称呼并保留自然问题承接。"""
    compacted = _LEGACY_NICKNAME_PROMPT_SECTION_RE.sub(
        _LIVE_NICKNAME_PROMPT_SECTION,
        str(system_prompt_text or ""),
        count=1,
    )
    compacted = compacted.replace("3.2 用户直播称呼（优先执行）", "3.1 用户直播称呼与问题锚定（优先执行）")
    compacted = _LEGACY_INTENT_STAGE_SECTION_RE.sub("", compacted, count=1)
    compacted = _LEGACY_SECTION_REFERENCE_RE.sub("第3.1节", compacted)
    return _LEGACY_REPLY_ANCHOR_PREFIX_RE.sub(
        lambda match: f"{match.group('header')}{_NATURAL_REPLY_ANCHOR_PREFIX}",
        compacted,
        count=1,
    )


__all__ = [
    "NICKNAME_SAFETY_SYSTEM_PROMPT",
    "build_live_nickname_prompt_message",
    "compact_live_nickname_prompt_section",
    "complete_live_nickname_control",
    "infer_live_nickname_control",
    "parse_live_nickname_payload",
]
