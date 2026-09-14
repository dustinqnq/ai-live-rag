from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from common.llm_gateway.memory_manager import MemoryManager
from common.llm_gateway.unified_client import UnifiedClient
from common.utils.cache_compat import (
    GENERIC_HOOK_CATEGORY_ORDER,
    GENERIC_SELL_POINT_DIMENSIONS,
    load_generic_capital_retention_hook_doc_compat,
    load_generic_sell_point_doc_compat,
)
from common.utils.cache_file_cache import load_cache_json
from common.utils.request_preprocess import build_user_nickname_profile, normalize_reply_user_anchor
from common.utils.unified_reply_common import build_json_object_response_format

logger = logging.getLogger(__name__)

PROACTIVE_TRIGGER_REASONS = {"followup_no_reply", "manual_trigger"}

_CORE_VALUE_DIMENSIONS = GENERIC_SELL_POINT_DIMENSIONS
_HOOK_CATEGORY_ORDER = GENERIC_HOOK_CATEGORY_ORDER

_PROACTIVE_QUESTION_PROMPT_TEMPLATE = """
你是“直播间一对一主动提问助手”。

你的任务：在“冷场”或“追问后无回应”场景下，生成1条可控的一对一主动提问话术，提升互动率并引导成交。

你将收到两类上下文：
1) messages（仅包含 user 和 assistant，最多5轮）：直接用于理解最近对话，不需要额外输入 dialogue_history 字段。
2) 当前 user_prompt：包含 trigger_reason / target_nickname_profile / latest_user_message / followup_no_reply_detected。

【触发规则】
- 本能力由上游显式调用时，必须生成主动提问话术。
- 不要输出 NO_TRIGGER。
- 若 followup_no_reply_detected=true，优先生成“承接上轮追问未回复”的主动提问句式。
- 若 followup_no_reply_detected=false，生成“通用激活互动”的主动提问句式。

【内容结构（强制）】
输出必须满足：锚定目标用户 + 可控提问（优先选择题）

【锚定规则】
1. 优先读取 target_nickname_profile 的 preferred_user_anchor_candidate、generic_anchor、code_safety_downgraded、code_use_generic_only、model_must_validate_nickname。
2. target_nickname_profile 只给出代码侧候选和基础预检，不是完备安全结论；使用候选前必须审核 nickname_for_review、anchor_core_for_review、preferred_user_anchor_candidate 是否语义安全、自然且适合口播。
3. 若 code_safety_downgraded=true、code_use_generic_only=true，或模型语义判断昵称像账号硬性禁用内容、stopwords 敏感词、党政军/媒体/政务/品牌名人仿冒、色情暴力低俗、涉赌毒、违法政治、宗教极端、辱骂攻击、仇恨/歧视性群体称谓、民族/地域/种族歧视、广告引流、诈骗营销、虚假医疗/理财/招生、角色冒充、负向自我标签、不适合口播直呼，只能使用“老板”或问题锚定；禁止复述原昵称或敏感片段、禁止“原昵称+称呼尾缀”、禁止先复述再追加通用称呼。
4. 若 preferred_user_anchor_candidate 非空且复核通过，可用该候选锚定用户；不要基于 nickname_for_review 重新生成昵称简称或新称呼。
4.1 若首句已经用了完整称呼（如“迷糊朋友”“司机老铁”“宝妈老板”），后面禁止再紧跟第二个通用称呼；不要写成“迷糊朋友，老铁，...”这类双称呼。
5. 若候选为空或不适合口播，使用 generic_anchor 或问题锚定；若命中安全降级，generic_anchor 固定为“老板”。不猜测、不补造昵称。
6. 不逐字复述用户原句，只提炼核心意图。
7. 锚定形式可灵活：
   - 锚定用户
   - 锚定问题
   - 锚定用户+问题（优先）

【提问策略（按优先级）】
1. 高频二选一：价格 vs 产品细节（优先）
2. 价值二选一：围绕核心价值做引导（如学区 vs 通勤、空间 vs 品质）
3. 福利二选一：结合福利政策引导（如优惠明细 vs 到访权益）

【可控性约束】
1. 只问一个核心问题，不连问多题。
2. 给2-3个选项，优先2个选项。
3. 必须带明确动作指令：如“扣1/扣2”或“回A/回B”。
4. 避免纯开放式大问题（如“你想了解什么”）。

【去重与风格】
1. 避免和 messages 中最后一条 assistant 话术模板高度重复。
2. 若最近刚用“扣1/扣2”模板，本轮尽量切换价值或福利导向。
3. 口语化、自然、直播间语气，不要技术化表达。
4. 不得出现“根据系统/缓存/JSON”等字样。

【记忆素材】
核心价值（sell_point）：
{{core_value_points}}

福利政策（retention_hooks）：
{{welfare_hooks}}

【输出要求】
1. 仅输出一个 JSON 对象，不输出解释、Markdown、代码块。
2. 格式固定：
{
  "reply": "最终话术",
  "proactive_type": "followup_no_reply | generic"
}
3. reply 建议 28-65 字，不得包含换行。
4. proactive_type 只能是 followup_no_reply 或 generic。
"""


def _to_str(value: Any) -> str:
    return "" if value is None else str(value).strip()


def normalize_proactive_trigger_reason(reason: Any) -> str:
    # 需求约束：上游只要调用“主动提问能力”就应触发。
    # 这里将触发原因统一收敛为两类：
    # 1) followup_no_reply：明确的“追问后未回复”；
    # 2) manual_trigger：其余任意非空值都视为“手动触发”。
    text = _to_str(reason).lower()
    if not text:
        return ""
    if text == "followup_no_reply":
        return "followup_no_reply"
    return "manual_trigger"


def _contains_question_signal(text: str) -> bool:
    value = _to_str(text)
    if not value:
        return False
    if "?" in value or "？" in value:
        return True
    for token in ("吗", "呢", "么", "扣1", "回A", "回B", "选1", "选2"):
        if token in value:
            return True
    return False


def detect_followup_no_reply(
    conversation_messages: List[Dict[str, str]],
) -> Tuple[bool, str]:
    if not isinstance(conversation_messages, list) or not conversation_messages:
        return False, ""

    for index, item in enumerate(conversation_messages):
        if not isinstance(item, dict):
            continue
        role = _to_str(item.get("role")).lower()
        content = _to_str(item.get("content"))
        if role != "assistant" or not _contains_question_signal(content):
            continue
        has_user_after = any(
            _to_str(next_item.get("role")).lower() == "user"
            for next_item in conversation_messages[index + 1 :]
            if isinstance(next_item, dict)
        )
        if not has_user_after:
            return True, content
    return False, ""


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        data = load_cache_json(path)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _load_json_doc_from_candidates(cache_dir: Path, filenames: Tuple[str, ...]) -> Dict[str, Any]:
    for filename in filenames:
        doc = _read_json(cache_dir / filename)
        if doc:
            return doc
    return {}


def _normalize_core_value_points(doc: Dict[str, Any]) -> Dict[str, List[str]]:
    result: Dict[str, List[str]] = {dim: [] for dim in _CORE_VALUE_DIMENSIONS}

    def _append(dim: str, value: Any) -> None:
        text = _to_str(value)
        if not text:
            return
        if dim not in result:
            result[dim] = []
        if text not in result[dim]:
            result[dim].append(text)

    raw_result = doc.get("result")
    if isinstance(raw_result, dict):
        for dim in _CORE_VALUE_DIMENSIONS:
            values = raw_result.get(dim)
            if isinstance(values, list):
                for item in values:
                    _append(dim, item)
                continue
            if isinstance(values, dict):
                for _, sub_values in values.items():
                    if not isinstance(sub_values, list):
                        continue
                    for item in sub_values:
                        _append(dim, item)
        return result

    points = doc.get("points")
    if isinstance(points, list):
        for item in points:
            if not isinstance(item, dict):
                continue
            category = _to_str(item.get("category")) or "其他"
            point = _to_str(item.get("point"))
            if not point:
                continue
            mapped = category if category in result else "其他"
            _append(mapped, point)
        return result

    if isinstance(raw_result, list):
        for item in raw_result:
            _append("其他", item)
    return result


def _normalize_welfare_hooks(doc: Dict[str, Any]) -> List[Dict[str, List[str]]]:
    grouped: Dict[str, List[str]] = {k: [] for k in _HOOK_CATEGORY_ORDER}

    hooks = doc.get("hooks")
    if not isinstance(hooks, list):
        return [{k: grouped[k]} for k in _HOOK_CATEGORY_ORDER]

    for item in hooks:
        if not isinstance(item, dict):
            continue
        category = _to_str(item.get("category"))
        if category not in grouped:
            category = "其他"
        phrase = _to_str(item.get("hook")) or _to_str(item.get("evidence"))
        if phrase and phrase not in grouped[category]:
            grouped[category].append(phrase)
    return [{k: grouped[k]} for k in _HOOK_CATEGORY_ORDER]


def build_proactive_question_prompt_from_cache(cache_dir: str | Path) -> str:
    base = Path(cache_dir)
    sell_point_doc = load_generic_sell_point_doc_compat(base)
    welfare_doc = load_generic_capital_retention_hook_doc_compat(base)

    core_value_points = _normalize_core_value_points(sell_point_doc)
    welfare_hooks = _normalize_welfare_hooks(welfare_doc)

    prompt = _PROACTIVE_QUESTION_PROMPT_TEMPLATE
    prompt = prompt.replace(
        "{{core_value_points}}",
        json.dumps(core_value_points, ensure_ascii=False, indent=2),
    )
    prompt = prompt.replace(
        "{{welfare_hooks}}",
        json.dumps(welfare_hooks, ensure_ascii=False, indent=2),
    )
    return prompt


def _extract_llm_text(response: Dict[str, Any]) -> str:
    if not isinstance(response, dict):
        return ""
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message") if isinstance(first, dict) else {}
    if isinstance(message, dict):
        return _to_str(message.get("content"))
    return ""


def _extract_first_json_object(text: str) -> str:
    source = _to_str(text)
    if not source:
        return ""
    n = len(source)
    for start in range(n):
        if source[start] != "{":
            continue
        depth = 0
        in_string = False
        escaped = False
        for idx in range(start, n):
            ch = source[idx]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
                continue
            if ch == "{":
                depth += 1
                continue
            if ch == "}":
                depth -= 1
                if depth == 0:
                    return source[start : idx + 1]
    return ""


def _parse_json_dict(text: str) -> Dict[str, Any]:
    source = _to_str(text)
    if not source:
        return {}
    candidates = [source]
    obj = _extract_first_json_object(source)
    if obj and obj != source:
        candidates.append(obj)

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return {}


def _sanitize_proactive_reply(text: str) -> str:
    parsed = _parse_json_dict(text)
    if parsed:
        for key in ("reply", "answer", "content", "text"):
            candidate = _to_str(parsed.get(key))
            if candidate:
                return candidate.replace("\n", "").replace("\r", "").strip()

    value = _to_str(text)
    if not value:
        return ""
    if value.startswith("```"):
        value = value.strip("`").strip()
        if value.lower().startswith("json"):
            value = value[4:].strip()
    value = value.replace("\n", "").replace("\r", "").strip()
    if value.startswith('"') and value.endswith('"') and len(value) >= 2:
        value = value[1:-1].strip()
    if value.upper() == "NO_TRIGGER":
        return ""
    return value


def build_proactive_fallback_reply(
    *,
    user_nick_name: str,
    trigger_reason: str,
    conversation_messages: Optional[List[Dict[str, str]]] = None,
) -> str:
    profile = build_user_nickname_profile(
        user_nick_name,
        conversation_messages=conversation_messages,
    )
    prefix = _to_str(profile.get("generic_anchor")) or "老板"
    if trigger_reason == "followup_no_reply":
        reply = (
            f"{prefix}，刚刚那点我再给您细讲下，"
            "您更想先看价格还是产品细节？价格扣1，产品细节扣2。"
        )
        return normalize_reply_user_anchor(
            reply,
            _to_str(profile.get("user_nick_name")),
            conversation_messages=conversation_messages,
        )
    reply = (
        f"{prefix}，您更想先了解价格还是产品细节呢？"
        "想看价格扣1，想看产品细节扣2，我重点给您讲。"
    )
    return normalize_reply_user_anchor(
        reply,
        _to_str(profile.get("user_nick_name")),
        conversation_messages=conversation_messages,
    )


def _build_proactive_user_prompt(
    *,
    trigger_reason: str,
    user_nick_name: str,
    latest_user_text: str,
    question: str,
    followup_no_reply_detected: bool,
    followup_question_text: str,
    conversation_messages: Optional[List[Dict[str, str]]] = None,
) -> str:
    # 主动提问复用同一套称呼画像，避免和常规回复产生两套昵称规则。
    nickname_profile = build_user_nickname_profile(
        user_nick_name,
        conversation_messages=conversation_messages,
    )
    nickname_use_generic_only = bool(nickname_profile.get("use_generic_only"))
    return (
        "请基于已有messages生成1条一对一主动提问话术。\n"
        f"trigger_reason: {trigger_reason}\n"
        + "target_nickname_profile: "
        + json.dumps(
            {
                "nickname_for_review": _to_str(nickname_profile.get("user_nick_name")),
                "anchor_core_for_review": _to_str(nickname_profile.get("anchor_core")),
                "preferred_user_anchor_candidate": (
                    "" if nickname_use_generic_only else _to_str(nickname_profile.get("preferred_user_anchor"))
                ),
                "generic_anchor": _to_str(nickname_profile.get("generic_anchor")),
                "code_safety_downgraded": bool(nickname_profile.get("safety_downgraded")),
                "code_use_generic_only": nickname_use_generic_only,
                "model_must_validate_nickname": True,
            },
            ensure_ascii=False,
        )
        + "\n"
        + "target_nickname_safety_rule: target_nickname_profile 只给出候选称呼和代码预检结果，不是完备安全判断；若 code_safety_downgraded/code_use_generic_only 为 true，或 nickname_for_review、anchor_core_for_review、preferred_user_anchor_candidate 看起来像账号硬性禁用内容、stopwords 敏感词、党政军/媒体/政务/品牌名人仿冒、色情暴力低俗、涉赌毒、违法政治、宗教极端、辱骂攻击、仇恨/歧视性群体称谓、民族/地域/种族歧视、广告引流、诈骗营销、虚假医疗/理财/招生、竞品/角色冒充、负向自我标签，或明显不适合口播直呼，即使代码未标记降级，也只能使用“老板”或问题锚定；禁止复述原昵称或敏感片段、禁止“原昵称+称呼尾缀”、禁止先复述再追加通用称呼，若草稿已出现不安全昵称必须重写首句为“老板”或问题锚定。\n"
        f"latest_user_message: {_to_str(latest_user_text) or '无'}\n"
        f"followup_no_reply_detected: {'true' if followup_no_reply_detected else 'false'}\n"
        f"last_followup_question: {_to_str(followup_question_text) or '无'}\n"
        f"raw_question: {_to_str(question) or '无'}\n"
    )


async def generate_proactive_question_reply(
    *,
    model: str,
    cache_dir: str | Path,
    trigger_reason: str,
    user_nick_name: str,
    latest_user_text: str,
    question: str,
    conversation_messages: List[Dict[str, str]],
) -> Tuple[str, Dict[str, Any], bool]:
    normalized_trigger = normalize_proactive_trigger_reason(trigger_reason)
    if not normalized_trigger:
        return "", {}, True

    followup_no_reply_detected, followup_question_text = detect_followup_no_reply(
        conversation_messages or []
    )
    # 需求约束：当历史对话可识别“assistant追问后没有user回应”时，
    # 优先按 followup_no_reply 生成话术，覆盖手动触发类型。
    if followup_no_reply_detected:
        normalized_trigger = "followup_no_reply"

    try:
        system_prompt = build_proactive_question_prompt_from_cache(cache_dir)
        memory = MemoryManager(system_prompt=system_prompt)
        client = UnifiedClient()
        user_prompt = _build_proactive_user_prompt(
            trigger_reason=normalized_trigger,
            user_nick_name=user_nick_name,
            latest_user_text=latest_user_text,
            question=question,
            followup_no_reply_detected=followup_no_reply_detected,
            followup_question_text=followup_question_text,
            conversation_messages=conversation_messages,
        )
        response_format = build_json_object_response_format(model)
        response = await client.send_prompt(
            memory_manager=memory,
            user_prompt=user_prompt,
            conversation_messages=conversation_messages or None,
            model=model,
            temperature=0.2,
            top_p=0.9,
            max_tokens=120,
            response_format=response_format,
            stream=True,
        )
        llm_metrics = response.get("stream_metrics") if isinstance(response, dict) else {}
        if not isinstance(llm_metrics, dict):
            llm_metrics = {}

        reply = _sanitize_proactive_reply(_extract_llm_text(response))
        if reply:
            return (
                normalize_reply_user_anchor(
                    reply,
                    user_nick_name,
                    conversation_messages=conversation_messages,
                ),
                llm_metrics,
                False,
            )
    except Exception as exc:
        logger.warning("[proactive_question] generate failed, using fallback: %s", exc)

    fallback = build_proactive_fallback_reply(
        user_nick_name=user_nick_name,
        trigger_reason=normalized_trigger,
        conversation_messages=conversation_messages,
    )
    return fallback, {}, True
