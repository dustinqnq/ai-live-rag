from __future__ import annotations

"""Helpers for live interaction guide trigger-code context."""

import re
import json
from typing import Any, Dict, List, Optional

_ARABIC_CODE_PATTERN = re.compile(r"^[0-9]$")
_CHINESE_DIGIT_TO_CODE = {
    "零": "0",
    "〇": "0",
    "一": "1",
    "二": "2",
    "两": "2",
    "三": "3",
    "四": "4",
    "五": "5",
    "六": "6",
    "七": "7",
    "八": "8",
    "九": "9",
}
_TRIGGER_PATTERN = re.compile(r"扣\s*(?:个\s*)?([0-9零〇一二两三四五六七八九])")


def normalize_interaction_trigger_code(value: Any) -> str:
    """Return a single 0-9 code only when the latest user text is exactly one digit."""
    text = str(value if value is not None else "").strip()
    if not text:
        return ""
    if _ARABIC_CODE_PATTERN.fullmatch(text):
        return text
    return _CHINESE_DIGIT_TO_CODE.get(text, "")


def normalize_interaction_guides(value: Any) -> List[str]:
    """Normalize live_context.interaction_guides without accepting malformed values."""
    if not isinstance(value, list):
        return []
    guides: List[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        text = item.strip()
        if text:
            guides.append(text)
    return guides


def extract_all_codes_from_guide(guide: Any) -> List[str]:
    """Extract distinct single-digit interaction codes from one guide in source order."""
    text = _norm_text(guide)
    codes: List[str] = []
    for index, character in enumerate(text):
        chinese_code = _CHINESE_DIGIT_TO_CODE.get(character)
        if chinese_code:
            codes.append(chinese_code)
            continue
        if character not in "0123456789":
            continue
        previous_character = text[index - 1] if index else ""
        next_character = text[index + 1] if index + 1 < len(text) else ""
        if (
            previous_character and previous_character in "0123456789"
        ) or (
            next_character and next_character in "0123456789"
        ):
            continue
        codes.append(character)
    return list(dict.fromkeys(codes))


def extract_available_code_set(guides: List[str]) -> set[str]:
    """Aggregate all single-digit interaction codes declared by current guides."""
    return {
        code
        for guide in guides
        for code in extract_all_codes_from_guide(guide)
    }


def default_interaction_guide_context(*, reason: str = "not_triggered") -> Dict[str, Any]:
    return {
        "has_interaction_match": False,
        "response_required": None,
        "trigger_code": "",
        "source_text": "",
        "all_interaction_guides": [],
        "guide_category": "",
        "semantic_user_intent": "",
        "no_response_reason": "",
        "parse_reason": reason,
    }


def build_interaction_guide_precheck(
    *,
    latest_user_text: Any,
    interaction_guides: Any,
) -> Dict[str, Any]:
    """Build the local precheck context before deciding whether to call the control model."""
    guides = normalize_interaction_guides(interaction_guides)
    if not guides:
        context = default_interaction_guide_context(reason="empty_interaction_guides")
        trigger_code = normalize_interaction_trigger_code(latest_user_text)
        context.update(
            {
                "response_required": False if trigger_code else None,
                "trigger_code": trigger_code,
                "all_interaction_guides": [],
                "guide_category": "other" if trigger_code else "",
                "semantic_user_intent": f"用户发送未匹配扣码{trigger_code}" if trigger_code else "",
                "no_response_reason": "本轮没有可匹配的互动引导" if trigger_code else "",
            }
        )
        return context

    trigger_code = normalize_interaction_trigger_code(latest_user_text)
    if not trigger_code:
        context = default_interaction_guide_context(reason="latest_user_text_not_pure_digit")
        context["all_interaction_guides"] = guides
        return context

    available_codes = extract_available_code_set(guides)
    if trigger_code not in available_codes:
        context = default_interaction_guide_context(reason="no_matching_trigger_code")
        context.update(
            {
                "response_required": False,
                "trigger_code": trigger_code,
                "all_interaction_guides": guides,
                "guide_category": "other",
                "semantic_user_intent": f"用户发送未匹配扣码{trigger_code}",
                "no_response_reason": "用户扣码不在本轮互动引导可用码集合中",
            }
        )
        return context

    return {
        "has_interaction_match": True,
        "response_required": None,
        "trigger_code": trigger_code,
        "source_text": _build_source_text_for_code(guides, trigger_code),
        "all_interaction_guides": guides,
        "guide_category": "",
        "semantic_user_intent": "",
        "no_response_reason": "",
        "parse_reason": "matched",
    }


def build_interaction_control_payload(context: Dict[str, Any]) -> Dict[str, Any]:
    """Return the compact payload sent to the lightweight control model."""
    return {
        "latest_user_text": str(context.get("trigger_code") or ""),
        "trigger_code": str(context.get("trigger_code") or ""),
        "source_text": str(context.get("source_text") or ""),
        "all_interaction_guides": list(context.get("all_interaction_guides") or []),
    }


def parse_interaction_response_required_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    payload = data.get("result") if isinstance(data.get("result"), dict) else data
    raw_required = payload.get("response_required")
    if raw_required is None:
        raw_required = payload.get("rr")
    response_required = _to_bool(raw_required)
    if response_required is None:
        raise ValueError(f"response_required invalid: {raw_required}")
    return {
        "response_required": response_required,
        "guide_category": _norm_text(payload.get("guide_category") or payload.get("gc")),
        "semantic_user_intent": _norm_text(payload.get("semantic_user_intent") or payload.get("intent")),
        "no_response_reason": _norm_text(payload.get("no_response_reason") or payload.get("reason")),
    }


def merge_interaction_control_result(
    *,
    context: Dict[str, Any],
    control_result: Optional[Dict[str, Any]],
    fallback_response_required: bool = True,
) -> Dict[str, Any]:
    merged = dict(context or default_interaction_guide_context())
    if not merged.get("has_interaction_match"):
        return merged
    if not isinstance(control_result, dict):
        merged["response_required"] = fallback_response_required
        merged["parse_reason"] = "control_model_fallback"
        return merged
    merged["response_required"] = bool(control_result.get("response_required"))
    merged["guide_category"] = _norm_text(control_result.get("guide_category"))
    merged["semantic_user_intent"] = _norm_text(control_result.get("semantic_user_intent"))
    merged["no_response_reason"] = _norm_text(control_result.get("no_response_reason"))
    return merged


def build_interaction_guide_prompt_message(context: Optional[Dict[str, Any]]) -> str:
    """构建注入主 prompt 的扣码上下文块；未触发或不需要回复时返回空串。"""
    if not isinstance(context, dict):
        return ""
    # 只有“本地预解析已命中扣码 + 小模型判断需要业务回复”时，才允许进入主 prompt。
    # 其它情况保持原链路，避免把普通数字评论误解释成扣码咨询。
    if context.get("has_interaction_match") is not True:
        return ""
    if context.get("response_required") is not True:
        return ""

    payload = {
        "latest_user_text": _norm_text(context.get("trigger_code")),
        "trigger_code": _norm_text(context.get("trigger_code")),
        "source_text": _norm_text(context.get("source_text")),
        "semantic_user_intent": _norm_text(context.get("semantic_user_intent")),
        "guide_category": _norm_text(context.get("guide_category")),
    }
    return (
        "直播互动扣码上下文参数：\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n规则：\n"
        + "●本轮用户最新评论是对主播互动引导话术的扣码回复，不要把数字本身当作普通问题。\n"
        + "●source_text 是用户 trigger_code 对应的主播引导片段或候选引导集合；当它包含多条候选时，结合 trigger_code 与 all_interaction_guides 判断用户实际选择的话题。\n"
        + "●回复开头不要机械固定为“看到你打了/发了 trigger_code 哈”。允许三种自然表达：1）显式扣码锚定，如“看到你发了 trigger_code 哈，XX这块我说下”；2）轻量话题承接，如“XX这块我给您展开讲一下”；3）直接回答型，如“XX方面，咱们目前是...”。\n"
        + "●第一信息点必须回答 trigger_code 对应的可确定业务话题；无论是否显式提到 trigger_code，都要先围绕该话题给答案。禁止先输出泛化直播主体介绍，除非该介绍本身就是该话题的直接答案。\n"
        + "●本块只会在 response_required=true 时注入；因此默认该扣码需要业务回复。若没有更明确分类，意图默认按产品咨询处理；guide_category=price_info 时优先按价格咨询处理。\n"
        + "●不要复述“想要XX扣1”这类原始引导句，也不要解释“1是什么意思”。\n"
    )


def should_skip_interaction_guide_response(context: Optional[Dict[str, Any]]) -> bool:
    """Return True when interaction-guide control says the main reply should be skipped."""
    if not isinstance(context, dict):
        return False
    if context.get("response_required") is not False:
        return False
    if context.get("has_interaction_match") is True:
        return True
    return (
        context.get("parse_reason")
        in {
            "no_matching_trigger_code",
            "empty_interaction_guides",
        }
        and bool(_norm_text(context.get("trigger_code")))
    )


def render_interaction_guide_prompt_section(
    prompt_text: str,
    *,
    placeholder: str,
    runtime_block: str,
    section_title: str,
    next_markers: tuple[str, ...] = ("执行铁律：", "执行铁律:"),
) -> str:
    """渲染互动扣码章节：触发时填充内容，不触发时删除整章。"""
    text = str(prompt_text or "")
    block = _norm_text(runtime_block)
    if block:
        if placeholder in text:
            return text.replace(placeholder, block)
        # 远端/本地 prompt 应使用官方占位符；缺少占位符时不兜底插入，避免污染主提示词。
        return text

    if placeholder not in text:
        return text

    # 不触发扣码链路时，不能只清空变量，否则会残留“11.7/11.8 外部直播互动扣码上下文参数”
    # 这种空章节。这里从章节名删到“执行铁律”前，确保主 prompt 完全看不到扣码章节。
    section_start = text.find(section_title)
    placeholder_pos = text.find(placeholder)
    if section_start >= 0 and section_start < placeholder_pos:
        search_from = placeholder_pos + len(placeholder)
        end_candidates = [
            pos
            for marker in next_markers
            if (pos := text.find(marker, search_from)) >= 0
        ]
        end = min(end_candidates) if end_candidates else search_from
        before = text[:section_start].rstrip("\n")
        after = text[end:].lstrip("\n")
        if before and after:
            return f"{before}\n\n{after}"
        return before or after

    # 模板异常兜底：如果找不到章节标题，至少清掉占位符本身。
    return text.replace(placeholder, "")


def _find_guide_matches_for_code(guides: List[str], trigger_code: str) -> List[Dict[str, str]]:
    matches: List[Dict[str, str]] = []
    for guide in guides:
        trigger_matches = list(_TRIGGER_PATTERN.finditer(guide))
        for index, match in enumerate(trigger_matches):
            code = normalize_interaction_trigger_code(match.group(1))
            if code != trigger_code:
                continue
            previous_end = trigger_matches[index - 1].end() if index else 0
            source_text = guide[previous_end : match.end()].strip(" ，,。！？!?；;\n")
            if source_text:
                matches.append({"source_text": source_text})
    return matches


def _build_source_text_for_code(guides: List[str], trigger_code: str) -> str:
    precise_source_texts = [
        _norm_text(match.get("source_text"))
        for match in _find_guide_matches_for_code(guides, trigger_code)
        if _norm_text(match.get("source_text"))
    ]
    if precise_source_texts:
        return "\n".join(dict.fromkeys(precise_source_texts))

    candidate_guides = [
        guide
        for guide in guides
        if trigger_code in extract_all_codes_from_guide(guide)
    ]
    return "\n".join(dict.fromkeys(candidate_guides))


def _norm_text(value: Any) -> str:
    return str(value or "").strip()


def _to_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return value == 1
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "y"}:
            return True
        if lowered in {"false", "0", "no", "n"}:
            return False
    return None


__all__ = [
    "build_interaction_control_payload",
    "build_interaction_guide_precheck",
    "build_interaction_guide_prompt_message",
    "default_interaction_guide_context",
    "extract_all_codes_from_guide",
    "extract_available_code_set",
    "merge_interaction_control_result",
    "normalize_interaction_guides",
    "normalize_interaction_trigger_code",
    "parse_interaction_response_required_payload",
    "render_interaction_guide_prompt_section",
    "should_skip_interaction_guide_response",
]
