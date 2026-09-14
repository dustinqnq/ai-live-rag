from __future__ import annotations

import json
import re
from copy import deepcopy
from typing import Any, Dict, List, Optional

from .common import _norm_text

_LOCATION_HEADER_SPLIT_RE = re.compile(r"[:：]", re.ASCII)
_LOCATION_TRIGGER_SPLIT_RE = re.compile(r"[，,]")


def _normalize_strict_qa_items(strict_qa: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    result: List[Dict[str, str]] = []
    for item in strict_qa or []:
        if not isinstance(item, dict):
            continue
        question = _norm_text(item.get("question"))
        answer = _norm_text(item.get("answer"))
        if not (question and answer):
            continue
        result.append(
            {
                "id": _norm_text(item.get("id")),
                "question": question,
                "answer": answer,
            }
        )
    return result


def _normalize_qa_items(qa: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for item in qa or []:
        if not isinstance(item, dict):
            continue
        question = _norm_text(item.get("question"))
        answer = _norm_text(item.get("answer"))
        if not (question or answer):
            continue
        result.append(
            {
                "问题": question,
                "回答": answer,
            }
        )
    return result


def _normalize_location_entries(locations: str, *, disable_locations: bool) -> List[Dict[str, Any]]:
    if disable_locations:
        return []

    raw_text = str(locations or "").strip()
    if not raw_text:
        return []

    result: List[Dict[str, Any]] = []
    for block in raw_text.split("\n\n\n"):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        header = lines[0]
        header_parts = _LOCATION_HEADER_SPLIT_RE.split(header, maxsplit=1)
        name = header_parts[0].strip()
        trigger_text = header_parts[1].strip() if len(header_parts) > 1 else ""
        if not name:
            continue
        trigger_words = [
            token.strip()
            for token in _LOCATION_TRIGGER_SPLIT_RE.split(trigger_text)
            if token.strip()
        ]
        result.append(
            {
                "点位名称": name,
                "点位触发词": trigger_words,
                "点位话术": lines[1:],
            }
        )
    return result


def _normalize_live_mode_label(value: Any) -> str:
    """把缓存里的 live_mode 协议值转成便于 Prompt 消费的中文文案。"""
    text = _norm_text(value)
    return {
        "1": "坐播",
        "2": "机器人走播",
        "3": "主播提词",
    }.get(text, text)


def _normalize_goods_info_items(goods_info: Any) -> List[Dict[str, Any]]:
    """只保留回答侧需要看的商品详情轻量字段，避免把原始商品 JSON 带回 Prompt。"""
    if not isinstance(goods_info, list):
        return []
    normalized: List[Dict[str, Any]] = []
    for item in goods_info:
        if not isinstance(item, dict):
            continue
        goods_id = _norm_text(item.get("goods_id"))
        detail = _norm_text(item.get("detail"))
        if not (goods_id or detail):
            continue
        payload: Dict[str, Any] = {
            "goods_id": goods_id,
            "detail": detail,
        }
        if item.get("item_number") is not None:
            payload["item_number"] = item.get("item_number")
        normalized.append(payload)
    return normalized


def _normalize_location_dialogue_meta(value: Any) -> List[Any]:
    """dialogue_meta 是缓存构建侧已整理好的结构，这里只做类型保护和深拷贝。"""
    if not isinstance(value, list):
        return []
    return [deepcopy(item) for item in value if isinstance(item, dict)]


def _normalize_current_goods_context(value: Any) -> Dict[str, Any]:
    context = value if isinstance(value, dict) else {}
    goods = context.get("goods") if isinstance(context.get("goods"), list) else []
    return {
        "has_current_goods": bool(context.get("has_current_goods") and goods),
        "source": _norm_text(context.get("source")) or "none",
        "dialogue_id": _norm_text(context.get("dialogue_id")),
        "goods": [dict(item) for item in goods if isinstance(item, dict)],
    }


def build_runtime_strategy_knowledge_base(
    *,
    live_subjects: str,
    start_dialogue: str,
    locations: str,
    dialogues_flattened: List[str],
    qa: List[Dict[str, Any]],
    picked_fallback: str,
    disable_locations: bool,
    live_mode: Any = None,
    live_conversion: str = "",
    goods_info: Any = None,
    location_dialogue_meta: Any = None,
    current_goods_context: Any = None,
) -> Dict[str, Any]:
    loop_dialogues = [_norm_text(item) for item in dialogues_flattened or [] if _norm_text(item)]
    location_entries = _normalize_location_entries(locations, disable_locations=disable_locations)
    # 将点位话术元数据按索引对齐注入到对应点位上，供小房子等场景消费
    if location_entries and isinstance(location_dialogue_meta, list):
        for idx, entry in enumerate(location_entries):
            meta = (
                location_dialogue_meta[idx]
                if idx < len(location_dialogue_meta)
                else []
            )
            normalized_meta = _normalize_location_dialogue_meta(meta)
            if normalized_meta:
                entry["dialogue_meta"] = normalized_meta

    strategy: Dict[str, Any] = {
        "直播主体": _norm_text(live_subjects),
        "开关播话术": _norm_text(start_dialogue),
        "循环话术": loop_dialogues,
        "点位列表": location_entries,
        "兜底话术": _norm_text(picked_fallback),
        "互动话术": _normalize_qa_items(qa),
    }
    # 新缓存才有的三个可选扩展字段，按需注入策略知识库
    live_mode_label = _normalize_live_mode_label(live_mode)
    live_conversion_text = _norm_text(live_conversion)
    goods_items = _normalize_goods_info_items(goods_info)
    if live_mode_label:
        strategy["直播模式"] = live_mode_label
    if live_conversion_text:
        strategy["转化方式"] = live_conversion_text
    if goods_items:
        strategy["商品详情"] = goods_items
    current_goods = _normalize_current_goods_context(current_goods_context)
    if current_goods.get("has_current_goods"):
        strategy["当前商品"] = current_goods
    return strategy


def extract_runtime_core_selling_points(sell_point_doc: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    doc = sell_point_doc if isinstance(sell_point_doc, dict) else {}
    points = doc.get("points")
    if isinstance(points, list):
        cleaned: List[Dict[str, Any]] = []
        for item in points:
            if not isinstance(item, dict):
                continue
            point_text = _norm_text(item.get("point"))
            if not point_text:
                continue
            normalized_item: Dict[str, Any] = {
                "category": _norm_text(item.get("category")) or "通用价值",
                "point": point_text,
                "level": item.get("level", "核心卖点"),
            }
            feature = _norm_text(item.get("feature") or item.get("feature_name"))
            if feature:
                normalized_item["feature"] = feature
            cleaned.append(normalized_item)
        if cleaned:
            return {"points": cleaned}

    result = doc.get("result")
    if not isinstance(result, dict):
        return {}

    cleaned_result: Dict[str, Any] = {}
    for key, value in result.items():
        key_text = _norm_text(key)
        if not key_text:
            continue
        if isinstance(value, list):
            cleaned_values = [_norm_text(item) for item in value if _norm_text(item)]
            if cleaned_values:
                cleaned_result[key_text] = cleaned_values
            continue
        if isinstance(value, dict):
            nested: Dict[str, List[str]] = {}
            for sub_key, sub_value in value.items():
                sub_key_text = _norm_text(sub_key)
                if not sub_key_text or not isinstance(sub_value, list):
                    continue
                cleaned_nested_values = [_norm_text(item) for item in sub_value if _norm_text(item)]
                if cleaned_nested_values:
                    nested[sub_key_text] = cleaned_nested_values
            if nested:
                cleaned_result[key_text] = nested
            continue
        text = _norm_text(value)
        if text:
            cleaned_result[key_text] = text
    return cleaned_result


def render_runtime_memory_placeholders(
    prompt_text: str,
    *,
    live_subjects: str,
    start_dialogue: str,
    locations: str,
    dialogues_flattened: List[str],
    qa: List[Dict[str, Any]],
    strict_qa: List[Dict[str, Any]],
    picked_fallback: str,
    sell_point_doc: Optional[Dict[str, Any]],
    disable_locations: bool,
    live_mode: Any = None,
    live_conversion: str = "",
    goods_info: Any = None,
    location_dialogue_meta: Any = None,
    current_goods_context: Any = None,
) -> str:
    rendered = str(prompt_text or "")
    strategy_knowledge_base = build_runtime_strategy_knowledge_base(
        live_subjects=live_subjects,
        start_dialogue=start_dialogue,
        locations=locations,
        dialogues_flattened=dialogues_flattened,
        qa=qa,
        picked_fallback=picked_fallback,
        disable_locations=disable_locations,
        live_mode=live_mode,
        live_conversion=live_conversion,
        goods_info=goods_info,
        location_dialogue_meta=location_dialogue_meta,
        current_goods_context=current_goods_context,
    )
    core_selling_points = extract_runtime_core_selling_points(sell_point_doc)
    strict_qa_items = _normalize_strict_qa_items(strict_qa)

    rendered = rendered.replace(
        "{{strategy_knowledge_base}}",
        json.dumps(strategy_knowledge_base, ensure_ascii=False, indent=2),
    )
    rendered = rendered.replace(
        "{{core_selling_points}}",
        json.dumps(core_selling_points, ensure_ascii=False, indent=2),
    )
    rendered = rendered.replace("{{sales_hooks}}", "[]")
    rendered = rendered.replace(
        "{{strict_qa}}",
        json.dumps(strict_qa_items, ensure_ascii=False, indent=2),
    )
    return rendered


__all__ = [
    "build_runtime_strategy_knowledge_base",
    "extract_runtime_core_selling_points",
    "render_runtime_memory_placeholders",
]
