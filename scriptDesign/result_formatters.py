"""将生成文本转换为公共 API 响应结构。

大模型输出使用便于阅读的车型和点位标题，请求绑定关系则保存稳定的主体与商品 ID。
格式化过程负责重新关联两者，无需让模型复述标识符。
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, List

from .pipeline_helpers import (
    LEGACY_MODULE_ALIASES,
    WALKTHROUGH_LOOP_GROUP_NAME,
    _normalize_location_trigger_words,
    find_subject_binding,
    generate_default_trigger_words,
    goods_from_ids,
    merge_unique_goods,
    merge_unique_items,
    normalize_text,
    resolve_output_trigger_words,
)


def split_generated_sections(module_key: str, text: str) -> List[Dict[str, str]]:
    """将内部车型和点位标题解析为独立内容段。"""

    module_key = LEGACY_MODULE_ALIASES.get(module_key, module_key)
    value = normalize_text(text)
    if not value:
        return []

    if module_key not in {"looping", "location"}:
        return [{"car_model": "", "point_name": "", "content": value}]

    raw_sections = [item.strip() for item in value.split("【车型】") if item.strip()]
    sections: List[Dict[str, str]] = []
    for raw_section in raw_sections:
        lines = [line for line in raw_section.splitlines() if line.strip()]
        if not lines:
            continue
        car_model = lines[0].strip()
        point_name = ""
        body_lines = lines[1:]
        if module_key == "location" and body_lines and body_lines[0].startswith("【点位】"):
            point_name = body_lines[0].replace("【点位】", "", 1).strip()
            body_lines = body_lines[1:]
        sections.append(
            {
                "car_model": car_model,
                "point_name": point_name,
                "content": "\n".join(body_lines).strip(),
            }
        )
    return sections


def format_looping_result(
    content: str,
    request_context: Dict[str, Any],
    meta: Dict[str, Any] | None = None,
) -> List[Dict[str, Any]]:
    """对循环话术段落分组，并恢复主体和商品绑定。"""

    sections = split_generated_sections("looping", content)
    items_meta = (meta.get("items") or []) if isinstance(meta, dict) else []
    groups: OrderedDict[str, Dict[str, Any]] = OrderedDict()
    loop_group_bindings = (
        request_context.get("loop_group_bindings")
        if isinstance(request_context.get("loop_group_bindings"), dict)
        else {}
    )
    for index, section in enumerate(sections, start=1):
        item_meta = items_meta[index - 1] if index - 1 < len(items_meta) else {}
        car_model = normalize_text(section.get("car_model"))
        if car_model in loop_group_bindings:
            binding = loop_group_bindings.get(car_model) or {}
        elif car_model == WALKTHROUGH_LOOP_GROUP_NAME:
            binding = {
                "subject_ids": merge_unique_items(
                    [
                        subject_id
                        for item in request_context["subject_bindings"]
                        for subject_id in item.get("subject_ids") or []
                    ]
                ),
                "goods_ids": merge_unique_items(
                    [
                        goods_id
                        for item in request_context["subject_bindings"]
                        for goods_id in item.get("goods_ids") or []
                    ]
                ),
                "goods": merge_unique_goods(
                    [
                        goods
                        for item in request_context["subject_bindings"]
                        for goods in item.get("goods") or []
                    ]
                ),
            }
        else:
            binding = find_subject_binding(car_model, request_context["subject_bindings"])
        if "subject_ids" in item_meta:
            raw_subject_ids = item_meta.get("subject_ids")
        elif "subjectIds" in item_meta:
            raw_subject_ids = item_meta.get("subjectIds")
        else:
            raw_subject_ids = binding.get("subject_ids")
        subject_ids = merge_unique_items(raw_subject_ids or [])
        goods_ids = merge_unique_items(
            item_meta.get("goods_ids")
            or item_meta.get("goodsIds")
            or binding.get("goods_ids")
            or []
        )
        goods = (
            merge_unique_goods(
                list(item_meta.get("goods") or [])
                + goods_from_ids(goods_ids, request_context.get("goods") or [])
            )
            or merge_unique_goods(
                list(binding.get("goods") or [])
                + goods_from_ids(goods_ids, request_context.get("goods") or [])
            )
        )
        group_name = car_model or f"第{index}组"
        group_key = group_name
        group = groups.setdefault(group_key, {"group_name": group_name, "dialogue": []})
        group["dialogue"].append(
            {
                "content": normalize_text(section.get("content")),
                "subject_ids": subject_ids,
                "goods": goods,
            }
        )
    return list(groups.values())


def format_location_result(
    content: str,
    meta: Dict[str, Any],
    request_context: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """格式化点位话术，并确保不同点位的最终触发词全局不重复。"""

    sections = split_generated_sections("location", content)
    items_meta = (meta.get("items") or []) if isinstance(meta, dict) else []
    groups: OrderedDict[str, Dict[str, Any]] = OrderedDict()
    used_output_trigger_words: set[str] = set()
    for index, section in enumerate(sections, start=1):
        item_meta = items_meta[index - 1] if index - 1 < len(items_meta) else {}
        routing_car_model = normalize_text(section.get("car_model"))
        car_model = (
            normalize_text(item_meta.get("car_model"))
            if "car_model" in item_meta
            else routing_car_model
        )
        live_conversion = normalize_text(
            (request_context.get("form_data") or {}).get("live_conversion")
        ).lower()
        is_xfz = live_conversion in {"小房子", "xfz"}
        point_name = normalize_text(section.get("point_name") or item_meta.get("point_name"))
        raw_trigger_words = (
            _normalize_location_trigger_words(item_meta.get("trigger_words") or [])
            or generate_default_trigger_words(point_name)
        )
        binding = request_context["location_bindings"].get((routing_car_model, point_name)) or {
            "id": "",
            "name": point_name,
            "subject_ids": list(
                find_subject_binding(routing_car_model, request_context["subject_bindings"]).get("subject_ids")
                or []
            ),
            "goods_ids": list(
                find_subject_binding(routing_car_model, request_context["subject_bindings"]).get("goods_ids")
                or []
            ),
            "goods": list(
                find_subject_binding(routing_car_model, request_context["subject_bindings"]).get("goods")
                or []
            ),
        }
        if "matched_selling_points" in item_meta:
            raw_matched_selling_points = item_meta.get("matched_selling_points")
        elif "matchedSellingPoints" in item_meta:
            raw_matched_selling_points = item_meta.get("matchedSellingPoints")
        else:
            raw_matched_selling_points = binding.get("matched_selling_points")
        matched_selling_points = merge_unique_items(raw_matched_selling_points or [])
        if "subject_ids" in item_meta:
            raw_subject_ids = item_meta.get("subject_ids")
        elif "subjectIds" in item_meta:
            raw_subject_ids = item_meta.get("subjectIds")
        else:
            raw_subject_ids = binding.get("subject_ids")
        subject_ids = merge_unique_items(raw_subject_ids or [])
        goods_ids = merge_unique_items(
            item_meta.get("goods_ids")
            or item_meta.get("goodsIds")
            or binding.get("goods_ids")
            or []
        )
        goods = (
            merge_unique_goods(
                list(item_meta.get("goods") or [])
                + goods_from_ids(goods_ids, request_context.get("goods") or [])
            )
            or merge_unique_goods(
                list(binding.get("goods") or [])
                + goods_from_ids(goods_ids, request_context.get("goods") or [])
            )
        )
        if is_xfz and not goods:
            continue
        binding_id = normalize_text(binding.get("id"))
        group_name = normalize_text(binding.get("name")) or point_name
        group_identity = car_model or routing_car_model or str(index)
        group_key = (
            f"{binding_id}::{group_identity}::{group_name or index}"
            if binding_id
            else f"{group_identity}::{group_name or point_name or index}"
        )
        if group_key not in groups:
            resolved_trigger_words = resolve_output_trigger_words(
                point_name=point_name,
                item_trigger_words=raw_trigger_words,
                car_model="" if is_xfz else car_model,
                excluded_trigger_words=list(used_output_trigger_words),
            )
            used_output_trigger_words.update(resolved_trigger_words)
            groups[group_key] = {
                "id": binding_id,
                "name": group_name,
                "car_model": car_model,
                "trigger_word": resolved_trigger_words,
                "matched_selling_points": matched_selling_points,
                "dialogue": [],
            }
        group = groups[group_key]
        group["matched_selling_points"] = merge_unique_items(
            list(group.get("matched_selling_points") or []) + matched_selling_points
        )
        group["dialogue"].append(
            {
                "content": normalize_text(section.get("content")),
                "subject_ids": subject_ids,
                "goods": goods,
            }
        )
    return list(groups.values())


def format_module_result(
    *,
    module_key: str,
    content: str,
    meta: Dict[str, Any],
    request_context: Dict[str, Any],
) -> str | List[Dict[str, Any]]:
    """将生成模块分派给对应的公共响应格式化器。"""

    module_key = LEGACY_MODULE_ALIASES.get(module_key, module_key)
    if module_key in {"opening", "ending"}:
        section = (split_generated_sections(module_key, content) or [{"content": ""}])[0]
        return section.get("content", "")
    if module_key == "transition":
        items_meta = (meta.get("items") or []) if isinstance(meta, dict) else []
        return [
            {"content": normalize_text(item.get("content"))}
            for item in items_meta
            if isinstance(item, dict) and normalize_text(item.get("content"))
        ]
    if module_key == "looping":
        return format_looping_result(content=content, request_context=request_context, meta=meta)
    if module_key == "location":
        return format_location_result(content=content, meta=meta, request_context=request_context)
    raise ValueError(f"不支持的模块：{module_key}")
