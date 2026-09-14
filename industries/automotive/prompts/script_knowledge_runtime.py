from __future__ import annotations

from copy import deepcopy
import json
from typing import Any, Dict, Iterable, List, Optional


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _text_list(value: Any) -> List[str]:
    if isinstance(value, list):
        result = [_text(item) for item in value]
        return [item for index, item in enumerate(result) if item and item not in result[:index]]
    raw = _text(value)
    if not raw:
        return []
    return [part.strip() for part in raw.replace("，", ",").split(",") if part.strip()]


def _fact_texts(knowledge: Dict[str, Any], fact_ids: Iterable[str]) -> List[str]:
    facts = knowledge.get("facts")
    if not isinstance(facts, dict):
        return []
    result: List[str] = []
    for fact_id in fact_ids:
        fact = facts.get(fact_id)
        text = _text(fact.get("text")) if isinstance(fact, dict) else ""
        if text and text not in result:
            result.append(text)
    return result


def _qa_entries(compressed: Dict[str, Any]) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    for qa in compressed.get("qa") or []:
        if not isinstance(qa, dict):
            continue
        question = _text(qa.get("question"))
        answer = _text(qa.get("answer"))
        if not (question or answer):
            continue
        entries.append(
            {
                "问题": question,
                "回答": answer,
            }
        )
    return entries


def build_location_dialogue_meta(
    answer_knowledge: Optional[Dict[str, Any]],
) -> Optional[List[Dict[str, Any]]]:
    """从 Schema v2 路由恢复点位与话术级商品绑定；旧 Schema 返回 None。"""
    if not isinstance(answer_knowledge, dict):
        return None
    if answer_knowledge.get("knowledge_schema_version") != 2:
        return None
    routes = answer_knowledge.get("routes")
    if not isinstance(routes, dict):
        return []

    result: List[Dict[str, Any]] = []
    for location in routes.get("locations") or []:
        if not isinstance(location, dict):
            continue
        dialogue_meta: List[Dict[str, Any]] = []
        for dialogue in location.get("dialogues") or []:
            if not isinstance(dialogue, dict):
                continue
            dialogue_id = _text(dialogue.get("id"))
            if dialogue_id.startswith("location_dialogue:"):
                dialogue_id = dialogue_id.split(":", 1)[1]
            entry: Dict[str, Any] = {}
            if dialogue_id:
                entry["id"] = dialogue_id
            for field in ("car_series_ids", "goods"):
                if dialogue.get(field):
                    entry[field] = deepcopy(dialogue.get(field))
            if entry and any(field in entry for field in ("car_series_ids", "goods")):
                dialogue_meta.append(entry)
        if dialogue_meta:
            result.append(
                {
                    "name": _text(location.get("name")),
                    "dialogue_meta": dialogue_meta,
                }
            )
    return result


def build_script_knowledge_strategy(
    compressed: Dict[str, Any],
    answer_knowledge: Optional[Dict[str, Any]] = None,
    *,
    include_locations: bool,
) -> Optional[Dict[str, Any]]:
    if (
        isinstance(answer_knowledge, dict)
        and answer_knowledge.get("knowledge_schema_version") == 2
    ):
        fact_catalog = answer_knowledge.get("fact_catalog")
        routes = answer_knowledge.get("routes")
        effective_fact_ids = answer_knowledge.get("effective_fact_ids")
        if not isinstance(fact_catalog, dict) or not isinstance(routes, dict):
            return None
        if not isinstance(effective_fact_ids, list):
            return None

        runtime_projection_version = answer_knowledge.get("runtime_projection_version")
        requested_fact_ids: List[str] = []

        def _request_fact_ids(value: Any) -> None:
            if not isinstance(value, list):
                return
            for fact_id in value:
                if (
                    isinstance(fact_id, str)
                    and fact_id in fact_catalog
                    and fact_id not in requested_fact_ids
                ):
                    requested_fact_ids.append(fact_id)

        _request_fact_ids(effective_fact_ids)
        if runtime_projection_version != 1:
            for route_name in ("opening", "closing"):
                route = routes.get(route_name)
                if isinstance(route, dict):
                    _request_fact_ids(route.get("fact_ids"))
            for route_name in ("base_dialogues", "round_groups"):
                for route in routes.get(route_name) or []:
                    if isinstance(route, dict):
                        _request_fact_ids(route.get("fact_ids"))
            if include_locations:
                for route in routes.get("locations") or []:
                    if isinstance(route, dict):
                        _request_fact_ids(route.get("fact_ids"))

        for fact_id in list(requested_fact_ids):
            fact = fact_catalog.get(fact_id)
            text_ref = _text(fact.get("text_ref")) if isinstance(fact, dict) else ""
            if text_ref in fact_catalog and text_ref not in requested_fact_ids:
                requested_fact_ids.append(text_ref)

        prompt_fact_catalog = {
            fact_id: fact_catalog[fact_id]
            for fact_id in fact_catalog
            if fact_id in requested_fact_ids
        }
        fact_entries: List[str] = []
        for fact_id, fact in prompt_fact_catalog.items():
            if not isinstance(fact_id, str) or not isinstance(fact, dict):
                continue
            text = _text(fact.get("text"))
            text_ref = _text(fact.get("text_ref"))
            if not text and text_ref:
                referenced_fact = fact_catalog.get(text_ref)
                if isinstance(referenced_fact, dict):
                    text = _text(referenced_fact.get("text"))
            if text and text not in fact_entries:
                fact_entries.append(text)

        locations: List[Dict[str, Any]] = []
        if include_locations:
            for location in routes.get("locations") or []:
                if not isinstance(location, dict):
                    continue
                location_entry: Dict[str, Any] = {
                    "点位名称": _text(location.get("name")),
                    "点位触发词": _text_list(location.get("trigger_words")),
                }
                for field in ("car_series_ids", "goods"):
                    if location.get(field):
                        location_entry[field] = deepcopy(location.get(field))
                locations.append(location_entry)

        strategy: Dict[str, Any] = {
            "直播主体": _text(compressed.get("live_subjects")),
            "事实目录": fact_entries,
            "点位列表": locations,
        }
        qa_entries = _qa_entries(compressed)
        if qa_entries:
            strategy["互动话术"] = qa_entries
        goods_info = [
            deepcopy(item)
            for item in compressed.get("goods_info") or []
            if isinstance(item, dict)
        ]
        if goods_info:
            strategy["商品详情"] = goods_info
        return strategy

    if compressed.get("knowledge_schema_version") != 1:
        return None
    knowledge = compressed.get("script_knowledge")
    effective = compressed.get("effective_answer_knowledge")
    if not isinstance(knowledge, dict) or not isinstance(effective, dict):
        return None

    opening = knowledge.get("opening")
    closing = knowledge.get("closing")
    opening_ids = opening.get("fact_ids") if isinstance(opening, dict) else []
    closing_ids = closing.get("fact_ids") if isinstance(closing, dict) else []

    round_groups: List[Dict[str, Any]] = []
    for group in knowledge.get("round_groups") or []:
        if not isinstance(group, dict):
            continue
        entry: Dict[str, Any] = {
            "轮次ID": _text(group.get("id")),
            "轮次名称": _text(group.get("name")),
            "知识点": _fact_texts(knowledge, group.get("fact_ids") or []),
        }
        for field in ("car_series_ids", "goods"):
            if group.get(field):
                entry[field] = deepcopy(group.get(field))
        round_groups.append(entry)

    locations: List[Dict[str, Any]] = []
    if include_locations:
        for location in knowledge.get("locations") or []:
            if not isinstance(location, dict):
                continue
            dialogues: List[Dict[str, Any]] = []
            for dialogue in location.get("dialogues") or []:
                if not isinstance(dialogue, dict):
                    continue
                dialogue_entry: Dict[str, Any] = {
                    "话术ID": _text(dialogue.get("id")),
                }
                for field in ("car_series_ids", "goods"):
                    if dialogue.get(field):
                        dialogue_entry[field] = deepcopy(dialogue.get(field))
                dialogues.append(dialogue_entry)
            locations.append(
                {
                    "点位ID": _text(location.get("id")),
                    "点位名称": _text(location.get("name")),
                    "点位触发词": _text_list(location.get("trigger_words")),
                    "点位知识点": _fact_texts(knowledge, location.get("fact_ids") or []),
                    "话术绑定": dialogues,
                }
            )

    return {
        "知识使用规则": "回答知识点、开播知识点、关播知识点、循环知识点和点位知识点均为正式事实证据，必须参与可答性判断；不得因为旧完整话术字段不存在而走兜底。",
        "事实冲突裁决": "能直接回答当前实体的具体知识点高于互动话术中的泛化表达、转化指令和兜底承接，必须先直答具体事实。",
        "直播主体": _text(compressed.get("live_subjects")),
        "回答知识点": _text(effective.get("rendered_text")),
        "开播知识点": _fact_texts(knowledge, opening_ids or []),
        "关播知识点": _fact_texts(knowledge, closing_ids or []),
        "循环知识点": round_groups,
        "点位列表": locations,
        "互动话术": _qa_entries(compressed),
    }


def build_priority_fact_instruction(strategy: Any) -> str:
    if not isinstance(strategy, dict):
        return ""
    facts = strategy.get("主体门店活动事实")
    if not isinstance(facts, dict) or not facts:
        return ""
    return (
        "## 缓存具体事实最终裁决（高于互动QA、兜底与转化动作）\n"
        "用户问到下列已知事实时，必须先直接回答事实，不得用留资、跳转入口、“公屏不方便”或泛化QA代替。"
        "门店名称与门店详细地址是不同问题：已知名称就必须回答名称，未知地址才可对地址做服务承接。\n"
        f"{json.dumps(facts, ensure_ascii=False)}"
    )


__all__ = ["build_priority_fact_instruction", "build_script_knowledge_strategy"]
