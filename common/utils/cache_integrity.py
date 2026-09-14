from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from common.utils.cache_file_cache import load_cache_json


def _verify_fallback_answers(value: Any, label: str) -> Tuple[bool, str]:
    """
    验证fallback_answers格式：
      List[{"content": str, "need_rewrite": 1|2}, ...]
    """
    if not isinstance(value, list):
        return False, f"{label}.fallback_answers must be a list"
    for idx, item in enumerate(value):
        if not isinstance(item, dict):
            return (
                False,
                f"{label}.fallback_answers[{idx}] must be an object with keys content/need_rewrite",
            )
        content = item.get("content")
        nr = item.get("need_rewrite")
        if not isinstance(content, str):
            return False, f"{label}.fallback_answers[{idx}].content must be a string"
        if not isinstance(nr, int) or nr not in (1, 2):
            return False, f"{label}.fallback_answers[{idx}].need_rewrite must be 1 or 2"
    return True, ""

def _build_strict_qa_payload(raw_payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    构建strict_qa.json载荷：
      {"version": 1, "items": [{"id": "q1", "question": "...", "answer": "..."}, ...]}

    注意：
    - 如果相同问题出现多次，第一个胜出（稳定的id）。
    - 忽略空问题。
    """
    qa = raw_payload.get("qa") or []
    items: List[Dict[str, str]] = []
    if not isinstance(qa, list):
        return {"version": 1, "items": []}

    seen_q: set[str] = set()
    idx = 0
    for item in qa:
        if not isinstance(item, dict):
            continue
        # 2=false(no rewrite), everything else true(need rewrite)
        if item.get("need_rewrite") != 2:
            continue
        q = item.get("question")
        a = item.get("answer")
        if not isinstance(q, str):
            continue
        q = q.strip()
        if not q:
            continue
        if q in seen_q:
            continue
        seen_q.add(q)
        if not isinstance(a, str):
            a = "" if a is None else str(a)
        idx += 1
        items.append({"id": f"q{idx}", "question": q, "answer": a})

    return {"version": 1, "items": items}


def _verify_answer_knowledge(value: Any) -> Tuple[bool, str]:
    if not isinstance(value, dict):
        return False, "answer_knowledge.json must be a JSON object"
    if value.get("knowledge_schema_version") != 2:
        return False, "answer_knowledge.json knowledge_schema_version mismatch"

    fact_catalog = value.get("fact_catalog")
    if not isinstance(fact_catalog, dict):
        return False, "answer_knowledge.json.fact_catalog must be an object"
    fact_text_ids: Dict[str, str] = {}
    text_references: Dict[str, str] = {}
    for fact_id, fact in fact_catalog.items():
        if not isinstance(fact_id, str) or not fact_id:
            return False, "answer_knowledge.json.fact_catalog has an invalid fact ID"
        if not isinstance(fact, dict):
            return False, f"answer_knowledge.json.fact_catalog[{fact_id}] must be an object"
        text = fact.get("text")
        text_ref = fact.get("text_ref")
        if isinstance(text, str) and text:
            normalized_text = "".join(text.split())
            duplicate_fact_id = fact_text_ids.get(normalized_text)
            if duplicate_fact_id:
                return False, (
                    "answer_knowledge.json.fact_catalog contains duplicate fact text "
                    f"(fact_ids={[duplicate_fact_id, fact_id]}, text={text})"
                )
            fact_text_ids[normalized_text] = fact_id
        elif isinstance(text_ref, str) and text_ref:
            text_references[fact_id] = text_ref
        else:
            return False, (
                f"answer_knowledge.json.fact_catalog[{fact_id}] must contain text or text_ref"
            )

    invalid_text_references = sorted(
        fact_id
        for fact_id, text_ref in text_references.items()
        if text_ref == fact_id
        or text_ref not in fact_catalog
        or not isinstance(fact_catalog.get(text_ref), dict)
        or not fact_catalog[text_ref].get("text")
    )
    if invalid_text_references:
        return False, (
            "answer_knowledge.json.fact_catalog has invalid text_ref entries: "
            f"{invalid_text_references}"
        )

    effective_fact_ids = value.get("effective_fact_ids")
    if not isinstance(effective_fact_ids, list):
        return False, "answer_knowledge.json.effective_fact_ids must be a list"
    if len(effective_fact_ids) != len(set(effective_fact_ids)):
        return False, "answer_knowledge.json.effective_fact_ids contains duplicates"
    runtime_projection_version = value.get("runtime_projection_version")
    if runtime_projection_version not in (None, 1):
        return False, "answer_knowledge.json runtime_projection_version mismatch"
    if runtime_projection_version == 1 and set(effective_fact_ids) != set(fact_catalog):
        return False, (
            "answer_knowledge.json runtime projection must contain only effective facts"
        )

    routes = value.get("routes")
    if not isinstance(routes, dict):
        return False, "answer_knowledge.json.routes must be an object"
    required_routes = {"opening", "closing", "base_dialogues", "round_groups", "locations"}
    missing_routes = sorted(required_routes - set(routes))
    if missing_routes:
        return False, f"answer_knowledge.json.routes missing keys: {missing_routes}"

    locations = routes.get("locations")
    if not isinstance(locations, list):
        return False, "answer_knowledge.json.routes.locations must be a list"

    def _binding_ids(binding: Any, label: str) -> Tuple[set[str], str]:
        if binding is None:
            return set(), ""
        if not isinstance(binding, list):
            return set(), f"{label} must be a list"
        result: set[str] = set()
        for index, item in enumerate(binding):
            if not isinstance(item, str) or not item.strip():
                return set(), f"{label}[{index}] must be a non-empty string"
            normalized = item.strip()
            if normalized in result:
                return set(), f"{label} contains duplicates"
            result.add(normalized)
        return result, ""

    def _goods_keys(goods: Any, label: str) -> Tuple[set[tuple[str, Any]], str]:
        if goods is None:
            return set(), ""
        if not isinstance(goods, list):
            return set(), f"{label} must be a list"
        result: set[tuple[str, Any]] = set()
        for index, item in enumerate(goods):
            if not isinstance(item, dict):
                return set(), f"{label}[{index}] must be an object"
            goods_id = item.get("goods_id")
            if not isinstance(goods_id, str) or not goods_id.strip():
                return set(), f"{label}[{index}].goods_id must be a non-empty string"
            item_number: Any = None
            if "item_number" in item:
                raw_item_number = item.get("item_number")
                if isinstance(raw_item_number, bool):
                    return set(), f"{label}[{index}].item_number must be a positive integer"
                if isinstance(raw_item_number, int):
                    item_number = raw_item_number
                elif isinstance(raw_item_number, str) and raw_item_number.strip().isdigit():
                    item_number = int(raw_item_number.strip())
                else:
                    return set(), f"{label}[{index}].item_number must be a positive integer"
                if item_number <= 0:
                    return set(), f"{label}[{index}].item_number must be a positive integer"
            key = (goods_id.strip(), item_number)
            if key in result:
                return set(), f"{label} contains duplicate goods bindings"
            result.add(key)
        return result, ""

    location_ids: set[str] = set()
    dialogue_ids: set[str] = set()
    for location_index, location in enumerate(locations):
        location_label = f"answer_knowledge.json.routes.locations[{location_index}]"
        if not isinstance(location, dict):
            return False, f"{location_label} must be an object"
        location_id = location.get("id")
        if not isinstance(location_id, str) or not location_id.strip():
            return False, f"{location_label}.id must be a non-empty string"
        if location_id in location_ids:
            return False, "answer_knowledge.json.routes.locations contains duplicate IDs"
        location_ids.add(location_id)

        dialogues = location.get("dialogues")
        if not isinstance(dialogues, list):
            return False, f"{location_label}.dialogues must be a list"
        dialogue_goods: set[tuple[str, Any]] = set()
        dialogue_series: set[str] = set()
        for dialogue_index, dialogue in enumerate(dialogues):
            dialogue_label = f"{location_label}.dialogues[{dialogue_index}]"
            if not isinstance(dialogue, dict):
                return False, f"{dialogue_label} must be an object"
            dialogue_id = dialogue.get("id")
            if not isinstance(dialogue_id, str) or not dialogue_id.strip():
                return False, f"{dialogue_label}.id must be a non-empty string"
            if dialogue_id in dialogue_ids:
                return False, "answer_knowledge.json.routes.locations has duplicate dialogue IDs"
            dialogue_ids.add(dialogue_id)
            goods_keys, goods_error = _goods_keys(dialogue.get("goods"), f"{dialogue_label}.goods")
            if goods_error:
                return False, goods_error
            dialogue_goods.update(goods_keys)
            series_ids, series_error = _binding_ids(
                dialogue.get("car_series_ids"),
                f"{dialogue_label}.car_series_ids",
            )
            if series_error:
                return False, series_error
            dialogue_series.update(series_ids)

        location_goods, goods_error = _goods_keys(location.get("goods"), f"{location_label}.goods")
        if goods_error:
            return False, goods_error
        if location_goods != dialogue_goods:
            return False, f"{location_label}.goods does not match dialogue goods aggregate"
        location_series, series_error = _binding_ids(
            location.get("car_series_ids"),
            f"{location_label}.car_series_ids",
        )
        if series_error:
            return False, series_error
        if location_series != dialogue_series:
            return False, f"{location_label}.car_series_ids does not match dialogue aggregate"

    referenced_ids: List[str] = list(effective_fact_ids)

    def _collect_fact_ids(route: Any, label: str) -> Optional[str]:
        if isinstance(route, dict):
            fact_ids = route.get("fact_ids")
            if fact_ids is not None:
                if not isinstance(fact_ids, list):
                    return f"{label}.fact_ids must be a list"
                if len(fact_ids) != len(set(fact_ids)):
                    return f"{label}.fact_ids contains duplicates"
                referenced_ids.extend(fact_ids)
            for key, child in route.items():
                if key != "fact_ids":
                    error = _collect_fact_ids(child, f"{label}.{key}")
                    if error:
                        return error
        elif isinstance(route, list):
            for index, child in enumerate(route):
                error = _collect_fact_ids(child, f"{label}[{index}]")
                if error:
                    return error
        return None

    route_error = _collect_fact_ids(routes, "answer_knowledge.json.routes")
    if route_error:
        return False, route_error
    invalid_references = sorted(
        {
            fact_id
            for fact_id in referenced_ids
            if not isinstance(fact_id, str) or fact_id not in fact_catalog
        },
        key=str,
    )
    if invalid_references:
        return False, f"answer_knowledge.json has dangling fact IDs: {invalid_references}"
    return True, ""


def verify_cache_integrity(
    cache_root: str | Path,
    scope_id: str,
    *,
    allow_empty_strict_qa: bool = False,
    require_answer_knowledge: bool = False,
) -> Tuple[bool, str]:
    """
    验证`.cache/{scope_id}`（或`{cache_root}/{scope_id}`）的完整性。

    检查：
    - raw.json存在且为有效的JSON对象
    - compressed.json存在且为有效的JSON对象，具有预期的顶级键
    - strict_qa.json存在且与从raw.json.qa构建的映射匹配（need_rewrite == 0）

    返回：
      (ok, details) 其中当ok==True时details为空；否则为可读的原因。
    """
    try:
        base_dir = Path(cache_root) / str(scope_id)
    except Exception as exc:
        return False, f"Invalid cache_root/scope_id: {exc}"

    raw_path = base_dir / "raw.json"
    compressed_path = base_dir / "compressed.json"
    strict_qa_path = base_dir / "strict_qa.json"
    answer_knowledge_path = base_dir / "answer_knowledge.json"

    if not base_dir.exists():
        return False, f"base_dir missing: {base_dir}"

    # ---- raw.json ----
    if not raw_path.exists():
        return False, f"raw.json missing: {raw_path}"
    try:
        raw = load_cache_json(raw_path)
    except Exception as exc:
        return False, f"raw.json invalid: {exc}"
    if not isinstance(raw, dict):
        return False, "raw.json must be a JSON object"

    ok_fb, fb_details = _verify_fallback_answers(raw.get("fallback_answers"), "raw.json")
    if not ok_fb:
        return False, fb_details

    # ---- compressed.json ----
    if not compressed_path.exists():
        return False, f"compressed.json missing: {compressed_path}"
    try:
        compressed = load_cache_json(compressed_path)
    except Exception as exc:
        return False, f"compressed.json invalid: {exc}"
    if not isinstance(compressed, dict):
        return False, "compressed.json must be a JSON object"

    # 最小schema健全性检查（镜像CompressionAgent.verify_input必需键）。
    required_keys = {
        "id",
        "live_subjects",
        "start_dialogue",
        "fallback_answers",
        "locations",
        "dialogues_flattened",
        "qa",
    }
    missing = sorted([k for k in required_keys if k not in compressed])
    if missing:
        return False, f"compressed.json missing keys: {missing}"

    ok_fb, fb_details = _verify_fallback_answers(
        compressed.get("fallback_answers"), "compressed.json"
    )
    if not ok_fb:
        return False, fb_details

    if require_answer_knowledge:
        if not answer_knowledge_path.exists():
            return False, f"answer_knowledge.json missing: {answer_knowledge_path}"
        try:
            answer_knowledge = load_cache_json(answer_knowledge_path)
        except Exception as exc:
            return False, f"answer_knowledge.json invalid: {exc}"
        ok_knowledge, knowledge_details = _verify_answer_knowledge(answer_knowledge)
        if not ok_knowledge:
            return False, knowledge_details
        duplicated_keys = sorted(
            key
            for key in (
                "knowledge_schema_version",
                "script_knowledge",
                "effective_answer_knowledge",
            )
            if key in compressed
        )
        if duplicated_keys:
            return False, f"compressed.json contains duplicated knowledge keys: {duplicated_keys}"

    # ---- strict_qa.json ----
    if not strict_qa_path.exists():
        return False, f"strict_qa.json missing: {strict_qa_path}"
    try:
        strict_qa = load_cache_json(strict_qa_path)
    except Exception as exc:
        return False, f"strict_qa.json invalid: {exc}"
    if not isinstance(strict_qa, dict):
        return False, "strict_qa.json must be a JSON object"
    if strict_qa.get("version") != 1:
        return False, "strict_qa.json version mismatch"
    items = strict_qa.get("items")
    if not isinstance(items, list):
        return False, "strict_qa.json.items must be a list"
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            return False, f"strict_qa.json.items[{idx}] must be an object"
        if not isinstance(item.get("id"), str) or not item.get("id"):
            return False, f"strict_qa.json.items[{idx}].id must be a non-empty string"
        if not isinstance(item.get("question"), str):
            return False, f"strict_qa.json.items[{idx}].question must be a string"
        if not isinstance(item.get("answer"), str):
            return False, f"strict_qa.json.items[{idx}].answer must be a string"

    if allow_empty_strict_qa:
        if strict_qa.get("items"):
            return False, "strict_qa.json must be empty when allow_empty_strict_qa is enabled"
    else:
        expected = _build_strict_qa_payload(raw)
        if strict_qa != expected:
            return (
                False,
                "strict_qa.json does not match payload derived from raw.json.qa (need_rewrite==2)",
            )

    return True, ""


__all__ = ["verify_cache_integrity"]
