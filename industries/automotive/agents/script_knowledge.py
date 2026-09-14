from __future__ import annotations

import asyncio
from copy import deepcopy
import hashlib
import json
import os
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

from common.llm_gateway.memory_manager import MemoryManager
from common.llm_gateway.unified_client import UnifiedClient
from common.utils.cache_utils import log_construct_cache_event
from industries.automotive.prompts.script_knowledge_extract import (
    automotive_script_knowledge_extract_prompt,
    automotive_script_knowledge_merge_prompt,
)


KNOWLEDGE_SCHEMA_VERSION = 2
RUNTIME_PROJECTION_VERSION = 1
SCRIPT_KNOWLEDGE_MODEL = "deepseek-v4-flash"
SCRIPT_KNOWLEDGE_RECOVERY_MODEL = "my-openai-model-gpt-5.5"
SCRIPT_KNOWLEDGE_PROMPT_VERSION = 5
SCRIPT_KNOWLEDGE_REQUEST_TIMEOUT_SECONDS = 55.0
SCRIPT_KNOWLEDGE_TOTAL_TIMEOUT_SECONDS = 60.0

_CHANGE_TYPES = {
    "style_only",
    "strategy_only",
    "fact_added",
    "fact_changed",
    "fact_removed",
    "mixed",
    "conflict",
}
_FACT_CATEGORIES = {
    "live_subject",
    "store",
    "activity",
    "benefit",
    "discount",
    "subsidy",
    "replacement",
    "finance",
    "warranty",
    "goods",
    "vehicle_spec",
    "service",
    "other",
}
_BASELINE_RELATIONS = {"new", "duplicate", "override", "conflict"}
_EVIDENCE_IGNORED_CHARS = set(" \t\r\n,，.。;；:：!！?？、\"“”'‘’()（）[]【】")
_STRATEGY_FACT_MARKERS = (
    "小房子",
    "小黄车",
    "商品链接",
    "点击链接",
    "拍下",
    "拍券",
    "先拍",
    "立即拍",
    "下单",
    "留电话",
    "留手机号",
    "留下电话",
    "留下手机号",
    "添加企微",
    "加企微",
    "私信",
    "顾问联系",
    "助理联系",
    "公屏扣",
    "评论区扣",
    "点赞关注",
)


def _text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _text_list(value: Any) -> List[str]:
    if not isinstance(value, list):
        return []
    result: List[str] = []
    for item in value:
        text = _text(item)
        if text and text not in result:
            result.append(text)
    return result


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    except (TypeError, ValueError):
        return str(value)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _short_digest(value: Any) -> str:
    return hashlib.sha1(_canonical_json(value).encode("utf-8")).hexdigest()[:20]


def _semantic_merge_enabled() -> bool:
    return str(os.getenv("SCRIPT_KNOWLEDGE_SEMANTIC_MERGE", "0")).strip().lower() in {
        "1",
        "true",
        "on",
        "yes",
    }


def _canonical_fact_text(value: Any) -> str:
    return "".join(
        char
        for char in _text(value).lower()
        if char not in _EVIDENCE_IGNORED_CHARS
    )


def _evidence_matches(evidence: str, source_text: str) -> bool:
    if evidence and evidence in source_text:
        return True
    normalized_evidence = "".join(
        char for char in evidence if char not in _EVIDENCE_IGNORED_CHARS
    )
    normalized_source = "".join(
        char for char in source_text if char not in _EVIDENCE_IGNORED_CHARS
    )
    return len(normalized_evidence) >= 4 and normalized_evidence in normalized_source


def _is_strategy_fact(raw_fact: Any) -> bool:
    if not isinstance(raw_fact, dict):
        return False
    text = " ".join(
        _text(raw_fact.get(field))
        for field in ("attribute", "value", "evidence_after")
    )
    return any(marker in text for marker in _STRATEGY_FACT_MARKERS)


def _unwrap_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    nested = payload.get("payload")
    return nested if isinstance(nested, dict) else payload


def _binding_from_dialogue(dialogue: Dict[str, Any]) -> Dict[str, Any]:
    binding: Dict[str, Any] = {}
    car_series_ids = _text_list(dialogue.get("car_series_ids"))
    if car_series_ids:
        binding["car_series_ids"] = car_series_ids

    goods: List[Dict[str, Any]] = []
    raw_goods = dialogue.get("goods")
    if isinstance(raw_goods, list):
        for item in raw_goods:
            if not isinstance(item, dict):
                continue
            goods_id = _text(item.get("goods_id") or item.get("product_id") or item.get("id"))
            if not goods_id:
                continue
            normalized: Dict[str, Any] = {"goods_id": goods_id}
            if item.get("item_number") is not None:
                normalized["item_number"] = item.get("item_number")
            goods.append(normalized)
    if goods:
        binding["goods"] = goods
    return binding


def _merge_binding(target: Dict[str, Any], source: Dict[str, Any]) -> None:
    target_series = target.setdefault("car_series_ids", [])
    for value in source.get("car_series_ids") or []:
        if value not in target_series:
            target_series.append(value)

    target_goods = target.setdefault("goods", [])
    seen_goods = {
        (_text(item.get("goods_id")), str(item.get("item_number", "")))
        for item in target_goods
        if isinstance(item, dict)
    }
    for item in source.get("goods") or []:
        if not isinstance(item, dict):
            continue
        key = (_text(item.get("goods_id")), str(item.get("item_number", "")))
        if key[0] and key not in seen_goods:
            target_goods.append(deepcopy(item))
            seen_goods.add(key)
    if not target.get("car_series_ids"):
        target.pop("car_series_ids", None)
    if not target.get("goods"):
        target.pop("goods", None)


def _stable_id(prefix: str, explicit_id: Any, fallback: str, seen: Dict[str, int]) -> str:
    explicit = _text(explicit_id)
    base = explicit or fallback
    candidate = f"{prefix}:{base}"
    count = seen.get(candidate, 0) + 1
    seen[candidate] = count
    return candidate if count == 1 else f"{candidate}:{count}"


def _base_bucket(dialogue_type: Any) -> str:
    if dialogue_type == 1:
        return "opening"
    if dialogue_type == 2:
        return "closing"
    return "base_dialogues"


def _grouped_dialogue_text(
    dialogues: List[Dict[str, Any]],
    *,
    core_name: str = "",
) -> str:
    sections: List[str] = []
    if core_name:
        sections.append(f"分组核心名称：{core_name}")
    for dialogue in dialogues:
        content = _text(dialogue.get("content"))
        if not content:
            continue
        dialogue_id = _text(dialogue.get("id"))
        header = f"话术ID：{dialogue_id}" if dialogue_id else "话术"
        sections.append(f"{header}\n{content}")
    return "\n\n".join(sections)


def build_script_sources(
    payload: Dict[str, Any],
    next_raw: Dict[str, Any],
    next_trace: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    source_payload = _unwrap_payload(payload)
    sources: List[Dict[str, Any]] = []
    topology: Dict[str, Any] = {
        "opening": {"dialogue_ids": [], "source_ids": [], "fact_ids": []},
        "closing": {"dialogue_ids": [], "source_ids": [], "fact_ids": []},
        "base_dialogues": [],
        "round_groups": [],
        "locations": [],
    }
    seen: Dict[str, int] = {}

    if any(key in source_payload for key in ("base_dialogue", "round_groups", "qa_groups")):
        base_groups: Dict[str, Dict[str, Any]] = {}
        base_dialogues = source_payload.get("base_dialogue")
        if isinstance(base_dialogues, list):
            for index, item in enumerate(base_dialogues):
                if not isinstance(item, dict):
                    continue
                content = _text(item.get("content"))
                if not content:
                    continue
                bucket = _base_bucket(item.get("type"))
                dialogue_id = _stable_id("base", item.get("id"), f"{bucket}:{index}", seen)
                group = base_groups.setdefault(
                    bucket,
                    {"dialogues": [], "binding": {}, "type": item.get("type")},
                )
                group["dialogues"].append({"id": dialogue_id, "content": content})
                _merge_binding(group["binding"], _binding_from_dialogue(item))

        for bucket in ("opening", "closing", "base_dialogues"):
            group = base_groups.get(bucket)
            if not isinstance(group, dict):
                continue
            grouped_dialogues = group.get("dialogues") or []
            source_id = f"base_group:{bucket}"
            member_ids = [item["id"] for item in grouped_dialogues]
            sources.append(
                {
                    "source_id": source_id,
                    "source_type": bucket,
                    "text": _grouped_dialogue_text(grouped_dialogues),
                    "binding": deepcopy(group.get("binding") or {}),
                    "member_ids": member_ids,
                    "extraction_group": "base_dialogue",
                    "order": len(sources),
                }
            )
            if bucket in ("opening", "closing"):
                topology[bucket]["source_ids"] = [source_id]
                topology[bucket]["dialogue_ids"].extend(member_ids)
            else:
                topology["base_dialogues"].append(
                    {
                        "id": source_id,
                        "type": group.get("type"),
                        "dialogue_ids": member_ids,
                        "fact_ids": [],
                    }
                )

        round_groups = source_payload.get("round_groups")
        if isinstance(round_groups, list):
            for group_index, group in enumerate(round_groups):
                if not isinstance(group, dict):
                    continue
                group_id = _stable_id("round_group", group.get("id"), str(group_index), seen)
                group_entry: Dict[str, Any] = {
                    "id": group_id,
                    "source_id": group_id,
                    "name": _text(group.get("name")),
                    "dialogues": [],
                }
                group_binding: Dict[str, Any] = {}
                grouped_dialogues: List[Dict[str, Any]] = []
                dialogues = group.get("dialogues")
                if isinstance(dialogues, list):
                    for dialogue_index, dialogue in enumerate(dialogues):
                        if not isinstance(dialogue, dict):
                            continue
                        content = _text(dialogue.get("content"))
                        if not content:
                            continue
                        dialogue_id = _stable_id(
                            "round_dialogue",
                            dialogue.get("id"),
                            f"{group_id}:{dialogue_index}",
                            seen,
                        )
                        binding = _binding_from_dialogue(dialogue)
                        _merge_binding(group_binding, binding)
                        grouped_dialogues.append({"id": dialogue_id, "content": content})
                        group_entry["dialogues"].append(
                            {"id": dialogue_id, **deepcopy(binding), "fact_ids": []}
                        )
                group_entry.update(group_binding)
                topology["round_groups"].append(group_entry)
                grouped_text = _grouped_dialogue_text(
                    grouped_dialogues,
                    core_name=group_entry["name"],
                )
                if grouped_text:
                    sources.append(
                        {
                            "source_id": group_id,
                            "source_type": "round_group",
                            "parent_id": group_id,
                            "group_name": group_entry["name"],
                            "text": grouped_text,
                            "binding": deepcopy(group_binding),
                            "member_ids": [item["id"] for item in grouped_dialogues],
                            "extraction_group": group_id,
                            "order": len(sources),
                        }
                    )

        locations = source_payload.get("locations")
        if isinstance(locations, list):
            for location_index, location in enumerate(locations):
                if not isinstance(location, dict):
                    continue
                location_id = _stable_id("location", location.get("id"), str(location_index), seen)
                location_entry: Dict[str, Any] = {
                    "id": location_id,
                    "source_id": location_id,
                    "name": _text(location.get("name")),
                    "trigger_words": location.get("trigger_words") or "",
                    "dialogues": [],
                }
                location_binding: Dict[str, Any] = {}
                grouped_dialogues: List[Dict[str, Any]] = []
                dialogues = location.get("dialogues")
                if isinstance(dialogues, list):
                    for dialogue_index, dialogue in enumerate(dialogues):
                        if not isinstance(dialogue, dict):
                            continue
                        content = _text(dialogue.get("content"))
                        if not content:
                            continue
                        dialogue_id = _stable_id(
                            "location_dialogue",
                            dialogue.get("id"),
                            f"{location_id}:{dialogue_index}",
                            seen,
                        )
                        binding = _binding_from_dialogue(dialogue)
                        _merge_binding(location_binding, binding)
                        grouped_dialogues.append({"id": dialogue_id, "content": content})
                        location_entry["dialogues"].append(
                            {"id": dialogue_id, **deepcopy(binding), "fact_ids": []}
                        )
                location_entry.update(location_binding)
                topology["locations"].append(location_entry)
                grouped_text = _grouped_dialogue_text(grouped_dialogues)
                if grouped_text:
                    sources.append(
                        {
                            "source_id": location_id,
                            "source_type": "location",
                            "parent_id": location_id,
                            "group_name": location_entry["name"],
                            "trigger_words": location_entry["trigger_words"],
                            "text": grouped_text,
                            "binding": deepcopy(location_binding),
                            "member_ids": [item["id"] for item in grouped_dialogues],
                            "extraction_group": location_id,
                            "order": len(sources),
                        }
                    )
        return sources, topology

    start_trace = next_trace.get("start_dialogue")
    if isinstance(start_trace, dict) and _text(start_trace.get("content")):
        dialogue_id = _text(start_trace.get("key")) or "opening:0"
        source_id = "base_group:opening"
        sources.append(
            {
                "source_id": source_id,
                "source_type": "opening",
                "text": _grouped_dialogue_text(
                    [{"id": dialogue_id, "content": _text(start_trace.get("content"))}]
                ),
                "binding": {},
                "member_ids": [dialogue_id],
                "extraction_group": "base_dialogue",
                "order": len(sources),
            }
        )
        topology["opening"]["source_ids"] = [source_id]
        topology["opening"]["dialogue_ids"].append(dialogue_id)

    for index, group in enumerate(next_trace.get("dialogues_flattened") or []):
        if not isinstance(group, dict) or not _text(group.get("content")):
            continue
        source_id = _text(group.get("key")) or f"round_group:{index}"
        group_name = _text(group.get("name"))
        sources.append(
            {
                "source_id": source_id,
                "source_type": "round_group",
                "parent_id": source_id,
                "group_name": group_name,
                "text": _grouped_dialogue_text(
                    [{"id": source_id, "content": _text(group.get("content"))}],
                    core_name=group_name,
                ),
                "binding": {},
                "member_ids": [source_id],
                "extraction_group": source_id,
                "order": len(sources),
            }
        )
        topology["round_groups"].append(
            {
                "id": source_id,
                "source_id": source_id,
                "name": group_name,
                "dialogues": [{"id": source_id, "fact_ids": []}],
            }
        )

    raw_locations = next_raw.get("locations") or []
    for location_index, location in enumerate(next_trace.get("locations") or []):
        if not isinstance(location, dict):
            continue
        location_id = _text(location.get("key")) or f"location:{location_index}"
        raw_location = raw_locations[location_index] if location_index < len(raw_locations) else {}
        dialogue_meta = raw_location.get("dialogue_meta") if isinstance(raw_location, dict) else []
        location_entry = {
            "id": location_id,
            "source_id": location_id,
            "name": _text(location.get("name")),
            "trigger_words": location.get("trigger_words") or "",
            "dialogues": [],
        }
        location_binding: Dict[str, Any] = {}
        grouped_dialogues: List[Dict[str, Any]] = []
        for dialogue_index, dialogue in enumerate(location.get("dialogues") or []):
            if not isinstance(dialogue, dict) or not _text(dialogue.get("content")):
                continue
            dialogue_id = _text(dialogue.get("key")) or f"location_dialogue:{location_id}:{dialogue_index}"
            binding: Dict[str, Any] = {}
            if isinstance(dialogue_meta, list) and dialogue_index < len(dialogue_meta):
                meta = dialogue_meta[dialogue_index]
                if isinstance(meta, dict):
                    binding = deepcopy(meta)
            _merge_binding(location_binding, binding)
            grouped_dialogues.append(
                {"id": dialogue_id, "content": _text(dialogue.get("content"))}
            )
            location_entry["dialogues"].append(
                {"id": dialogue_id, **deepcopy(binding), "fact_ids": []}
            )
        location_entry.update(location_binding)
        topology["locations"].append(location_entry)
        grouped_text = _grouped_dialogue_text(grouped_dialogues)
        if grouped_text:
            sources.append(
                {
                    "source_id": location_id,
                    "source_type": "location",
                    "parent_id": location_id,
                    "group_name": location_entry["name"],
                    "trigger_words": location_entry["trigger_words"],
                    "text": grouped_text,
                    "binding": deepcopy(location_binding),
                    "member_ids": [item["id"] for item in grouped_dialogues],
                    "extraction_group": location_id,
                    "order": len(sources),
                }
            )
    return sources, topology


def _collect_sell_point_texts(value: Any, target: List[str]) -> None:
    if len(target) >= 80:
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"point", "selling_point"}:
                text = _text(item)
                if text and text not in target:
                    target.append(text)
            else:
                _collect_sell_point_texts(item, target)
    elif isinstance(value, list):
        for item in value:
            _collect_sell_point_texts(item, target)


def build_baseline_context(
    compressed: Dict[str, Any],
    sell_point_data: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    sell_points: List[str] = []
    if isinstance(sell_point_data, dict):
        _collect_sell_point_texts(sell_point_data, sell_points)
    return {
        "live_subjects": compressed.get("live_subjects") or "",
        "car_specs_description": compressed.get("car_specs_description") or "",
        "goods_info": deepcopy(compressed.get("goods_info") or []),
        "qa": deepcopy(compressed.get("qa") or []),
        "sell_point_coverage_candidates": sell_points,
    }


def build_baseline_state(
    baseline_context: Dict[str, Any],
    existing_trace: Optional[Dict[str, Any]],
    revision: int,
) -> Tuple[Dict[str, Any], bool]:
    previous_state = {}
    if isinstance(existing_trace, dict):
        trace_knowledge = existing_trace.get("script_knowledge")
        if isinstance(trace_knowledge, dict) and isinstance(trace_knowledge.get("baseline_state"), dict):
            previous_state = trace_knowledge.get("baseline_state") or {}
    previous_fields = previous_state.get("fields") if isinstance(previous_state, dict) else {}
    if not isinstance(previous_fields, dict):
        previous_fields = {}

    fields: Dict[str, Any] = {}
    changed = False
    for field in ("live_subjects", "car_specs_description", "goods_info", "qa"):
        field_hash = _digest(baseline_context.get(field))
        previous = previous_fields.get(field)
        previous_hash = previous.get("hash") if isinstance(previous, dict) else ""
        if previous_hash == field_hash:
            field_revision = int(previous.get("revision") or 0)
        else:
            field_revision = revision
            changed = True
        fields[field] = {"hash": field_hash, "revision": field_revision}
    return {"fields": fields, "latest_revision": max((x["revision"] for x in fields.values()), default=0)}, changed


def render_fact(fact: Dict[str, Any]) -> str:
    subject = _text(fact.get("subject"))
    attribute = _text(fact.get("attribute"))
    value = _text(fact.get("value"))
    core = "".join(part for part in (subject, attribute) if part)
    if core and value:
        rendered = f"{core}：{value}"
    else:
        rendered = value or core
    conditions = _text_list(fact.get("conditions"))
    applicability = _text_list(fact.get("applicability"))
    suffix: List[str] = []
    if conditions:
        suffix.append(f"条件：{'、'.join(conditions)}")
    if applicability:
        suffix.append(f"适用：{'、'.join(applicability)}")
    return f"{rendered}（{'；'.join(suffix)}）" if rendered and suffix else rendered


class AutomotiveScriptKnowledgeExtractor:
    def __init__(
        self,
        client: UnifiedClient,
        *,
        model: str = SCRIPT_KNOWLEDGE_MODEL,
        parallel_limit: int = 12,
        request_timeout_seconds: float = SCRIPT_KNOWLEDGE_REQUEST_TIMEOUT_SECONDS,
        total_timeout_seconds: float = SCRIPT_KNOWLEDGE_TOTAL_TIMEOUT_SECONDS,
        semantic_merge_enabled: Optional[bool] = None,
        recovery_model: str = SCRIPT_KNOWLEDGE_RECOVERY_MODEL,
    ) -> None:
        self._client = client
        self.model = model
        self.parallel_limit = max(int(parallel_limit), 1)
        self.request_timeout_seconds = max(float(request_timeout_seconds), 0.01)
        self.total_timeout_seconds = max(float(total_timeout_seconds), 0.01)
        self.recovery_model = _text(recovery_model) or SCRIPT_KNOWLEDGE_RECOVERY_MODEL
        self.semantic_merge_enabled = (
            _semantic_merge_enabled()
            if semantic_merge_enabled is None
            else bool(semantic_merge_enabled)
        )

    @staticmethod
    def _parse_json(text: str) -> Dict[str, Any]:
        content = _text(text)
        if content.startswith("```"):
            lines = content.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            content = "\n".join(lines).strip()
        try:
            parsed = json.loads(content)
        except (json.JSONDecodeError, TypeError, ValueError):
            start = content.find("{")
            end = content.rfind("}")
            if start < 0 or end <= start:
                return {}
            try:
                parsed = json.loads(content[start:end + 1])
            except (json.JSONDecodeError, TypeError, ValueError):
                return {}
        return parsed if isinstance(parsed, dict) else {}

    async def _request_batch(
        self,
        request_doc: Dict[str, Any],
        *,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        selected_model = _text(model) or self.model
        memory = MemoryManager(
            system_prompt=automotive_script_knowledge_extract_prompt,
            stateful=False,
        )
        response = await self._client.send_prompt(
            memory_manager=memory,
            user_prompt=json.dumps(request_doc, ensure_ascii=False, separators=(",", ":")),
            model=selected_model,
            temperature=0.0,
            max_tokens=8192,
            response_format={"type": "json_object"},
            request_timeout_seconds=min(
                self.request_timeout_seconds,
                self.total_timeout_seconds,
            ),
        )
        try:
            choice = (response.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            content = _text(message.get("content"))
            finish_reason = _text(choice.get("finish_reason"))
        except (AttributeError, IndexError, KeyError, TypeError):
            content = ""
            finish_reason = ""
        parsed = self._parse_json(content)
        if not parsed:
            raise ValueError(
                f"{selected_model} returned invalid JSON "
                f"(finish_reason={finish_reason or 'unknown'}, chars={len(content)})"
            )
        return parsed

    async def _request_semantic_merge(
        self,
        facts: Dict[str, Dict[str, Any]],
        *,
        timeout_seconds: float,
    ) -> List[List[str]]:
        memory = MemoryManager(
            system_prompt=automotive_script_knowledge_merge_prompt,
            stateful=False,
        )
        request_facts = []
        for fact_id, fact in facts.items():
            request_facts.append(
                {
                    "fact_id": fact_id,
                    "fact_key": fact.get("fact_key"),
                    "category": fact.get("category"),
                    "subject": fact.get("subject"),
                    "attribute": fact.get("attribute"),
                    "value": fact.get("value"),
                    "conditions": fact.get("conditions") or [],
                    "applicability": fact.get("applicability") or [],
                    "polarity": fact.get("polarity"),
                    "precision": fact.get("precision"),
                    "text": fact.get("text"),
                }
            )
        response = await self._client.send_prompt(
            memory_manager=memory,
            user_prompt=json.dumps(
                {"facts": request_facts},
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            model=self.model,
            temperature=0.0,
            max_tokens=4096,
            response_format={"type": "json_object"},
            request_timeout_seconds=min(self.request_timeout_seconds, timeout_seconds),
        )
        try:
            choice = (response.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            content = _text(message.get("content"))
        except (AttributeError, IndexError, KeyError, TypeError):
            content = ""
        parsed = self._parse_json(content)
        groups = parsed.get("merge_groups") if isinstance(parsed, dict) else None
        if not isinstance(groups, list):
            raise ValueError("semantic merge response.merge_groups must be a list")
        normalized: List[List[str]] = []
        seen: set[str] = set()
        for raw_group in groups:
            raw_ids = raw_group.get("fact_ids") if isinstance(raw_group, dict) else None
            if not isinstance(raw_ids, list):
                raise ValueError("semantic merge fact_ids must be a list")
            fact_ids = []
            for raw_fact_id in raw_ids:
                fact_id = _text(raw_fact_id)
                if fact_id not in facts:
                    raise ValueError(f"semantic merge returned unknown fact_id: {fact_id}")
                if fact_id in seen:
                    raise ValueError(f"semantic merge repeated fact_id: {fact_id}")
                if fact_id not in fact_ids:
                    fact_ids.append(fact_id)
            if len(fact_ids) < 2:
                continue
            seen.update(fact_ids)
            normalized.append(fact_ids)
        return normalized

    @staticmethod
    def _extraction_jobs(
        sources: List[Dict[str, Any]],
    ) -> List[List[Dict[str, Any]]]:
        base_sources: List[Dict[str, Any]] = []
        location_jobs: List[List[Dict[str, Any]]] = []
        round_jobs: List[List[Dict[str, Any]]] = []
        other_jobs: List[List[Dict[str, Any]]] = []
        for source in sources:
            source_type = _text(source.get("source_type"))
            if source_type in {"opening", "closing", "base_dialogues"}:
                base_sources.append(source)
            elif source_type == "location":
                location_jobs.append([source])
            elif source_type == "round_group":
                round_jobs.append([source])
            else:
                other_jobs.append([source])
        base_jobs = [base_sources] if base_sources else []
        return location_jobs + base_jobs + round_jobs + other_jobs

    @staticmethod
    def _validate_extracted_source(
        result: Dict[str, Any],
        request_source: Dict[str, Any],
    ) -> None:
        source_id = _text(request_source.get("source_id"))
        change_type = _text(result.get("change_type"))
        if change_type not in _CHANGE_TYPES:
            raise ValueError(f"invalid change_type for {source_id}: {change_type}")
        if change_type == "style_only" and not _text(request_source.get("previous_text")):
            raise ValueError(f"first extraction cannot be style_only for {source_id}")

        raw_facts = result.get("facts")
        if not isinstance(raw_facts, list):
            raise ValueError(f"knowledge facts must be a list for {source_id}")
        if change_type in {"fact_added", "fact_changed", "mixed", "conflict"} and not raw_facts:
            raise ValueError(f"knowledge facts must not be empty for {source_id}")

        current_text = _text(request_source.get("current_text"))
        for fact_index, fact in enumerate(raw_facts):
            if not isinstance(fact, dict):
                raise ValueError(f"knowledge fact must be an object for {source_id}")
            evidence = _text(fact.get("evidence_after"))
            if not evidence or not _evidence_matches(evidence, current_text):
                evidence_preview = evidence[:500]
                raise ValueError(
                    "knowledge fact evidence is not in current text "
                    f"for {source_id} (fact_index={fact_index}, "
                    f"fact_key={_text(fact.get('fact_key'))!r}, "
                    f"evidence_after={evidence_preview!r})"
                )
            if not _text(fact.get("fact_key")) or not _text(fact.get("value")):
                raise ValueError(f"knowledge fact key/value is empty for {source_id}")
            if _text(fact.get("category")) not in _FACT_CATEGORIES:
                raise ValueError(f"invalid knowledge category for {source_id}")
            if _text(fact.get("baseline_relation")) not in _BASELINE_RELATIONS:
                raise ValueError(f"invalid baseline relation for {source_id}")
            if not isinstance(fact.get("conditions"), list) or not isinstance(
                fact.get("applicability"), list
            ):
                raise ValueError(f"knowledge fact conditions/applicability must be lists for {source_id}")

        discarded_content = result.get("discarded_content")
        if not isinstance(discarded_content, list):
            raise ValueError(f"discarded_content must be a list for {source_id}")
        for discarded in discarded_content:
            if not isinstance(discarded, dict):
                raise ValueError(f"discarded content must be an object for {source_id}")

    @classmethod
    def _normalize_batch_response(
        cls,
        parsed: Dict[str, Any],
        batch: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        raw_sources = parsed.get("sources")
        if not isinstance(raw_sources, list):
            raise ValueError("knowledge response.sources must be a list")
        expected_ids = {_text(item.get("source_id")) for item in batch}
        normalized = {
            _text(item.get("source_id")): item
            for item in raw_sources
            if isinstance(item, dict) and _text(item.get("source_id"))
        }
        if set(normalized) != expected_ids:
            missing_ids = sorted(expected_ids - set(normalized))
            extra_ids = sorted(set(normalized) - expected_ids)
            raise ValueError(
                "knowledge response source IDs do not match request "
                f"(missing={missing_ids}, extra={extra_ids})"
            )
        request_by_id = {
            _text(item.get("source_id")): item
            for item in batch
        }
        for source_id, result in normalized.items():
            cls._validate_extracted_source(result, request_by_id[source_id])
        return normalized

    async def _extract_changed_sources(
        self,
        changed_sources: List[Dict[str, Any]],
        baseline_context: Dict[str, Any],
        *,
        timeout_seconds: Optional[float] = None,
    ) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
        if not changed_sources:
            return {}, []
        batches = self._extraction_jobs(changed_sources)
        semaphore = asyncio.Semaphore(self.parallel_limit)

        async def _run_batch(
            batch: List[Dict[str, Any]],
            *,
            allow_single_source_fallback: bool = True,
        ) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
            request_doc = {
                "schema_version": KNOWLEDGE_SCHEMA_VERSION,
                "prompt_version": SCRIPT_KNOWLEDGE_PROMPT_VERSION,
                "baseline_context": baseline_context,
                "sources": batch,
            }
            attempt_errors: List[Dict[str, Any]] = []
            for attempt in range(1, 3):
                try:
                    async with semaphore:
                        parsed = await self._request_batch(request_doc)
                    normalized = self._normalize_batch_response(parsed, batch)
                    return normalized, []
                except Exception as exc:
                    attempt_errors.append(
                        {
                            "attempt": attempt,
                            "model": self.model,
                            "error_type": type(exc).__name__,
                            "error": str(exc)[:4000],
                        }
                    )
            if allow_single_source_fallback and len(batch) > 1:
                single_results = await asyncio.gather(
                    *(
                        _run_batch(
                            [source],
                            allow_single_source_fallback=False,
                        )
                        for source in batch
                    )
                )
                merged_single_results: Dict[str, Dict[str, Any]] = {}
                merged_failures: List[Dict[str, Any]] = []
                for single_result, single_failures in single_results:
                    merged_single_results.update(single_result)
                    merged_failures.extend(single_failures)
                return merged_single_results, merged_failures
            try:
                async with semaphore:
                    parsed = await self._request_batch(
                        request_doc,
                        model=self.recovery_model,
                    )
                normalized = self._normalize_batch_response(parsed, batch)
                return normalized, []
            except Exception as exc:
                attempt_errors.append(
                    {
                        "attempt": 3,
                        "model": self.recovery_model,
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:4000],
                    }
                )
            failures = [
                {
                    "source_id": _text(source.get("source_id")),
                    "source_type": _text(source.get("source_type")),
                    "group_name": _text(source.get("group_name")),
                    "attempts": deepcopy(attempt_errors),
                    "error": attempt_errors[-1]["error"] if attempt_errors else "unknown extraction error",
                }
                for source in batch
            ]
            return {}, failures

        tasks = {
            asyncio.create_task(_run_batch(batch)): batch
            for batch in batches
        }
        wait_timeout = self.total_timeout_seconds if timeout_seconds is None else max(timeout_seconds, 0.01)
        done, pending = await asyncio.wait(tasks, timeout=wait_timeout)
        merged: Dict[str, Dict[str, Any]] = {}
        failures: List[Dict[str, Any]] = []
        for task in done:
            batch = tasks[task]
            try:
                result, task_failures = task.result()
            except Exception as exc:
                task_failures = [
                    {
                        "source_id": _text(source.get("source_id")),
                        "source_type": _text(source.get("source_type")),
                        "group_name": _text(source.get("group_name")),
                        "attempts": [],
                        "error": f"{type(exc).__name__}: {str(exc)[:4000]}",
                    }
                    for source in batch
                ]
                result = {}
            merged.update(result)
            failures.extend(task_failures)
        if pending:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for task in pending:
                for source in tasks[task]:
                    failures.append(
                        {
                            "source_id": _text(source.get("source_id")),
                            "source_type": _text(source.get("source_type")),
                            "group_name": _text(source.get("group_name")),
                            "attempts": [],
                            "error": (
                                "script knowledge extraction source timed out after "
                                f"{wait_timeout:g} seconds"
                            ),
                        }
                    )
        return merged, failures

    @staticmethod
    def _normalize_fact(raw_fact: Any, source: Dict[str, Any], revision: int) -> Optional[Dict[str, Any]]:
        if not isinstance(raw_fact, dict) or _is_strategy_fact(raw_fact):
            return None
        current_text = _text(source.get("text"))
        evidence = _text(raw_fact.get("evidence_after"))
        fact_key = _text(raw_fact.get("fact_key"))
        value = _text(raw_fact.get("value"))
        if not evidence or not _evidence_matches(evidence, current_text) or not fact_key or not value:
            return None
        category = _text(raw_fact.get("category"))
        if category not in _FACT_CATEGORIES:
            category = "other"
        relation = _text(raw_fact.get("baseline_relation"))
        if relation not in _BASELINE_RELATIONS:
            relation = "new"
        polarity = _text(raw_fact.get("polarity"))
        precision = _text(raw_fact.get("precision"))
        fact = {
            "fact_key": fact_key,
            "category": category,
            "subject": _text(raw_fact.get("subject")),
            "attribute": _text(raw_fact.get("attribute")),
            "value": value,
            "conditions": _text_list(raw_fact.get("conditions")),
            "applicability": _text_list(raw_fact.get("applicability")),
            "polarity": polarity if polarity in {"positive", "negative"} else "positive",
            "precision": precision if precision in {"exact", "qualitative"} else "qualitative",
            "evidence": evidence,
            "baseline_relation": relation,
            "baseline_fact_key": _text(raw_fact.get("baseline_fact_key")),
            "source_revision": revision,
            "source_ids": [_text(source.get("source_id"))],
        }
        fact["text"] = render_fact(fact)
        return fact if fact["text"] else None

    @staticmethod
    def _fact_id(fact: Dict[str, Any]) -> str:
        identity = {
            "fact_key": fact.get("fact_key"),
            "value": fact.get("value"),
            "conditions": fact.get("conditions"),
            "applicability": fact.get("applicability"),
            "polarity": fact.get("polarity"),
        }
        return f"fact:{_short_digest(identity)}"

    @staticmethod
    def _old_fact_map(
        existing_trace: Optional[Dict[str, Any]],
        existing_answer_knowledge: Optional[Dict[str, Any]],
        existing_compressed: Optional[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        facts: Any = None
        if isinstance(existing_trace, dict):
            trace_knowledge = existing_trace.get("script_knowledge")
            if isinstance(trace_knowledge, dict):
                facts = trace_knowledge.get("fact_records")
        if isinstance(existing_answer_knowledge, dict):
            if not isinstance(facts, dict):
                facts = existing_answer_knowledge.get("fact_catalog")
        if not isinstance(facts, dict) and isinstance(existing_compressed, dict):
            knowledge = existing_compressed.get("script_knowledge")
            facts = knowledge.get("facts") if isinstance(knowledge, dict) else {}
        if not isinstance(facts, dict):
            return {}
        return {key: deepcopy(value) for key, value in facts.items() if isinstance(value, dict)}

    @staticmethod
    def _old_source_map(
        existing_trace: Optional[Dict[str, Any]],
        existing_compressed: Optional[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        sources: Any = None
        if isinstance(existing_trace, dict):
            trace_knowledge = existing_trace.get("script_knowledge")
            if isinstance(trace_knowledge, dict):
                sources = trace_knowledge.get("source_records")
        if not isinstance(sources, dict) and isinstance(existing_compressed, dict):
            knowledge = existing_compressed.get("script_knowledge")
            sources = knowledge.get("sources") if isinstance(knowledge, dict) else {}
        if not isinstance(sources, dict):
            return {}
        return {key: deepcopy(value) for key, value in sources.items() if isinstance(value, dict)}

    @staticmethod
    def _old_snapshots(existing_trace: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        if not isinstance(existing_trace, dict):
            return {}
        knowledge = existing_trace.get("script_knowledge")
        snapshots = knowledge.get("source_snapshots") if isinstance(knowledge, dict) else {}
        if not isinstance(snapshots, dict):
            return {}
        return {key: deepcopy(value) for key, value in snapshots.items() if isinstance(value, dict)}

    @staticmethod
    def _attach_fact_ids(topology: Dict[str, Any], source_map: Dict[str, Dict[str, Any]]) -> None:
        for bucket in ("opening", "closing"):
            source_ids = topology[bucket].get("source_ids") or []
            topology[bucket]["fact_ids"] = list(
                dict.fromkeys(
                    fact_id
                    for source_id in source_ids
                    for fact_id in (source_map.get(source_id, {}).get("fact_ids") or [])
                )
            )
        for item in topology.get("base_dialogues") or []:
            item["fact_ids"] = deepcopy(source_map.get(item.get("id"), {}).get("fact_ids") or [])
        for collection in ("round_groups", "locations"):
            for parent in topology.get(collection) or []:
                parent["fact_ids"] = deepcopy(
                    source_map.get(parent.get("source_id") or parent.get("id"), {}).get("fact_ids") or []
                )
                for dialogue in parent.get("dialogues") or []:
                    dialogue["fact_ids"] = []

    @staticmethod
    def _merge_fact(store: Dict[str, Dict[str, Any]], fact_id: str, fact: Dict[str, Any]) -> None:
        existing = store.get(fact_id)
        if not isinstance(existing, dict):
            store[fact_id] = deepcopy(fact)
            return
        for source_id in fact.get("source_ids") or []:
            if source_id not in existing.setdefault("source_ids", []):
                existing["source_ids"].append(source_id)
        existing["source_revision"] = max(
            int(existing.get("source_revision") or 0),
            int(fact.get("source_revision") or 0),
        )

    @staticmethod
    def _fact_value_guard(fact: Dict[str, Any]) -> tuple:
        return (
            _canonical_fact_text(fact.get("value")),
            tuple(_canonical_fact_text(item) for item in fact.get("conditions") or []),
            tuple(_canonical_fact_text(item) for item in fact.get("applicability") or []),
            _text(fact.get("polarity")),
            _text(fact.get("precision")),
        )

    @classmethod
    def _fact_merge_guard(cls, fact: Dict[str, Any]) -> tuple:
        return (
            _text(fact.get("category")),
            _canonical_fact_text(fact.get("subject")),
            _canonical_fact_text(fact.get("attribute")),
            cls._fact_value_guard(fact),
        )

    @classmethod
    def _exact_fact_merge_key(cls, fact: Dict[str, Any]) -> tuple:
        return (
            cls._fact_merge_guard(fact),
            _canonical_fact_text(fact.get("text")),
        )

    @classmethod
    def _consolidate_exact_facts(
        cls,
        facts: Dict[str, Dict[str, Any]],
    ) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str], List[List[str]]]:
        merged: Dict[str, Dict[str, Any]] = {}
        representative_by_key: Dict[tuple, str] = {}
        remap: Dict[str, str] = {}
        groups_by_representative: Dict[str, List[str]] = {}
        for fact_id, fact in facts.items():
            merge_key = cls._exact_fact_merge_key(fact)
            representative_id = representative_by_key.get(merge_key)
            if representative_id is None:
                representative_by_key[merge_key] = fact_id
                representative_id = fact_id
                merged[fact_id] = deepcopy(fact)
            else:
                cls._merge_fact(merged, representative_id, fact)
                groups_by_representative.setdefault(representative_id, [representative_id]).append(
                    fact_id
                )
            remap[fact_id] = representative_id
        return merged, remap, list(groups_by_representative.values())

    @classmethod
    def _semantic_group_is_safe(
        cls,
        facts: Dict[str, Dict[str, Any]],
        fact_ids: List[str],
    ) -> bool:
        if len(fact_ids) < 2 or any(fact_id not in facts for fact_id in fact_ids):
            return False
        value_guards = {
            (
                _text(facts[fact_id].get("category")),
                cls._fact_value_guard(facts[fact_id]),
            )
            for fact_id in fact_ids
        }
        if len(value_guards) != 1:
            return False
        subjects = {
            _canonical_fact_text(facts[fact_id].get("subject"))
            for fact_id in fact_ids
        }
        if len(subjects) == 1:
            return True
        categories = {
            _text(facts[fact_id].get("category"))
            for fact_id in fact_ids
        }
        attributes = {
            _canonical_fact_text(facts[fact_id].get("attribute"))
            for fact_id in fact_ids
        }
        return categories == {"live_subject"} and len(attributes) == 1

    @classmethod
    def _apply_fact_id_remap(
        cls,
        facts: Dict[str, Dict[str, Any]],
        source_map: Dict[str, Dict[str, Any]],
        remap: Dict[str, str],
    ) -> Dict[str, Dict[str, Any]]:
        if not remap:
            return facts
        next_facts: Dict[str, Dict[str, Any]] = {}
        for fact_id, fact in facts.items():
            representative_id = remap.get(fact_id, fact_id)
            cls._merge_fact(next_facts, representative_id, fact)
        for source in source_map.values():
            source["fact_ids"] = list(
                dict.fromkeys(
                    remap.get(fact_id, fact_id)
                    for fact_id in source.get("fact_ids") or []
                    if remap.get(fact_id, fact_id) in next_facts
                )
            )
        return next_facts

    @staticmethod
    def _runtime_fact_catalog(facts: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        runtime_fields = (
            "category",
            "precision",
            "text",
        )
        catalog: Dict[str, Dict[str, Any]] = {}
        text_owner: Dict[str, str] = {}
        for fact_id, fact in facts.items():
            entry = {
                field: deepcopy(fact.get(field))
                for field in runtime_fields
                if field != "text" and fact.get(field) not in (None, "", [])
            }
            text = _text(fact.get("text"))
            normalized_text = _canonical_fact_text(text)
            owner_fact_id = text_owner.get(normalized_text)
            if text and owner_fact_id:
                entry["text_ref"] = owner_fact_id
            elif text:
                entry["text"] = text
                text_owner[normalized_text] = fact_id
            catalog[fact_id] = entry
        return catalog

    @staticmethod
    def _project_runtime_routes(
        routes: Dict[str, Any],
        effective_fact_ids: Iterable[str],
        fact_id_remap: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        valid_fact_ids = set(effective_fact_ids)
        remap = fact_id_remap or {}

        def _project(value: Any) -> Any:
            if isinstance(value, dict):
                projected: Dict[str, Any] = {}
                for key, child in value.items():
                    if key == "fact_ids":
                        fact_ids = child if isinstance(child, list) else []
                        projected[key] = list(
                            dict.fromkeys(
                                remap.get(fact_id, fact_id)
                                for fact_id in fact_ids
                                if isinstance(fact_id, str)
                                and remap.get(fact_id, fact_id) in valid_fact_ids
                            )
                        )
                    else:
                        projected[key] = _project(child)
                return projected
            if isinstance(value, list):
                return [_project(item) for item in value]
            return deepcopy(value)

        projected = _project(routes)
        return projected if isinstance(projected, dict) else {}

    @staticmethod
    def _build_effective_knowledge(
        facts: Dict[str, Dict[str, Any]],
        baseline_state: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        baseline_revision = int(baseline_state.get("latest_revision") or 0)
        by_key: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
        for fact_id, fact in facts.items():
            by_key.setdefault(_text(fact.get("fact_key")), []).append((fact_id, fact))

        selected: List[Tuple[str, Dict[str, Any]]] = []
        decisions: List[Dict[str, Any]] = []
        for fact_key, candidates in by_key.items():
            candidates.sort(
                key=lambda item: (
                    int(item[1].get("source_revision") or 0),
                    max((str(source_id) for source_id in item[1].get("source_ids") or [""]), default=""),
                )
            )
            latest_revision = max(
                int(fact.get("source_revision") or 0)
                for _, fact in candidates
            )
            latest_candidates = [
                (fact_id, fact)
                for fact_id, fact in candidates
                if int(fact.get("source_revision") or 0) == latest_revision
            ]
            included_candidates: List[Tuple[str, Dict[str, Any]]] = []
            for fact_id, fact in latest_candidates:
                relation = _text(fact.get("baseline_relation"))
                include = relation == "new" or (
                    relation in {"override", "conflict"}
                    and latest_revision >= baseline_revision
                )
                if include:
                    included_candidates.append((fact_id, fact))
            selected.extend(included_candidates)
            decision_fact_id, decision_fact = (
                included_candidates[-1]
                if included_candidates
                else latest_candidates[-1]
            )
            decisions.append(
                {
                    "fact_key": fact_key,
                    "script_fact_id": decision_fact_id,
                    "script_fact_ids": [
                        fact_id for fact_id, _ in latest_candidates
                    ],
                    "effective_script_fact_ids": [
                        fact_id for fact_id, _ in included_candidates
                    ],
                    "script_revision": latest_revision,
                    "baseline_revision": baseline_revision,
                    "baseline_relation": _text(
                        decision_fact.get("baseline_relation")
                    ),
                    "effective_source": (
                        "script" if included_candidates else "baseline"
                    ),
                    "candidate_count": len(candidates),
                }
            )

        rendered_lines: List[str] = []
        effective_facts: List[Dict[str, Any]] = []
        for fact_id, fact in selected:
            text = _text(fact.get("text"))
            if text and text not in rendered_lines:
                rendered_lines.append(text)
            effective_facts.append(
                {
                    "fact_id": fact_id,
                    "fact_key": fact.get("fact_key"),
                    "category": fact.get("category"),
                    "text": text,
                    "source_revision": fact.get("source_revision"),
                }
            )
        return {
            "facts": effective_facts,
            "rendered_text": "\n".join(f"- {line}" for line in rendered_lines),
            "baseline_latest_revision": baseline_revision,
        }, decisions

    async def build(
        self,
        *,
        payload: Dict[str, Any],
        next_raw: Dict[str, Any],
        compressed: Dict[str, Any],
        existing_compressed: Optional[Dict[str, Any]],
        existing_answer_knowledge: Optional[Dict[str, Any]],
        existing_trace: Optional[Dict[str, Any]],
        next_trace: Dict[str, Any],
        sell_point_data: Optional[Dict[str, Any]],
        force_full_rebuild: bool,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        build_started_at = time.monotonic()
        payload_root = _unwrap_payload(payload)
        scope_id = _text(payload_root.get("scope_id") or payload_root.get("id"))
        sources, topology = build_script_sources(payload, next_raw, next_trace)
        old_sources = self._old_source_map(existing_trace, existing_compressed)
        old_facts = self._old_fact_map(
            existing_trace,
            existing_answer_knowledge,
            existing_compressed,
        )
        old_snapshots = self._old_snapshots(existing_trace)
        old_knowledge: Any = existing_answer_knowledge
        if not isinstance(old_knowledge, dict) and isinstance(existing_compressed, dict):
            old_knowledge = existing_compressed.get("script_knowledge")
        old_revision = (
            int(old_knowledge.get("generation_revision") or 0)
            if isinstance(old_knowledge, dict)
            else 0
        )

        source_changed = force_full_rebuild or set(old_sources) != {item["source_id"] for item in sources}
        for source in sources:
            source["source_hash"] = _digest(source.get("text"))
            old_source = old_sources.get(source["source_id"])
            if not isinstance(old_source, dict) or old_source.get("source_hash") != source["source_hash"]:
                source_changed = True

        baseline_context = build_baseline_context(compressed, sell_point_data)
        provisional_revision = old_revision + 1
        baseline_state, baseline_changed = build_baseline_state(
            baseline_context,
            existing_trace,
            provisional_revision,
        )
        generation_revision = provisional_revision if (source_changed or baseline_changed or old_revision <= 0) else old_revision
        if generation_revision != provisional_revision:
            baseline_state, _ = build_baseline_state(baseline_context, existing_trace, generation_revision)

        source_requests: Dict[str, Dict[str, Any]] = {}
        previous_state_compatibility: Dict[str, bool] = {}
        changed_request_ids: List[str] = []
        for source in sources:
            old_source = old_sources.get(source["source_id"])
            previous_state_compatible = (
                not force_full_rebuild
                and isinstance(old_source, dict)
                and old_source.get("model") == self.model
                and old_source.get("prompt_version") == SCRIPT_KNOWLEDGE_PROMPT_VERSION
            )
            previous_state_compatibility[source["source_id"]] = previous_state_compatible
            unchanged = (
                previous_state_compatible
                and old_source.get("source_hash") == source["source_hash"]
            )
            source["unchanged"] = unchanged
            previous_snapshot = (
                old_snapshots.get(source["source_id"], {})
                if previous_state_compatible
                else {}
            )
            previous_fact_ids = old_source.get("fact_ids") if previous_state_compatible else []
            previous_facts = [
                old_facts[fact_id]
                for fact_id in previous_fact_ids or []
                if fact_id in old_facts
            ]
            source_requests[source["source_id"]] = {
                "source_id": source["source_id"],
                "source_type": source.get("source_type"),
                "parent_id": source.get("parent_id", ""),
                "group_name": source.get("group_name", ""),
                "trigger_words": source.get("trigger_words", ""),
                "binding": source.get("binding") or {},
                "member_ids": deepcopy(source.get("member_ids") or []),
                "previous_text": _text(previous_snapshot.get("text")),
                "current_text": source["text"],
                "previous_facts": previous_facts,
            }
            if not unchanged:
                changed_request_ids.append(source["source_id"])

        base_source_ids = [
            source["source_id"]
            for source in sources
            if source.get("source_type") in {"opening", "closing", "base_dialogues"}
        ]
        if any(source_id in changed_request_ids for source_id in base_source_ids):
            for source_id in base_source_ids:
                if source_id not in changed_request_ids:
                    changed_request_ids.append(source_id)
        changed_requests = [source_requests[source_id] for source_id in changed_request_ids]

        extraction_timeout = max(
            self.total_timeout_seconds - (time.monotonic() - build_started_at),
            0.01,
        )
        extracted, extraction_failures = await self._extract_changed_sources(
            changed_requests,
            baseline_context,
            timeout_seconds=extraction_timeout,
        )
        extraction_failure_by_source = {
            _text(item.get("source_id")): item
            for item in extraction_failures
            if isinstance(item, dict) and _text(item.get("source_id"))
        }
        for failure in extraction_failures:
            log_construct_cache_event(
                scope_id,
                (
                    "【脚本知识】单来源抽取失败，已丢弃该来源本轮结果并继续构建: "
                    + json.dumps(failure, ensure_ascii=False, default=str)
                ),
            )
        source_map: Dict[str, Dict[str, Any]] = {}
        facts: Dict[str, Dict[str, Any]] = {}
        changed_source_ids: List[str] = []
        failed_sources: List[Dict[str, Any]] = []
        style_only_changes: List[str] = []
        discarded_strategy: List[Dict[str, Any]] = []
        conflicts: List[Dict[str, Any]] = []

        for source in sources:
            source_id = source["source_id"]
            old_source = old_sources.get(source_id)
            if source.get("unchanged") and isinstance(old_source, dict):
                source_record = deepcopy(old_source)
                fact_ids = source_record.get("fact_ids") or []
                for fact_id in fact_ids:
                    old_fact = old_facts.get(fact_id)
                    if isinstance(old_fact, dict):
                        self._merge_fact(facts, fact_id, old_fact)
                source_map[source_id] = source_record
                continue

            changed_source_ids.append(source_id)
            result = extracted.get(source_id)
            if not isinstance(result, dict):
                failure = extraction_failure_by_source.get(source_id)
                if isinstance(failure, dict):
                    failed_sources.append(deepcopy(failure))
                    source_map[source_id] = {
                        "source_type": source.get("source_type"),
                        "parent_id": source.get("parent_id", ""),
                        "group_name": source.get("group_name", ""),
                        "member_ids": deepcopy(source.get("member_ids") or []),
                        "binding": deepcopy(source.get("binding") or {}),
                        "source_hash": source["source_hash"],
                        "change_type": "extraction_failed",
                        "fact_ids": [],
                        "source_revision": generation_revision,
                        "model": self.model,
                        "prompt_version": SCRIPT_KNOWLEDGE_PROMPT_VERSION,
                        "extraction_error": _text(failure.get("error")),
                    }
                    continue
                raise RuntimeError(f"missing script knowledge result for {source_id}")
            change_type = _text(result.get("change_type"))
            if change_type not in _CHANGE_TYPES:
                raise ValueError(f"invalid change_type for {source_id}: {change_type}")

            fact_ids: List[str] = []
            can_reuse_previous_facts = previous_state_compatibility.get(source_id, False)
            if change_type in {"style_only", "strategy_only"} and can_reuse_previous_facts:
                fact_ids = deepcopy(old_source.get("fact_ids") or [])
                for fact_id in fact_ids:
                    old_fact = old_facts.get(fact_id)
                    if isinstance(old_fact, dict):
                        self._merge_fact(facts, fact_id, old_fact)
                style_only_changes.append(source_id)
            elif change_type == "style_only":
                raise ValueError(
                    f"style_only requires compatible previous knowledge for {source_id}"
                )
            elif change_type == "strategy_only":
                style_only_changes.append(source_id)
            else:
                valid_fact_count = 0
                for raw_fact in result.get("facts") or []:
                    fact = self._normalize_fact(raw_fact, source, generation_revision)
                    if fact is None:
                        continue
                    fact_id = self._fact_id(fact)
                    fact.pop("evidence", None)
                    self._merge_fact(facts, fact_id, fact)
                    if fact_id not in fact_ids:
                        fact_ids.append(fact_id)
                    valid_fact_count += 1
                if change_type in {"fact_added", "fact_changed", "mixed", "conflict"} and valid_fact_count == 0:
                    raise ValueError(
                        f"knowledge facts for {source_id} contain no valid current-text evidence"
                    )

            for discarded in result.get("discarded_content") or []:
                if not isinstance(discarded, dict):
                    continue
                evidence = _text(discarded.get("evidence"))
                if evidence and _evidence_matches(evidence, source["text"]):
                    discarded_strategy.append(
                        {
                            "source_id": source_id,
                            "type": _text(discarded.get("type")),
                            "evidence": evidence,
                        }
                    )
            raw_conflicts = result.get("conflicts")
            if isinstance(raw_conflicts, list):
                for conflict in raw_conflicts:
                    conflicts.append({"source_id": source_id, "detail": deepcopy(conflict)})

            source_map[source_id] = {
                "source_type": source.get("source_type"),
                "parent_id": source.get("parent_id", ""),
                "group_name": source.get("group_name", ""),
                "member_ids": deepcopy(source.get("member_ids") or []),
                "binding": deepcopy(source.get("binding") or {}),
                "source_hash": source["source_hash"],
                "change_type": change_type,
                "fact_ids": fact_ids,
                "source_revision": generation_revision,
                "model": self.model,
                "prompt_version": SCRIPT_KNOWLEDGE_PROMPT_VERSION,
            }

        facts, exact_remap, exact_merge_groups = self._consolidate_exact_facts(facts)
        facts = self._apply_fact_id_remap(facts, source_map, exact_remap)

        self._attach_fact_ids(topology, source_map)
        effective, decisions = self._build_effective_knowledge(facts, baseline_state)
        effective_fact_ids = [
            item["fact_id"]
            for item in effective.get("facts") or []
            if isinstance(item, dict) and _text(item.get("fact_id")) in facts
        ]
        runtime_facts = {
            fact_id: deepcopy(facts[fact_id])
            for fact_id in effective_fact_ids
        }

        semantic_merge_groups: List[List[str]] = []
        semantic_remap: Dict[str, str] = {}
        semantic_merge_failure: Optional[Dict[str, Any]] = None
        if self.semantic_merge_enabled and len(runtime_facts) > 1:
            remaining_timeout = self.total_timeout_seconds - (
                time.monotonic() - build_started_at
            )
            if remaining_timeout <= 0:
                semantic_merge_failure = {
                    "task": "semantic_merge",
                    "error": (
                        "semantic merge skipped because script knowledge total timeout "
                        f"of {self.total_timeout_seconds:g} seconds was exhausted"
                    ),
                }
                proposed_groups = []
            else:
                try:
                    proposed_groups = await asyncio.wait_for(
                        self._request_semantic_merge(
                            runtime_facts,
                            timeout_seconds=remaining_timeout,
                        ),
                        timeout=remaining_timeout,
                    )
                except Exception as exc:
                    semantic_merge_failure = {
                        "task": "semantic_merge",
                        "error_type": type(exc).__name__,
                        "error": str(exc)[:4000],
                    }
                    proposed_groups = []
            if semantic_merge_failure:
                log_construct_cache_event(
                    scope_id,
                    (
                        "【脚本知识】语义合并失败，已跳过可选合并并继续构建: "
                        + json.dumps(
                            semantic_merge_failure,
                            ensure_ascii=False,
                            default=str,
                        )
                    ),
                )
            for fact_ids in proposed_groups:
                if not self._semantic_group_is_safe(runtime_facts, fact_ids):
                    continue
                representative_id = next(
                    fact_id for fact_id in effective_fact_ids if fact_id in fact_ids
                )
                for fact_id in fact_ids:
                    semantic_remap[fact_id] = representative_id
                semantic_merge_groups.append(fact_ids)
            runtime_facts = self._apply_fact_id_remap(
                runtime_facts,
                {},
                semantic_remap,
            )
            effective_fact_ids = list(
                dict.fromkeys(
                    semantic_remap.get(fact_id, fact_id)
                    for fact_id in effective_fact_ids
                    if semantic_remap.get(fact_id, fact_id) in runtime_facts
                )
            )

        source_routes = {
            "opening": topology["opening"],
            "closing": topology["closing"],
            "base_dialogues": topology["base_dialogues"],
            "round_groups": topology["round_groups"],
            "locations": topology["locations"],
        }
        routes = self._project_runtime_routes(
            source_routes,
            effective_fact_ids,
            semantic_remap,
        )
        answer_knowledge = {
            "knowledge_schema_version": KNOWLEDGE_SCHEMA_VERSION,
            "runtime_projection_version": RUNTIME_PROJECTION_VERSION,
            "generation_revision": generation_revision,
            "model": self.model,
            "prompt_version": SCRIPT_KNOWLEDGE_PROMPT_VERSION,
            "fact_catalog": self._runtime_fact_catalog(runtime_facts),
            "effective_fact_ids": effective_fact_ids,
            "routes": routes,
        }

        deleted_source_ids = sorted(set(old_sources) - set(source_map))
        coverage_audit = {
            "baseline_fields": {
                "live_subjects": bool(_text(baseline_context.get("live_subjects"))),
                "car_specs_description": bool(_text(baseline_context.get("car_specs_description"))),
                "goods_info_count": len(baseline_context.get("goods_info") or []),
                "qa_count": len(baseline_context.get("qa") or []),
            },
            "sell_point_candidate_count": len(baseline_context.get("sell_point_coverage_candidates") or []),
            "script_source_count": len(sources),
            "script_dialogue_count": sum(
                max(1, len(source.get("member_ids") or [])) for source in sources
            ),
            "script_source_result_count": len(source_map) - len(failed_sources),
            "failed_source_ids": [item["source_id"] for item in failed_sources],
            "failed_sources": deepcopy(failed_sources),
            "missing_source_ids": sorted({item["source_id"] for item in sources} - set(source_map)),
        }
        if coverage_audit["missing_source_ids"]:
            raise RuntimeError("script knowledge coverage audit failed")

        next_compressed = dict(compressed)
        next_compressed.pop("knowledge_schema_version", None)
        next_compressed.pop("script_knowledge", None)
        next_compressed.pop("effective_answer_knowledge", None)

        next_trace = dict(next_trace)
        next_trace["script_knowledge"] = {
            "knowledge_schema_version": KNOWLEDGE_SCHEMA_VERSION,
            "generation_revision": generation_revision,
            "model": self.model,
            "prompt_version": SCRIPT_KNOWLEDGE_PROMPT_VERSION,
            "baseline_state": baseline_state,
            "fact_records": facts,
            "source_records": source_map,
            "source_snapshots": {
                source["source_id"]: {
                    "source_type": source.get("source_type"),
                    "parent_id": source.get("parent_id", ""),
                    "group_name": source.get("group_name", ""),
                    "member_ids": deepcopy(source.get("member_ids") or []),
                    "text": source.get("text", ""),
                    "source_hash": source.get("source_hash"),
                    "binding": deepcopy(source.get("binding") or {}),
                }
                for source in sources
            },
            "coverage_audit": coverage_audit,
        }
        next_trace["knowledge_audit"] = {
            "generation_revision": generation_revision,
            "model": self.model,
            "extraction_mode": "full" if not old_sources or force_full_rebuild else "incremental",
            "changed_source_ids": changed_source_ids,
            "deleted_source_ids": deleted_source_ids,
            "style_or_strategy_only_changes": style_only_changes,
            "discarded_strategy": discarded_strategy,
            "source_conflicts": conflicts,
            "effective_source_decisions": decisions,
            "effective_answer_knowledge": effective,
            "exact_fact_merge_groups": exact_merge_groups,
            "semantic_fact_merge_enabled": self.semantic_merge_enabled,
            "semantic_fact_merge_groups": semantic_merge_groups,
            "semantic_merge_failure": semantic_merge_failure,
            "coverage_audit": coverage_audit,
        }
        return next_compressed, answer_knowledge, next_trace


def knowledge_fact_texts(knowledge: Dict[str, Any], fact_ids: Iterable[str]) -> List[str]:
    facts = {}
    if isinstance(knowledge, dict):
        facts = knowledge.get("fact_catalog") or knowledge.get("facts") or {}
    if not isinstance(facts, dict):
        return []
    result: List[str] = []
    for fact_id in fact_ids:
        fact = facts.get(fact_id)
        text = _text(fact.get("text")) if isinstance(fact, dict) else ""
        if text and text not in result:
            result.append(text)
    return result


__all__ = [
    "AutomotiveScriptKnowledgeExtractor",
    "KNOWLEDGE_SCHEMA_VERSION",
    "SCRIPT_KNOWLEDGE_MODEL",
    "SCRIPT_KNOWLEDGE_RECOVERY_MODEL",
    "SCRIPT_KNOWLEDGE_REQUEST_TIMEOUT_SECONDS",
    "SCRIPT_KNOWLEDGE_TOTAL_TIMEOUT_SECONDS",
    "build_baseline_context",
    "build_script_sources",
    "knowledge_fact_texts",
    "render_fact",
]
