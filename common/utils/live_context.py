from __future__ import annotations

import json
import logging
from pathlib import Path
import re
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from common.utils.cache_file_cache import load_cache_json
from common.utils.cache_metadata import load_original_params_doc

if TYPE_CHECKING:
    from common.llm_gateway.unified_client import UnifiedClient

logger = logging.getLogger(__name__)

_LOCATION_ALIAS_SPLIT_PATTERN = re.compile(r"[、，,|/;\s]+")


def _norm_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _normalize_live_context_value(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    return {}


def _timestamp_value(item: Dict[str, Any]) -> float:
    """
    将 live_context 内的 timestamp 统一解析为 epoch 秒（float），供大小比较。

    支持：
    - 数字：秒 或 毫秒（>1e12 视为毫秒）
    - 字符串：
      - ISO / 日期时间：YYYY-MM-DD[ T]HH:MM:SS[.ffffff]
      - 兼容 YYYY/MM/DD ...
      - 历史时分秒：HH:MM:SS(.ffffff)（补齐为 1970-01-01 以便与含日期的值可比较）
    """
    raw = item.get("timestamp")
    if isinstance(raw, (int, float)):
        val = float(raw)
        # > 1e12 基本可以视作毫秒时间戳
        if abs(val) >= 1e12:
            return val / 1000.0
        return val

    text = _norm_text(raw)
    if not text:
        return 0.0

    # 数字字符串（秒/毫秒 epoch）
    if re.fullmatch(r"-?\d+(\.\d+)?", text):
        try:
            val = float(text)
        except ValueError:
            return 0.0
        if abs(val) >= 1e12:
            return val / 1000.0
        return val

    # 日期时间：优先用 ISO 解析
    try_text = text
    if try_text.endswith("Z"):
        try_text = try_text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(try_text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except (TypeError, ValueError):
        pass

    # 常见日期时间格式
    dt_formats = [
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S.%f",
        "%Y/%m/%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y/%m/%dT%H:%M:%S.%f",
        "%Y/%m/%dT%H:%M:%S",
    ]
    for fmt in dt_formats:
        try:
            dt = datetime.strptime(text, fmt)
            dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            continue

    # 历史：仅时分秒，补齐日期用于可比较
    parts = text.split(":")
    if len(parts) != 3:
        return 0.0
    try:
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = float(parts[2])
    except ValueError:
        return 0.0

    if hours < 0 or hours >= 24 or minutes < 0 or minutes >= 60 or seconds < 0 or seconds >= 60:
        return 0.0

    dt = datetime(1970, 1, 1, hours, minutes, int(seconds), tzinfo=timezone.utc)
    # 保留小数秒（如果有）
    frac = seconds - int(seconds)
    return dt.timestamp() + frac


def _join_texts(parts: List[str], *, sep: str = " ") -> str:
    return sep.join(part for part in (_norm_text(item) for item in parts) if part).strip()


def _dialogue_item_content(item: Any) -> List[str]:
    if isinstance(item, dict):
        content = _norm_text(item.get("content"))
        return [content] if content else []
    if isinstance(item, list):
        contents: List[str] = []
        for child in item:
            contents.extend(_dialogue_item_content(child))
        return contents
    if isinstance(item, str):
        text = item.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except (TypeError, ValueError, json.JSONDecodeError):
            return [text]
        parsed_contents = _dialogue_item_content(parsed)
        return parsed_contents or []
    text = _norm_text(item)
    return [text] if text else []


def _dialogues_content_text(dialogues: Any, fallback_name: str = "") -> str:
    contents: List[str] = []
    if isinstance(dialogues, list):
        for item in dialogues:
            contents.extend(_dialogue_item_content(item))
    elif isinstance(dialogues, dict):
        contents.extend(_dialogue_item_content(dialogues))
    elif isinstance(dialogues, str):
        text = dialogues.strip()
        if text:
            try:
                parsed = json.loads(text)
            except (TypeError, ValueError, json.JSONDecodeError):
                contents.append(text)
            else:
                contents.extend(_dialogue_item_content(parsed))

    return _join_texts(contents) or _norm_text(fallback_name)


def _build_round_group_text_by_id(original_params: Dict[str, Any]) -> Dict[str, str]:
    result: Dict[str, str] = {}
    groups = original_params.get("round_groups") if isinstance(original_params, dict) else None
    if not isinstance(groups, list):
        return result

    for group in groups:
        if not isinstance(group, dict):
            continue
        group_id = _norm_text(group.get("id"))
        if not group_id:
            continue
        result[group_id] = _dialogues_content_text(
            group.get("dialogues"),
            fallback_name=_norm_text(group.get("name")),
        )
    return result


def _normalize_goods_refs(value: Any) -> List[Dict[str, Any]]:
    refs: List[Dict[str, Any]] = []
    if not isinstance(value, list):
        return refs
    for item in value:
        if not isinstance(item, dict):
            continue
        goods_id = _norm_text(item.get("goods_id"))
        if not goods_id:
            continue
        ref: Dict[str, Any] = {"goods_id": goods_id}
        if "item_number" in item:
            ref["item_number"] = item.get("item_number")
        refs.append(ref)
    return refs


def _normalize_str_list(value: Any) -> List[str]:
    if not isinstance(value, list):
        return []
    result: List[str] = []
    for item in value:
        text = _norm_text(item)
        if text:
            result.append(text)
    return result


def _dialogue_meta_from_item(dialogue: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": _norm_text(dialogue.get("id")),
        "content": _norm_text(dialogue.get("content")),
        "goods": _normalize_goods_refs(dialogue.get("goods")),
        "car_series_ids": _normalize_str_list(dialogue.get("car_series_ids")),
    }


def _build_round_dialogue_entry_by_id(original_params: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """按话术级 id 索引循环话术，并保留所属组 id 供内部还原旧 loop_groups。"""
    result: Dict[str, Dict[str, Any]] = {}
    groups = original_params.get("round_groups") if isinstance(original_params, dict) else None
    if not isinstance(groups, list):
        return result
    for group in groups:
        if not isinstance(group, dict):
            continue
        group_id = _norm_text(group.get("id"))
        group_name = _norm_text(group.get("name"))
        dialogues = group.get("dialogues")
        if not isinstance(dialogues, list):
            continue
        for dialogue in dialogues:
            if not isinstance(dialogue, dict):
                continue
            dialogue_id = _norm_text(dialogue.get("id"))
            if not dialogue_id:
                continue
            meta = _dialogue_meta_from_item(dialogue)
            meta.update(
                {
                    "source": "loop_dialogue",
                    "group_id": group_id,
                    "group_name": group_name,
                }
            )
            result[dialogue_id] = meta
    return result


def _normalize_trigger_words(value: Any) -> str:
    if isinstance(value, list):
        return _join_texts([_norm_text(item) for item in value], sep=",")
    return _norm_text(value)


def _add_location_alias(aliases: List[str], seen: set[str], value: Any) -> None:
    alias = _norm_text(value).strip(" -—_()（）[]【】")
    if not alias or alias in seen:
        return
    seen.add(alias)
    aliases.append(alias)


def _build_location_aliases(name: str, trigger_words: Any) -> List[str]:
    aliases: List[str] = []
    seen: set[str] = set()
    _add_location_alias(aliases, seen, name)

    if isinstance(trigger_words, list):
        raw_items = trigger_words
    else:
        raw_items = _LOCATION_ALIAS_SPLIT_PATTERN.split(_norm_text(trigger_words))

    for raw in raw_items:
        _add_location_alias(aliases, seen, raw)
    return aliases


def _location_text(name: str, trigger_words: Any) -> str:
    return _join_texts(
        [
            name,
            _normalize_trigger_words(trigger_words),
        ],
        sep=" ",
    )


def _build_location_entries_by_id(original_params: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    result: Dict[str, Dict[str, Any]] = {}
    locations = original_params.get("locations") if isinstance(original_params, dict) else None
    if not isinstance(locations, list):
        return result

    for loc in locations:
        if not isinstance(loc, dict):
            continue
        loc_id = _norm_text(loc.get("id"))
        if not loc_id:
            continue
        name = _norm_text(loc.get("name"))
        trigger_words = loc.get("trigger_words")
        result[loc_id] = {
            "name": name,
            "text": _location_text(name, trigger_words),
            "aliases": _build_location_aliases(name, trigger_words),
        }
    return result


def _build_location_dialogue_entry_by_id(original_params: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """按话术级 id 索引点位话术，并保留所属点位 id 供内部还原旧 location_name。"""
    result: Dict[str, Dict[str, Any]] = {}
    locations = original_params.get("locations") if isinstance(original_params, dict) else None
    if not isinstance(locations, list):
        return result
    for loc in locations:
        if not isinstance(loc, dict):
            continue
        location_id = _norm_text(loc.get("id"))
        name = _norm_text(loc.get("name"))
        trigger_words = loc.get("trigger_words")
        dialogues = loc.get("dialogues")
        if not isinstance(dialogues, list):
            continue
        for dialogue in dialogues:
            if not isinstance(dialogue, dict):
                continue
            dialogue_id = _norm_text(dialogue.get("id"))
            if not dialogue_id:
                continue
            meta = _dialogue_meta_from_item(dialogue)
            meta.update(
                {
                    "source": "location_dialogue",
                    "location_id": location_id,
                    "location_name": name,
                    "trigger_words": _normalize_trigger_words(trigger_words),
                    "location_text": _location_text(name, trigger_words),
                }
            )
            result[dialogue_id] = meta
    return result


def _live_context_item_for_entry(raw_item: Dict[str, Any], entry: Dict[str, Any], id_key: str) -> Dict[str, Any]:
    derived = {
        "id": _norm_text(entry.get(id_key)),
        "timestamp": raw_item.get("timestamp", ""),
    }
    return derived if derived["id"] else {}


def _text_for_id(value: Any, mapping: Dict[str, str]) -> str:
    item = _normalize_live_context_value(value)
    item_id = _norm_text(item.get("id"))
    if not item_id:
        return ""
    return _norm_text(mapping.get(item_id))


def _load_compressed_doc(cache_root: str | Path, scope_id: str) -> Dict[str, Any]:
    compressed_path = Path(cache_root) / str(scope_id) / "compressed.json"
    try:
        doc = load_cache_json(compressed_path)
    except (OSError, json.JSONDecodeError):
        return {}
    return doc if isinstance(doc, dict) else {}


def _goods_detail_by_id(compressed_doc: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    result: Dict[str, Dict[str, Any]] = {}
    goods_info = compressed_doc.get("goods_info") if isinstance(compressed_doc, dict) else None
    if not isinstance(goods_info, list):
        return result
    for item in goods_info:
        if not isinstance(item, dict):
            continue
        goods_id = _norm_text(item.get("goods_id"))
        if goods_id:
            result[goods_id] = dict(item)
    return result


def _car_series_by_id(original_params: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    result: Dict[str, Dict[str, Any]] = {}
    series_items = original_params.get("car_series_specs") if isinstance(original_params, dict) else None
    if not isinstance(series_items, list):
        return result
    for item in series_items:
        if not isinstance(item, dict):
            continue
        series_id = _norm_text(item.get("car_series_id"))
        if series_id:
            result[series_id] = dict(item)
    return result


def _enrich_goods_refs(
    refs: Any,
    goods_by_id: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for ref in _normalize_goods_refs(refs):
        goods_id = _norm_text(ref.get("goods_id"))
        detail = dict(goods_by_id.get(goods_id) or {})
        item: Dict[str, Any] = {
            "goods_id": goods_id,
            "item_number": ref.get("item_number", detail.get("item_number")),
            "detail": _norm_text(detail.get("detail")),
        }
        result.append(item)
    return result


def _select_current_car_series_context(
    *,
    loop_entry: Optional[Dict[str, Any]],
    loop_item: Dict[str, Any],
    location_entry: Optional[Dict[str, Any]],
    location_item: Dict[str, Any],
    car_series_by_id: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    candidates: List[tuple[float, Dict[str, Any]]] = []
    if isinstance(loop_entry, dict):
        candidates.append((_timestamp_value(loop_item), loop_entry))
    if isinstance(location_entry, dict):
        candidates.append((_timestamp_value(location_item), location_entry))
    candidates.sort(key=lambda item: item[0], reverse=True)

    for timestamp, entry in candidates:
        series_ids = _normalize_str_list(entry.get("car_series_ids"))
        if not series_ids:
            continue
        series_names: List[str] = []
        for series_id in series_ids:
            series_name = _norm_text((car_series_by_id.get(series_id) or {}).get("series_name"))
            if series_name:
                series_names.append(series_name)
        return {
            "has_current_vehicle": len(series_names) == 1,
            "has_vehicle_candidates": bool(series_names),
            "source": _norm_text(entry.get("source")) or "none",
            "dialogue_id": _norm_text(entry.get("id")),
            "car_series_ids": series_ids,
            "car_series_names": series_names,
            "current_vehicle_name": series_names[0] if len(series_names) == 1 else "",
            "timestamp": timestamp,
            "reason": (
                "live_context_dialogue_car_series_ids"
                if len(series_names) == 1
                else "live_context_dialogue_multiple_car_series_ids"
            ),
        }
    return {
        "has_current_vehicle": False,
        "has_vehicle_candidates": False,
        "source": "none",
        "dialogue_id": "",
        "car_series_ids": [],
        "car_series_names": [],
        "current_vehicle_name": "",
        "reason": "no_dialogue_car_series_ids",
    }


def _current_goods_context_payload(
    *,
    entry: Optional[Dict[str, Any]],
    raw_item: Optional[Dict[str, Any]],
    goods_by_id: Dict[str, Dict[str, Any]],
    reason: str,
) -> Dict[str, Any]:
    if not isinstance(entry, dict):
        return {
            "has_current_goods": False,
            "source": "none",
            "dialogue_id": "",
            "goods": [],
            "reason": reason,
        }
    goods = _enrich_goods_refs(entry.get("goods"), goods_by_id)
    return {
        "has_current_goods": bool(goods),
        "source": _norm_text(entry.get("source")) or "none",
        "dialogue_id": _norm_text(entry.get("id")),
        "content": _norm_text(entry.get("content")),
        "group_id": _norm_text(entry.get("group_id")),
        "group_name": _norm_text(entry.get("group_name")),
        "location_id": _norm_text(entry.get("location_id")),
        "location_name": _norm_text(entry.get("location_name")),
        "car_series_ids": _normalize_str_list(entry.get("car_series_ids")),
        "goods": goods,
        "timestamp": _timestamp_value(raw_item or {}),
        "reason": reason,
    }


def _select_current_goods_context(
    *,
    loop_entry: Optional[Dict[str, Any]],
    loop_item: Dict[str, Any],
    location_entry: Optional[Dict[str, Any]],
    location_item: Dict[str, Any],
    goods_by_id: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    candidates: List[tuple[float, Dict[str, Any], Dict[str, Any]]] = []
    if isinstance(loop_entry, dict):
        candidates.append((_timestamp_value(loop_item), loop_entry, loop_item))
    if isinstance(location_entry, dict):
        candidates.append((_timestamp_value(location_item), location_entry, location_item))
    candidates.sort(key=lambda item: item[0], reverse=True)

    # 更近的话术优先；如果更近的话术没挂商品，再降级到另一条有商品的话术。
    for _, entry, raw_item in candidates:
        payload = _current_goods_context_payload(
            entry=entry,
            raw_item=raw_item,
            goods_by_id=goods_by_id,
            reason="live_context_dialogue_goods",
        )
        if payload.get("has_current_goods"):
            return payload
    return _current_goods_context_payload(
        entry=candidates[0][1] if candidates else None,
        raw_item=candidates[0][2] if candidates else None,
        goods_by_id=goods_by_id,
        reason="no_dialogue_goods",
    )


def _extract_loop_group_location_candidates(
    loop_groups_text: str,
    location_entries_by_id: Dict[str, Dict[str, Any]],
) -> List[str]:
    """从 loop_groups 轮次文本里提取可能的点位集合。

    对齐 Docx/live_context_flow.md 当前规则：
    - location_name 路径不需要二次提取，映射出 `name + trigger_words` 即算有点位
    - loop_groups 路径需要先拿到轮次话术文本，再根据 locations 的名称/触发词做命中提取
    - 这里保留全部命中的点位，后续由 _select_final_location_source 结合数量和 timestamp 决策
    """
    text = _norm_text(loop_groups_text)
    if not text:
        return []

    candidates: List[str] = []
    seen: set[str] = set()
    for entry in location_entries_by_id.values():
        if not isinstance(entry, dict):
            continue
        location_text = _norm_text(entry.get("text")) or _norm_text(entry.get("name"))
        aliases = entry.get("aliases")
        if not location_text or not isinstance(aliases, list):
            continue
        if any(alias and alias in text for alias in aliases):
            if location_text in seen:
                continue
            seen.add(location_text)
            candidates.append(location_text)
    return candidates


def _select_final_location_source(
    *,
    loop_groups_location_candidates: List[str],
    location_name_text: str,
    loop_timestamp: float,
    location_timestamp: float,
) -> tuple[str, str]:
    """按 live_context_flow.md 里的最新规则选择最终点位来源。"""
    loop_location_text = _join_texts(loop_groups_location_candidates, sep=" | ")
    has_loop_location = bool(loop_location_text)
    has_location_name = bool(location_name_text)

    if has_loop_location and not has_location_name:
        # 只有 loop_groups 有点位时 normally 直接使用该边；
        # 但若 loop_groups 一次提取出超过 2 个点位，说明当前轮次过于发散，按文档要求直接置空。
        if len(loop_groups_location_candidates) > 2:
            return "none", ""
        return "loop_groups", loop_location_text
    if has_location_name and not has_loop_location:
        # location_name 一旦映射出 `name + trigger_words`，就视为该路点位明确，不再做额外处理。
        return "location_name", location_name_text
    if not has_loop_location and not has_location_name:
        return "none", ""

    # 两边都提取出点位时，才进入 timestamp 比较。
    if loop_timestamp > location_timestamp:
        # 若 loop_groups 更新更晚，但提取出的点位过多（>2），按文档要求不信任该轮次：
        # - location_name 有值时退回 location_name
        # - location_name 无值时置空（不过正常不会走到这个分支，因为上面已拦截 only-loop 情况）
        if len(loop_groups_location_candidates) > 2:
            return ("location_name", location_name_text) if has_location_name else ("none", "")
        return "loop_groups", loop_location_text
    return "location_name", location_name_text


async def resolve_live_context_for_answer(
    *,
    cache_root: str | Path,
    scope_id: str,
    live_context: Optional[Dict[str, Any]],
    client: Optional[UnifiedClient] = None,
) -> Dict[str, Any]:
    """按 scope 原始参数把 live_context 的 id/timestamp 解析为可用文本。

    处理顺序：
    1. 先用新协议 loop_dialogue/location_dialogue 的话术级 id 回查 original_params.json
    2. 内部派生旧协议 loop_groups/location_name，继续喂给现有当前车/当前主体逻辑
    3. 同时保留话术级 goods/car_series_ids/content，供商品转化和当前车型识别使用
    4. 只有两路都提取出点位时才比较 timestamp
    """
    if not isinstance(live_context, dict) or not live_context:
        return {}

    normalized: Dict[str, Any] = dict(live_context)
    original_params = load_original_params_doc(Path(cache_root) / str(scope_id)) or {}
    compressed_doc = _load_compressed_doc(cache_root, scope_id)

    round_group_text_by_id = _build_round_group_text_by_id(original_params)
    round_dialogue_entry_by_id = _build_round_dialogue_entry_by_id(original_params)
    location_entries_by_id = _build_location_entries_by_id(original_params)
    location_dialogue_entry_by_id = _build_location_dialogue_entry_by_id(original_params)
    goods_by_id = _goods_detail_by_id(compressed_doc)
    car_series_by_id = _car_series_by_id(original_params)
    # location_name 路径直接消费 locations 的 `name + trigger_words` 文本；
    # 同时保留 aliases，供 loop_groups 文本做点位提取。
    location_text_by_id = {
        loc_id: _norm_text(entry.get("text"))
        for loc_id, entry in location_entries_by_id.items()
        if isinstance(entry, dict)
    }

    loop_dialogue_item = _normalize_live_context_value(live_context.get("loop_dialogue"))
    location_dialogue_item = _normalize_live_context_value(live_context.get("location_dialogue"))
    loop_dialogue_id = _norm_text(loop_dialogue_item.get("id"))
    location_dialogue_id = _norm_text(location_dialogue_item.get("id"))
    loop_dialogue_entry = round_dialogue_entry_by_id.get(loop_dialogue_id, {})
    location_dialogue_entry = location_dialogue_entry_by_id.get(location_dialogue_id, {})
    # 对外 live_context 已替换成话术级 id；这里内部还原旧 group/location id，
    # 让当前车/当前主体等老控制逻辑无需理解新协议即可继续工作。
    loop_item = _live_context_item_for_entry(loop_dialogue_item, loop_dialogue_entry, "group_id")
    location_item = _live_context_item_for_entry(location_dialogue_item, location_dialogue_entry, "location_id")
    # 只按 original_params.json 做 id -> 文本映射：
    # - loop_groups 使用 round_groups.dialogues[*].content（无 content 时 fallback 到 name）
    # - location_name 使用 locations.name + locations.trigger_words，映射成功即视为已提取点位
    loop_groups_text = _text_for_id(loop_item, round_group_text_by_id)
    location_name_text = _text_for_id(location_item, location_text_by_id)
    # loop_groups 只先得到“轮次话术文本”，真正的点位要再从文本里按 location alias 提取。
    loop_groups_location_candidates = _extract_loop_group_location_candidates(
        loop_groups_text,
        location_entries_by_id,
    )
    loop_timestamp = _timestamp_value(loop_item)
    location_timestamp = _timestamp_value(location_item)

    final_source, final_location_text = _select_final_location_source(
        loop_groups_location_candidates=loop_groups_location_candidates,
        location_name_text=location_name_text,
        loop_timestamp=loop_timestamp,
        location_timestamp=location_timestamp,
    )

    normalized.update(
        {
            "loop_dialogue": loop_dialogue_entry or {},
            "location_dialogue": location_dialogue_entry or {},
            "current_loop_dialogue": loop_dialogue_entry or {},
            "current_location_dialogue": location_dialogue_entry or {},
            "current_goods_context": _select_current_goods_context(
                loop_entry=loop_dialogue_entry,
                loop_item=loop_dialogue_item,
                location_entry=location_dialogue_entry,
                location_item=location_dialogue_item,
                goods_by_id=goods_by_id,
            ),
            "current_car_series_context": _select_current_car_series_context(
                loop_entry=loop_dialogue_entry,
                loop_item=loop_dialogue_item,
                location_entry=location_dialogue_entry,
                location_item=location_dialogue_item,
                car_series_by_id=car_series_by_id,
            ),
            "derived_loop_groups": loop_item,
            "derived_location_name": location_item,
            "loop_groups": loop_groups_text,
            "location_name": final_location_text,
            "loop_groups_text": loop_groups_text,
            "location_name_text": location_name_text,
            "loop_groups_location_candidates": loop_groups_location_candidates,
            "loop_groups_location_count": len(loop_groups_location_candidates),
            "live_context_location_source": final_source,
            "loop_groups_timestamp": loop_timestamp,
            "location_name_timestamp": location_timestamp,
        }
    )
    return normalized


__all__ = [
    "resolve_live_context_for_answer",
]
