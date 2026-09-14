from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from common.utils.cache_file_cache import load_cache_json


_PRODUCT_LINK_QUERY_PATTERN = re.compile(
    r"(第?[一二三四五六七八九十百零两0-9]+号(链接|商品|券)?|"
    r"(链接|商品链接|团购券|券)(是什么|是啥|有什么|有什么好|怎么|怎么买|下单|介绍|详情|看看|看下)?|"
    r"(看看|看下|看一下)(第?[一二三四五六七八九十百零两0-9]+号|链接|商品链接))"
)
_LOCATION_VIEW_ACTION_PATTERN = re.compile(
    r"(带我看一下|带我看|介绍一下|看一下|看看|看下|想看|带我去|给我看|展示|切到|镜头给到|镜头切到|拍下|拍一下|拍一拍|(?<!想)(?<!要)看(?!中))"
)
_LOCATION_VIEW_INFORMATION_QUERY_PATTERN = re.compile(
    r"(指导价|落地价|裸车价|多少钱|什么价|价格|首付|月供|优惠|折扣|金融|贷款|配置|动力|续航|油耗|多少|多大|怎么样|能不能|可以吗|有没有|是否|会不会)"
)
_LOCATION_TRIGGER_SEPARATOR_PATTERN = re.compile(r"[、,，;；/|\n]+")
_CHINESE_DIGIT_TRANSLATION = str.maketrans(
    {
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
)


def _norm_text(value: Any) -> str:
    return str(value or "").strip()


def _compact_match_text(value: Any) -> str:
    return re.sub(r"[^\w]+", "", _norm_text(value).lower()).translate(_CHINESE_DIGIT_TRANSLATION)


def _iter_trigger_terms(location: Dict[str, Any]) -> List[str]:
    raw_trigger_words = location.get("trigger_words")
    raw_terms = raw_trigger_words if isinstance(raw_trigger_words, list) else [raw_trigger_words]
    terms: List[str] = []
    for raw_term in raw_terms:
        for term in _LOCATION_TRIGGER_SEPARATOR_PATTERN.split(_norm_text(raw_term)):
            compact_term = _compact_match_text(term)
            if len(compact_term) >= 2 and compact_term not in terms:
                terms.append(compact_term)
    return terms


def load_configured_locations(cache_dir: Optional[str | Path]) -> List[Dict[str, Any]]:
    if not cache_dir:
        return []
    try:
        compressed = load_cache_json(Path(cache_dir) / "compressed.json")
    except (OSError, TypeError, ValueError):
        return []
    locations = compressed.get("locations") if isinstance(compressed, dict) else None
    return [location for location in locations if isinstance(location, dict)] if isinstance(locations, list) else []


def resolve_configured_location_view_request(
    *,
    latest_user_text: str,
    locations: Any,
) -> str:
    text = _norm_text(latest_user_text)
    compact_text = _compact_match_text(text)
    if (
        not compact_text
        or not isinstance(locations, list)
        or _PRODUCT_LINK_QUERY_PATTERN.search(compact_text)
        or _LOCATION_VIEW_INFORMATION_QUERY_PATTERN.search(text)
        or not _LOCATION_VIEW_ACTION_PATTERN.search(text)
    ):
        return ""

    candidates: List[tuple[str, int]] = []
    for location in locations:
        if not isinstance(location, dict):
            continue
        location_name = _norm_text(location.get("name"))
        compact_name = _compact_match_text(location_name)
        if not location_name or not compact_name:
            continue

        score = 0
        if compact_name in compact_text:
            score += 100 + len(compact_name)
        for trigger in _iter_trigger_terms(location):
            if trigger in compact_text:
                score += len(trigger)
        if score:
            candidates.append((location_name, score))

    if not candidates:
        return ""
    highest_score = max(score for _, score in candidates)
    best_names = [name for name, score in candidates if score == highest_score]
    return best_names[0] if len(best_names) == 1 else ""


__all__ = ["load_configured_locations", "resolve_configured_location_view_request"]
