from __future__ import annotations

"""Compatibility helpers for legacy cache-side marketing assets.

The answer path should be able to consume older cache directories without
rewriting them first.  This module centralizes filename fallbacks and the
small amount of schema normalization needed by prompt rendering/runtime
controls.
"""

from pathlib import Path
from typing import Any, Dict, List, Sequence

from common.utils.cache_file_cache import read_cache_json
from common.utils.lead_capture_channels import (
    build_lead_capture_channel_item,
    get_lead_capture_channel_label,
    get_lead_capture_channel_type,
    normalize_lead_capture_channel_id,
)


GENERIC_SELL_POINT_DIMENSIONS: tuple[str, ...] = (
    "产品服务",
    "价格权益",
    "体验场景",
    "品牌口碑",
    "售后保障",
    "活动政策",
    "其他",
)

GENERIC_HOOK_CATEGORY_ORDER: tuple[str, ...] = (
    "资料权益",
    "专属服务",
    "价格权益",
    "活动权益",
    "售后服务",
    "其他",
)

REAL_ESTATE_SELL_POINT_DIMENSIONS: tuple[str, ...] = (
    "配套价值",
    "户型价值",
    "社区价值",
    "区位价值",
)

REAL_ESTATE_HOOK_CATEGORY_ORDER: tuple[str, ...] = (
    "资料权益",
    "到访权益",
    "成交权益",
    "价格优惠",
    "其他",
)

SELL_POINT_FILE_CANDIDATES: tuple[str, ...] = (
    "sell_point.json",
    "core_selling_points.json",
    "core_sell_points.json",
    "core_sell_point.json",
    "selling_points.json",
)

CAPITAL_RETENTION_HOOK_FILE_CANDIDATES: tuple[str, ...] = (
    "capital_retention_hook.json",
    "capital_retention.json",
    "captital_retention.json",
    "captital_retention_hook.json",
    "captial_retention_hook.json",
    "captial_renentation_hook.json",
    "capital_renentation_hook.json",
    "capital_rentation_hook.json",
    "retention_hook.json",
    "retention_hooks.json",
    "welfare_hooks.json",
)

LEAD_CAPTURE_CHANNEL_FILE_CANDIDATES: tuple[str, ...] = (
    "lead_capture_channel.json",
)

_POINT_TEXT_FIELDS = (
    "point",
    "sell_point",
    "selling_point",
    "content",
    "text",
    "value",
    "description",
    "name",
    "title",
)
_CATEGORY_FIELDS = ("category", "dimension", "big", "big_category", "type")
_SUBCATEGORY_FIELDS = ("subcategory", "small", "small_category", "tag")
_HOOK_TEXT_FIELDS = (
    "hook",
    "title",
    "name",
    "content",
    "text",
    "point",
    "value",
    "evidence",
    "description",
)
_HOOK_WRAPPER_KEYS = (
    "hooks",
    "result",
    "items",
    "data",
    "retention_hooks",
    "welfare_hooks",
    "capital_retention_hook",
    "capital_retention",
)


def _to_str(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _read_json_any(path: Path) -> Any:
    return read_cache_json(path, default=None)


def _has_payload(value: Any) -> bool:
    if isinstance(value, dict):
        return bool(value)
    if isinstance(value, list):
        return bool(value)
    return _to_str(value) != ""


def load_cache_json_from_candidates(cache_dir: str | Path, filenames: Sequence[str]) -> Any:
    """Return the first parseable cache JSON payload from candidate filenames."""
    base = Path(cache_dir)
    for filename in filenames:
        data = _read_json_any(base / filename)
        if _has_payload(data):
            return data
    return {}


def load_sell_point_doc_compat(cache_dir: str | Path) -> Dict[str, Any]:
    return normalize_sell_point_doc(
        load_cache_json_from_candidates(cache_dir, SELL_POINT_FILE_CANDIDATES)
    )


def load_generic_sell_point_doc_compat(cache_dir: str | Path) -> Dict[str, Any]:
    return normalize_generic_sell_point_doc(
        load_cache_json_from_candidates(cache_dir, SELL_POINT_FILE_CANDIDATES)
    )


def load_capital_retention_hook_doc_compat(cache_dir: str | Path) -> Dict[str, Any]:
    return normalize_capital_retention_hook_doc(
        load_cache_json_from_candidates(cache_dir, CAPITAL_RETENTION_HOOK_FILE_CANDIDATES)
    )


def load_generic_capital_retention_hook_doc_compat(cache_dir: str | Path) -> Dict[str, Any]:
    return normalize_generic_capital_retention_hook_doc(
        load_cache_json_from_candidates(cache_dir, CAPITAL_RETENTION_HOOK_FILE_CANDIDATES)
    )


def load_lead_capture_channel_doc_compat(cache_dir: str | Path) -> Dict[str, Any]:
    return normalize_lead_capture_channel_doc(
        load_cache_json_from_candidates(cache_dir, LEAD_CAPTURE_CHANNEL_FILE_CANDIDATES)
    )


def _first_text(item: Dict[str, Any], fields: Sequence[str]) -> str:
    for field in fields:
        text = _to_str(item.get(field))
        if text:
            return text
    return ""


def _resolve_real_estate_dimension(category: Any) -> str:
    text = _to_str(category)
    if text in REAL_ESTATE_SELL_POINT_DIMENSIONS:
        return text
    if not text:
        return "其他"

    mapping = (
        ("配套价值", ("配套", "学校", "教育", "地铁", "交通", "商业", "医疗", "医院", "公园")),
        ("户型价值", ("户型", "面积", "空间", "采光", "通风", "得房", "精装", "层高", "厨房", "卧室", "阳台", "设计")),
        ("社区价值", ("社区", "园林", "物业", "容积", "品质", "楼栋", "车位", "会所", "规模")),
        ("区位价值", ("区位", "位置", "地段", "板块", "地址", "区域")),
    )
    for dim, tokens in mapping:
        if any(token in text for token in tokens):
            return dim
    return "其他"


def _resolve_generic_dimension(category: Any, point_text: str = "") -> str:
    text = _to_str(category)
    if text in GENERIC_SELL_POINT_DIMENSIONS:
        return text
    probe = f"{text} {point_text}"
    if any(token in probe for token in ("价格", "费用", "优惠", "折扣", "补贴", "权益", "预算", "套餐")):
        return "价格权益"
    if any(token in probe for token in ("体验", "场景", "案例", "效果", "使用", "试用", "到店", "预约")):
        return "体验场景"
    if any(token in probe for token in ("品牌", "口碑", "资质", "认证", "实力", "信任", "品质", "质量")):
        return "品牌口碑"
    if any(token in probe for token in ("售后", "保修", "质保", "服务", "维护", "交付", "保障")):
        return "售后保障"
    if any(token in probe for token in ("活动", "政策", "福利", "礼品", "限时", "名额")):
        return "活动政策"
    return "其他"


def _append_sell_point(
    result: Dict[str, Any],
    *,
    category: Any,
    value: Any,
    subcategory: Any = "",
) -> None:
    text = _to_str(value)
    if not text:
        return

    dim = _resolve_real_estate_dimension(category)
    sub = _to_str(subcategory)
    if not sub and dim != _to_str(category) and _to_str(category):
        sub = _to_str(category)

    if sub:
        bucket = result.get(dim)
        if not isinstance(bucket, dict):
            bucket = {}
            result[dim] = bucket
        values = bucket.setdefault(sub, [])
        if isinstance(values, list) and text not in values:
            values.append(text)
        return

    values = result.get(dim)
    if isinstance(values, dict):
        values = values.setdefault("其他", [])
    elif not isinstance(values, list):
        values = []
        result[dim] = values
    if text not in values:
        values.append(text)


def _append_generic_sell_point(
    result: Dict[str, List[str]],
    *,
    category: Any,
    value: Any,
) -> None:
    text = _to_str(value)
    if not text:
        return
    dim = _resolve_generic_dimension(category, text)
    bucket = result.setdefault(dim, [])
    if text not in bucket:
        bucket.append(text)


def _consume_sell_point_value(
    value: Any,
    result: Dict[str, Any],
    *,
    category_hint: Any = "",
    subcategory_hint: Any = "",
) -> None:
    if isinstance(value, dict):
        text = _first_text(value, _POINT_TEXT_FIELDS)
        if text:
            category = _first_text(value, _CATEGORY_FIELDS) or category_hint
            subcategory = _first_text(value, _SUBCATEGORY_FIELDS) or subcategory_hint
            _append_sell_point(
                result,
                category=category,
                subcategory=subcategory,
                value=text,
            )
            return

        if any(key in value for key in REAL_ESTATE_SELL_POINT_DIMENSIONS):
            for key, nested in value.items():
                _consume_sell_point_value(nested, result, category_hint=key)
            return

        if category_hint:
            for key, nested in value.items():
                _consume_sell_point_value(
                    nested,
                    result,
                    category_hint=category_hint,
                    subcategory_hint=key,
                )
            return

        for _, nested in value.items():
            _consume_sell_point_value(nested, result)
        return

    if isinstance(value, list):
        for item in value:
            _consume_sell_point_value(
                item,
                result,
                category_hint=category_hint,
                subcategory_hint=subcategory_hint,
            )
        return

    _append_sell_point(
        result,
        category=category_hint or "其他",
        subcategory=subcategory_hint,
        value=value,
    )


def _consume_generic_sell_point_value(
    value: Any,
    result: Dict[str, List[str]],
    *,
    category_hint: Any = "",
) -> None:
    if isinstance(value, dict):
        text = _first_text(value, _POINT_TEXT_FIELDS)
        if text:
            category = _first_text(value, _CATEGORY_FIELDS) or category_hint
            _append_generic_sell_point(result, category=category, value=text)
            return

        for key, nested in value.items():
            if key in {"version", "ok", "used_default", "meta"}:
                continue
            _consume_generic_sell_point_value(nested, result, category_hint=key or category_hint)
        return

    if isinstance(value, list):
        for item in value:
            _consume_generic_sell_point_value(item, result, category_hint=category_hint)
        return

    _append_generic_sell_point(result, category=category_hint or "其他", value=value)


def normalize_sell_point_doc(doc: Any) -> Dict[str, Any]:
    """Normalize legacy/new sell-point payloads into a ``{"result": ...}`` doc."""
    payload = doc
    if isinstance(doc, dict):
        for key in ("result", "points", "items", "data", "sell_points", "selling_points"):
            candidate = doc.get(key)
            if _has_payload(candidate):
                payload = candidate
                break

    result: Dict[str, Any] = {}
    # 旧版 sell_point.result 可能是扁平 list。历史 prompt 构建会把这类内容
    # 注入到可消费的地产维度中；这里保留该降级行为，避免卖点落到“其他”后被主
    # prompt 的维度过滤静默丢弃。
    if isinstance(payload, list):
        _consume_sell_point_value(payload, result, category_hint=REAL_ESTATE_SELL_POINT_DIMENSIONS[0])
    else:
        _consume_sell_point_value(payload, result)

    if isinstance(doc, dict):
        normalized = dict(doc)
    else:
        normalized = {}
    normalized["result"] = result
    return normalized


def normalize_generic_sell_point_doc(doc: Any) -> Dict[str, Any]:
    """Normalize sell-point payloads into generic category buckets."""
    payload = doc
    if isinstance(doc, dict):
        for key in ("points", "result", "items", "data", "sell_points", "selling_points"):
            candidate = doc.get(key)
            if _has_payload(candidate):
                payload = candidate
                break

    result: Dict[str, List[str]] = {dim: [] for dim in GENERIC_SELL_POINT_DIMENSIONS}
    _consume_generic_sell_point_value(payload, result)
    result = {key: values for key, values in result.items() if values}

    if isinstance(doc, dict):
        normalized = dict(doc)
    else:
        normalized = {}
    normalized["result"] = result
    return normalized


def _resolve_hook_category(category: Any, hook_text: str = "") -> str:
    text = _to_str(category)
    if text in REAL_ESTATE_HOOK_CATEGORY_ORDER:
        return text
    probe = f"{text} {hook_text}"
    if any(token in probe for token in ("资料", "户型图", "一房一价", "方案", "底价单", "配置表")):
        return "资料权益"
    if any(token in probe for token in ("到访", "看房", "接送", "打车", "报销", "礼盒")):
        return "到访权益"
    if any(token in probe for token in ("成交", "认购", "签约", "家电", "砸金蛋", "成交礼")):
        return "成交权益"
    if any(token in probe for token in ("优惠", "折扣", "特价", "底价", "减免", "抵扣")):
        return "价格优惠"
    return "其他"


def _resolve_generic_hook_category(category: Any, hook_text: str = "") -> str:
    text = _to_str(category)
    if text in GENERIC_HOOK_CATEGORY_ORDER:
        return text
    probe = f"{text} {hook_text}"
    if any(token in probe for token in ("资料", "手册", "清单", "报价", "方案", "详情", "配置表")):
        return "资料权益"
    if any(token in probe for token in ("专属", "咨询", "顾问", "预约", "测评", "定制", "方案")):
        return "专属服务"
    if any(token in probe for token in ("价格", "优惠", "折扣", "特价", "减免", "补贴", "券")):
        return "价格权益"
    if any(token in probe for token in ("活动", "福利", "礼品", "礼盒", "名额", "限时")):
        return "活动权益"
    if any(token in probe for token in ("售后", "保修", "质保", "维护", "保障", "服务")):
        return "售后服务"
    return "其他"


def _append_hook(
    hooks: List[Dict[str, Any]],
    *,
    hook: Any,
    category: Any = "",
    evidence: Any = "",
) -> None:
    hook_text = _to_str(hook) or _to_str(evidence)
    if not hook_text:
        return
    evidence_text = _to_str(evidence) or hook_text
    category_text = _resolve_hook_category(category, hook_text)
    if any(
        item.get("hook") == hook_text
        and item.get("category") == category_text
        and item.get("evidence") == evidence_text
        for item in hooks
    ):
        return
    hooks.append(
        {
            "hook": hook_text,
            "category": category_text,
            "evidence": evidence_text,
        }
    )


def _append_generic_hook(
    hooks: List[Dict[str, Any]],
    *,
    hook: Any,
    category: Any = "",
    evidence: Any = "",
) -> None:
    hook_text = _to_str(hook) or _to_str(evidence)
    if not hook_text:
        return
    evidence_text = _to_str(evidence) or hook_text
    category_text = _resolve_generic_hook_category(category, hook_text)
    if any(
        item.get("hook") == hook_text
        and item.get("category") == category_text
        and item.get("evidence") == evidence_text
        for item in hooks
    ):
        return
    hooks.append(
        {
            "hook": hook_text,
            "category": category_text,
            "evidence": evidence_text,
        }
    )


def _consume_hook_value(value: Any, hooks: List[Dict[str, Any]], *, category_hint: Any = "") -> None:
    if isinstance(value, dict):
        if any(key in value for key in _HOOK_TEXT_FIELDS):
            hook_text = _first_text(value, _HOOK_TEXT_FIELDS)
            category = _first_text(value, _CATEGORY_FIELDS) or category_hint
            evidence = _to_str(value.get("evidence")) or _to_str(value.get("content"))
            _append_hook(hooks, hook=hook_text, category=category, evidence=evidence)
            return

        for key in _HOOK_WRAPPER_KEYS:
            candidate = value.get(key)
            if _has_payload(candidate):
                _consume_hook_value(candidate, hooks, category_hint=category_hint)
                return

        for key, nested in value.items():
            if key in {"version", "ok", "used_default", "meta"}:
                continue
            _consume_hook_value(nested, hooks, category_hint=key)
        return

    if isinstance(value, list):
        for item in value:
            _consume_hook_value(item, hooks, category_hint=category_hint)
        return

    _append_hook(hooks, hook=value, category=category_hint)


def _consume_generic_hook_value(value: Any, hooks: List[Dict[str, Any]], *, category_hint: Any = "") -> None:
    if isinstance(value, dict):
        if any(key in value for key in _HOOK_TEXT_FIELDS):
            hook_text = _first_text(value, _HOOK_TEXT_FIELDS)
            category = _first_text(value, _CATEGORY_FIELDS) or category_hint
            evidence = _to_str(value.get("evidence")) or _to_str(value.get("content"))
            _append_generic_hook(hooks, hook=hook_text, category=category, evidence=evidence)
            return

        for key in _HOOK_WRAPPER_KEYS:
            candidate = value.get(key)
            if _has_payload(candidate):
                _consume_generic_hook_value(candidate, hooks, category_hint=category_hint)
                return

        for key, nested in value.items():
            if key in {"version", "ok", "used_default", "meta"}:
                continue
            _consume_generic_hook_value(nested, hooks, category_hint=key)
        return

    if isinstance(value, list):
        for item in value:
            _consume_generic_hook_value(item, hooks, category_hint=category_hint)
        return

    _append_generic_hook(hooks, hook=value, category=category_hint)


def normalize_capital_retention_hook_doc(doc: Any) -> Dict[str, Any]:
    """Normalize legacy/new retention-hook payloads into a ``{"hooks": [...]}`` doc."""
    hooks: List[Dict[str, Any]] = []
    _consume_hook_value(doc, hooks)

    if isinstance(doc, dict):
        normalized = dict(doc)
    else:
        normalized = {}
    normalized["hooks"] = hooks
    return normalized


def normalize_generic_capital_retention_hook_doc(doc: Any) -> Dict[str, Any]:
    """Normalize retention-hook payloads into generic hook categories."""
    hooks: List[Dict[str, Any]] = []
    _consume_generic_hook_value(doc, hooks)

    if isinstance(doc, dict):
        normalized = dict(doc)
    else:
        normalized = {}
    normalized["hooks"] = hooks
    return normalized


def normalize_lead_capture_channel_doc(doc: Any) -> Dict[str, Any]:
    channels_raw: Any
    if isinstance(doc, dict):
        channels_raw = doc.get("channels")
    elif isinstance(doc, list):
        channels_raw = doc
    else:
        channels_raw = []

    channels: List[Dict[str, Any]] = []
    seen_channel_labels: set[tuple[str, str]] = set()
    if isinstance(channels_raw, list):
        for item in channels_raw:
            if isinstance(item, dict):
                channel_id = normalize_lead_capture_channel_id(
                    item.get("id") or item.get("label") or item.get("name")
                )
                label = item.get("label") or item.get("name")
                evidence = item.get("evidence") or item.get("text") or item.get("content")
                source_key = item.get("source_key")
                source_keys = item.get("source_keys")
            else:
                channel_id = normalize_lead_capture_channel_id(item)
                label = item
                evidence = ""
                source_key = ""
                source_keys = None
            if not channel_id:
                continue
            normalized_item = build_lead_capture_channel_item(
                channel_id,
                label=label,
                evidence=evidence,
                source_key=source_key,
                source_keys=source_keys,
            )
            if normalized_item:
                dedupe_key = (
                    str(normalized_item.get("id") or "").strip(),
                    str(normalized_item.get("label") or "").strip(),
                )
                if dedupe_key in seen_channel_labels:
                    continue
                seen_channel_labels.add(dedupe_key)
                channels.append(normalized_item)

    if isinstance(doc, dict):
        normalized = dict(doc)
    else:
        normalized = {}
    normalized["channels"] = channels
    if not isinstance(normalized.get("enabled"), bool):
        normalized["enabled"] = bool(channels)
    else:
        normalized["enabled"] = bool(normalized.get("enabled")) and bool(channels)
    normalized.setdefault("version", 1)
    normalized.setdefault("ok", True)
    meta = normalized.get("meta")
    if not isinstance(meta, dict):
        meta = {}
    normalized["meta"] = meta
    for item in normalized["channels"]:
        item.setdefault("label", get_lead_capture_channel_label(item.get("id")))
        item.setdefault("channel_type", get_lead_capture_channel_type(item.get("id")))
    return normalized


__all__ = [
    "CAPITAL_RETENTION_HOOK_FILE_CANDIDATES",
    "GENERIC_HOOK_CATEGORY_ORDER",
    "LEAD_CAPTURE_CHANNEL_FILE_CANDIDATES",
    "GENERIC_SELL_POINT_DIMENSIONS",
    "REAL_ESTATE_HOOK_CATEGORY_ORDER",
    "REAL_ESTATE_SELL_POINT_DIMENSIONS",
    "SELL_POINT_FILE_CANDIDATES",
    "load_cache_json_from_candidates",
    "load_capital_retention_hook_doc_compat",
    "load_lead_capture_channel_doc_compat",
    "load_generic_capital_retention_hook_doc_compat",
    "load_generic_sell_point_doc_compat",
    "load_sell_point_doc_compat",
    "normalize_capital_retention_hook_doc",
    "normalize_generic_capital_retention_hook_doc",
    "normalize_lead_capture_channel_doc",
    "normalize_generic_sell_point_doc",
    "normalize_sell_point_doc",
]
