from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Optional

_MAX_GOODS_FOLLOWUP_ITEMS = 3
_MAX_DETAIL_SUMMARY_CHARS = 96
_MAX_LABEL_CHARS = 24
_MAX_OPTION_TEXT_CHARS = 20
_COUPON_HISTORY_SCAN_LIMIT = 6

_FEATURE_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("权益内容", ("权益", "优惠", "抵扣", "补贴", "礼包", "赠送", "专属")),
    ("适用范围", ("适用", "仅限", "车型", "对象", "范围", "适合")),
    ("使用规则", ("使用规则", "有效期", "核销", "限用", "购买", "领取", "到店")),
    ("价格库存", ("价格", "售价", "原价", "库存", "份", "金额")),
    ("服务保障", ("服务", "保障", "售后", "质保", "预约")),
)

_COUPON_DETAIL_MODULES = ("商品名称", "团购详情", "图片详情", "购买须知")
# 商品链路的追问不是泛泛追卖点，而是帮助用户完成“选券/下单”决策；
# 这里按产品给出的优先级，把可从券详情中稳定抽取的方向整理成结构化候选。
_COUPON_PRIORITY_SPECS: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    (
        "applicable_object",
        "适用对象",
        ("适用车型", "适用范围", "参与车型", "车型", "适用对象", "适用人群", "仅限"),
        "您具体看哪款车型或哪类权益？我帮您确认这张券是不是适用。",
    ),
    (
        "store_city",
        "门店/城市",
        ("门店", "城市", "经销商", "到店", "本店", "授权店", "适用门店"),
        "您准备在哪个城市或哪家店用？我给您说得更准。",
    ),
    (
        "usage_time",
        "使用时间",
        ("有效期", "活动时间", "使用时间", "预约", "提前", "核销时间", "到期", "日期"),
        "您是近期就用，还是先拍下来囤着？",
    ),
    (
        "core_concern",
        "核心顾虑",
        ("核销", "退款", "退回", "额外费用", "不可叠加", "不同享", "限制", "须知", "兑现"),
        "您主要担心不能核销，还是担心到店有额外费用？",
    ),
    (
        "goods_preference",
        "商品偏好",
        ("权益", "优惠", "抵扣", "膨胀", "补贴", "礼包", "服务", "保养", "价格", "金额", "团购"),
        "您更关注价格优惠、权益内容，还是到店服务？",
    ),
)

_COUPON_FOLLOWUP_DETECTION_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "applicable_object",
        (
            "适用哪些车型",
            "适用什么车型",
            "适用哪些车",
            "适用什么车",
            "适用哪些车系",
            "适用什么车系",
            "适用车型",
            "适用车系",
            "适用哪些对象",
            "适用什么对象",
            "适用对象",
            "适用范围",
            "能不能用",
            "可以用",
            "哪款车型",
            "哪款车系",
            "豹款还是虎款",
            "虎款还是豹款",
        ),
    ),
    (
        "store_city",
        ("哪个城市", "什么城市", "哪家店", "哪家门店", "门店", "城市", "经销商", "到店", "在哪用", "哪里用"),
    ),
    (
        "usage_time",
        ("有效期", "活动时间", "使用时间", "到期", "几号", "多久", "什么时候", "预约", "提前几天"),
    ),
    (
        "core_concern",
        ("套路", "退款", "可以退", "能退", "退不退", "附加条件", "额外费用", "不同享", "不可叠加", "限制", "核销"),
    ),
    (
        "goods_preference",
        ("更关注", "更看重", "价格优惠", "权益内容", "到店服务", "哪个好", "选哪个", "偏好"),
    ),
)

_COUPON_INTRO_SCOPE_QUESTION_HINTS = (
    "有什么券",
    "有什么优惠",
    "有什么权益",
    "有什么活动",
    "哪些券",
    "什么券",
    "直播间有什么",
    "直播间券",
    "直播间优惠",
    "直播间权益",
)

_OPTION_TEXT_SECTION_PRIORITY = ("图片详情", "团购详情", "商品名称", "购买须知")
_OPTION_TEXT_KEYWORDS = (
    "膨胀金",
    "抵扣",
    "优惠",
    "补贴",
    "礼包",
    "保养",
    "试驾",
    "权益",
    "服务",
    "套餐",
    "代金",
    "检测",
    "预约",
    "核销",
    "到店",
)
_OPTION_TEXT_STRONG_PATTERN = re.compile(
    r"(\d{2,6}\s*元.{0,10}(?:抵|减|补|送|兑|锁)|"
    r"(?:膨胀金|抵扣|优惠|补贴|礼包|保养|试驾|权益|服务|套餐|代金|检测).{0,12}\d{0,6}\s*元|"
    r"\d{2,6}\s*元)"
)
_OPTION_TEXT_SPLIT_PATTERN = re.compile(r"[；;。！？!?，,\n]+")

def _norm_text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _compact_text(value: Any) -> str:
    text = _norm_text(value)
    return re.sub(r"\s+", " ", text).strip()


def _clip_text(value: Any, max_chars: int) -> str:
    text = _compact_text(value)
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


def _normalize_item_number(value: Any) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, float) and value.is_integer():
        number = int(value)
        return number if number > 0 else None
    text = _norm_text(value)
    if text.isdigit():
        number = int(text)
        return number if number > 0 else None
    return None


def _safe_json_loads(value: Any) -> Any:
    text = _norm_text(value)
    if not text:
        return None
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


def _iter_product_entries(goods_item: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    data = goods_item.get("data") if isinstance(goods_item.get("data"), dict) else goods_item
    products = data.get("products") if isinstance(data, dict) else None
    if not isinstance(products, list):
        return []
    return [item for item in products if isinstance(item, dict)]


def _commodity_names(sku: Dict[str, Any]) -> List[str]:
    attr_map = sku.get("attr_key_value_map") if isinstance(sku.get("attr_key_value_map"), dict) else {}
    commodity = _safe_json_loads(attr_map.get("commodity"))
    names: List[str] = []
    if not isinstance(commodity, list):
        return names
    for group in commodity:
        if not isinstance(group, dict):
            continue
        group_name = _compact_text(group.get("group_name"))
        if group_name and group_name not in names:
            names.append(group_name)
        for item in group.get("item_list") or []:
            if not isinstance(item, dict):
                continue
            name = _compact_text(item.get("name"))
            if name and name not in names:
                names.append(name)
    return names


def _amount_text(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return ""
    if isinstance(value, (int, float)):
        return str(int(value)) if float(value).is_integer() else str(value)
    return _compact_text(value)


def _raw_product_to_goods(product_entry: Dict[str, Any], *, fallback_item_number: Any = None) -> Dict[str, Any]:
    product = product_entry.get("product") if isinstance(product_entry.get("product"), dict) else {}
    sku = product_entry.get("sku") if isinstance(product_entry.get("sku"), dict) else {}
    attr_map = product.get("attr_key_value_map") if isinstance(product.get("attr_key_value_map"), dict) else {}
    stock = sku.get("stock") if isinstance(sku.get("stock"), dict) else {}

    goods_id = (
        _compact_text(product.get("product_id"))
        or _compact_text(product_entry.get("product_id"))
        or _compact_text(sku.get("sku_id"))
    )
    label = _compact_text(product.get("product_name")) or _compact_text(sku.get("sku_name")) or goods_id
    if not (goods_id or label):
        return {}

    detail_parts = [
        f"商品名称：{label}" if label else "",
        f"分类：{_compact_text(product.get('category_full_name'))}" if product.get("category_full_name") else "",
        _compact_text(attr_map.get("groupon_supplementary_instruction")),
        f"原价：{_amount_text(sku.get('origin_amount'))}" if sku.get("origin_amount") is not None else "",
        f"售价：{_amount_text(sku.get('actual_amount'))}" if sku.get("actual_amount") is not None else "",
        f"库存：{_amount_text(stock.get('stock_qty'))}" if stock.get("stock_qty") is not None else "",
    ]
    commodities = _commodity_names(sku)
    if commodities:
        detail_parts.append("权益：" + "、".join(commodities[:3]))
    detail = "；".join(part for part in detail_parts if part)
    return {
        "goods_id": goods_id,
        "item_number": _normalize_item_number(fallback_item_number),
        "label": _clip_text(label, _MAX_LABEL_CHARS),
        "detail": detail,
    }


def _extract_label_from_detail(detail: str, fallback: str = "") -> str:
    patterns = (
        r"商品名称\s*[：:]?\s*(.+?)(?=\s*(?:团购详情|图片详情|购买须知)\s*[：:]?|[，。；\n]|$)",
        r"商品\d+[：:]\s*(?:本次解析的商品为|这款商品为)?([^，。；\n]{2,30})",
        r"(?:本次解析的商品为|这款商品为|商品为|商品名称[:：]|SKU名称为|SKU名称是)([^，。；\n]{2,30})",
    )
    for pattern in patterns:
        match = re.search(pattern, detail)
        if match:
            label = _compact_text(match.group(1))
            if label:
                return _clip_text(label, _MAX_LABEL_CHARS)
    return _clip_text(fallback, _MAX_LABEL_CHARS)


def _fallback_goods_label(item_number: Any) -> str:
    normalized = _normalize_item_number(item_number)
    if normalized is None:
        return ""
    return f"{normalized}号链接"


def _normalize_goods_item(
    item: Any,
    *,
    fallback_item_number: Any = None,
    fallback_detail: Any = "",
) -> List[Dict[str, Any]]:
    if not isinstance(item, dict):
        return []

    direct_goods_id = _compact_text(item.get("goods_id") or item.get("product_id") or item.get("matched_goods_id"))
    direct_detail = _compact_text(item.get("detail") or item.get("description") or item.get("goods_detail"))
    direct_label = _compact_text(
        item.get("label") or item.get("name") or item.get("title") or item.get("goods_name")
    )
    item_number = _normalize_item_number(item.get("item_number"))
    if item_number is None:
        item_number = _normalize_item_number(fallback_item_number)
    if direct_goods_id or direct_detail or direct_label:
        normalized_detail = direct_detail or _compact_text(fallback_detail)
        label = direct_label or _extract_label_from_detail(
            normalized_detail,
            _fallback_goods_label(item_number) or direct_goods_id,
        )
        return [
            {
                "goods_id": direct_goods_id,
                "item_number": item_number,
                "label": label,
                "detail": normalized_detail,
            }
        ]

    result: List[Dict[str, Any]] = []
    for product_entry in _iter_product_entries(item):
        normalized = _raw_product_to_goods(product_entry, fallback_item_number=fallback_item_number)
        if normalized:
            result.append(normalized)
    return result


def _goods_from_current_context(current_goods_context: Any) -> List[Dict[str, Any]]:
    if not isinstance(current_goods_context, dict):
        return []
    goods = current_goods_context.get("goods")
    if not isinstance(goods, list):
        return []
    content_detail = _compact_text(current_goods_context.get("content")) if len(goods) == 1 else ""
    result: List[Dict[str, Any]] = []
    for item in goods:
        result.extend(_normalize_goods_item(item, fallback_detail=content_detail))
    return result


def _goods_from_goods_info(goods_info: Any) -> List[Dict[str, Any]]:
    if not isinstance(goods_info, list):
        return []
    result: List[Dict[str, Any]] = []
    for index, item in enumerate(goods_info, start=1):
        result.extend(_normalize_goods_item(item, fallback_item_number=index))
    return result


def _merge_goods(primary: List[Dict[str, Any]], secondary: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []
    index_by_id: Dict[str, int] = {}
    for item in primary + secondary:
        goods_id = _compact_text(item.get("goods_id"))
        label = _compact_text(item.get("label"))
        detail = _compact_text(item.get("detail"))
        if not (goods_id or label or detail):
            continue
        payload = {
            "goods_id": goods_id,
            "item_number": _normalize_item_number(item.get("item_number")),
            "label": _clip_text(
                label
                or _extract_label_from_detail(
                    detail,
                    _fallback_goods_label(item.get("item_number")) or goods_id,
                ),
                _MAX_LABEL_CHARS,
            ),
            "detail": detail,
        }
        if goods_id and goods_id in index_by_id:
            existing = merged[index_by_id[goods_id]]
            # 当前话术通常带 item_number，全量商品通常带 detail；两边互补。
            if existing.get("item_number") is None and payload.get("item_number") is not None:
                existing["item_number"] = payload["item_number"]
            if not existing.get("label") and payload.get("label"):
                existing["label"] = payload["label"]
            if not existing.get("detail") and payload.get("detail"):
                existing["detail"] = payload["detail"]
            continue
        if goods_id:
            index_by_id[goods_id] = len(merged)
        merged.append(payload)
    return merged


def _sort_goods_by_item_number(goods: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """按直播间真实链接序号排序；无有效序号的候选保持在已编号券之后。"""
    return sorted(
        goods,
        key=lambda item: (
            item.get("item_number") is None,
            item.get("item_number") if item.get("item_number") is not None else 0,
        ),
    )


def _feature_words_from_detail(detail: str) -> List[str]:
    compact = _compact_text(detail)
    if not compact:
        return []
    words: List[str] = []
    for feature, keywords in _FEATURE_PATTERNS:
        if any(keyword in compact for keyword in keywords):
            words.append(feature)
    return words[:3]


def _extract_coupon_sections(detail: str) -> Dict[str, str]:
    text = _norm_text(detail)
    if not text:
        return {}

    # compressed.json 中的新券详情由 LLM 解析成四个模块；
    # 这里保留模块边界，后续追问只使用这些真实内容作证据。
    marker_pattern = r"(商品名称|团购详情|图片详情|购买须知)\s*[：:]?"
    matches = list(re.finditer(marker_pattern, text))
    sections: Dict[str, str] = {}
    for index, match in enumerate(matches):
        marker = match.group(1)
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        content = _compact_text(text[start:end])
        if content:
            sections[marker] = content
    return sections


def _clean_option_text(value: Any) -> str:
    text = _compact_text(value)
    if not text:
        return ""
    text = re.sub(r"^(商品名称|团购详情|图片详情|购买须知)\s*[：:]?", "", text)
    text = re.sub(r"^(适用于|适用|仅限|参与车型为|参与车型|车型为|活动内容为)", "", text)
    text = re.sub(r"^(可享|可用|包含|享受)", "", text)
    text = text.strip("：:，,；;。！!？? ")
    return _clip_text(text, _MAX_OPTION_TEXT_CHARS)


def _option_text_candidates(detail: str, *, fallback_label: str = "") -> List[Dict[str, str]]:
    sections = _extract_coupon_sections(detail)
    candidates: List[Dict[str, str]] = []
    seen_texts: set[str] = set()

    def add_candidate(text: Any, *, source: str, strong: bool) -> None:
        cleaned = _clean_option_text(text)
        if not cleaned or cleaned in seen_texts:
            return
        if len(cleaned) < 2:
            return
        seen_texts.add(cleaned)
        candidates.append(
            {
                "text": cleaned,
                "source": source,
                "strong": "true" if strong else "false",
            }
        )

    def add_candidates_from_text(text: str, *, source: str) -> None:
        strong_segments: List[str] = []
        normal_segments: List[str] = []
        for raw_segment in _OPTION_TEXT_SPLIT_PATTERN.split(text):
            segment = _compact_text(raw_segment)
            if not segment:
                continue
            if _OPTION_TEXT_STRONG_PATTERN.search(segment) or any(
                keyword in segment for keyword in _OPTION_TEXT_KEYWORDS
            ):
                strong_segments.append(segment)
            else:
                normal_segments.append(segment)
        for segment in strong_segments:
            add_candidate(segment, source=source, strong=True)
        for segment in normal_segments[:2]:
            add_candidate(segment, source=source, strong=False)
        add_candidate(text, source=source, strong=bool(_OPTION_TEXT_STRONG_PATTERN.search(text)))

    for section_name in _OPTION_TEXT_SECTION_PRIORITY:
        section_text = _compact_text(sections.get(section_name))
        if not section_text:
            continue
        add_candidates_from_text(section_text, source=section_name)

    if detail and not sections:
        add_candidates_from_text(detail, source="detail")
    if fallback_label:
        add_candidate(fallback_label, source="label", strong=bool(_OPTION_TEXT_STRONG_PATTERN.search(fallback_label)))
    if not candidates:
        add_candidate(detail, source="detail", strong=False)
    return candidates


def _normalize_option_key(text: Any) -> str:
    compact = _compact_text(text)
    return re.sub(r"[\s：:，,；;。！!？?（）()、]+", "", compact)


def _select_goods_pool_option_payloads(goods_items: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    candidate_groups = [
        _option_text_candidates(_compact_text(item.get("detail")), fallback_label=_compact_text(item.get("label")))
        for item in goods_items
    ]
    candidate_counts: Dict[str, int] = {}
    for candidates in candidate_groups:
        seen_keys: set[str] = set()
        for candidate in candidates:
            key = _normalize_option_key(candidate.get("text"))
            if not key or key in seen_keys:
                continue
            seen_keys.add(key)
            candidate_counts[key] = candidate_counts.get(key, 0) + 1

    selected_payloads: List[Dict[str, str]] = []
    for candidates in candidate_groups:
        selected = {}
        for candidate in candidates:
            key = _normalize_option_key(candidate.get("text"))
            if not key:
                continue
            if candidate_counts.get(key) == 1 and candidate.get("strong") == "true":
                selected = candidate
                break
        if not selected:
            for candidate in candidates:
                key = _normalize_option_key(candidate.get("text"))
                if key and candidate_counts.get(key) == 1:
                    selected = candidate
                    break
        if not selected and candidates:
            selected = candidates[0]
        selected_payloads.append(selected)
    return selected_payloads


def _detect_coupon_modules(detail: str, sections: Dict[str, str]) -> List[str]:
    modules: List[str] = []
    for module in _COUPON_DETAIL_MODULES:
        if sections.get(module) or re.search(rf"{module}\s*[：:]?", detail):
            modules.append(module)
    refund_tags = _refund_tags_from_detail(detail)
    if refund_tags:
        # 退款信息可能在图片详情或购买须知里，不一定有独立模块。
        modules.append("退款规则")
    return modules


def _refund_tags_from_detail(detail: str) -> List[str]:
    compact = _compact_text(detail)
    tags: List[str] = []
    # 只抽取券详情里已有的退款承诺，避免 Prompt 后续虚构“随时退/过期退”。
    refund_patterns = (
        ("随时退", ("随时退", "未核销主动退款", "主动退款", "申请退款")),
        ("过期退", ("过期退", "未核销自动退款", "自动退款", "未核销.*原路退回")),
        ("核销后不退", ("一经核销不予退款", "核销后不予退款", "核销.*不予退款")),
    )
    for label, patterns in refund_patterns:
        if any(re.search(pattern, compact) for pattern in patterns):
            tags.append(label)
    return tags


def _question_like_segments(text: Any) -> List[str]:
    compact = _compact_text(text)
    if not compact:
        return []
    segments = [_compact_text(item) for item in re.findall(r"[^？?]*[？?]", compact) if _compact_text(item)]
    if segments:
        return segments
    fallback_segments: List[str] = []
    for item in re.split(r"[。！!；;\n]", compact):
        clause = _compact_text(item)
        if clause and re.search(r"(吗|么|呢|呀|啊)$", clause):
            fallback_segments.append(clause)
    return fallback_segments


def _detect_coupon_followup_type_from_text(text: Any, *, question_like_only: bool = False) -> str:
    compact = _compact_text(text)
    if not compact:
        return ""
    segments = _question_like_segments(compact) if question_like_only else [compact]
    if not segments:
        return ""
    for segment in segments:
        for priority_type, _label, _keywords, question_direction in _COUPON_PRIORITY_SPECS:
            if question_direction and question_direction in segment:
                return priority_type
        for priority_type, hints in _COUPON_FOLLOWUP_DETECTION_HINTS:
            if any(hint in segment for hint in hints):
                return priority_type
    return ""


def _coupon_intro_requires_scope_answer(text: Any) -> bool:
    compact = re.sub(r"\s+", "", _norm_text(text))
    if not compact:
        return False
    return any(hint in compact for hint in _COUPON_INTRO_SCOPE_QUESTION_HINTS)


def _recent_coupon_followup_types(conversation_messages: Any) -> List[str]:
    if not isinstance(conversation_messages, list):
        return []
    recent_types: List[str] = []
    assistant_count = 0
    for item in reversed(conversation_messages):
        if not isinstance(item, dict):
            continue
        if _norm_text(item.get("role")).lower() != "assistant":
            continue
        assistant_count += 1
        detected_type = _detect_coupon_followup_type_from_text(
            item.get("content"),
            question_like_only=True,
        )
        if detected_type and detected_type not in recent_types:
            recent_types.append(detected_type)
        if assistant_count >= _COUPON_HISTORY_SCAN_LIMIT:
            break
    return recent_types


def _reorder_coupon_priority(
    priority: List[Dict[str, str]],
    *,
    selected_type: str,
) -> List[Dict[str, str]]:
    if not priority or not selected_type:
        return list(priority)
    selected_items = [item for item in priority if _norm_text(item.get("type")) == selected_type]
    remaining_items = [item for item in priority if _norm_text(item.get("type")) != selected_type]
    return selected_items + remaining_items


def _select_coupon_priority_item(
    priority: List[Dict[str, str]],
    *,
    latest_user_text: Any = "",
    conversation_messages: Any = None,
) -> Dict[str, Any]:
    if not priority:
        return {
            "selected_item": {},
            "reordered_priority": [],
            "selection_reason": "empty_priority",
            "recent_followup_types": [],
            "current_user_topic_type": "",
            "suppressed_followup_types": [],
            "scope_answered_by_current_question": False,
        }

    recent_followup_types = _recent_coupon_followup_types(conversation_messages)
    current_user_topic_type = _detect_coupon_followup_type_from_text(latest_user_text)
    scope_answered_by_current_question = _coupon_intro_requires_scope_answer(latest_user_text)
    suppressed_followup_types: List[str] = []
    suppression_candidates = recent_followup_types + ([current_user_topic_type] if current_user_topic_type else [])
    if scope_answered_by_current_question:
        suppression_candidates.append("applicable_object")
    for item_type in suppression_candidates:
        if item_type and item_type not in suppressed_followup_types:
            suppressed_followup_types.append(item_type)

    selected_item: Dict[str, str] = {}
    selection_reason = "priority_first_available"
    for item in priority:
        item_type = _norm_text(item.get("type"))
        if item_type and item_type not in suppressed_followup_types:
            selected_item = item
            selection_reason = "skip_recent_and_current_topic"
            break
    if not selected_item and current_user_topic_type:
        for item in priority:
            item_type = _norm_text(item.get("type"))
            if item_type != current_user_topic_type:
                selected_item = item
                selection_reason = "skip_current_topic_only"
                break
    if not selected_item and recent_followup_types:
        for item in priority:
            item_type = _norm_text(item.get("type"))
            if item_type not in recent_followup_types:
                selected_item = item
                selection_reason = "skip_recent_topic_only"
                break
    if not selected_item:
        selected_item = priority[0]
        selection_reason = "priority_fallback"

    selected_type = _norm_text(selected_item.get("type"))
    return {
        "selected_item": selected_item,
        "reordered_priority": _reorder_coupon_priority(priority, selected_type=selected_type),
        "selection_reason": selection_reason,
        "recent_followup_types": recent_followup_types,
        "current_user_topic_type": current_user_topic_type,
        "suppressed_followup_types": suppressed_followup_types,
        "scope_answered_by_current_question": scope_answered_by_current_question,
    }


def _section_evidence(sections: Dict[str, str], keywords: tuple[str, ...], detail: str) -> str:
    # 证据优先取结构化模块，便于主模型知道追问方向来自哪段券详情。
    for section_name in ("团购详情", "购买须知", "图片详情", "商品名称"):
        section_text = sections.get(section_name, "")
        if not section_text:
            continue
        if any(keyword in section_text for keyword in keywords):
            return _clip_text(section_text, 48)
    return _clip_text(detail, 48)


def _build_coupon_followup_priority(
    detail: str,
) -> List[Dict[str, str]]:
    compact = _compact_text(detail)
    sections = _extract_coupon_sections(detail)
    priority: List[Dict[str, str]] = []
    for priority_type, label, keywords, question_direction in _COUPON_PRIORITY_SPECS:
        if not compact or not any(keyword in compact for keyword in keywords):
            continue
        priority.append(
            {
                "type": priority_type,
                "label": label,
                "question_direction": question_direction,
                "evidence": _section_evidence(sections, keywords, compact),
            }
        )

    if not priority and compact:
        # 历史缓存可能没有四模块结构，至少给一个“商品偏好”兜底方向。
        priority.append(
            {
                "type": "goods_preference",
                "label": "商品偏好",
                "question_direction": "您更关注价格优惠、权益内容，还是到店服务？",
                "evidence": _clip_text(compact, 48),
            }
        )
    return priority[:6]


def _coupon_context_from_detail(detail: str) -> Dict[str, Any]:
    # 汇总给第11.6节使用：Prompt 读这些字段即可生成券追问，不再临场猜商品维度。
    sections = _extract_coupon_sections(detail)
    priority = _build_coupon_followup_priority(detail)
    labels = [item["label"] for item in priority if item.get("label")]
    return {
        "modules": _detect_coupon_modules(detail, sections),
        "refund_tags": _refund_tags_from_detail(detail),
        "followup_priority": priority,
        "followup_labels": labels[:3],
    }


def _prompt_goods_item(item: Dict[str, Any], *, display_index: int) -> Dict[str, Any]:
    detail = _compact_text(item.get("detail"))
    fallback_label = _fallback_goods_label(item.get("item_number"))
    payload: Dict[str, Any] = {
        "goods_id": _compact_text(item.get("goods_id")),
        "display_index": display_index,
        "label": _clip_text(
            item.get("label") or fallback_label or item.get("goods_id") or f"商品{display_index}",
            _MAX_LABEL_CHARS,
        ),
        "detail_summary": _clip_text(detail, _MAX_DETAIL_SUMMARY_CHARS),
    }
    item_number = _normalize_item_number(item.get("item_number"))
    if item_number is not None:
        payload["item_number"] = item_number
    coupon_context = _coupon_context_from_detail(detail)
    if coupon_context.get("modules"):
        payload["coupon_modules"] = coupon_context["modules"]
    if coupon_context.get("refund_tags"):
        payload["refund_tags"] = coupon_context["refund_tags"]
    if coupon_context.get("followup_labels"):
        payload["coupon_followup_labels"] = coupon_context["followup_labels"]
    return payload


def build_goods_followup_strategy(
    *,
    goods_info: Any = None,
    current_goods_context: Any = None,
    latest_user_text: Any = "",
    conversation_messages: Any = None,
) -> Dict[str, Any]:
    """为商品链路生成追问候选。

    这里不判断本轮是否必须追问，只负责把“选哪张券/追哪个下单决策点”
    整理成主 Prompt 可直接消费的结构化参数。
    """
    current_goods = _goods_from_current_context(current_goods_context)
    all_goods = _sort_goods_by_item_number(
        _merge_goods(current_goods, _goods_from_goods_info(goods_info))
    )
    source = "none"
    if current_goods and goods_info:
        source = "current_goods_context+goods_info"
    elif current_goods:
        source = "current_goods_context"
    elif goods_info:
        source = "goods_info"

    if len(all_goods) >= 2:
        source_goods_items = all_goods[:_MAX_GOODS_FOLLOWUP_ITEMS]
        goods_items = [
            _prompt_goods_item(item, display_index=index)
            for index, item in enumerate(source_goods_items, start=1)
        ]
        option_payloads = _select_goods_pool_option_payloads(source_goods_items)
        for goods_item, option_payload in zip(goods_items, option_payloads):
            option_text = _compact_text(option_payload.get("text"))
            if option_text:
                goods_item["option_text"] = option_text
            option_source = _compact_text(option_payload.get("source"))
            if option_source:
                goods_item["option_text_source"] = option_source
        # 多商品时合并前3个候选的券详情，只用于抽取公共追问方向和模块信号。
        joined_detail = " ".join(_compact_text(item.get("detail")) for item in all_goods[:_MAX_GOODS_FOLLOWUP_ITEMS])
        coupon_context = _coupon_context_from_detail(joined_detail)
        coupon_followup_priority = _build_coupon_followup_priority(joined_detail)
        return {
            "mode": "goods_pool",
            "source": source,
            "reason": "multiple_goods_candidates_differentiator_followup",
            # 追问只展示前三个候选，但总览答复仍须知道实际商品总数，避免误报“只有3张券”。
            "total_goods_count": len(all_goods),
            "shown_goods_count": len(goods_items),
            "has_more_goods": len(all_goods) > len(goods_items),
            "followup_enabled": True,
            "link_choice_followup_enabled": False,
            "link_choice_followup_disabled_reason": "goods_pool_link_choice_followup_disabled",
            "goods_followup_items": goods_items,
            "goods_ids": [item["goods_id"] for item in goods_items if item.get("goods_id")],
            "selected_goods": {},
            "goods_feature_words": [],
            "coupon_modules": coupon_context["modules"],
            "refund_tags": coupon_context["refund_tags"],
            "coupon_followup_priority": coupon_followup_priority,
        }

    if len(all_goods) == 1:
        selected = _prompt_goods_item(all_goods[0], display_index=1)
        detail = _compact_text(all_goods[0].get("detail", ""))
        coupon_context = _coupon_context_from_detail(detail)
        selection = _select_coupon_priority_item(
            coupon_context["followup_priority"],
            latest_user_text=latest_user_text,
            conversation_messages=conversation_messages,
        )
        reordered_priority = selection["reordered_priority"]
        # 商品链路优先输出“选券/下单”相关追问维度；旧版权益/规则标签作为兜底，兼容历史缓存。
        feature_words = [item["label"] for item in reordered_priority if item.get("label")] or _feature_words_from_detail(detail)
        if feature_words and reordered_priority:
            selected_item = selection["selected_item"] if isinstance(selection.get("selected_item"), dict) else {}
            return {
                "mode": "single_goods_feature",
                "source": source,
                "reason": "single_goods_candidate",
                "goods_followup_items": [],
                "goods_ids": [selected["goods_id"]] if selected.get("goods_id") else [],
                "selected_goods": selected,
                "goods_feature_words": feature_words,
                "selected_feature": _norm_text(selected_item.get("label")) or feature_words[0],
                "selected_followup_type": _norm_text(selected_item.get("type")),
                "selection_reason": _norm_text(selection.get("selection_reason")),
                "recent_assistant_followup_types": list(selection.get("recent_followup_types") or []),
                "current_user_topic_type": _norm_text(selection.get("current_user_topic_type")),
                "suppressed_followup_types": list(selection.get("suppressed_followup_types") or []),
                "scope_answered_by_current_question": bool(selection.get("scope_answered_by_current_question")),
                "coupon_modules": coupon_context["modules"],
                "refund_tags": coupon_context["refund_tags"],
                "coupon_followup_priority": reordered_priority,
            }

    return {
        "mode": "disabled",
        "source": source,
        "reason": "insufficient_goods_candidates",
        "goods_followup_items": [],
        "goods_ids": [],
        "selected_goods": {},
        "goods_feature_words": [],
        "coupon_modules": [],
        "refund_tags": [],
        "coupon_followup_priority": [],
    }


__all__ = ["build_goods_followup_strategy"]
