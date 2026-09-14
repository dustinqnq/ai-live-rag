"""将小房子商品与其可以描述的车型进行匹配。

适用性决定商品可携带哪些车型事实。适用范围未知或未匹配的商品仍可用于明确的点位绑定，
但不能带入无关车型的卖点。
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

from .pipeline_helpers import (
    _build_model_title,
    extract_goods_ids,
    format_vehicle_level_label,
    merge_unique_goods,
    merge_unique_items,
    normalize_text,
    parse_json_like,
)


def compact_xfz_match_text(value: Any) -> str:
    return re.sub(r"\s+", "", normalize_text(value)).lower()


def _extract_xfz_subject_identity(model_item: Dict[str, Any]) -> Dict[str, Any]:
    series_source = model_item.get("series_source") or {}
    if not isinstance(series_source, dict):
        series_source = {}

    series_id = normalize_text(
        series_source.get("car_series_id") or model_item.get("car_series_id")
    )
    series_name = normalize_text(
        series_source.get("series_name") or model_item.get("model_name")
    )
    specs: List[Dict[str, str]] = []
    values: List[Any] = [
        series_name,
        series_id,
        model_item.get("model_variant"),
        model_item.get("car_spec_id"),
        model_item.get("id"),
    ]
    for spec in series_source.get("car_specs") or []:
        if not isinstance(spec, dict):
            continue
        spec_detail = spec.get("spec_detail") or {}
        if not isinstance(spec_detail, dict):
            spec_detail = {}
        spec_id = normalize_text(
            spec.get("car_spec_id")
            or spec.get("spec_id")
            or spec_detail.get("car_spec_id")
        )
        spec_name = normalize_text(spec.get("spec_name"))
        if spec_id or spec_name:
            specs.append({"car_spec_id": spec_id, "spec_name": spec_name})
        values.extend(
            [
                spec_name,
                spec_id,
            ]
        )

    return {
        "car_series_id": series_id,
        "series_name": series_name,
        "specs": specs,
        "match_values": merge_unique_items(
            compact_xfz_match_text(value)
            for value in values
            if compact_xfz_match_text(value)
        ),
    }


def extract_xfz_goods_applicable_terms(payload: Dict[str, Any]) -> List[str]:
    terms: List[str] = []
    products = []
    if isinstance(payload.get("product"), dict):
        products.append(payload.get("product") or {})

    parsed_products = payload.get("products")
    if isinstance(parsed_products, list):
        products.extend(
            [item.get("product") or item for item in parsed_products if isinstance(item, dict)]
        )

    data_products = (
        (payload.get("data") or {}).get("products")
        if isinstance(payload.get("data"), dict)
        else []
    )
    if isinstance(data_products, list):
        products.extend(
            [item.get("product") or item for item in data_products if isinstance(item, dict)]
        )

    for product in products:
        if not isinstance(product, dict):
            continue
        attr_map = product.get("attr_key_value_map") or {}
        car_info = parse_json_like(attr_map.get("car_info_list"))
        if isinstance(car_info, dict):
            for first_item in car_info.get("two_level_enum_list") or []:
                if not isinstance(first_item, dict):
                    continue
                for second_item in first_item.get("second_level_enum_list") or []:
                    if not isinstance(second_item, dict):
                        continue
                    terms.extend([second_item.get("value"), second_item.get("key")])
        description = parse_json_like(attr_map.get("description_rich_text"))
        description_items = description if isinstance(description, list) else [description]
        for item in description_items:
            if not isinstance(item, dict):
                continue
            content = normalize_text(item.get("content"))
            if "适用" in content and any(
                marker in content for marker in ("车型", "车系", "款", "系列", "范围")
            ):
                terms.append(content)
    return merge_unique_items([term for term in terms if normalize_text(term)])


def extract_xfz_goods_declared_scope_terms(payload: Dict[str, Any]) -> List[str]:
    """返回商品原始、可读的适用范围字段。"""
    products: List[Dict[str, Any]] = []
    if isinstance(payload.get("product"), dict):
        products.append(payload.get("product") or {})

    parsed_products = payload.get("products")
    if isinstance(parsed_products, list):
        products.extend(
            [item.get("product") or item for item in parsed_products if isinstance(item, dict)]
        )

    data_products = (
        (payload.get("data") or {}).get("products")
        if isinstance(payload.get("data"), dict)
        else []
    )
    if isinstance(data_products, list):
        products.extend(
            [item.get("product") or item for item in data_products if isinstance(item, dict)]
        )

    scope_terms: List[str] = []
    for product in products:
        if not isinstance(product, dict):
            continue
        attr_map = product.get("attr_key_value_map") or {}
        description = parse_json_like(attr_map.get("description_rich_text"))
        description_items = description if isinstance(description, list) else [description]
        for item in description_items:
            if not isinstance(item, dict):
                continue
            content = normalize_text(item.get("content"))
            if "适用" in content and any(
                marker in content for marker in ("车型", "车系", "款", "系列", "范围")
            ):
                scope_terms.append(content)
    return merge_unique_items(scope_terms)


def _xfz_term_matches_model(term: str, entry: Dict[str, Any]) -> bool:
    if any(term == match_value for match_value in entry["match_values"]):
        return True
    model_title = compact_xfz_match_text(entry["model_title"])
    if not model_title:
        return False
    return bool(re.search(rf"{re.escape(model_title)}(?![a-z0-9])", term))


def _extract_xfz_universal_family_terms(compact_terms: List[str]) -> List[str]:
    families: List[str] = []
    for term in compact_terms:
        if "通用" not in term:
            continue
        family = re.sub(r"(?:系列)?(?:全系)?通用.*$", "", term)
        family = re.sub(r"^(?:适用范围[:：]?适用于?)", "", family)
        if family and family not in {"全系", "全部车型", "所有车型"}:
            families.append(family)
    return merge_unique_items(families)


def build_xfz_goods_applicability(
    *,
    goods_payloads: List[Dict[str, Any]],
    goods: List[Dict[str, str]],
    models_data: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """根据商品字段和车型 ID 构建逐商品适用性索引。"""

    model_entries: List[Dict[str, Any]] = []
    for model_item in models_data:
        model_title = _build_model_title(model_item)
        identity = _extract_xfz_subject_identity(model_item)
        model_entries.append(
            {
                "model": model_item,
                "model_title": model_title,
                "identity": identity,
                "match_values": identity["match_values"],
            }
        )

    payloads_by_goods_id: Dict[str, List[Dict[str, Any]]] = {}
    for payload in goods_payloads:
        for goods_id in extract_goods_ids([payload]):
            payloads_by_goods_id.setdefault(goods_id, []).append(payload)

    applicability: Dict[str, Dict[str, Any]] = {}
    for goods_item in goods:
        goods_id = normalize_text(goods_item.get("goods_id"))
        if not goods_id:
            continue
        raw_terms: List[str] = []
        declared_scope_terms: List[str] = []
        for payload in payloads_by_goods_id.get(goods_id) or []:
            raw_terms.extend(extract_xfz_goods_applicable_terms(payload))
            declared_scope_terms.extend(extract_xfz_goods_declared_scope_terms(payload))
        compact_terms = [
            compact_xfz_match_text(term)
            for term in raw_terms
            if compact_xfz_match_text(term)
        ]
        explicitly_applies_all = any(
            "全系" in term or "通用" in term for term in compact_terms
        )
        matched_entries = [
            entry
            for entry in model_entries
            if any(
                term and _xfz_term_matches_model(term, entry)
                for term in compact_terms
            )
        ]
        applicable_entries: List[Dict[str, Any]] = []
        if explicitly_applies_all:
            family_terms = _extract_xfz_universal_family_terms(compact_terms)
            family_entries = [
                entry
                for entry in model_entries
                if any(
                    family in compact_xfz_match_text(entry["model_title"])
                    for family in family_terms
                )
            ]
            has_explicit_scope_description = any(
                "适用" in term
                and "通用" not in term
                and any(
                    marker in term for marker in ("车型", "车系", "款", "系列", "范围")
                )
                for term in compact_terms
            )
            if matched_entries:
                applicable_entries = matched_entries
            elif family_terms:
                applicable_entries = family_entries
            elif has_explicit_scope_description:
                applicable_entries = []
            else:
                applicable_entries = model_entries
            model_titles = [entry["model_title"] for entry in applicable_entries]
            model_items = [entry["model"] for entry in applicable_entries]
            match_status = "all"
        elif matched_entries:
            applicable_entries = matched_entries
            model_titles = [entry["model_title"] for entry in matched_entries]
            model_items = [entry["model"] for entry in matched_entries]
            match_status = "matched"
        else:
            model_titles = []
            model_items = []
            match_status = "unmatched" if compact_terms else "unknown"
        applicability[goods_id] = {
            # 未知或未匹配商品仍可用于明确的点位绑定，
            # 但不能将无关的已上传车型暴露为适用上下文。
            "all": match_status in {"all", "unknown", "unmatched"},
            "match_status": match_status,
            "model_titles": merge_unique_items(model_titles),
            "models": model_items,
            "series_ids": merge_unique_items(
                entry["identity"].get("car_series_id")
                for entry in applicable_entries
                if entry["identity"].get("car_series_id")
            ),
            "specs_by_series_id": {
                entry["identity"]["car_series_id"]: list(
                    entry["identity"].get("specs") or []
                )
                for entry in applicable_entries
                if entry["identity"].get("car_series_id")
            },
            "raw_terms": merge_unique_items(raw_terms),
            "declared_scope_terms": merge_unique_items(declared_scope_terms),
        }
    return applicability


def filter_goods_for_xfz_model(
    goods: List[Dict[str, str]],
    *,
    car_model: str,
    applicability: Dict[str, Dict[str, Any]],
) -> List[Dict[str, str]]:
    """保留与车型兼容的商品，以及没有可用适用范围的商品。"""

    compact_car_model = compact_xfz_match_text(car_model)
    filtered: List[Dict[str, str]] = []
    for goods_item in merge_unique_goods(goods or []):
        goods_id = normalize_text(goods_item.get("goods_id"))
        applies_to = applicability.get(goods_id) or {}
        model_titles = [
            compact_xfz_match_text(title)
            for title in applies_to.get("model_titles") or []
        ]
        match_status = normalize_text(applies_to.get("match_status"))
        if (
            (match_status == "all" and model_titles and compact_car_model in model_titles)
            or (match_status != "all" and applies_to.get("all"))
            or not model_titles
            or compact_car_model in model_titles
        ):
            filtered.append(goods_item)
    return merge_unique_goods(filtered)


def apply_xfz_goods_applicability(
    *,
    request_context: Dict[str, Any],
    goods_payloads: List[Dict[str, Any]],
    goods: List[Dict[str, str]],
) -> None:
    """挂载适用性索引，并原地收窄车系级商品绑定。"""

    models_data = request_context["form_data"].get("models_data") or []
    applicability = build_xfz_goods_applicability(
        goods_payloads=goods_payloads,
        goods=goods,
        models_data=models_data,
    )
    if not applicability:
        return

    # 车系级商品只保留适用车型，但绝不移除点位明确绑定的商品。
    # 点位适用性仅决定话术生成时允许使用哪些车型上下文。
    for binding in request_context.get("subject_bindings") or []:
        car_model = normalize_text(binding.get("car_model"))
        binding_goods = merge_unique_goods(binding.get("goods") or goods)
        filtered_goods = filter_goods_for_xfz_model(
            binding_goods,
            car_model=car_model,
            applicability=applicability,
        )
        binding["goods"] = filtered_goods
        binding["goods_ids"] = [item["goods_id"] for item in filtered_goods]

    request_context["xfz_goods_applicability"] = applicability


def build_xfz_goods_models_context(
    request_context: Dict[str, Any],
    goods_id: str,
    *,
    car_model: str = "",
    include_selling_points: bool = True,
) -> str:
    applies_to = (request_context.get("xfz_goods_applicability") or {}).get(goods_id) or {}
    models = applies_to.get("models") or []
    compact_car_model = compact_xfz_match_text(car_model)
    if compact_car_model:
        models = [
            model_item
            for model_item in models
            if compact_xfz_match_text(_build_model_title(model_item)) == compact_car_model
        ]
    sections: List[str] = []
    model_titles: List[str] = []
    for model_item in models:
        if not isinstance(model_item, dict):
            continue
        model_title = _build_model_title(model_item)
        model_titles.append(model_title)
        lines = [f"- 车系：{model_title}"]
        vehicle_level_label = format_vehicle_level_label(model_item)
        if vehicle_level_label:
            lines.append(f"  级别：{vehicle_level_label}")
        selling_points = merge_unique_items(model_item.get("selling_points") or [])
        if include_selling_points and selling_points:
            lines.append("  卖点：" + "；".join(selling_points))
        notes = merge_unique_items(model_item.get("notes") or [])
        if include_selling_points and notes:
            lines.append("  补充说明：" + "；".join(notes))
        sections.append("\n".join(lines))
    declared_scope_terms = merge_unique_items(applies_to.get("declared_scope_terms") or [])
    if not sections and not declared_scope_terms:
        return ""
    context_sections: List[str] = []
    if declared_scope_terms:
        context_sections.append(
            "商品原始适用车系字段（必须完整、忠实讲述，不得按已上传车系缩减）：\n"
            + "\n".join(f"- {term}" for term in declared_scope_terms)
        )
    if sections:
        context_sections.append(
            "已匹配且可用于卖点讲解的上传车系："
            + "、".join(merge_unique_items(model_titles))
            + (
                "。只可讲解以下匹配车系各自的卖点，不得使用其他已上传车系的卖点：\n"
                if include_selling_points
                else "。循环话术不得展开这些车系的卖点：\n"
            )
            + "\n".join(sections)
        )
    return "\n\n".join(context_sections)


def xfz_goods_allows_model_context(
    request_context: Dict[str, Any],
    goods_id: str,
) -> bool:
    applies_to = (request_context.get("xfz_goods_applicability") or {}).get(goods_id) or {}
    match_status = normalize_text(applies_to.get("match_status"))
    return match_status in {"all", "matched"} and bool(applies_to.get("models"))
