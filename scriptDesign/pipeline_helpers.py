from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Mapping

from .script_counts import normalize_location_script_count

SUPPORTED_MODULE_KEYS = ["opening", "transition", "location", "looping", "ending"]
WALKTHROUGH_LOOP_GROUP_NAME = "通用"
LEGACY_MODULE_ALIASES = {
    "loop": "looping",
    "closing": "ending",
}
LIVE_MODE_MAPPING = {
    1: "坐播",
    2: "机器人走播",
}
PLATFORM_TYPE_MAPPING = {
    1: "抖音",
    2: "视频号",
}
LIVE_CONVERSION_MAPPING = {
    "xfc": "小风车",
    "xfz": "小房子",
    "undefined": "无",
}
INDUSTRY_MAPPING = {
    "automobile": "汽车",
}
RAW_SUBJECT_ID_KEYS = ("car_spec_id", "spec_id", "id", "subject_id", "subjectId")
RAW_GOODS_ID_KEYS = (
    "id",
    "goods_id",
    "goodsId",
    "product_id",
    "productId",
    "item_id",
    "itemId",
    "sku_id",
    "skuId",
)
RAW_GOODS_NAME_KEYS = (
    "goods_name",
    "goodsName",
    "product_name",
    "productName",
    "sku_name",
    "skuName",
    "name",
    "title",
)
RAW_POLICY_KEYS = (
    "preferential_policy",
    "subsidy_policy",
    "replacement_policy",
    "finance_policy",
    "warranty_policy",
    "additional_policy",
)
SERIES_SOURCE_MEANINGFUL_KEYS = (
    "selling_points",
    "sellingPoints",
    "preferential_policy",
    "subsidy_policy",
    "replacement_policy",
    "finance_policy",
    "warranty_policy",
    "delivery_time",
    "additional_policy",
)
SERIES_SOURCE_BASE_KEYS = (
    "car_series_id",
    "series_id",
    "series_name",
    "name",
    "factory_guide_lowest_price",
    "factory_guide_highest_price",
    "sale_status",
)
CAR_SPEC_BASE_KEYS = (
    "car_spec_id",
    "spec_id",
    "spec_name",
    "factory_guide_price",
    "sale_status",
    "year",
)
_CAR_SPEC_IDENTITY_KEYS = (
    "spec_name",
    "car_spec_id",
    "spec_id",
    "energy_type",
    "factory_guide_price",
    "spec_detail",
)
_SERIES_IDENTITY_KEYS = (
    "car_series_id",
    "series_id",
    "series_name",
    "car_specs",
)
MAX_SCRIPT_COPY_COUNT = 30
TARGET_IMAGE_FIELDS = [
    "Images",
    "environment_image_list",
    "image_1v1_list",
    "image_list",
]
URL_PATTERN = re.compile(r"https?://[^\s\"'<>]+")
LOCATION_CATEGORY_KEYWORDS = (
    ("front", ("车头正前方", "车前45度", "车前45", "车前", "前脸", "车头", "前舱", "前机舱", "引擎盖")),
    ("side", ("车侧", "侧面", "侧身", "腰线", "侧裙")),
    ("wheel", ("轮毂", "轮胎", "轮圈")),
    ("rear", ("车后45度", "车后45", "车后", "车尾", "尾部", "尾灯", "后尾", "尾门")),
    ("driver", ("主驾", "驾驶位", "方向盘", "中控", "前排", "仪表", "座舱")),
    ("rear_seat", ("后排", "第二排", "后座")),
    ("trunk", ("后备箱", "后备厢", "尾箱", "装载", "储物", "露营", "收纳", "行李")),
    ("roof", ("天窗", "车顶", "顶部", "顶棚")),
)
DEFAULT_LOCATION_TRIGGER_WORDS = {
    "front": ["车头", "前脸", "车前"],
    "side": ["车侧", "侧面", "侧身"],
    "wheel": ["轮毂", "轮胎", "轮圈"],
    "rear": ["车尾", "尾部", "后尾"],
    "driver": ["主驾", "驾驶位", "前排"],
    "rear_seat": ["后排", "后座", "第二排"],
    "trunk": ["后备箱", "后备厢", "尾箱"],
    "roof": ["天窗", "车顶", "顶部"],
}
MAX_LOCATION_TRIGGER_WORDS_CHARS = 20
PRODUCT_OR_WELFARE_TRIGGER_KEYWORDS = (
    "券",
    "膨胀",
    "福利",
    "优惠",
    "补贴",
    "权益",
    "抵扣",
    "核销",
    "拍下",
    "下单",
    "链接",
    "小房子",
    "小风车",
    "转化",
    "预约",
    "领取",
)


def normalize_text(value: Any) -> str:
    return str(value or "").strip()


def dedupe_items(items: List[str]) -> List[str]:
    seen: set[str] = set()
    result: List[str] = []
    for item in items:
        text = normalize_text(item)
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def merge_unique_items(items: Any) -> List[str]:
    if not isinstance(items, list):
        items = list(items or [])
    return dedupe_items([normalize_text(item) for item in items if normalize_text(item)])


def normalize_string_list(items: Any) -> List[str]:
    return merge_unique_items(items if isinstance(items, list) else [])


def normalize_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def parse_json_object(value: str) -> Dict[str, Any] | None:
    text = normalize_text(value)
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def parse_json_like(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text or text[0] not in "[{":
        return value
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return value


def _looks_like_generic_series_value(value: Any) -> bool:
    text = normalize_text(value)
    if not text:
        return False
    compact_text = re.sub(r"\s+", "", text)
    return bool(re.fullmatch(r"都是有[^，。；;、,.!?？！]+的", compact_text))


def _extract_meaningful_series_fields(source: Dict[str, Any]) -> Dict[str, str]:
    meaningful_fields: Dict[str, str] = {}
    for key in SERIES_SOURCE_MEANINGFUL_KEYS:
        text = normalize_text(source.get(key))
        if not text or _looks_like_generic_series_value(text):
            continue
        meaningful_fields[key] = text
    return meaningful_fields


def _normalized_comparison_text(value: Any) -> str:
    return re.sub(r"\s+", "", normalize_text(value)).strip("，,。.；;、")


def _as_mapping(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _looks_like_car_spec_node(node: Dict[str, Any]) -> bool:
    return any(node.get(key) not in (None, "", [], {}) for key in _CAR_SPEC_IDENTITY_KEYS)


def _looks_like_series_node(node: Dict[str, Any]) -> bool:
    return any(node.get(key) not in (None, "", [], {}) for key in _SERIES_IDENTITY_KEYS)


def _read_vehicle_class_fields(node: Dict[str, Any]) -> Dict[str, str]:
    fields: Dict[str, str] = {}
    level = normalize_text(node.get("level"))
    sub_level = normalize_text(node.get("sub_level"))
    if level:
        fields["vehicle_level"] = level
    if sub_level:
        fields["vehicle_sub_level"] = sub_level
    return fields


def extract_vehicle_class_fields(node: Any) -> Dict[str, str]:
    """只从车型库已知路径读取 level / sub_level，避免误读卖点 level。"""

    if not isinstance(node, dict):
        return {}
    spec_detail = _as_mapping(node.get("spec_detail"))
    nested_spec = _as_mapping(spec_detail.get("spec") or node.get("spec"))
    for candidate in (nested_spec, spec_detail):
        fields = _read_vehicle_class_fields(candidate)
        if fields.get("vehicle_level"):
            return fields
    if _looks_like_car_spec_node(node) or _looks_like_series_node(node):
        return _read_vehicle_class_fields(node)
    return {}


def collect_vehicle_class_fields(*nodes: Any) -> Dict[str, str]:
    """在多个节点间对车身大类做共识；混级时不猜测。"""

    levels: List[str] = []
    sub_levels: List[str] = []

    def _consume(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                _consume(item)
            return
        if not isinstance(node, dict):
            return
        fields = extract_vehicle_class_fields(node)
        if fields.get("vehicle_level"):
            levels.append(fields["vehicle_level"])
        if fields.get("vehicle_sub_level"):
            sub_levels.append(fields["vehicle_sub_level"])
        _consume(node.get("car_specs"))

    for node in nodes:
        _consume(node)

    resolved: Dict[str, str] = {}
    unique_levels = merge_unique_items(levels)
    unique_sub_levels = merge_unique_items(sub_levels)
    if len(unique_levels) == 1:
        resolved["vehicle_level"] = unique_levels[0]
    if len(unique_sub_levels) == 1:
        resolved["vehicle_sub_level"] = unique_sub_levels[0]
    return resolved


def apply_vehicle_class_fields(target: Dict[str, Any], *sources: Any) -> Dict[str, Any]:
    fields = collect_vehicle_class_fields(target, *sources)
    for key in ("vehicle_level", "vehicle_sub_level"):
        value = normalize_text(fields.get(key))
        if value:
            target[key] = value
        else:
            target.pop(key, None)
    return target


def format_vehicle_level_label(source: Any) -> str:
    if not isinstance(source, dict):
        return ""
    series_source = (
        source.get("series_source")
        if isinstance(source.get("series_source"), dict)
        else {}
    )
    level = normalize_text(
        source.get("vehicle_level") or series_source.get("vehicle_level")
    )
    sub_level = normalize_text(
        source.get("vehicle_sub_level") or series_source.get("vehicle_sub_level")
    )
    if level and sub_level and sub_level not in level:
        return f"{level}（{sub_level}）"
    return level


def _compress_car_specs_for_series_source(
    raw_specs: Any,
    series_fields: Dict[str, str] | None = None,
) -> List[Dict[str, Any]]:
    if not isinstance(raw_specs, list):
        return []
    normalized_series_fields = {
        key: _normalized_comparison_text(value)
        for key, value in (series_fields or {}).items()
        if _normalized_comparison_text(value)
    }
    compressed_specs: List[Dict[str, Any]] = []
    seen_spec_ids: set[str] = set()
    for raw_spec in raw_specs:
        if not isinstance(raw_spec, dict):
            continue
        spec_id = first_non_empty_value(raw_spec, ("car_spec_id", "spec_id"))
        if spec_id and spec_id in seen_spec_ids:
            continue
        compressed_spec = {
            key: raw_spec.get(key)
            for key in CAR_SPEC_BASE_KEYS
            if raw_spec.get(key) not in (None, "", [], {})
        }
        vehicle_class = extract_vehicle_class_fields(raw_spec)
        if vehicle_class.get("vehicle_level"):
            compressed_spec["level"] = vehicle_class["vehicle_level"]
        if vehicle_class.get("vehicle_sub_level"):
            compressed_spec["sub_level"] = vehicle_class["vehicle_sub_level"]
        spec_fields = _extract_meaningful_series_fields(raw_spec)
        compressed_spec.update(
            {
                key: value
                for key, value in spec_fields.items()
                if _normalized_comparison_text(value) != normalized_series_fields.get(key)
            }
        )
        if compressed_spec:
            compressed_specs.append(compressed_spec)
            if spec_id:
                seen_spec_ids.add(spec_id)
    return compressed_specs


def compact_series_source(source: Any) -> Dict[str, Any]:
    if not isinstance(source, dict):
        return {}
    meaningful_fields = _extract_meaningful_series_fields(source)
    compressed = {
        key: source.get(key)
        for key in SERIES_SOURCE_BASE_KEYS
        if source.get(key) not in (None, "", [], {})
    }
    compressed.update(meaningful_fields)
    compressed_specs = _compress_car_specs_for_series_source(
        source.get("car_specs"),
        meaningful_fields,
    )
    if compressed_specs:
        compressed["car_specs"] = compressed_specs
    vehicle_class = collect_vehicle_class_fields(source, compressed)
    if vehicle_class.get("vehicle_level"):
        compressed["vehicle_level"] = vehicle_class["vehicle_level"]
    if vehicle_class.get("vehicle_sub_level"):
        compressed["vehicle_sub_level"] = vehicle_class["vehicle_sub_level"]
    return compressed


def normalize_series_source(source: Any) -> Dict[str, Any]:
    return compact_series_source(source)


def _extract_spec_specific_content(
    series_source: Dict[str, Any],
) -> tuple[List[str], List[str]]:
    selling_points: List[str] = []
    welfare_policies: List[str] = []
    policy_labels = {
        "preferential_policy": "优惠政策",
        "subsidy_policy": "补贴政策",
        "replacement_policy": "置换政策",
        "finance_policy": "金融政策",
        "warranty_policy": "质保政策",
        "delivery_time": "交付信息",
        "additional_policy": "补充政策",
    }
    for spec in series_source.get("car_specs") or []:
        if not isinstance(spec, dict):
            continue
        spec_name = normalize_text(spec.get("spec_name")) or normalize_text(
            spec.get("car_spec_id") or spec.get("spec_id")
        )
        if not spec_name:
            continue
        spec_selling_points = normalize_text(
            spec.get("selling_points") or spec.get("sellingPoints")
        )
        if spec_selling_points:
            selling_points.append(f"{spec_name}专属：{spec_selling_points}")
        for key, label in policy_labels.items():
            value = normalize_text(spec.get(key))
            if value:
                welfare_policies.append(f"{spec_name}{label}：{value}")
    return merge_unique_items(selling_points), merge_unique_items(welfare_policies)


def _merge_series_sources(existing: Any, incoming: Any) -> Dict[str, Any]:
    existing_source = existing if isinstance(existing, dict) else {}
    incoming_source = incoming if isinstance(incoming, dict) else {}
    merged = {
        **incoming_source,
        **existing_source,
    }
    merged_specs = list(existing_source.get("car_specs") or []) + list(
        incoming_source.get("car_specs") or []
    )
    if merged_specs:
        merged["car_specs"] = merged_specs
    return compact_series_source(merged)


def collect_urls(node: Any) -> list[str]:
    urls: list[str] = []

    def _walk(value: Any) -> None:
        if isinstance(value, str):
            urls.extend(URL_PATTERN.findall(value))
            return
        if isinstance(value, list):
            for item in value:
                _walk(item)
            return
        if isinstance(value, dict):
            for item in value.values():
                _walk(item)

    _walk(node)
    return dedupe_items(urls)


def normalize_products(payload: dict[str, Any]) -> list[dict[str, Any]]:
    data = payload.get("data")
    if isinstance(data, dict) and isinstance(data.get("products"), list):
        return [item for item in data["products"] if isinstance(item, dict)]
    if isinstance(payload.get("products"), list):
        return [item for item in payload["products"] if isinstance(item, dict)]
    if "product" in payload and isinstance(payload["product"], dict):
        return [payload]
    return []


def build_image_hints(payload: dict[str, Any]) -> str:
    products = normalize_products(payload)
    if not products:
        return "未在输入参数中识别到标准 products 结构。"

    lines: list[str] = []
    for index, item in enumerate(products, start=1):
        product = item.get("product") or {}
        sku = item.get("sku") or {}
        attr_map = product.get("attr_key_value_map") or {}

        lines.append(f"商品{index}:")
        lines.append(f"- product_id: {product.get('product_id', '')}")
        lines.append(f"- product_name: {product.get('product_name', '')}")
        lines.append(f"- out_id: {product.get('out_id', '')}")
        lines.append(f"- account_name: {product.get('account_name', '')}")
        lines.append(f"- category_full_name: {product.get('category_full_name', '')}")
        lines.append(
            f"- sku_name: {sku.get('sku_name', '')}, actual_amount: {sku.get('actual_amount', '')}, origin_amount: {sku.get('origin_amount', '')}"
        )
        lines.append("- 图片字段预扫描:")

        total_urls = 0
        for field_name in TARGET_IMAGE_FIELDS:
            raw_value = attr_map.get(field_name)
            parsed_value = parse_json_like(raw_value)
            urls = collect_urls(parsed_value)
            total_urls += len(urls)
            preview = "；".join(urls[:2]) if urls else "无"
            lines.append(f"  - {field_name}: {len(urls)} 张，示例: {preview}")

        lines.append(f"- 图片字段合计: {total_urls} 张")
        lines.append(f"- use_date: {attr_map.get('use_date', '')}")
        lines.append(f"- appointment: {attr_map.get('appointment', '')}")
        lines.append(f"- appointment_method: {attr_map.get('appointment_method', '')}")
        lines.append(
            f"- groupon_supplementary_instruction: {attr_map.get('groupon_supplementary_instruction', '')}"
        )
        lines.append("")

    return "\n".join(lines).strip()


def extract_goods_payloads(goods: List[Any]) -> List[Dict[str, Any]]:
    payloads: List[Dict[str, Any]] = []

    def _walk(value: Any) -> None:
        parsed_value = parse_json_like(value)
        if isinstance(parsed_value, list):
            for item in parsed_value:
                _walk(item)
            return
        if isinstance(parsed_value, dict):
            payloads.append(parsed_value)

    for item in goods:
        _walk(item)

    deduped: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for payload in payloads:
        try:
            key = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        except TypeError:
            key = repr(payload)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(payload)
    return deduped


def collect_request_goods(payload: Mapping[str, Any]) -> List[Any]:
    raw_goods = payload.get("goods")
    if isinstance(raw_goods, list):
        return list(raw_goods)

    collected: List[Any] = []
    relationships_raw = payload.get("relationship")
    if not isinstance(relationships_raw, list):
        return collected

    for raw_item in relationships_raw:
        if isinstance(raw_item, str):
            parsed_item = parse_json_object(raw_item)
            if parsed_item is None:
                continue
            raw_item = parsed_item
        if not isinstance(raw_item, dict):
            continue
        relationship_goods = raw_item.get("goods")
        if isinstance(relationship_goods, list):
            collected.extend(relationship_goods)
    return collected


def _extract_goods_name_from_dict(item: Dict[str, Any]) -> str:
    direct_name = first_non_empty_value(item, RAW_GOODS_NAME_KEYS)
    if direct_name:
        return direct_name
    for nested_key in ("product", "sku", "data", "item"):
        nested_value = item.get(nested_key)
        if isinstance(nested_value, dict):
            nested_name = _extract_goods_name_from_dict(nested_value)
            if nested_name:
                return nested_name
    return ""


def normalize_goods_items(goods: Any) -> List[Dict[str, str]]:
    items = goods if isinstance(goods, list) else [goods]
    normalized: List[Dict[str, str]] = []

    def _walk(value: Any) -> None:
        parsed_value = parse_json_like(value)
        if isinstance(parsed_value, list):
            for nested_item in parsed_value:
                _walk(nested_item)
            return
        if isinstance(parsed_value, str):
            goods_id = normalize_text(parsed_value)
            if goods_id:
                normalized.append({"goods_id": goods_id, "goods_name": ""})
            return
        if not isinstance(parsed_value, dict):
            return

        direct_id = first_non_empty_value(parsed_value, RAW_GOODS_ID_KEYS)
        direct_name = _extract_goods_name_from_dict(parsed_value)
        if direct_id:
            normalized.append({"goods_id": direct_id, "goods_name": direct_name})
            return

        for nested_key in ("data", "item", "product", "sku"):
            nested_value = parsed_value.get(nested_key)
            if isinstance(nested_value, dict):
                _walk(nested_value)

        for nested_key in ("items", "goods", "list", "rows", "products", "skus"):
            nested_value = parsed_value.get(nested_key)
            if isinstance(nested_value, list):
                _walk(nested_value)

    for item in items:
        _walk(item)
    return merge_unique_goods(normalized)


def merge_unique_goods(goods: Any) -> List[Dict[str, str]]:
    items = goods if isinstance(goods, list) else []
    seen: Dict[str, Dict[str, str]] = {}
    order: List[str] = []
    for item in items:
        if isinstance(item, str):
            goods_id = normalize_text(item)
            goods_name = ""
        elif isinstance(item, dict):
            goods_id = normalize_text(
                item.get("goods_id")
                or item.get("goodsId")
                or item.get("id")
                or item.get("product_id")
                or item.get("productId")
            )
            goods_name = normalize_text(item.get("goods_name") or item.get("goodsName") or item.get("name"))
        else:
            continue
        if not goods_id:
            continue
        if goods_id not in seen:
            seen[goods_id] = {"goods_id": goods_id, "goods_name": goods_name}
            order.append(goods_id)
        elif goods_name and not seen[goods_id].get("goods_name"):
            seen[goods_id]["goods_name"] = goods_name
    return [seen[goods_id] for goods_id in order]


def goods_from_ids(goods_ids: Any, goods_catalog: Any = None) -> List[Dict[str, str]]:
    catalog_by_id = {
        item["goods_id"]: item
        for item in merge_unique_goods(normalize_goods_items(goods_catalog or []))
    }
    goods = []
    for goods_id in merge_unique_items(goods_ids or []):
        catalog_item = catalog_by_id.get(goods_id) or {}
        goods.append(
            {
                "goods_id": goods_id,
                "goods_name": normalize_text(catalog_item.get("goods_name")),
            }
        )
    return merge_unique_goods(goods)


def first_non_empty_value(source: Any, keys: tuple[str, ...], fallback: str = "") -> str:
    if not isinstance(source, dict):
        return normalize_text(fallback)
    for key in keys:
        value = normalize_text(source.get(key))
        if value:
            return value
    return normalize_text(fallback)


def extract_selling_points(value: Any) -> List[str]:
    if isinstance(value, list):
        return normalize_string_list(value)

    raw_text = normalize_text(value)
    if not raw_text:
        return []

    numbered_segments = re.split(
        r"(?:^|[\n\r]+)\s*\d+\s*[、.)）]\s*",
        raw_text,
    )
    numbered_points = [
        normalize_text(segment).strip("，,。.；;")
        for segment in numbered_segments
        if normalize_text(segment).strip("，,。.；;")
    ]
    if len(numbered_points) > 1:
        return dedupe_items(numbered_points)

    segments = re.split(r"[；;、\n\r]+", raw_text)
    if len(segments) == 1 and re.search(r"\s+", raw_text):
        segments = re.split(r"\s+", raw_text)
    return [
        item
        for item in dedupe_items(
            [normalize_text(segment).strip("，,。.；;") for segment in segments]
        )
        if item
    ]


def extract_text_list(value: Any) -> List[str]:
    if isinstance(value, list):
        return normalize_string_list(value)
    text = normalize_text(value)
    return [text] if text else []


def _split_policy_value(key: str, value: Any) -> List[str]:
    text = normalize_text(value)
    if not text:
        return []
    if key != "additional_policy":
        return [text]

    parts = re.split(
        r"(?:^|[\n\r]+)\s*(?:\d+\s*[、.)）]\s*)?",
        text,
    )
    return [
        item
        for item in (
            normalize_text(part).strip("，,。.；; ") for part in parts
        )
        if item
    ]


def _generic_policy_category(value: str) -> str:
    compact = re.sub(r"[\s，,。.；;：:]", "", normalize_text(value))
    match = re.fullmatch(
        r"(?:都是?)?(?:有|享有|提供)?(?:相关)?(优惠|补贴|置换|金融|质保)政策(?:的)?",
        compact,
    )
    return match.group(1) if match else ""


def _policy_categories(value: str) -> set[str]:
    text = normalize_text(value)
    categories: set[str] = set()
    if any(term in text for term in ("优惠", "让利", "减免")):
        categories.add("优惠")
    if any(term in text for term in ("补贴", "国补", "省补", "厂补", "购置税")):
        categories.add("补贴")
    if any(term in text for term in ("置换", "增换购", "旧车")):
        categories.add("置换")
    if any(term in text for term in ("金融", "分期", "首付", "贴息", "免息")):
        categories.add("金融")
    if any(term in text for term in ("质保", "保修")):
        categories.add("质保")
    return categories


def _canonical_policy_text(value: str) -> str:
    text = normalize_text(value)
    text = re.sub(r"^\d+\s*[、.)）]\s*", "", text)
    text = re.sub(
        r"^(?:补充政策|优惠政策|补贴政策|置换政策|金融政策|质保政策|国补|省补|厂补|保险)\s*[：:]\s*",
        "",
        text,
    )
    return re.sub(r"[\s，,。.；;：:]", "", text).lower()


def normalize_welfare_policy_items(values: List[str]) -> List[str]:
    normalized = [normalize_text(value).strip("，,。.；; ") for value in values]
    normalized = [value for value in normalized if value]
    concrete_categories: set[str] = set()
    for value in normalized:
        if not _generic_policy_category(value):
            concrete_categories.update(_policy_categories(value))

    filtered = [
        value
        for value in normalized
        if not (
            _generic_policy_category(value)
            and _generic_policy_category(value) in concrete_categories
        )
    ]
    result: List[str] = []
    canonical_values: List[str] = []
    for value in filtered:
        canonical = _canonical_policy_text(value)
        if not canonical:
            continue
        if canonical in canonical_values:
            continue
        result.append(value)
        canonical_values.append(canonical)
    return result


def extract_welfare_policies(spec_item: Dict[str, Any], series_item: Dict[str, Any]) -> List[str]:
    policies: List[str] = []
    for key in RAW_POLICY_KEYS:
        policies.extend(_split_policy_value(key, spec_item.get(key)))
    for key in RAW_POLICY_KEYS:
        policies.extend(_split_policy_value(key, series_item.get(key)))
    policies.extend(
        extract_text_list(spec_item.get("welfare_policies") or spec_item.get("welfarePolicies"))
    )
    policies.extend(
        extract_text_list(
            series_item.get("welfare_policies") or series_item.get("welfarePolicies")
        )
    )
    return normalize_welfare_policy_items(policies)


def extract_notes(spec_item: Dict[str, Any], series_item: Dict[str, Any]) -> List[str]:
    notes = extract_text_list(spec_item.get("notes") or series_item.get("notes"))
    delivery_time = normalize_text(
        spec_item.get("delivery_time") or series_item.get("delivery_time")
    )
    if delivery_time:
        notes.append(f"交付周期：{delivery_time}")
    return dedupe_items(notes)


def create_empty_location() -> Dict[str, Any]:
    return {"name": "", "trigger_word": [], "matched_selling_points": []}


def split_semantic_terms(value: Any) -> List[str]:
    if isinstance(value, list):
        return merge_unique_items(value)
    text = normalize_text(value)
    if not text:
        return []
    return merge_unique_items(
        [part.strip() for part in re.split(r"[；;、,\n\r]+", text) if normalize_text(part)]
    )


def _normalize_location_trigger_words(value: Any) -> List[str]:
    return split_semantic_terms(value)


def normalize_mapping_selling_points(value: Any) -> List[str]:
    points: List[str] = []
    for item in value or []:
        if isinstance(item, dict):
            selling_point = normalize_text(item.get("selling_point"))
            if selling_point:
                points.append(selling_point)
        elif normalize_text(item):
            points.append(normalize_text(item))
    return merge_unique_items(points)


def build_location_card(
    *,
    name: Any,
    trigger_word: Any = None,
    matched_selling_points: Any = None,
    script_count: Any = None,
) -> Dict[str, Any]:
    return {
        "name": normalize_text(name),
        "trigger_word": _normalize_location_trigger_words(trigger_word or []),
        "matched_selling_points": merge_unique_items(matched_selling_points or []),
        "script_count": normalize_location_script_count(script_count),
    }


def detect_location_category(point_name: str) -> str:
    text = normalize_text(point_name)
    if not text:
        return "general"
    for category_name, keywords in LOCATION_CATEGORY_KEYWORDS:
        if any(keyword in text for keyword in keywords):
            return category_name
    return "general"


def generate_default_trigger_words(point_name: str) -> List[str]:
    text = normalize_text(point_name)
    if not text:
        return []

    category = detect_location_category(text)
    if "45" in text and category == "front":
        return ["车前", "前脸", "车头"]
    if category in DEFAULT_LOCATION_TRIGGER_WORDS:
        return list(DEFAULT_LOCATION_TRIGGER_WORDS[category])
    return merge_unique_items([text, f"{text}位置", f"{text}区域"])[:3]


def _compact_trigger_car_model(car_model: Any) -> str:
    text = normalize_text(car_model)
    if not text:
        return ""
    text = text.split("/", 1)[0].strip()
    text = re.split(
        r"\s+(?=\d{4}款\b|\d{4}\b|[.\d]+[TtLl]\b|AT\b|MT\b|CVT\b|DCT\b|两驱\b|四驱\b)",
        text,
        maxsplit=1,
    )[0].strip()
    return text


def _is_vehicle_location_trigger_word(value: str) -> bool:
    text = normalize_text(value)
    if not text:
        return False
    vehicle_location_keywords = (
        "车头",
        "车前",
        "前脸",
        "前舱",
        "前机舱",
        "引擎盖",
        "车侧",
        "侧面",
        "侧身",
        "腰线",
        "轮毂",
        "轮胎",
        "轮圈",
        "车尾",
        "尾部",
        "尾灯",
        "后尾",
        "尾门",
        "主驾",
        "驾驶位",
        "方向盘",
        "中控",
        "前排",
        "仪表",
        "座舱",
        "后排",
        "后座",
        "第二排",
        "后备箱",
        "后备厢",
        "尾箱",
        "天窗",
        "车顶",
        "顶部",
        "大灯",
        "格栅",
    )
    return any(keyword in text for keyword in vehicle_location_keywords)


def _is_product_or_welfare_trigger_word(value: str) -> bool:
    text = normalize_text(value)
    return bool(text) and any(
        keyword in text for keyword in PRODUCT_OR_WELFARE_TRIGGER_KEYWORDS
    )


def filter_location_trigger_words(trigger_words: Any, *, point_name: str = "") -> List[str]:
    """去掉商品/福利类触发词，保证触发词只表示点位位置别称。"""

    kept = [
        word
        for word in _normalize_location_trigger_words(trigger_words or [])
        if not _is_product_or_welfare_trigger_word(word)
    ]
    return kept or generate_default_trigger_words(point_name)


def qualify_trigger_words_with_car_model(
    trigger_words: Any,
    *,
    car_model: Any = "",
    point_name: Any = "",
) -> List[str]:
    words = _normalize_location_trigger_words(trigger_words or [])
    model_name = _compact_trigger_car_model(car_model)
    if not words or not model_name:
        return words

    point_is_vehicle_location = _is_vehicle_location_trigger_word(normalize_text(point_name))
    qualified: List[str] = []
    for word in words:
        if (
            point_is_vehicle_location
            and _is_vehicle_location_trigger_word(word)
            and model_name not in word
        ):
            qualified.append(f"{model_name}{word}")
        else:
            qualified.append(word)
    return merge_unique_items(qualified)


def _trigger_words_char_length(trigger_words: List[str]) -> int:
    return sum(len(word) for word in trigger_words or [])


def _take_unique_trigger_words(
    trigger_words: List[str],
    *,
    used: set[str],
    fallback: str = "",
    max_count: int = 3,
) -> List[str]:
    unique: List[str] = []
    for word in merge_unique_items(trigger_words or []):
        if not word or word in used:
            continue
        unique.append(word)
        if max_count > 0 and len(unique) >= max_count:
            break
    if not unique and fallback and fallback not in used:
        unique = [fallback]
    used.update(unique)
    return unique


def unique_location_trigger_words(
    locations: List[Dict[str, Any]],
    *,
    max_count: int = 3,
) -> List[Dict[str, Any]]:
    """同一车系内按点位顺序去重触发词，允许不足 3 个，禁止跨点位重复。"""

    used: set[str] = set()
    resolved: List[Dict[str, Any]] = []
    for point in locations or []:
        if not isinstance(point, dict):
            continue
        point_name = normalize_text(point.get("name"))
        words = filter_location_trigger_words(
            point.get("trigger_word") or [],
            point_name=point_name,
        )
        unique = _take_unique_trigger_words(
            words,
            used=used,
            fallback=point_name,
            max_count=max_count,
        )
        resolved.append({**point, "trigger_word": unique})
    return resolved


def resolve_output_trigger_words(
    *,
    point_name: str,
    item_trigger_words: Any = None,
    car_model: Any = "",
    excluded_trigger_words: Any = None,
) -> List[str]:
    trigger_words = filter_location_trigger_words(
        item_trigger_words,
        point_name=point_name,
    )
    qualified = qualify_trigger_words_with_car_model(
        trigger_words,
        car_model=car_model,
        point_name=point_name,
    )
    fallback = qualify_trigger_words_with_car_model(
        [point_name] if point_name else [],
        car_model=car_model,
        point_name=point_name,
    )
    used = set(_normalize_location_trigger_words(excluded_trigger_words or []))
    unique = _take_unique_trigger_words(
        qualified,
        used=set(used),
        fallback=fallback[0] if fallback else "",
        max_count=3,
    )
    if _trigger_words_char_length(unique) <= MAX_LOCATION_TRIGGER_WORDS_CHARS:
        return unique
    return _take_unique_trigger_words(
        trigger_words,
        used=used,
        fallback=point_name,
        max_count=3,
    )


def _normalize_copy_count(raw_value: Any, default: int = 1) -> int:
    try:
        value = int(raw_value or default)
    except (TypeError, ValueError):
        value = default
    return max(1, min(MAX_SCRIPT_COPY_COUNT, value))


def normalize_locations(items: Any) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        normalized.append(
            build_location_card(
                name=item.get("name"),
                trigger_word=item.get("trigger_word") or item.get("trigger_words") or [],
                matched_selling_points=item.get("matched_selling_points") or [],
                script_count=item.get("script_count")
                if "script_count" in item
                else item.get("scriptCount"),
            )
        )
    return normalized or [create_empty_location()]


def normalize_model_card(item: Dict[str, Any]) -> Dict[str, Any]:
    normalized = {
        "model_name": normalize_text(item.get("model_name")),
        "model_variant": normalize_text(item.get("model_variant")),
        "selling_points": merge_unique_items(item.get("selling_points") or []),
        "selling_point_categories": {
            normalize_text(point): normalize_text(category)
            for point, category in (item.get("selling_point_categories") or {}).items()
            if normalize_text(point) and normalize_text(category)
        },
        "raw_selling_points": merge_unique_items(item.get("raw_selling_points") or []),
        "selling_points_input_provided": bool(item.get("selling_points_input_provided")),
        "welfare_policies": merge_unique_items(item.get("welfare_policies") or []),
        "audience_groups": merge_unique_items(item.get("audience_groups") or []),
        "locations": normalize_locations(item.get("locations") or []),
        "notes": merge_unique_items(item.get("notes") or []),
        "loop_copy_count": _normalize_copy_count(item.get("loop_copy_count"), default=10),
        "template_fields": {
            normalize_text(key): normalize_text(value)
            for key, value in (item.get("template_fields") or {}).items()
            if normalize_text(key) and normalize_text(value)
        },
    }
    series_source = item.get("series_source")
    if isinstance(series_source, dict):
        normalized["series_source"] = series_source
    apply_vehicle_class_fields(normalized, item, series_source)
    return normalized


def _build_model_title(model_item: Dict[str, Any]) -> str:
    model_name = normalize_text(model_item.get("model_name"))
    model_variant = normalize_text(model_item.get("model_variant"))
    if model_name and model_variant and model_name in model_variant:
        return model_variant
    if model_name and model_variant:
        return f"{model_name} / {model_variant}"
    return model_variant or model_name or "未命名车型"


def is_normalized_subject(value: Dict[str, Any]) -> bool:
    if (
        "data" in value
        or isinstance(value.get("car_specs"), list)
        or normalize_text(value.get("series_name"))
        or normalize_text(value.get("car_series_id"))
    ):
        return False
    return any(
        key in value
        for key in (
            "id",
            "subject_id",
            "subjectId",
            "model_variant",
            "modelVariant",
            "selling_points",
            "sellingPoints",
            "welfare_policies",
            "welfarePolicies",
            "audience_groups",
            "audienceGroups",
            "notes",
            "loop_copy_count",
            "loopCopyCount",
        )
    )


def expand_subject_inputs(raw_subjects: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw_subjects, list):
        return []
    normalized_subjects: List[Dict[str, Any]] = []
    for raw_subject in raw_subjects:
        normalized_subjects.extend(extract_subject_cards(raw_subject))
    return merge_subject_cards_by_series(normalized_subjects)


def merge_subject_cards_by_series(subjects: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged_subjects: List[Dict[str, Any]] = []
    series_indexes: Dict[str, int] = {}
    list_fields = ("selling_points", "welfare_policies", "audience_groups", "notes")

    for subject in subjects:
        series_id = normalize_text(subject.get("car_series_id") or subject.get("series_id"))
        if not series_id or series_id not in series_indexes:
            merged_subjects.append(dict(subject))
            if series_id:
                series_indexes[series_id] = len(merged_subjects) - 1
            continue

        existing = merged_subjects[series_indexes[series_id]]
        for field in list_fields:
            existing[field] = merge_unique_items(
                list(existing.get(field) or []) + list(subject.get(field) or [])
            )
        existing["series_source"] = _merge_series_sources(
            existing.get("series_source"),
            subject.get("series_source"),
        )
        apply_vehicle_class_fields(existing, subject, existing.get("series_source"))

    return merged_subjects


def extract_subject_cards(raw_subject: Any) -> List[Dict[str, Any]]:
    if isinstance(raw_subject, str):
        parsed_subject = parse_json_object(raw_subject)
        if parsed_subject is not None:
            return extract_subject_cards(parsed_subject)
        return []
    if not isinstance(raw_subject, dict):
        return []
    if is_normalized_subject(raw_subject):
        return [raw_subject]

    items = raw_subject.get("data", {}).get("items")
    if isinstance(items, list):
        extracted: List[Dict[str, Any]] = []
        for item in items:
            extracted.extend(extract_subject_cards_from_series_item(item))
        return extracted

    return extract_subject_cards_from_series_item(raw_subject)


def extract_subject_cards_from_series_item(raw_item: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw_item, dict):
        return []

    car_specs = raw_item.get("car_specs")
    if isinstance(car_specs, list) and car_specs:
        subject_card = build_subject_card_from_source(raw_item, {})
        return [subject_card] if subject_card else []

    subject_card = build_subject_card_from_source(raw_item, raw_item)
    return [subject_card] if subject_card else []


def build_subject_card_from_source(
    series_item: Dict[str, Any],
    spec_item: Dict[str, Any],
) -> Dict[str, Any]:
    subject_id = first_non_empty_value(
        spec_item,
        RAW_SUBJECT_ID_KEYS,
        fallback=first_non_empty_value(spec_item.get("spec_detail"), ("car_spec_id",))
        or first_non_empty_value(series_item, ("car_series_id", "series_id")),
    )
    model_name = first_non_empty_value(series_item, ("series_name", "name")) or first_non_empty_value(
        spec_item,
        ("series_name", "name", "model_name", "modelName"),
    )
    model_variant = first_non_empty_value(
        spec_item,
        ("spec_name", "model_variant", "modelVariant"),
    ) or first_non_empty_value(series_item, ("model_variant", "modelVariant"))
    series_source = normalize_series_source(series_item)
    spec_selling_points, spec_welfare_policies = _extract_spec_specific_content(
        series_source
    )
    selling_points = merge_unique_items(
        extract_selling_points(
            series_item.get("selling_points") or series_item.get("sellingPoints")
        )
        + spec_selling_points
    )
    welfare_policies = normalize_welfare_policy_items(
        extract_welfare_policies(spec_item, series_item) + spec_welfare_policies
    )
    audience_groups = extract_text_list(
        spec_item.get("audience_groups")
        or spec_item.get("audienceGroups")
        or series_item.get("audience_groups")
        or series_item.get("audienceGroups")
    )
    notes = extract_notes(spec_item, series_item)

    if not any(
        [
            subject_id,
            model_name,
            model_variant,
            selling_points,
            welfare_policies,
            audience_groups,
            notes,
        ]
    ):
        return {}

    return {
        "id": subject_id,
        "car_series_id": first_non_empty_value(series_item, ("car_series_id", "series_id")),
        "car_spec_id": first_non_empty_value(
            spec_item,
            ("car_spec_id", "spec_id"),
            fallback=first_non_empty_value(spec_item.get("spec_detail"), ("car_spec_id",)),
        ),
        "name": model_name,
        "model_variant": model_variant,
        "selling_points": selling_points,
        "welfare_policies": welfare_policies,
        "audience_groups": audience_groups,
        "notes": notes,
        "loop_copy_count": 10,
        "series_source": series_source,
        **collect_vehicle_class_fields(series_item, spec_item, series_source),
    }


def normalize_relationships(
    items: List[Any],
) -> List[Dict[str, Any]]:
    relationships: List[Dict[str, Any]] = []
    for raw_item in items:
        if isinstance(raw_item, str):
            parsed_item = parse_json_object(raw_item)
            if parsed_item is None:
                continue
            raw_item = parsed_item
        if not isinstance(raw_item, dict):
            continue
        raw_location = raw_item.get("location")
        location = raw_location if isinstance(raw_location, dict) else {}
        raw_subject_ids = raw_item.get("subject_ids")
        subject_ids = normalize_string_list(
            raw_subject_ids if isinstance(raw_subject_ids, list) else []
        )
        raw_goods = raw_item.get("goods")
        relationship_goods = raw_goods if isinstance(raw_goods, list) else []
        goods = normalize_goods_items(relationship_goods)
        raw_goods_ids = raw_item.get("goods_ids") or raw_item.get("goodsIds")
        explicit_goods_ids = normalize_string_list(
            raw_goods_ids if isinstance(raw_goods_ids, list) else []
        )
        goods_ids = merge_unique_items(
            [item["goods_id"] for item in goods] + explicit_goods_ids
        )
        goods = merge_unique_goods(goods + goods_from_ids(explicit_goods_ids))
        relationships.append(
            {
                "location_id": normalize_text(location.get("id")),
                "location_name": normalize_text(location.get("name")),
                "trigger_word": _normalize_location_trigger_words(
                    location.get("trigger_word") or location.get("trigger_words") or []
                ),
                "matched_selling_points": merge_unique_items(
                    location.get("matched_selling_points")
                    or location.get("matchedSellingPoints")
                    or []
                ),
                "script_count": normalize_location_script_count(
                    location.get("script_count")
                    if "script_count" in location
                    else location.get("scriptCount")
                ),
                "subject_ids": subject_ids,
                "goods": goods,
                "goods_ids": goods_ids,
            }
        )
    return relationships


def index_relationships_by_subject(
    subjects_raw: List[Any],
    relationships: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    indexed: Dict[str, List[Dict[str, Any]]] = {}
    subject_matchers: List[tuple[Dict[str, Any], List[str]]] = []
    for subject in subjects_raw:
        if not isinstance(subject, dict):
            continue
        matcher_values = merge_unique_items(
            [
                subject.get("name"),
                subject.get("model_name"),
                subject.get("modelName"),
                subject.get("model_variant"),
                subject.get("modelVariant"),
                subject.get("series_name"),
                subject.get("seriesName"),
            ]
        )
        if matcher_values:
            subject_matchers.append((subject, matcher_values))
    series_ids = merge_unique_items(
        [
            subject.get("car_series_id") or subject.get("series_id")
            for subject in subjects_raw
            if isinstance(subject, dict)
        ]
    )
    default_series_id = series_ids[0] if len(series_ids) == 1 else ""
    default_key = "__index__:1" if len(subjects_raw) == 1 else ""

    def _compact_match_text(value: Any) -> str:
        return re.sub(r"\s+", "", normalize_text(value)).lower()

    for item in relationships:
        subject_ids = item.get("subject_ids") or []
        if subject_ids:
            for subject_id in subject_ids:
                indexed.setdefault(subject_id, []).append(item)
        elif normalize_text(item.get("location_name")) and subject_matchers:
            location_name = normalize_text(item.get("location_name"))
            compact_location_name = _compact_match_text(location_name)
            matched_subject_pairs = []
            for subject, matcher_values in subject_matchers:
                compact_values = [
                    _compact_match_text(value)
                    for value in matcher_values
                    if _compact_match_text(value)
                ]
                best_match_length = max(
                    [
                        len(value)
                        for value in compact_values
                        if compact_location_name.startswith(value)
                        or value in compact_location_name
                        or compact_location_name in value
                    ]
                    or [0]
                )
                if best_match_length:
                    matched_subject_pairs.append((best_match_length, subject))
            if matched_subject_pairs:
                max_match_length = max(length for length, _subject in matched_subject_pairs)
                matched_subjects = [
                    subject
                    for length, subject in matched_subject_pairs
                    if length == max_match_length
                ]
            else:
                matched_subjects = []
            if not matched_subjects:
                matched_subjects = [subject for subject, _matcher_values in subject_matchers]
            for subject in matched_subjects:
                for subject_id in subject_match_ids(subject):
                    indexed.setdefault(subject_id, []).append(item)
        elif default_series_id:
            indexed.setdefault(default_series_id, []).append(item)
        elif default_key:
            indexed.setdefault(default_key, []).append(item)
    return indexed


def subject_match_ids(subject: Dict[str, Any]) -> List[str]:
    return merge_unique_items(
        [
            subject.get("id"),
            subject.get("subject_id"),
            subject.get("subjectId"),
            subject.get("car_series_id"),
            subject.get("series_id"),
            subject.get("car_spec_id"),
            subject.get("spec_id"),
        ]
    )


def subject_output_id(subject: Dict[str, Any]) -> str:
    return first_non_empty_value(
        subject,
        ("car_series_id", "series_id", "id", "subject_id", "subjectId", "car_spec_id", "spec_id"),
    )


def resolve_subject_relationships(
    subject_relationships: Dict[str, List[Dict[str, Any]]],
    subject: Dict[str, Any],
    index: int,
) -> List[Dict[str, Any]]:
    related: List[Dict[str, Any]] = []
    seen: set[int] = set()
    for subject_id in subject_match_ids(subject):
        for item in subject_relationships.get(subject_id) or []:
            item_id = id(item)
            if item_id in seen:
                continue
            seen.add(item_id)
            related.append(item)
    if not related:
        related.extend(subject_relationships.get(f"__index__:{index}") or [])
    return related


def build_locations_for_subject(
    subject: Dict[str, Any],
    related_relationships: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    relationship_locations: List[Dict[str, Any]] = []
    for item in related_relationships:
        location_name = normalize_text(item.get("location_name"))
        if not location_name:
            continue
        relationship_locations.append(
            build_location_card(
                name=location_name,
                trigger_word=item.get("trigger_word") or [],
                matched_selling_points=item.get("matched_selling_points") or [],
                script_count=item.get("script_count"),
            )
        )
    if relationship_locations:
        return relationship_locations

    locations = subject.get("locations")
    if not isinstance(locations, list):
        return []
    normalized: List[Dict[str, Any]] = []
    for raw_point in locations:
        point = raw_point if isinstance(raw_point, dict) else {}
        normalized.append(
            build_location_card(
                name=point.get("name"),
                trigger_word=point.get("trigger_word") or point.get("trigger_words") or [],
                matched_selling_points=point.get("matched_selling_points")
                or point.get("matchedSellingPoints")
                or [],
                script_count=point.get("script_count")
                if "script_count" in point
                else point.get("scriptCount"),
            )
        )
    return normalized


def build_model_card_input(
    subject: Dict[str, Any],
    related_relationships: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "model_name": normalize_text(
            subject.get("name")
            or subject.get("model_name")
            or subject.get("modelName")
            or subject.get("series_name")
            or subject.get("seriesName")
        ),
        "model_variant": normalize_text(
            subject.get("model_variant")
            or subject.get("variant_name")
            or subject.get("modelVariant")
        ),
        "selling_points": normalize_string_list(
            subject.get("selling_points") or subject.get("sellingPoints") or []
        ),
        "welfare_policies": normalize_string_list(
            subject.get("welfare_policies") or subject.get("welfarePolicies") or []
        ),
        "audience_groups": normalize_string_list(
            subject.get("audience_groups") or subject.get("audienceGroups") or []
        ),
        "notes": normalize_string_list(subject.get("notes") or []),
        "loop_copy_count": subject.get("loop_copy_count")
        or subject.get("loopCopyCount")
        or 10,
        "locations": build_locations_for_subject(subject, related_relationships),
        "template_fields": normalize_dict(
            subject.get("template_fields") or subject.get("templateFields") or {}
        ),
        "series_source": subject.get("series_source")
        if isinstance(subject.get("series_source"), dict)
        else {},
        **collect_vehicle_class_fields(
            subject,
            subject.get("series_source")
            if isinstance(subject.get("series_source"), dict)
            else {},
        ),
    }


def build_models_data(
    subjects_raw: List[Any],
    relationships: List[Dict[str, Any]],
    *,
    common_goods_ids: List[str] | None = None,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[tuple[str, str], Dict[str, Any]]]:
    models_data: List[Dict[str, Any]] = []
    subject_bindings: List[Dict[str, Any]] = []
    location_bindings: Dict[tuple[str, str], Dict[str, Any]] = {}
    normalized_common_goods_ids = merge_unique_items(common_goods_ids or [])
    if not subjects_raw:
        return models_data, subject_bindings, location_bindings

    subject_relationships = index_relationships_by_subject(subjects_raw, relationships)
    for index, raw_subject in enumerate(subjects_raw, start=1):
        subject = raw_subject if isinstance(raw_subject, dict) else {}
        output_subject_id = subject_output_id(subject)
        related = resolve_subject_relationships(subject_relationships, subject, index)
        normalized_model = normalize_model_card(build_model_card_input(subject, related))
        car_model = _build_model_title(normalized_model)
        related_goods_ids = merge_unique_items(
            [goods_id for item in related for goods_id in item.get("goods_ids") or []]
        )
        related_goods = merge_unique_goods(
            [goods for item in related for goods in item.get("goods") or []]
        )
        goods_ids = related_goods_ids or list(normalized_common_goods_ids)
        goods = related_goods or goods_from_ids(goods_ids)
        binding = {
            "subject_ids": [output_subject_id] if output_subject_id else [],
            "car_model": car_model,
            "goods": goods,
            "goods_ids": goods_ids,
        }
        models_data.append(normalized_model)
        subject_bindings.append(binding)
        for item in related:
            location_name = normalize_text(item.get("location_name"))
            if not location_name:
                continue
            location_key = (car_model, location_name)
            existing = location_bindings.get(location_key) or {
                "id": normalize_text(item.get("location_id")),
                "name": location_name,
                "subject_ids": list(binding["subject_ids"]),
                "goods": list(item.get("goods") or goods),
                "goods_ids": list(item.get("goods_ids") or goods_ids),
                "script_count": normalize_location_script_count(
                    item.get("script_count")
                ),
            }
            existing["subject_ids"] = merge_unique_items(
                list(existing.get("subject_ids") or []) + list(binding["subject_ids"])
            )
            existing["goods_ids"] = merge_unique_items(
                list(existing.get("goods_ids") or []) + list(item.get("goods_ids") or [])
            )
            existing["goods"] = merge_unique_goods(
                list(existing.get("goods") or []) + list(item.get("goods") or [])
            )
            existing["script_count"] = max(
                normalize_location_script_count(existing.get("script_count")),
                normalize_location_script_count(item.get("script_count")),
            )
            location_bindings[location_key] = existing
    return models_data, subject_bindings, location_bindings


def resolve_live_mode(payload: Mapping[str, Any]) -> str:
    live_mode = payload.get("live_mode")
    if live_mode in (1, "1"):
        return LIVE_MODE_MAPPING[1]
    if live_mode in (2, "2"):
        return LIVE_MODE_MAPPING[2]
    return ""


def resolve_platform(payload: Mapping[str, Any]) -> str:
    platform_type = payload.get("platform_type")
    if platform_type in (1, "1"):
        return PLATFORM_TYPE_MAPPING[1]
    if platform_type in (2, "2"):
        return PLATFORM_TYPE_MAPPING[2]
    return ""


def resolve_live_conversion(payload: Mapping[str, Any]) -> str:
    live_conversion = payload.get("live_conversion")
    if live_conversion in LIVE_CONVERSION_MAPPING:
        return LIVE_CONVERSION_MAPPING[live_conversion]

    normalized = normalize_text(live_conversion).lower()
    return LIVE_CONVERSION_MAPPING.get(normalized, "")


def resolve_category(payload: Mapping[str, Any]) -> str:
    live_industry = normalize_text(payload.get("live_industry"))
    if live_industry:
        return INDUSTRY_MAPPING.get(live_industry, live_industry)
    return ""


def is_walking_live_mode(payload: Mapping[str, Any]) -> bool:
    return payload.get("live_mode") in (2, "2")


def _has_named_subject_locations(subjects_raw: List[Dict[str, Any]]) -> bool:
    for subject in subjects_raw:
        locations = subject.get("locations")
        if not isinstance(locations, list):
            continue
        for point in locations:
            if isinstance(point, dict) and normalize_text(point.get("name")):
                return True
    return False


def has_explicit_location_inputs(payload: Mapping[str, Any]) -> bool:
    relationships_raw = payload.get("relationship")
    relationships = normalize_relationships(
        relationships_raw if isinstance(relationships_raw, list) else []
    )
    if any(normalize_text(item.get("location_name")) for item in relationships):
        return True

    subjects_raw = expand_subject_inputs(payload.get("subjects"))
    return _has_named_subject_locations(subjects_raw)


def resolve_module_keys(payload: Mapping[str, Any]) -> List[str]:
    generate_range = payload.get("generate_range")
    if generate_range in (None, "", 0, "0"):
        if is_walking_live_mode(payload):
            return list(SUPPORTED_MODULE_KEYS)
        if payload.get("live_mode") in (1, "1"):
            if has_explicit_location_inputs(payload):
                return list(SUPPORTED_MODULE_KEYS)
            return ["opening", "transition", "looping", "ending"]
        return list(SUPPORTED_MODULE_KEYS)
    if generate_range in (1, "1"):
        return ["looping"]
    if generate_range in (2, "2"):
        return ["location"]
    raise ValueError("generate_range 仅支持 0、1、2")


def find_subject_binding(car_model: str, bindings: List[Dict[str, Any]]) -> Dict[str, Any]:
    normalized_car_model = normalize_text(car_model)
    for binding in bindings:
        if normalize_text(binding.get("car_model")) == normalized_car_model:
            return binding

    prefix_matches = [
        binding
        for binding in bindings
        if normalize_text(binding.get("car_model"))
        and normalized_car_model.startswith(f"{normalize_text(binding.get('car_model'))} ")
    ]
    if prefix_matches:
        return max(prefix_matches, key=lambda item: len(normalize_text(item.get("car_model"))))

    short_matches = [
        binding
        for binding in bindings
        if normalize_text(binding.get("car_model"))
        and normalized_car_model.split(" ", 1)[0]
        and normalize_text(binding.get("car_model")).startswith(
            f"{normalized_car_model.split(' ', 1)[0]} "
        )
    ]
    if short_matches:
        return max(short_matches, key=lambda item: len(normalize_text(item.get("car_model"))))

    return {"subject_ids": [], "goods_ids": [], "car_model": normalized_car_model}


def extract_goods_ids(goods: List[Any]) -> List[str]:
    normalized_goods = normalize_goods_items(goods)
    if normalized_goods:
        return [item["goods_id"] for item in normalized_goods]

    goods_ids: List[str] = []
    for item in goods:
        if isinstance(item, list):
            goods_ids.extend(extract_goods_ids(item))
        elif isinstance(item, dict):
            goods_ids.extend(extract_goods_ids_from_dict(item))
        elif isinstance(item, str):
            parsed_item = parse_json_like(item)
            if parsed_item is not item:
                goods_ids.extend(
                    extract_goods_ids(parsed_item if isinstance(parsed_item, list) else [parsed_item])
                )
                continue
            value = normalize_text(item)
            if value:
                goods_ids.append(value)
        elif item is not None:
            value = normalize_text(item)
            if value:
                goods_ids.append(value)
    return dedupe_items(goods_ids)


def extract_goods_ids_from_dict(item: Dict[str, Any]) -> List[str]:
    goods_ids: List[str] = []
    direct_id = first_non_empty_value(item, RAW_GOODS_ID_KEYS)
    if direct_id:
        goods_ids.append(direct_id)
        return dedupe_items(goods_ids)

    for nested_key in ("data", "item", "product", "sku"):
        nested_value = item.get(nested_key)
        if isinstance(nested_value, dict):
            goods_ids.extend(extract_goods_ids_from_dict(nested_value))

    for nested_key in ("items", "goods", "list", "rows", "products", "skus"):
        nested_value = item.get(nested_key)
        if isinstance(nested_value, list):
            goods_ids.extend(extract_goods_ids(nested_value))

    return dedupe_items(goods_ids)


def has_generation_basis(form_data: Dict[str, Any]) -> bool:
    for model in form_data.get("models_data") or []:
        if (
            model.get("model_name")
            or model.get("model_variant")
            or model.get("selling_points")
            or model.get("welfare_policies")
            or model.get("audience_groups")
            or model.get("notes")
        ):
            return True
    return False


def validate_form_data(form_data: Dict[str, Any], module_keys: List[str] | None = None) -> List[str]:
    errors: List[str] = []
    selected_keys = set(module_keys or [])

    if not has_generation_basis(form_data):
        errors.append("请至少补充一个车型卡片后再生成。")

    models = form_data.get("models_data") or []
    valid_models = [item for item in models if item.get("model_name") or item.get("model_variant")]
    if not valid_models:
        errors.append("subjects 不能为空")

    should_validate_location = (not selected_keys) or ("location" in selected_keys)
    if should_validate_location:
        has_any_location = any(
            normalize_text(point.get("name"))
            for item in valid_models
            for point in (item.get("locations") or [])
        )
        if not has_any_location:
            errors.append("生成点位话术前，请至少填写一个直播点位。")
    return errors
