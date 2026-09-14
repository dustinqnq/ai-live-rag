"""
汽车门店车型目录（vehicle_catalog）构建模块。

职责（对应《门店车型回复策略实施方案》第 5/6 章）：
缓存构建阶段从本次请求的 `all_car_series`（门店全量目录）与
`car_series_specs`（本场直播车型配置）全量重建分类，产出**两段式结构**
写入 compressed.json 的 `vehicle_catalog` 字段：

1. `names_text`：轻量名称清单文本（直播/在售车系+车型名、不在售车系名、
   品牌），注入 controls.py 控制小模型提示词，仅用于判断用户评论提到的
   车属于哪一类、返回车系/车型名——不含价格政策详情，控制 token 成本。
2. `series_details`：按规范化车系名索引的详情检索库。answer 侧按控制
   结果返回的名称检索，只把**命中车系**的 `fact_text`（价格口径/政策/
   卖点/车型清单）注入主提示词，避免全量目录进入主模型。
3. `spec_to_series`：规范化车型名 → 车系 key 映射，支持按车型名定位车系。

分类规则（车型级 sale_status 为最终权威）：
- live：精确命中 `car_series_specs` 的 (car_series_id, car_spec_id) 车型对；
  直播判定不下放到整个车系——直播车系下未被覆盖的车型（历史停售款）
  按其自身 sale_status 归类。
- in_sale：车型 sale_status == 1 且不属于直播车型对。
- not_in_sale：车型 sale_status == 2，或状态未知/缺失（降级承接，记质量告警）。
- 车系级 sale_status 仅在「只命中车系、未点到具体车型」时作兜底。

价格话术硬规则（§5.3）：自定义价（>0）优先于官方指导价；
自定义价表述「综合优惠后 xx 万起」并取低值；无价不编造。

本模块为纯函数实现，不依赖 LLM 与 IO，便于缓存构建与测试复用。
"""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Optional, Set, Tuple

# compressed.json 中的字段名（两段式结构：判断用轻量文本 + 检索用详情库）
VEHICLE_CATALOG_KEY = "vehicle_catalog"

# 全角字符转半角的翻译表（字母/数字/空格/连接符）
_FULLWIDTH_TRANS = str.maketrans(
    "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ　－＿＋",
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz -_+",
)

# 连接符统一映射为普通连字符
_DASH_RE = re.compile(r"[—–ー﹣]+")


def normalize_vehicle_name(name: Any) -> str:
    """
    车型/车系/品牌名称归一化（检索 key 与提示词判断共用同一规则）。

    只处理表面差异：全半角、大小写、空白与连接符；
    不删除字母、数字或中间词，避免误合并不同车型。
    """
    text = "" if name is None else str(name).strip()
    if not text:
        return ""
    text = text.translate(_FULLWIDTH_TRANS)
    text = _DASH_RE.sub("-", text)
    text = re.sub(r"\s+", " ", text)
    return text.lower()

# sale_status 取值约定：1=在售，2=不在售（不存在第三种状态码）
_SALE_STATUS_IN_SALE = 1
_SALE_STATUS_NOT_IN_SALE = 2

# 在售车系/车型上需要渲染进文本的政策类字段（中文标签 -> 字段名）
_POLICY_FIELDS: Tuple[Tuple[str, str], ...] = (
    ("优惠政策", "preferential_policy"),
    ("金融政策", "finance_policy"),
    ("置换补贴", "replacement_policy"),
    ("补贴政策", "subsidy_policy"),
    ("质保政策", "warranty_policy"),
    ("其他政策", "additional_policy"),
    ("提车周期", "delivery_time"),
)

# 车型级（car_specs 内）需要渲染进在售车型清单的字段（中文标签 -> 字段名）
_SPEC_FACT_FIELDS: Tuple[Tuple[str, str], ...] = (
    ("级别", "level"),
    ("能源类型", "energy_type"),
    ("续航里程(km)", "range_km"),
    ("变速箱类型", "gearbox_type"),
    ("颜色", "color"),
    ("排量(L)", "capacity_l"),
    ("年款", "year"),
)

# 车系根节点上需要透传给 in_sale_series 的字段：价格口径 + 政策类 + 卖点。
# §5.1 第6条：列表页/根字段（指导价、自定义价、政策、卖点等）即使 spec_detail=null
# 仍是可答证据；_render_series_fact_text 依赖这些字段渲染 in_sale 车系的事实文本块。
_SERIES_ROOT_FACT_FIELDS: Tuple[str, ...] = (
    "custom_lowest_price",
    "custom_highest_price",
    "factory_guide_price",
    "factory_guide_lowest_price",
    "factory_guide_highest_price",
    *tuple(key for _, key in _POLICY_FIELDS),
    "selling_points",
)


def _text(value: Any) -> str:
    """安全转字符串：None 返回空串，其余 strip。"""
    return "" if value is None else str(value).strip()


def _sale_status_of(record: Dict[str, Any]) -> Optional[int]:
    """
    解析 sale_status：仅接受 1/2（含整数字符串），其余返回 None。

    上游可能传 int 或 str，这里统一收敛；未知值由调用方记质量告警。
    """
    raw = record.get("sale_status")
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int) and raw in (_SALE_STATUS_IN_SALE, _SALE_STATUS_NOT_IN_SALE):
        return raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped in ("1", "2"):
            return int(stripped)
    return None


def _collect_series_brand_names(series: Dict[str, Any]) -> List[str]:
    """
    收集车系展示品牌名。

    车系根节点通常没有 brand_name，品牌名在车型记录上；
    同一车系出现多个品牌名时保留候选（质量统计中告警），
    不用 car_brand_id 反推中文名。
    """
    brands: List[str] = []
    seen: Set[str] = set()
    root_brand = _text(series.get("brand_name"))
    if root_brand:
        brands.append(root_brand)
        seen.add(root_brand)
    for spec in series.get("car_specs") or []:
        if not isinstance(spec, dict):
            continue
        brand = _text(spec.get("brand_name"))
        if brand and brand not in seen:
            brands.append(brand)
            seen.add(brand)
    return brands


def _extract_live_pairs(car_series_specs: Any) -> Tuple[Set[Tuple[str, str]], Set[str]]:
    """
    从 car_series_specs 提取直播集合。

    返回：
      - live_pairs：{(car_series_id, car_spec_id)} 精确直播车型对；
      - live_series_ids：直播车系 ID 集合（含无 car_specs 的空记录）。
    """
    live_pairs: Set[Tuple[str, str]] = set()
    live_series_ids: Set[str] = set()
    if not isinstance(car_series_specs, list):
        return live_pairs, live_series_ids
    for series in car_series_specs:
        if not isinstance(series, dict):
            continue
        series_id = _text(series.get("car_series_id"))
        if series_id:
            live_series_ids.add(series_id)
        for spec in series.get("car_specs") or []:
            if not isinstance(spec, dict):
                continue
            spec_id = _text(spec.get("car_spec_id"))
            if series_id and spec_id:
                live_pairs.add((series_id, spec_id))
    return live_pairs, live_series_ids


def build_vehicle_catalog(
    all_car_series: Any,
    car_series_specs: Any,
) -> Optional[Dict[str, Any]]:
    """
    构建内部结构化车型目录（供文本渲染使用，不直接落盘）。

    每次缓存构建都从本次请求全量重建，不依赖历史目录内容；
    `all_car_series` 缺失/为空时返回 None（不生成强制分类，保持旧行为）。

    Returns:
        Optional[Dict[str, Any]]: 含 live_series / in_sale_series /
        not_in_sale_series 三个分类集合与 stats 质量统计的目录；
        输入无目录时返回 None。
    """
    if not isinstance(all_car_series, list) or not all_car_series:
        return None

    catalog: Dict[str, Any] = {
        "live_series": [],
        "in_sale_series": [],
        "not_in_sale_series": [],
        "brands": [],
        "stats": {},
    }
    stats = {
        "series_total": 0,
        "spec_total": 0,
        "live_series": 0,
        "live_spec": 0,
        "in_sale_series": 0,
        "in_sale_spec": 0,
        "not_in_sale_series": 0,
        "not_in_sale_spec": 0,
        "unknown_sale_status_spec": 0,
        "series_spec_status_conflict": 0,
        "missing_series_key": 0,
        "live_series_uncovered_spec": 0,
        "multi_brand_series": 0,
    }

    live_pairs, live_series_ids = _extract_live_pairs(car_series_specs)
    brand_set: Set[str] = set()
    seen_series_keys: Set[str] = set()
    # 兼容旧缓存的门店价格口径，同时单独收集本场直播车系价格。
    # 价格泛问应优先使用直播车口径，不能把门店其它在售车的价格混进来。
    custom_price_bounds: List[Tuple[float, float]] = []
    factory_price_bounds: List[Tuple[float, float]] = []
    live_price_bounds: List[Tuple[float, float]] = []
    live_price_bases: Set[str] = set()
    live_series_names: List[str] = []

    for series in all_car_series:
        if not isinstance(series, dict):
            continue
        series_id = _text(series.get("car_series_id"))
        series_name = _text(series.get("series_name"))
        series_key = series_id or f"name::{series_name}"
        if not series_key or series_key.endswith("name::"):
            stats["missing_series_key"] += 1
            continue
        if series_key in seen_series_keys:
            # 同一车系多条记录：按 ID 合并，跳过重复记录
            continue
        seen_series_keys.add(series_key)

        stats["series_total"] += 1
        series_status = _sale_status_of(series)
        is_live_series = series_id in live_series_ids
        if is_live_series and series_name and series_name not in live_series_names:
            live_series_names.append(series_name)
        # 旧门店价格口径收集：仅统计在售车系（sale_status=1）。
        # 该桶只在没有本场直播车型数据的旧缓存中作为兼容回退，不再作为新缓存的泛问口径。
        if series_status == _SALE_STATUS_IN_SALE:
            series_price = extract_price_fact(series)
            if series_price:
                bounds = (series_price["lowest_price"], series_price["highest_price"])
                if series_price["price_basis"] == "custom":
                    custom_price_bounds.append(bounds)
                else:
                    factory_price_bounds.append(bounds)
        # 直播车价格口径按直播车系收集。车系根节点有区间时优先使用根节点；
        # 根节点无价时，稍后从被 car_series_specs 精确覆盖的直播车型价格补齐。
        live_series_price = extract_price_fact(series) if is_live_series else None
        live_series_price_found = bool(live_series_price)
        if live_series_price:
            live_price_bounds.append(
                (live_series_price["lowest_price"], live_series_price["highest_price"])
            )
            live_price_bases.add(live_series_price["price_basis"])
        brand_names = _collect_series_brand_names(series)
        if len(brand_names) > 1:
            stats["multi_brand_series"] += 1
        display_brand = brand_names[0] if brand_names else ""
        if display_brand:
            brand_set.add(display_brand)

        live_specs: List[Dict[str, Any]] = []
        in_sale_specs: List[Dict[str, Any]] = []
        not_in_sale_spec_names: List[str] = []
        series_has_live = False
        series_has_in_sale = False
        series_has_not_in_sale = False

        for spec in series.get("car_specs") or []:
            if not isinstance(spec, dict):
                continue
            stats["spec_total"] += 1
            spec_id = _text(spec.get("car_spec_id"))
            spec_name = _text(spec.get("spec_name"))
            spec_status = _sale_status_of(spec)

            # 分类：先判直播车型对（精确到 (车系ID, 车型ID)），再按车型级状态
            if series_id and spec_id and (series_id, spec_id) in live_pairs:
                source = "live"
            elif spec_status == _SALE_STATUS_IN_SALE:
                source = "in_sale"
            else:
                # sale_status=2、未知/缺失统一按不在售边界承接；未知记质量告警
                source = "not_in_sale"
                if spec_status is None:
                    stats["unknown_sale_status_spec"] += 1

            # 车系级与车型级冲突：一律以车型级为准，记一次冲突统计
            if series_status is not None and spec_status is not None and series_status != spec_status:
                stats["series_spec_status_conflict"] += 1

            if source == "live":
                live_specs.append(
                    {
                        "spec_name": spec_name,
                        "car_spec_id": spec_id,
                        # 直播车详细配置由 car_specs_description / car_series_specs 提供
                        "detail_ref": "live_car_specs",
                    }
                )
                series_has_live = True
                # 某些目录只有车型级价格，车系根节点没有价格字段；此时用直播车型
                # 的价格形成直播车系范围，且不把非直播车型带入泛问口径。
                if not live_series_price_found:
                    spec_price = extract_price_fact(spec)
                    if spec_price:
                        live_price_bounds.append(
                            (spec_price["lowest_price"], spec_price["highest_price"])
                        )
                        live_price_bases.add(spec_price["price_basis"])
            elif source == "in_sale":
                # 在售车保留完整车型对象（根字段价格/政策/卖点，渲染时使用）
                in_sale_specs.append(copy.deepcopy(spec))
                series_has_in_sale = True
            else:
                not_in_sale_spec_names.append(spec_name)
                series_has_not_in_sale = True
                if is_live_series:
                    # 直播车系下未被 car_series_specs 覆盖的车型（历史停售款，正常情况）
                    stats["live_series_uncovered_spec"] += 1

        base = {
            "brand_name": display_brand,
            "series_name": series_name,
            "car_series_id": series_id,
            "sale_status": series_status if series_status is not None else 0,
        }
        # 透传车系根节点的价格/政策/卖点字段：fact_text 渲染依赖它们（§5.1 第6条），
        # 只透传非 None 值，避免把空字段写进目录。
        for field in _SERIES_ROOT_FACT_FIELDS:
            if series.get(field) is not None:
                base[field] = series.get(field)
        if series_has_live:
            catalog["live_series"].append({**base, "specs": live_specs})
            stats["live_series"] += 1
            stats["live_spec"] += len(live_specs)
        if series_has_in_sale:
            catalog["in_sale_series"].append({**base, "car_specs": in_sale_specs})
            stats["in_sale_series"] += 1
            stats["in_sale_spec"] += len(in_sale_specs)
        if series_has_not_in_sale:
            catalog["not_in_sale_series"].append(
                {**base, "spec_names": not_in_sale_spec_names}
            )
            stats["not_in_sale_series"] += 1
            stats["not_in_sale_spec"] += len(not_in_sale_spec_names)

    catalog["brands"] = sorted(brand_set)
    catalog["stats"] = stats
    def _build_price_scope(
        custom_bounds: List[Tuple[float, float]],
        factory_bounds: List[Tuple[float, float]],
        series_names: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        if custom_bounds:
            scope: Dict[str, Any] = {
                "price_basis": "custom",
                "lowest_price": min(b[0] for b in custom_bounds),
                "highest_price": max(b[1] for b in custom_bounds),
            }
            if series_names:
                scope["live_series_names"] = list(series_names)
            return scope
        if factory_bounds:
            scope = {
                "price_basis": "factory_guide",
                "lowest_price": min(b[0] for b in factory_bounds),
                "highest_price": max(b[1] for b in factory_bounds),
            }
            if series_names:
                scope["live_series_names"] = list(series_names)
            return scope
        return None

    def _build_live_price_scope() -> Optional[Dict[str, Any]]:
        if not live_price_bounds:
            return None
        if len(live_price_bases) == 1:
            price_basis = next(iter(live_price_bases))
        else:
            # 每个直播车系先按自身“自定义价优先、否则指导价”取数。
            # 多车系口径不一致时使用中性范围，不能把指导价伪装成优惠价。
            price_basis = "mixed"
        scope: Dict[str, Any] = {
            "price_basis": price_basis,
            "lowest_price": min(bounds[0] for bounds in live_price_bounds),
            "highest_price": max(bounds[1] for bounds in live_price_bounds),
        }
        if live_series_names:
            scope["live_series_names"] = list(live_series_names)
        return scope

    # 新缓存有明确的 car_series_specs 时，store_price_scope 实际表示“本场直播车系”
    # 口径；只有旧缓存没有直播集合时才回退到原门店全量口径，保持兼容。
    store_price_scope = (
        _build_live_price_scope()
        if live_series_ids
        else _build_price_scope(custom_price_bounds, factory_price_bounds)
    )
    catalog["store_price_scope"] = store_price_scope
    return catalog


def extract_price_fact(record: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    从车系/车型记录提取价格事实（价格话术硬规则 §5.3）。

    取数顺序：自定义价（custom_lowest_price/custom_highest_price，>0 有效）
    优先于官方指导价（factory_guide_price / factory_guide_lowest_price /
    factory_guide_highest_price）。返回口径标记 price_basis 与低值/高值（单位：元）。

    无任何有效价格时返回 None（该主题不可答，禁止编造）。
    """
    if not isinstance(record, dict):
        return None

    def _num(value: Any) -> Optional[float]:
        if isinstance(value, bool) or value is None:
            return None
        if isinstance(value, (int, float)) and value > 0:
            return float(value)
        if isinstance(value, str):
            stripped = value.strip()
            try:
                parsed = float(stripped)
                if parsed > 0:
                    return parsed
            except ValueError:
                return None
        return None

    custom_low = _num(record.get("custom_lowest_price"))
    custom_high = _num(record.get("custom_highest_price"))
    if custom_low or custom_high:
        return {
            "price_basis": "custom",
            "lowest_price": custom_low or custom_high,
            "highest_price": custom_high or custom_low,
        }

    # 车型级用 factory_guide_price 单值；车系级用 lowest/highest 区间
    guide_single = _num(record.get("factory_guide_price"))
    guide_low = _num(record.get("factory_guide_lowest_price"))
    guide_high = _num(record.get("factory_guide_highest_price"))
    if guide_single:
        return {
            "price_basis": "factory_guide",
            "lowest_price": guide_single,
            "highest_price": guide_single,
        }
    if guide_low or guide_high:
        return {
            "price_basis": "factory_guide",
            "lowest_price": guide_low or guide_high,
            "highest_price": guide_high or guide_low,
        }
    return None


def _format_wan(value: float) -> str:
    """元转万元文本：整数不带小数点，小数最多两位。"""
    wan = value / 10000.0
    if wan == int(wan):
        return str(int(wan))
    return f"{wan:.2f}".rstrip("0").rstrip(".")


def _render_price_text(price: Optional[Dict[str, Any]]) -> str:
    """
    按价格硬规则渲染价格短语。

    - 自定义价：「综合优惠后 xx 万起」（有区间时"xx-xx 万起"，对外仍以低值起步）；
    - 官方指导价：「官方指导价 xx-xx 万」（明确口径，不伪装优惠价）；
    - 无价：空串（不可答，不编造）。
    """
    if not price:
        return ""
    low = _format_wan(price["lowest_price"])
    high = _format_wan(price["highest_price"])
    price_basis = price.get("price_basis")
    if price_basis == "custom":
        range_text = low if low == high else f"{low}-{high}"
        return f"综合优惠后 {range_text} 万起"
    range_text = low if low == high else f"{low}-{high}"
    if price_basis == "factory_guide":
        return f"官方指导价 {range_text} 万"
    if price_basis == "mixed":
        return f"本场直播车系价格范围 {range_text} 万"
    return ""


def render_store_price_scope(scope: Optional[Dict[str, Any]]) -> str:
    """渲染门店价格口径文本（价格泛问兜底用）。

    复用价格话术硬规则：自定义价→「综合优惠后 xx 万起」；官方价→「官方指导价 xx-xx 万」；
    多直播车系混合口径→「本场直播车系价格范围 xx-xx 万」。
    scope 为空时返回空串。
    """
    if not isinstance(scope, dict):
        return ""
    return _render_price_text(scope)


def build_catalog_names_text(catalog: Optional[Dict[str, Any]]) -> str:
    """
    渲染轻量名称清单文本（注入 controls.py 控制小模型提示词）。

    只含分类标签 + 车系名 + 车型名 + 品牌名，不含价格/政策/卖点详情，
    供小模型判断用户评论提到的车属于哪一类并返回车系/车型名。
    """
    if not isinstance(catalog, dict):
        return ""
    stats = catalog.get("stats") or {}

    lines: List[str] = [
        "【门店车型名称清单】",
        (
            f"本场直播车系 {stats.get('live_series', 0)} 个/车型 {stats.get('live_spec', 0)} 款；"
            f"门店在售(非直播)车系 {stats.get('in_sale_series', 0)} 个/车型 {stats.get('in_sale_spec', 0)} 款；"
            f"门店目录内不在售车系 {stats.get('not_in_sale_series', 0)} 个。"
        ),
    ]

    # 一、直播车：车系名 + 车型名（详细配置由现有直播链路提供）
    lines.append("")
    lines.append("一、本场直播车（在播，按完整直播配置正常回答）")
    for series in catalog.get("live_series") or []:
        brand = _text(series.get("brand_name"))
        name = _text(series.get("series_name"))
        spec_names = [
            _text(spec.get("spec_name"))
            for spec in series.get("specs") or []
            if _text(spec.get("spec_name"))
        ]
        head = f"- {brand} {name}" if brand else f"- {name}"
        if spec_names:
            lines.append(f"{head}｜车型：{'；'.join(spec_names)}")
        else:
            lines.append(head)

    # 二、门店在售（非直播）：车系名 + 车型名（详情按命中车系检索注入）
    lines.append("")
    lines.append("二、门店在售车（非本场直播；可回答基础事实并引导留资、回拉直播车）")
    for series in catalog.get("in_sale_series") or []:
        brand = _text(series.get("brand_name"))
        name = _text(series.get("series_name"))
        spec_names = [
            _text(spec.get("spec_name"))
            for spec in series.get("car_specs") or []
            if _text(spec.get("spec_name"))
        ]
        head = f"- {brand} {name}" if brand else f"- {name}"
        if spec_names:
            lines.append(f"{head}｜车型：{'；'.join(spec_names)}")
        else:
            lines.append(head)

    # 三、门店不在售：车系名清单（与一、二节同构，逐行带品牌前缀）。
    # 注意：不得使用顿号连排的紧凑文本——小模型（意图分类）无法把顿号串里的条目
    # 识别为车系名（实测"小蚂蚁/QQ冰淇淋"被判"其他"、"欧萌达"被判"竞品咨询"），
    # 逐行"- 品牌 车系"结构化后才能被当作目录条目命中。
    lines.append("")
    lines.append("三、门店目录内但不在售的车系（含历史停售/未上市；不答配置细节，按留资承接处理）")
    for series in catalog.get("not_in_sale_series") or []:
        brand = _text(series.get("brand_name"))
        name = _text(series.get("series_name"))
        if not name:
            continue
        head = f"- {brand} {name}" if brand else f"- {name}"
        lines.append(head)

    # 四、门店经营品牌
    brands = catalog.get("brands") or []
    if brands:
        lines.append("")
        lines.append(f"四、门店经营品牌：{'、'.join(brands)}")

    return "\n".join(lines)


def _render_spec_fact_fields(spec: Dict[str, Any]) -> str:
    """渲染车型级业务字段（级别/能源类型/续航/变速箱/颜色/排量/年款）。

    跳过空值与 0 值（0 在 range_km/capacity_l 中表示不适用/未填写）。
    """
    parts: List[str] = []
    for label, key in _SPEC_FACT_FIELDS:
        value = spec.get(key)
        text = _text(value)
        if not text:
            continue
        # 0 与 0.0 视为空值（续航/排量未填或纯电不适用）
        if text in ("0", "0.0"):
            continue
        parts.append(f"{label}：{text}")
    return "；".join(parts)


def _render_spec_policy_fields(spec: Dict[str, Any]) -> str:
    """渲染车型级政策字段（优惠/金融/置换/补贴/质保/提车等）。

    车型级政策可能与车系级不同，按"车系下所有在售车型所有信息都送"的要求单独渲染；
    字段为空则返回空串。
    """
    parts: List[str] = []
    for label, key in _POLICY_FIELDS:
        value = _text(spec.get(key))
        if value:
            parts.append(f"{label}：{value}")
    return "；".join(parts)


def _render_spec_detail(spec_detail: Any) -> str:
    """渲染车型级完整配置对象 spec_detail（可答事实，非卖点营销）。

    值为对象时按"分类 → 键值对"扁平渲染；null/非对象返回空串。
    当前多数缓存 spec_detail 为 null，本函数保留结构以兼容有配置的目录。
    """
    if not isinstance(spec_detail, dict) or not spec_detail:
        return ""
    parts: List[str] = []
    for category, fields in spec_detail.items():
        if isinstance(fields, dict):
            kv = [f"{k}：{_text(v)}" for k, v in fields.items() if _text(v)]
            if kv:
                parts.append(f"{category}（{'；'.join(kv)}）")
        else:
            text = _text(fields)
            if text:
                parts.append(f"{category}：{text}")
    return "；".join(parts)


def _render_spec_full_fact(spec: Dict[str, Any]) -> str:
    """渲染单个在售车型的完整可答信息：业务字段 + 价格 + 政策 + 配置详情。

    这是"车系下所有在售车型所有信息都进主提示词"的落地入口；
    卖点（selling_points）仍按车系级"销售卖点："单独渲染、不并入本函数，
    避免营销形容词污染控制层可答性判定（见 _detect_unanswerable_topic_keyword）。
    """
    parts: List[str] = []
    business = _render_spec_fact_fields(spec)
    if business:
        parts.append(business)
    price = extract_price_fact(spec)
    if price:
        parts.append(_render_price_text(price))
    policy = _render_spec_policy_fields(spec)
    if policy:
        parts.append(policy)
    detail = _render_spec_detail(spec.get("spec_detail"))
    if detail:
        parts.append(detail)
    return "；".join(parts)


def _render_series_fact_text(series: Dict[str, Any]) -> str:
    """
    渲染单个在售车系的事实文本块（命中后注入主提示词的可答证据）。

    内容：价格口径（§5.3 硬规则）+ 政策类字段 + 销售卖点 + 在售车型清单
    （车型级价格与业务字段随行渲染）。未列出的字段即不可答，禁止主模型编造。
    """
    brand = _text(series.get("brand_name"))
    name = _text(series.get("series_name"))
    head = f"{brand} {name}".strip()
    # 政策类字段在前、价格口径殿后：用户问"有什么优惠/政策"时，模型优先命中权益政策内容，
    # 而不是先捡"综合优惠后 xx 万起"这种价格口径话术（价格口径只用于"多少钱/落地价"类问题）。
    facts: List[str] = []
    for label, key in _POLICY_FIELDS:
        value = _text(series.get(key))
        if value:
            facts.append(f"{label}：{value}")
    series_price = extract_price_fact(series)
    if series_price:
        facts.append(_render_price_text(series_price))

    lines: List[str] = []
    if facts:
        lines.append(f"{head}：" + "；".join(facts))
    else:
        lines.append(head)
    # 销售卖点单独成行、不并入 facts 主行：卖点是营销形容词（如"大空间/长续航/低油耗"），
    # 不含具体数值，不能作为技术主题（空间/续航/油耗等）可答性的证据。
    # 单独成行后，控制层 _detect_unanswerable_topic_keyword 按行剔除"销售卖点："，
    # 避免用户问"续航多少"时因卖点含"长续航"三字被误判可答而诱导主模型编造数值。
    selling_points = _text(series.get("selling_points"))
    if selling_points:
        lines.append(f"销售卖点：{selling_points}")
    spec_parts: List[str] = []
    for spec in series.get("car_specs") or []:
        spec_name = _text(spec.get("spec_name"))
        if not spec_name:
            continue
        spec_fact = _render_spec_full_fact(spec)
        if spec_fact:
            spec_parts.append(f"{spec_name}（{spec_fact}）")
        else:
            spec_parts.append(spec_name)
    if spec_parts:
        lines.append(f"在售车型：{'；'.join(spec_parts)}")
    return "\n".join(lines)


def build_vehicle_catalog_payload(
    all_car_series: Any,
    car_series_specs: Any,
) -> Optional[Dict[str, Any]]:
    """
    构建两段式 vehicle_catalog 载荷（写入 compressed.json）。

    返回结构：
    {
      "names_text": "轻量名称清单（controls 小模型判断用）",
      "series_details": {
        "<规范化车系名>": {
          "source": "live|in_sale|not_in_sale",
          "brand_name": "...", "series_name": "...",
          "car_series_id": "...",
          "fact_text": "在售车型事实文本块；纯 live/not_in_sale 车系为空串",
          "spec_names": ["车型名", ...],
          "live_spec_names": ["直播车型名", ...],
          "in_sale_spec_names": ["在售车型名", ...],
          "not_in_sale_spec_names": ["停售车型名", ...]
        }
      },
      "spec_to_series": {"<规范化车型名>": "<规范化车系名>"},
      "store_price_scope": {
        "price_basis": "custom|factory_guide|mixed",
        "lowest_price": 数字, "highest_price": 数字,
        "live_series_names": ["直播车系名", ...]
      } | null
    }

    all_car_series 缺失/为空时返回 None（不生成强制分类，保持旧行为）。
    """
    catalog = build_vehicle_catalog(all_car_series, car_series_specs)
    if catalog is None:
        return None

    series_details: Dict[str, Dict[str, Any]] = {}
    spec_to_series: Dict[str, str] = {}
    # 车系级 source 就高不就低：直播车系下可能同时存在直播/在售/停售车型
    _source_rank = {"live": 2, "in_sale": 1, "not_in_sale": 0}

    def _register_series(series: Dict[str, Any], source: str, fact_text: str, spec_names: List[str]) -> None:
        display_name = _text(series.get("series_name"))
        key = normalize_vehicle_name(display_name)
        if not key:
            return
        entry = series_details.get(key)
        if entry is None:
            entry = {
                "source": source,
                "brand_name": _text(series.get("brand_name")),
                "series_name": display_name,
                "car_series_id": _text(series.get("car_series_id")),
                "fact_text": fact_text if source == "in_sale" else "",
                "spec_names": [],
                "live_spec_names": [],
                "in_sale_spec_names": [],
                "not_in_sale_spec_names": [],
            }
            series_details[key] = entry
        else:
            # 同一车系落入多个分类（如直播车系下的停售款）：车系级取最高优先级
            if _source_rank[source] > _source_rank[entry["source"]]:
                entry["source"] = source
            # 在售事实块独立保留：车系兼有直播与在售车型时仍可按需注入
            if source == "in_sale" and fact_text and not entry["fact_text"]:
                entry["fact_text"] = fact_text
        # 车型级 source 名单：lookup 时按命中的车型名做权威判定（§5.1 第3条）
        if source == "live":
            source_bucket = entry["live_spec_names"]
        elif source == "in_sale":
            source_bucket = entry["in_sale_spec_names"]
        else:
            source_bucket = entry["not_in_sale_spec_names"]
        for spec_name in spec_names:
            if not spec_name:
                continue
            if spec_name not in entry["spec_names"]:
                entry["spec_names"].append(spec_name)
            spec_key = normalize_vehicle_name(spec_name)
            if spec_key and spec_key not in spec_to_series:
                spec_to_series[spec_key] = key
            if spec_name not in source_bucket:
                source_bucket.append(spec_name)

    # live：fact_text 为空（详细配置走现有 car_specs_description 直播链路）
    for series in catalog.get("live_series") or []:
        spec_names = [
            _text(spec.get("spec_name"))
            for spec in series.get("specs") or []
            if _text(spec.get("spec_name"))
        ]
        _register_series(series, "live", "", spec_names)

    # in_sale：fact_text 为该车系完整可答事实块
    for series in catalog.get("in_sale_series") or []:
        spec_names = [
            _text(spec.get("spec_name"))
            for spec in series.get("car_specs") or []
            if _text(spec.get("spec_name"))
        ]
        _register_series(series, "in_sale", _render_series_fact_text(series), spec_names)

    # not_in_sale：只保留车系名与车型名（spec_names 供检索定位，不含配置）
    for series in catalog.get("not_in_sale_series") or []:
        spec_names = [
            _text(name)
            for name in series.get("spec_names") or []
            if _text(name)
        ]
        _register_series(series, "not_in_sale", "", spec_names)

    return {
        "names_text": build_catalog_names_text(catalog),
        "series_details": series_details,
        "spec_to_series": spec_to_series,
        "store_price_scope": catalog.get("store_price_scope"),
    }


def lookup_series_detail(
    payload: Optional[Dict[str, Any]],
    series_name: Any = None,
    spec_name: Any = None,
) -> Optional[Dict[str, Any]]:
    """
    按车系名或车型名检索命中车系的详情条目（answer 侧按需取数入口）。

    检索顺序：
    1. 车型名规范化后经 spec_to_series 定位车系 key（精确定位所属车系）；
    2. 车系名规范化后直接作为 key 查 series_details；
    3. 未命中返回 None（调用方回退现有行为）。

    返回 series_details 中的条目（含 source 与 fact_text）。
    """
    if not isinstance(payload, dict):
        return None
    details = payload.get("series_details")
    spec_map = payload.get("spec_to_series")
    if not isinstance(details, dict) or not isinstance(spec_map, dict):
        return None

    spec_key = normalize_vehicle_name(spec_name)
    if spec_key:
        series_key = spec_map.get(spec_key)
        if isinstance(series_key, str) and series_key in details:
            entry = dict(details[series_key])
            entry["matched_by"] = "spec"
            entry["matched_spec_name"] = str(spec_name).strip()
            # 车型级修正（§5.1 第3条）：source 的最终权威是车型级归属，
            # 不能因所属车系在播/在售就一刀切。按命中的车型名在三个名单中定位：
            # - 直播车型名单 → live（不注入 fact_text）
            # - 在售车型名单 → in_sale（注入该车系 fact_text）
            # - 停售车型名单 → not_in_sale（清空 fact_text，不答配置）
            live_keys = {
                normalize_vehicle_name(name)
                for name in entry.get("live_spec_names") or []
            }
            in_sale_keys = {
                normalize_vehicle_name(name)
                for name in entry.get("in_sale_spec_names") or []
            }
            not_in_sale_keys = {
                normalize_vehicle_name(name)
                for name in entry.get("not_in_sale_spec_names") or []
            }
            if spec_key in not_in_sale_keys:
                entry["source"] = "not_in_sale"
                entry["fact_text"] = ""
            elif spec_key in live_keys:
                entry["source"] = "live"
                entry["fact_text"] = ""
            elif spec_key in in_sale_keys:
                entry["source"] = "in_sale"
            return entry

    series_key = normalize_vehicle_name(series_name)
    if series_key and series_key in details:
        entry = dict(details[series_key])
        entry["matched_by"] = "series"
        entry["matched_spec_name"] = ""
        return entry

    return None


def build_store_in_sale_vehicles_text(payload: Optional[Dict[str, Any]]) -> str:
    """渲染门店在售车系+车型名清单（注入主提示词 2.6 模型兜底）。

    只含品牌、车系名与在售车型名，不含价格/政策/卖点等额外参数；
    命中在售车系时的事实由运行时 vehicle_match 控制块按 series_details.fact_text 注入。
    """
    if not isinstance(payload, dict):
        return ""
    details = payload.get("series_details")
    if not isinstance(details, dict):
        return ""
    lines: List[str] = []
    for entry in details.values():
        if not isinstance(entry, dict):
            continue
        if _text(entry.get("source")) != "in_sale":
            continue
        brand = _text(entry.get("brand_name"))
        name = _text(entry.get("series_name"))
        if not name:
            continue
        spec_names = [
            _text(n) for n in entry.get("in_sale_spec_names") or [] if _text(n)
        ]
        head = f"{brand} {name}" if brand else name
        if spec_names:
            lines.append(f"- {head}｜车型：{'；'.join(spec_names)}")
        else:
            lines.append(f"- {head}")
    return "\n".join(lines)


def build_store_not_in_sale_vehicles_text(payload: Optional[Dict[str, Any]]) -> str:
    """渲染门店非在售车系+车型名清单（注入主提示词 2.7 模型兜底）。

    只含品牌、车系名与不在售车型名，不含价格/政策/卖点等额外参数；
    非在售车不答配置，回复走 not_in_sale 留资承接（车型名仅供模型识别归属）。
    """
    if not isinstance(payload, dict):
        return ""
    details = payload.get("series_details")
    if not isinstance(details, dict):
        return ""
    lines: List[str] = []
    for entry in details.values():
        if not isinstance(entry, dict):
            continue
        if _text(entry.get("source")) != "not_in_sale":
            continue
        brand = _text(entry.get("brand_name"))
        name = _text(entry.get("series_name"))
        if not name:
            continue
        spec_names = [
            _text(n) for n in entry.get("not_in_sale_spec_names") or [] if _text(n)
        ]
        head = f"{brand} {name}" if brand else name
        if spec_names:
            lines.append(f"- {head}｜车型：{'；'.join(spec_names)}")
        else:
            lines.append(f"- {head}")
    return "\n".join(lines)


__all__ = [
    "VEHICLE_CATALOG_KEY",
    "normalize_vehicle_name",
    "build_vehicle_catalog",
    "build_vehicle_catalog_payload",
    "build_catalog_names_text",
    "build_store_in_sale_vehicles_text",
    "build_store_not_in_sale_vehicles_text",
    "lookup_series_detail",
    "extract_price_fact",
    "render_store_price_scope",
]
