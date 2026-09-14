from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from common.utils.cache_file_cache import load_cache_json
from common.utils.cache_metadata import load_original_params_doc
from common.utils.goods_info_parser import extract_dialogue_goods_content_fallbacks


_ARABIC_ITEM_NUMBER_PATTERN = re.compile(
    r"(?:第)?(\d{1,3})\s*(?:号|#|个)?\s*(?:链接|商品|券)"
)
_CHINESE_ITEM_NUMBER_PATTERN = re.compile(
    r"(?:第)?([零〇一二两三四五六七八九十百]{1,8})\s*(?:号|个)?\s*(?:链接|商品|券)"
)
# 显式券名识别：商品元数据里以「专用XXXX膨胀金」格式命名的券（如"瑞虎8 PRO"专用22000膨胀金）。
# 用锚定式正则匹配，避免子串误伤（如 1000 命中 22000）。支持整数和小数金额（如 12345.67）。
_EXPLICIT_AMOUNT_COUPON_NAME_PATTERN = re.compile(r"专用(\d{4,}(?:\.\d+)?)\s*膨胀金")
# 4 位及以上独立金额（覆盖膨胀金/优惠券等各类金额量级），用于从用户 query 中提取显式券额。
# 支持小数金额（如 12345.67 元），小数部分可选。
_EXPLICIT_AMOUNT_QUERY_TOKEN_PATTERN = re.compile(r"(?<!\d)(\d{4,}(?:\.\d+)?)(?!\d)")
# 中文金额表达：如"两万二"→22000、"三万"→30000、"两万一"→21000。
# 匹配「X万Y」格式，X/Y 为中文数字，Y 可选（"三万"无 Y）。
_CN_AMOUNT_PATTERN = re.compile(
    r"([零〇一二两三四五六七八九])万([零〇一二两三四五六七八九])?(?:千)?"
)
# 「这张券/券/膨胀金/优惠」等券类关键词，配合金额使用时触发显式券名命中。
_COUPON_KEYWORD_PATTERN = re.compile(r"(这张券|那张券|张券|这个券|那个券|券|膨胀金|优惠券|优惠)")
_PRODUCT_RELATED_PATTERN = re.compile(
    r"(商品|链接|团购券|这个券|券|权益|套餐|服务|包含|优惠|活动|适用|使用|核销|下单|购买|怎么买|怎么拍|怎么下)"
)
_CJK_PATTERN = re.compile(r"[\u4e00-\u9fff]+")
_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]+")
_GENERIC_PRODUCT_TERMS = {
    "商品",
    "链接",
    "团购",
    "团购券",
    "这个",
    "那个",
    "详情",
    "内容",
    "权益",
    "套餐",
    "服务",
    "包含",
    "优惠",
    "活动",
    "适用",
    "使用",
    "核销",
    "下单",
    "购买",
    "怎么",
    "怎么买",
    "怎么拍",
    "怎么下",
    "什么",
    "多少",
    "可以",
    "能不能",
    "有没有",
}

_CN_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}


def _norm_text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _normalize_item_number(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    text = _norm_text(value)
    if not text:
        return None
    if re.fullmatch(r"\d+", text):
        number = int(text)
        return number if number > 0 else None
    return _parse_chinese_number(text)


def _parse_chinese_number(text: str) -> Optional[int]:
    """解析“十/十一/二十/一百”等常见商品序号写法。"""
    raw = _norm_text(text)
    if not raw:
        return None
    if raw in _CN_DIGITS:
        number = _CN_DIGITS[raw]
        return number if number > 0 else None

    if "百" in raw:
        left, _, right = raw.partition("百")
        hundreds = _CN_DIGITS.get(left, 1 if not left else None)
        if hundreds is None:
            return None
        tail = _parse_chinese_number(right) if right else 0
        if tail is None:
            return None
        number = hundreds * 100 + tail
        return number if number > 0 else None

    if "十" in raw:
        left, _, right = raw.partition("十")
        tens = _CN_DIGITS.get(left, 1 if not left else None)
        ones = _CN_DIGITS.get(right, 0 if not right else None)
        if tens is None or ones is None:
            return None
        number = tens * 10 + ones
        return number if number > 0 else None

    return None


def extract_goods_item_number_from_text(text: str) -> Optional[int]:
    """从“1号链接/一号链接/第2个商品”里抽取商品序号。"""
    compact = re.sub(r"\s+", "", _norm_text(text))
    if not compact:
        return None

    match = _ARABIC_ITEM_NUMBER_PATTERN.search(compact)
    if match:
        return _normalize_item_number(match.group(1))

    match = _CHINESE_ITEM_NUMBER_PATTERN.search(compact)
    if match:
        return _normalize_item_number(match.group(1))
    return None


def _load_compressed_goods_info(cache_dir: str | Path) -> List[Dict[str, Any]]:
    path = Path(cache_dir) / "compressed.json"
    try:
        doc = load_cache_json(path)
    except (OSError, json.JSONDecodeError):
        return []
    goods_info = doc.get("goods_info") if isinstance(doc, dict) else None
    return goods_info if isinstance(goods_info, list) else []


def _normalize_goods_item(item: Any) -> Dict[str, Any]:
    if not isinstance(item, dict):
        return {}
    goods_id = _norm_text(item.get("goods_id"))
    item_number = _normalize_item_number(item.get("item_number"))
    if not goods_id and item_number is None:
        return {}
    payload: Dict[str, Any] = {"goods_id": goods_id}
    if item_number is not None:
        payload["item_number"] = item_number
    return payload


def _goods_from_goods_info(goods_info: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    goods: List[Dict[str, Any]] = []
    for item in goods_info:
        normalized = _normalize_goods_item(item)
        if normalized.get("goods_id"):
            goods.append(normalized)
    return goods


def _goods_candidates_from_goods_info(goods_info: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    for item in goods_info:
        normalized = _normalize_goods_item(item)
        if not normalized.get("goods_id"):
            continue
        normalized["match_text"] = _norm_text(item.get("detail"))
        candidates.append(normalized)
    return candidates


def _load_original_dialogue_goods_candidates(cache_dir: str | Path) -> List[Dict[str, Any]]:
    original_params = load_original_params_doc(Path(cache_dir)) or {}
    candidates: List[Dict[str, Any]] = []
    # compressed.dialogues_flattened 已经融合话术，不能还原 goods 与同级 content 的关系。
    # 因此商品详情缺失时必须回 original_params.json 提取原始绑定语料。
    for item in extract_dialogue_goods_content_fallbacks(original_params):
        normalized = _normalize_goods_item(item)
        if not normalized.get("goods_id"):
            continue
        normalized["match_text"] = _norm_text(item.get("detail"))
        candidates.append(normalized)
    return candidates


def _load_original_dialogue_goods(cache_dir: str | Path) -> List[Dict[str, Any]]:
    original_params = load_original_params_doc(Path(cache_dir)) or {}
    goods: List[Dict[str, Any]] = []
    for item in extract_dialogue_goods_content_fallbacks(original_params):
        normalized = _normalize_goods_item(item)
        if normalized.get("goods_id"):
            goods.append(normalized)
    return goods


def _goods_from_current_context(runtime_controls: Dict[str, Any]) -> List[Dict[str, Any]]:
    context = runtime_controls.get("current_goods_context")
    if not isinstance(context, dict):
        return []
    current_goods = context.get("goods")
    if not isinstance(current_goods, list):
        return []
    goods: List[Dict[str, Any]] = []
    for item in current_goods:
        normalized = _normalize_goods_item(item)
        if normalized.get("goods_id"):
            goods.append(normalized)
    return goods


def _dedupe_goods(goods: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    deduped: List[Dict[str, Any]] = []
    seen: set[tuple[str, Any]] = set()
    for item in goods:
        goods_id = _norm_text(item.get("goods_id"))
        if not goods_id:
            continue
        key = (goods_id, item.get("item_number"))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(dict(item))
    return deduped


def _public_goods_payload(item: Dict[str, Any]) -> Dict[str, Any]:
    payload = {"goods_id": _norm_text(item.get("goods_id"))}
    item_number = _normalize_item_number(item.get("item_number"))
    if item_number is not None:
        payload["item_number"] = item_number
    return payload


def _query_match_terms(text: str) -> set[str]:
    normalized = _norm_text(text).lower()
    if not normalized:
        return set()
    terms: set[str] = set()
    for match in _TOKEN_PATTERN.findall(normalized):
        if not match or match in _GENERIC_PRODUCT_TERMS:
            continue
        if _CJK_PATTERN.fullmatch(match):
            # 生成 2/3 字片段，适配“保养套餐包含什么”这类短问法。
            for size in (2, 3):
                if len(match) < size:
                    continue
                for index in range(0, len(match) - size + 1):
                    term = match[index:index + size]
                    if term not in _GENERIC_PRODUCT_TERMS:
                        terms.add(term)
            if len(match) >= 4 and match not in _GENERIC_PRODUCT_TERMS:
                terms.add(match)
        elif len(match) >= 2:
            terms.add(match)
    return terms


def _content_match_score(question: str, candidate_text: str) -> int:
    content = _norm_text(candidate_text).lower()
    if not content:
        return 0
    score = 0
    for term in _query_match_terms(question):
        if term in content:
            score += max(1, len(term) - 1)
    return score


def _match_goods_by_content(
    *,
    question: str,
    candidates: List[Dict[str, Any]],
    source: str,
) -> Dict[str, Any]:
    scored: List[tuple[int, Dict[str, Any]]] = []
    for item in candidates:
        score = _content_match_score(question, _norm_text(item.get("match_text")))
        if score > 0:
            scored.append((score, item))
    if not scored:
        return _build_matched_goods_payload(source="none", goods=[])

    scored.sort(key=lambda pair: pair[0], reverse=True)
    best_score = scored[0][0]
    best_items = [
        item for score, item in scored
        if score == best_score
    ]
    deduped = _dedupe_goods([_public_goods_payload(item) for item in best_items])
    # 多个商品同分时不强行返回，避免把商品相关问题错绑到任意一个 goods_id。
    if len(deduped) != 1:
        return _build_matched_goods_payload(source="none", goods=[])
    return _build_matched_goods_payload(source=source, goods=deduped)


def _match_specific_goods_by_content(
    *,
    question: str,
    candidates: List[Dict[str, Any]],
    source: str,
) -> Dict[str, Any]:
    """匹配未带券类关键词、但包含明确商品实体的短问法。"""
    specific_terms = [term for term in _query_match_terms(question) if len(term) >= 3]
    if not specific_terms:
        return _build_matched_goods_payload(source="none", goods=[])

    scored: List[tuple[int, Dict[str, Any]]] = []
    for item in candidates:
        content = _norm_text(item.get("match_text")).lower()
        score = sum(len(term) for term in specific_terms if term in content)
        if score > 0:
            scored.append((score, item))
    if not scored:
        return _build_matched_goods_payload(source="none", goods=[])

    scored.sort(key=lambda pair: pair[0], reverse=True)
    best_score = scored[0][0]
    best_items = [item for score, item in scored if score == best_score]
    deduped = _dedupe_goods([_public_goods_payload(item) for item in best_items])
    if len(deduped) != 1:
        return _build_matched_goods_payload(source="none", goods=[])
    return _build_matched_goods_payload(source=source, goods=deduped)


def _match_explicit_amount_coupon(
    *,
    question: str,
    candidates: List[Dict[str, Any]],
    source: str = "explicit_amount_match",
) -> Dict[str, Any]:
    """高置信规则：用户 query 中出现独立金额数字或中文金额表达 + 券类关键词时，
    用商品元数据中「专用XXXX膨胀金」的精确格式锚定匹配，作为弱模型的兜底。

    支持的金额表达：
    - 阿拉伯数字：如 21000、22000、30000、12345.67（4 位及以上，支持小数）
    - 中文金额：如"两万二"→22000、"三万"→30000、"两万一"→21000

    触发条件（全部满足才命中）：
    1. 用户 query 里出现独立金额数字或中文金额表达；
    2. 同时出现「券/膨胀金/优惠」等券类关键词；
    3. 在 goods_info 的 detail 中用 `专用{金额}膨胀金` 精确格式匹配到唯一条目。

    不满足任一条件即返回空结果，不影响后续语义匹配或模型判断。
    """
    text = _norm_text(question)
    if not text:
        return _build_matched_goods_payload(source="none", goods=[])

    # 先检查是否含券类关键词，避免裸数字（如 "看一下22000" 不带券）被误触发。
    if not _COUPON_KEYWORD_PATTERN.search(text):
        return _build_matched_goods_payload(source="none", goods=[])

    # 收集所有候选金额字符串：阿拉伯数字 + 中文金额转换结果。
    amount_strs: List[str] = list(_EXPLICIT_AMOUNT_QUERY_TOKEN_PATTERN.findall(text))
    for m in _CN_AMOUNT_PATTERN.finditer(text):
        ten_thousands = _CN_DIGITS.get(m.group(1))
        thousands = _CN_DIGITS.get(m.group(2)) if m.group(2) else 0
        if ten_thousands is not None:
            amount_val = ten_thousands * 10000 + thousands * 1000
            if amount_val >= 1000:
                amount_strs.append(str(amount_val))

    if not amount_strs:
        return _build_matched_goods_payload(source="none", goods=[])

    # 去重后按金额逐个锚定匹配；只要某个金额精确锚定到唯一商品即返回高置信结果。
    for amount_str in set(amount_strs):
        pattern = re.compile(rf"专用{re.escape(amount_str)}\s*膨胀金")
        matched: List[Dict[str, Any]] = []
        for item in candidates:
            detail = _norm_text(item.get("match_text"))
            if not detail:
                continue
            if pattern.search(detail):
                matched.append(item)
        matched = _dedupe_goods([_public_goods_payload(item) for item in matched])
        # 精确锚定到唯一条目才命中；0 条或多条时继续尝试其他金额。
        if len(matched) == 1:
            return _build_matched_goods_payload(source=source, goods=matched)
    return _build_matched_goods_payload(source="none", goods=[])


def answer_goods_ids(payload: Any) -> List[str]:
    """从模型/规则商品命中载荷中提取去重后的 goods_id 列表。"""
    if not isinstance(payload, dict):
        return []

    goods_ids: List[str] = []
    for key in ("goods_id", "matched_goods_id"):
        value = _norm_text(payload.get(key))
        if value:
            goods_ids.append(value)

    raw_ids = payload.get("goods_ids")
    if isinstance(raw_ids, list):
        goods_ids.extend(_norm_text(item) for item in raw_ids if _norm_text(item))

    goods = payload.get("goods")
    if isinstance(goods, list):
        for item in goods:
            if not isinstance(item, dict):
                continue
            goods_id = _norm_text(item.get("goods_id") or item.get("matched_goods_id"))
            if goods_id:
                goods_ids.append(goods_id)

    deduped: List[str] = []
    for goods_id in goods_ids:
        if goods_id and goods_id not in deduped:
            deduped.append(goods_id)
    return deduped


def extract_model_matched_goods_from_result(
    res: Dict[str, Any],
    runtime_controls: Dict[str, Any],
) -> Dict[str, Any]:
    """提取模型侧产出的商品命中结果。

    主模型在 XFZ 商品链路里会被要求输出 goods_id/goods_ids。统一回复服务会先把
    这类字段标准化到 runtime_controls.model_matched_goods；这里优先读取该标准化结果。
    下面继续兼容 result.matched_goods 或顶层 goods_id/goods_ids，是为了防止行业
    AnswerAgent 后续调整返回结构时把模型商品命中结果放在不同层级。
    """
    model_matched_goods = (
        runtime_controls.get("model_matched_goods")
        if isinstance(runtime_controls, dict)
        else None
    )
    if isinstance(model_matched_goods, dict) and model_matched_goods.get("matched"):
        return model_matched_goods

    result_matched_goods = res.get("matched_goods") if isinstance(res, dict) else None
    if isinstance(result_matched_goods, dict) and result_matched_goods.get("matched"):
        return result_matched_goods

    goods_ids = answer_goods_ids(res)
    if not goods_ids:
        return {}

    payload: Dict[str, Any] = {
        "matched": True,
        "source": "model_output",
        "goods": [{"goods_id": goods_id} for goods_id in goods_ids],
        "goods_ids": goods_ids,
    }
    if len(goods_ids) == 1:
        payload["goods_id"] = goods_ids[0]
    return payload


def select_answer_matched_goods(
    *,
    model_matched_goods: Any,
    rule_matched_goods: Any,
    allow_goods_output: bool = True,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """按“模型优先、规则兜底”的策略选择 /answer 对外商品命中结果。

    设计原则：
    1. 商品 ID 只允许在小房子/小黄车这类商品转化链路对外输出。小风车是留资入口，
       按协议不会接商品信息；即使模型或规则异常命中商品，也不能透出 goods_id；
    2. 模型能结合当前话术商品、商品详情和用户语义判断“这个链接/商品详情”指向谁，
       所以模型已经给出唯一 goods_id 时，对外结果选择模型；
    3. 模型没有唯一 goods_id 时，再使用本地规则补齐。规则只覆盖确定性场景：
       “x号链接”按 goods_info.item_number 命中，或“这个券/商品详情”回退
       live_context 解析出的 current_goods_context；
    4. 模型和规则都命中但不一致时，不用规则覆盖模型，只在 validation 里记录
       rule_consistent=false，方便排查模型判断和本地上下文是否冲突。
    """
    model_payload = (
        model_matched_goods
        if isinstance(model_matched_goods, dict) and model_matched_goods.get("matched")
        else {}
    )
    rule_payload = (
        rule_matched_goods
        if isinstance(rule_matched_goods, dict) and rule_matched_goods.get("matched")
        else {}
    )

    model_ids = answer_goods_ids(model_payload)
    rule_ids = answer_goods_ids(rule_payload)
    if not allow_goods_output:
        validation: Dict[str, Any] = {
            "selected_source": "none",
            "model_matched": bool(model_payload),
            "rule_matched": bool(rule_payload),
            "goods_output_allowed": False,
        }
        if model_ids:
            validation["model_goods_ids"] = model_ids
        if rule_ids:
            validation["rule_goods_ids"] = rule_ids
        if model_payload and rule_payload:
            validation["rule_consistent"] = model_ids == rule_ids
        return {}, validation

    model_primary_goods_id = _norm_text(model_payload.get("goods_id"))
    rule_primary_goods_id = _norm_text(rule_payload.get("goods_id"))
    rule_source = _norm_text(rule_payload.get("source"))
    # 高置信规则覆盖：当规则命中显式序号（x号链接）或显式金额券名时，
    # 直接采用规则结果，不被弱模型的语义错误输出覆盖。这两种规则都是锚定式匹配，
    # 不会误命中，因此优先级高于模型。
    high_confidence_rule = rule_source in ("explicit_item_number", "explicit_amount_match")
    if high_confidence_rule and rule_primary_goods_id:
        selected = rule_payload
        selected_source = "rule_override"
    elif model_primary_goods_id:
        selected = model_payload
        selected_source = "model_output"
    elif rule_primary_goods_id:
        selected = rule_payload
        selected_source = "rule_fallback"
    elif model_payload:
        selected = model_payload
        selected_source = "model_output"
    elif rule_payload:
        selected = rule_payload
        selected_source = "rule_fallback"
    else:
        selected = {}
        selected_source = "none"

    selected_ids = answer_goods_ids(selected)

    validation: Dict[str, Any] = {
        "selected_source": selected_source,
        "model_matched": bool(model_payload),
        "rule_matched": bool(rule_payload),
        "goods_output_allowed": True,
    }
    if model_ids:
        validation["model_goods_ids"] = model_ids
    if rule_ids:
        validation["rule_goods_ids"] = rule_ids
    if selected_ids:
        validation["selected_goods_ids"] = selected_ids
    if model_payload and rule_payload:
        validation["rule_consistent"] = model_ids == rule_ids

    return dict(selected) if isinstance(selected, dict) else {}, validation


def sanitize_non_product_runtime_goods(runtime_controls: Any) -> None:
    """非商品转化链路清理运行时商品上下文。

    小风车是留资入口，不应该接商品信息。控制层为了兼容商品链路，可能仍会从
    live_context.loop_dialogue/location_dialogue.id 解析出 current_goods_context；
    如果直接把 runtime_controls 原样透出，调试响应里仍会出现 goods_id，容易让调用方
    误以为小风车链路也绑定了商品。这里仅在 is_product_conversion=false 时做出口清理：
    1. 清空 current_goods_context，避免 answer 响应带出商品 ID；
    2. 清掉 current_subject_context.live_context 里解析出的商品片段，避免嵌套字符串残留；
    3. 清掉 model_matched_goods，防止非商品链路异常模型输出继续被调试字段透出。
    商品链路（小房子/小黄车）不调用该清理，仍保留完整商品上下文。
    """
    if not isinstance(runtime_controls, dict):
        return

    runtime_controls.pop("model_matched_goods", None)
    runtime_controls["current_goods_context"] = {
        "has_current_goods": False,
        "source": "non_product_conversion",
        "reason": "goods_context_disabled_for_non_product_conversion",
        "goods": [],
    }

    current_subject_context = runtime_controls.get("current_subject_context")
    if not isinstance(current_subject_context, dict):
        return
    live_context = current_subject_context.get("live_context")
    if not isinstance(live_context, dict):
        return
    for key in (
        "current_goods_context",
        "current_loop_dialogue",
        "current_location_dialogue",
        "loop_dialogue",
        "location_dialogue",
    ):
        live_context.pop(key, None)


def resolve_answer_matched_goods(
    *,
    latest_user_text: str,
    cache_dir: str | Path,
    runtime_controls: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """为 /answer 出参生成结构化商品命中结果。

    匹配优先级：
    1. 用户明确说"x号链接/一号链接"时，用 item_number 命中 compressed.goods_info；
    2. 用户 query 同时出现独立金额数字（如 22000）+ 券类关键词时，用商品元数据
       `专用{金额}膨胀金` 精确锚定匹配，作为高置信规则兜底（explicit_amount_match）；
    3. 没有明确序号/金额但问题与商品/券相关时，先用 compressed.goods_info.detail
       做内容命中；
    4. goods_info 未命中时，再用 original_params.json 中绑定商品的同级 content 做内容命中；
    5. 都无法命中时回退到 current_goods_context，不影响旧接口字段。
    """
    text = _norm_text(latest_user_text)
    runtime_payload = runtime_controls if isinstance(runtime_controls, dict) else {}
    goods_info = _load_compressed_goods_info(cache_dir)
    item_number = extract_goods_item_number_from_text(text)

    if item_number is not None:
        all_goods = _dedupe_goods(
            _goods_from_goods_info(goods_info)
            + _goods_from_current_context(runtime_payload)
            + _load_original_dialogue_goods(cache_dir)
        )
        matched_goods = [
            item for item in all_goods
            if _normalize_item_number(item.get("item_number")) == item_number
        ]
        matched_goods = _dedupe_goods(matched_goods)
        return _build_matched_goods_payload(
            source="explicit_item_number",
            item_number=item_number,
            goods=matched_goods,
        )

    # 高置信兜底：用户 query 同时出现独立 4-5 位券额 + 券类关键词时，
    # 用商品元数据中「专用XXXX膨胀金」精确锚定匹配，解决弱模型将金额券错绑到其他
    # 商品的问题（如把 22000 券错绑到 2 号链接 21000 券）。
    goods_info_candidates = _goods_candidates_from_goods_info(goods_info)
    explicit_amount_match = _match_explicit_amount_coupon(
        question=text,
        candidates=goods_info_candidates,
        source="explicit_amount_match",
    )
    if explicit_amount_match.get("matched"):
        return explicit_amount_match

    if not _PRODUCT_RELATED_PATTERN.search(text):
        return _match_specific_goods_by_content(
            question=text,
            candidates=goods_info_candidates,
            source="goods_info_specific_entity",
        )

    # 正式商品详情优先：goods_info.detail 来自商品 JSON 解析，可信度高于话术 fallback。
    goods_info_content_match = _match_goods_by_content(
        question=text,
        candidates=goods_info_candidates,
        source="goods_info_content",
    )
    if goods_info_content_match.get("matched"):
        return goods_info_content_match

    # goods_info 无法覆盖的话术绑定商品，再从 original_params 的同级 content 里补充判断。
    original_content_match = _match_goods_by_content(
        question=text,
        candidates=_load_original_dialogue_goods_candidates(cache_dir),
        source="original_dialogue_content",
    )
    if original_content_match.get("matched"):
        return original_content_match

    current_goods = _dedupe_goods(_goods_from_current_context(runtime_payload))
    return _build_matched_goods_payload(
        source="current_goods_context" if current_goods else "none",
        goods=current_goods,
    )


def _build_matched_goods_payload(
    *,
    source: str,
    goods: List[Dict[str, Any]],
    item_number: Optional[int] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "matched": bool(goods),
        "source": source,
        "goods": goods,
    }
    if item_number is not None:
        payload["item_number"] = item_number
    if len(goods) == 1:
        payload["goods_id"] = goods[0].get("goods_id", "")
    if goods:
        payload["goods_ids"] = [item.get("goods_id", "") for item in goods if item.get("goods_id")]
    return payload


__all__ = [
    "answer_goods_ids",
    "extract_goods_item_number_from_text",
    "extract_model_matched_goods_from_result",
    "resolve_answer_matched_goods",
    "sanitize_non_product_runtime_goods",
    "select_answer_matched_goods",
]
