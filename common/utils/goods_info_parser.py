from __future__ import annotations

import asyncio
import os
import json
from copy import deepcopy
from typing import Any, Dict, List, Optional, Set

import aiohttp

from common.llm_gateway.memory_manager import MemoryManager
from common.utils.fetch_api import getVisionProxySetting


GOODS_INFO_PARSE_MODEL = "Doubao-seed-2.0-pro"
# 单个商品解析失败通常是网络/超时/网关抖动；每个商品最多补一次请求。
GOODS_INFO_PARSE_MAX_ATTEMPTS = 2
GOODS_INFO_IMAGE_MAX_URLS = 8
GOODS_INFO_IMAGE_FIELD = "image_1v1_list"
GOODS_INFO_IMAGE_OCR_FIELD = "image_1v1_ocr_text_list"
GOODS_INFO_IMAGE_DETAIL_MARKER = "图片详情："
GOODS_INFO_CACHE_VERSION = 2
GOODS_INFO_OCR_MAX_ATTEMPTS = 2
GOODS_INFO_OCR_PARALLEL_LIMIT = 2
GOODS_INFO_COMMON_PURCHASE_RULE = "随时退，过期退。所有门店通用。"
# 默认走当前 OCR 网关真实可用路径；如网关路径调整，可用环境变量覆盖，不需要改代码。
_GOODS_INFO_DEFAULT_OCR_URL = "https://myy-openai.myscrm.cn/v1/proxy/ocr/baidu/webimage"
_GOODS_INFO_DOCUMENTED_OCR_URL = "https://myy-openai.myscrm.cn/api/v1/v1/proxy/ocr/baidu/webimage"
GOODS_INFO_OCR_URL = os.getenv(
    "GOODS_INFO_OCR_URL",
    _GOODS_INFO_DEFAULT_OCR_URL,
)
GOODS_INFO_OCR_TIMEOUT_SECONDS = 30.0
GOODS_INFO_REQUIRED_DETAIL_MARKERS = (
    "商品名称",
    "团购详情：",
    GOODS_INFO_IMAGE_DETAIL_MARKER,
    "购买须知：",
)
GOODS_INFO_DETAIL_SOURCE_DIALOGUE_CONTENT_FALLBACK = "dialogue_content_fallback"
GOODS_INFO_PARSE_SYSTEM_PROMPT = (
    "你是商品信息解析助手。只能使用用户给出的商品 JSON 和图片 OCR 文本作答，不要编造。"
    "解析商品 JSON 时，只整理商品名称、团购详情、购买须知；"
    f"图片详情只能整理 attr_key_value_map.{GOODS_INFO_IMAGE_OCR_FIELD} 中已提供的 OCR 文本。"
    "图片详情必须按 OCR 原文尽量逐行抄录，不要总结、不要改写、不要补充推断。"
    "输出必须只包含以下四个模块：商品名称、团购详情：、图片详情：、购买须知：。"
    "不要输出 Markdown 表格。"
)


def normalize_goods_info(value: Any) -> List[Dict[str, Any]]:
    if not isinstance(value, list):
        return []
    # 这里只过滤非对象元素，不裁剪 update_time、extra.now 等字段；因此所有原始字段都会参与缓存一致性比较。
    return [item for item in value if isinstance(item, dict)]


def normalize_item_number(value: Any) -> Any:
    # item_number 由外部协议传入，可能是字符串数字；写入 compressed 前统一成 int。
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            try:
                return int(stripped)
            except ValueError:
                return value
    return value


def extract_response_text(response: Dict[str, Any]) -> str:
    try:
        message = (response.get("choices") or [{}])[0].get("message") or {}
    except (KeyError, IndexError, AttributeError, TypeError):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            text = item.get("text")
            if isinstance(text, str) and text.strip():
                parts.append(text.strip())
        return "\n".join(parts).strip()
    return str(content or "").strip()


def _extract_goods_product_items(goods_item: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not isinstance(goods_item, dict):
        return []

    data = goods_item.get("data")
    products = data.get("products") if isinstance(data, dict) else None
    if products is None:
        products = goods_item.get("products")
    if isinstance(products, list):
        return [item for item in products if isinstance(item, dict)]

    # Some callers pass a single product entry directly: {"product": ..., "sku": ...}.
    if (
        isinstance(goods_item.get("product"), dict)
        or isinstance(goods_item.get("sku"), dict)
        or str(goods_item.get("product_id") or "").strip()
    ):
        return [goods_item]
    return []


def extract_goods_product_ids(goods_item: Dict[str, Any]) -> List[str]:
    product_ids: List[str] = []
    for item in _extract_goods_product_items(goods_item):
        product = item.get("product")
        candidates = []
        if isinstance(product, dict):
            candidates.append(product.get("product_id"))
        candidates.append(item.get("product_id"))
        for candidate in candidates:
            product_id = str(candidate or "").strip()
            if product_id and product_id not in product_ids:
                product_ids.append(product_id)
    return product_ids


def extract_goods_product_name(goods_item: Dict[str, Any]) -> str:
    for item in _extract_goods_product_items(goods_item):
        product = item.get("product")
        if isinstance(product, dict):
            product_name = str(product.get("product_name") or "").strip()
            if product_name:
                return product_name
        sku = item.get("sku")
        if isinstance(sku, dict):
            sku_name = str(sku.get("sku_name") or "").strip()
            if sku_name:
                return sku_name
    return ""


def _normalize_dialogue_content(value: Any) -> str:
    return str(value or "").strip()


def _normalize_dialogue_goods_refs(value: Any) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    if not isinstance(value, list):
        return result
    for item in value:
        if not isinstance(item, dict):
            continue
        goods_id = str(item.get("goods_id") or "").strip()
        if not goods_id:
            continue
        payload: Dict[str, Any] = {"goods_id": goods_id}
        if "item_number" in item:
            payload["item_number"] = normalize_item_number(item.get("item_number"))
        result.append(payload)
    return result


def _append_dialogue_goods_content_fallbacks(
    result_by_goods_id: Dict[str, Dict[str, Any]],
    seen_detail_by_goods_id: Dict[str, Set[str]],
    *,
    goods_refs: Any,
    content: Any,
) -> None:
    detail = _normalize_dialogue_content(content)
    if not detail:
        return
    for ref in _normalize_dialogue_goods_refs(goods_refs):
        goods_id = str(ref.get("goods_id") or "").strip()
        if not goods_id:
            continue
        if goods_id not in result_by_goods_id:
            item: Dict[str, Any] = {
                "goods_id": goods_id,
                "detail": detail,
                "detail_source": GOODS_INFO_DETAIL_SOURCE_DIALOGUE_CONTENT_FALLBACK,
            }
            if ref.get("item_number") not in (None, ""):
                item["item_number"] = ref.get("item_number")
            result_by_goods_id[goods_id] = item
            seen_detail_by_goods_id[goods_id] = {detail}
            continue

        # 同一商品可能挂在多条话术下；用于 fallback 匹配时要聚合全部同级 content。
        if (
            ref.get("item_number") not in (None, "")
            and result_by_goods_id[goods_id].get("item_number") in (None, "")
        ):
            result_by_goods_id[goods_id]["item_number"] = ref.get("item_number")
        seen_details = seen_detail_by_goods_id.setdefault(goods_id, set())
        if detail in seen_details:
            continue
        result_by_goods_id[goods_id]["detail"] = (
            f"{result_by_goods_id[goods_id].get('detail', '').strip()}\n{detail}"
        ).strip()
        seen_details.add(detail)


def extract_dialogue_goods_content_fallbacks(payload: Any) -> List[Dict[str, Any]]:
    """从绑定商品的话术 content 里提取商品详情备选。

    正式 goods_info 里缺商品详情时，回答侧仍需要通过 item_number 命中“几号链接”。
    同一个 goods_id 可能绑定多条话术；这里按商品聚合所有同级 content，并标记来源，
    避免把话术备选误当成完整商品 JSON 解析结果。
    """
    if isinstance(payload, dict) and isinstance(payload.get("payload"), dict):
        payload = payload.get("payload")
    if not isinstance(payload, dict):
        return []

    result_by_goods_id: Dict[str, Dict[str, Any]] = {}
    seen_detail_by_goods_id: Dict[str, Set[str]] = {}

    # 新协议原始入参：循环话术和点位话术都能直接拿到同级 content。
    for group in payload.get("round_groups") or []:
        if not isinstance(group, dict):
            continue
        for dialogue in group.get("dialogues") or []:
            if not isinstance(dialogue, dict):
                continue
            _append_dialogue_goods_content_fallbacks(
                result_by_goods_id,
                seen_detail_by_goods_id,
                goods_refs=dialogue.get("goods"),
                content=dialogue.get("content"),
            )

    for location in payload.get("locations") or []:
        if not isinstance(location, dict):
            continue
        dialogues = location.get("dialogues") or []
        if not isinstance(dialogues, list):
            continue
        for index, dialogue in enumerate(dialogues):
            if isinstance(dialogue, dict):
                _append_dialogue_goods_content_fallbacks(
                    result_by_goods_id,
                    seen_detail_by_goods_id,
                    goods_refs=dialogue.get("goods"),
                    content=dialogue.get("content"),
                )
                continue

            # 转换后的 raw 结构里 locations.dialogues 是文本列表，goods 在并行的 dialogue_meta。
            meta_items = location.get("dialogue_meta") or []
            meta = meta_items[index] if isinstance(meta_items, list) and index < len(meta_items) else {}
            if isinstance(meta, dict):
                _append_dialogue_goods_content_fallbacks(
                    result_by_goods_id,
                    seen_detail_by_goods_id,
                    goods_refs=meta.get("goods"),
                    content=dialogue,
                )

    # 转换后的 raw 结构里循环话术只剩整组文本和聚合 goods，仍可作为较粗粒度备选。
    flattened = payload.get("dialogues_flattened") or []
    flattened_meta = payload.get("dialogues_flattened_meta") or []
    if isinstance(flattened, list) and isinstance(flattened_meta, list):
        for index, content in enumerate(flattened):
            meta = flattened_meta[index] if index < len(flattened_meta) else {}
            if isinstance(meta, dict):
                _append_dialogue_goods_content_fallbacks(
                    result_by_goods_id,
                    seen_detail_by_goods_id,
                    goods_refs=meta.get("goods"),
                    content=content,
                )

    return list(result_by_goods_id.values())


def build_goods_info_detail(goods_item: Dict[str, Any], detail: str) -> Dict[str, str]:
    product_ids = extract_goods_product_ids(goods_item)
    # 入参协议通常是一条 goods_info 对应一个商品；如果异常包含多个商品，
    # goods_id 保留第一个 product_id，detail 里仍会包含完整 JSON 的解析结果。
    goods_id = product_ids[0] if product_ids else ""
    return {
        "goods_id": goods_id,
        "detail": detail.strip() if isinstance(detail, str) else "",
    }


def _primary_goods_product_id(goods_item: Dict[str, Any]) -> str:
    product_ids = extract_goods_product_ids(goods_item)
    return product_ids[0] if product_ids else ""


def _goods_info_item_map_by_primary_id(
    goods_info: Any,
) -> tuple[Dict[str, Dict[str, Any]], List[str]]:
    item_map: Dict[str, Dict[str, Any]] = {}
    ordered_ids: List[str] = []
    for item in normalize_goods_info(goods_info):
        goods_id = _primary_goods_product_id(item)
        if not goods_id or goods_id in item_map:
            return {}, []
        item_map[goods_id] = item
        ordered_ids.append(goods_id)
    return item_map, ordered_ids


def reusable_goods_info_details_by_product_id(
    *,
    descriptions: Any,
    next_goods_info: Any,
    previous_goods_info: Any,
) -> Optional[List[Dict[str, Any]]]:
    """按商品 product_id 复用已有商品解析结果，允许 goods_info 列表换序。

    只在同一批商品的原始 JSON 内容完全一致、仅顺序变化时复用；任一商品内容变化、
    缺少稳定 product_id 或 product_id 重复时返回 None，让调用方重新解析。
    这里仅按新的 goods_info 顺序重排详情列表；item_number 仍由话术入参里的 goods 引用回填。
    """
    previous_map, previous_ids = _goods_info_item_map_by_primary_id(previous_goods_info)
    next_map, next_ids = _goods_info_item_map_by_primary_id(next_goods_info)
    if not previous_map or not next_map or set(previous_ids) != set(next_ids):
        return None
    for goods_id in next_ids:
        if previous_map.get(goods_id) != next_map.get(goods_id):
            return None

    if not is_goods_info_detail_list(
        descriptions,
        len(previous_ids),
        previous_ids,
        expected_goods_items=[previous_map[goods_id] for goods_id in previous_ids],
    ):
        return None

    # 只复用 detail 并按新 goods_info 顺序重排；item_number 后续仍按入参 goods 引用回填。
    detail_by_goods_id: Dict[str, Dict[str, Any]] = {}
    for item in descriptions:
        if not isinstance(item, dict):
            return None
        goods_id = str(item.get("goods_id") or "").strip()
        if not goods_id or goods_id in detail_by_goods_id:
            return None
        detail_by_goods_id[goods_id] = item

    reusable: List[Dict[str, Any]] = []
    for goods_id in next_ids:
        detail = detail_by_goods_id.get(goods_id)
        if not detail:
            return None
        reusable.append(deepcopy(detail))
    return reusable


def _try_parse_json_value(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped or stripped[0] not in "[{":
        return value
    try:
        return json.loads(stripped)
    except (TypeError, ValueError, json.JSONDecodeError):
        return value


def _looks_like_http_url(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    text = value.strip()
    return text.startswith("http://") or text.startswith("https://")


def _collect_image_urls_from_value(value: Any, urls: List[str], seen: Set[str]) -> None:
    if len(urls) >= GOODS_INFO_IMAGE_MAX_URLS:
        return

    parsed = _try_parse_json_value(value)
    if _looks_like_http_url(parsed):
        url = str(parsed).strip()
        if url not in seen:
            seen.add(url)
            urls.append(url)
        return

    if isinstance(parsed, list):
        for item in parsed:
            if len(urls) >= GOODS_INFO_IMAGE_MAX_URLS:
                break
            _collect_image_urls_from_value(item, urls, seen)
        return

    if isinstance(parsed, dict):
        for key, nested in parsed.items():
            if len(urls) >= GOODS_INFO_IMAGE_MAX_URLS:
                break
            key_text = str(key or "").lower()
            if "image" in key_text or key_text in {"url", "uri"}:
                _collect_image_urls_from_value(nested, urls, seen)


def extract_goods_info_image_urls(goods_item: Dict[str, Any]) -> List[str]:
    urls: List[str] = []
    seen: Set[str] = set()

    for product_item in _extract_goods_product_items(goods_item):
        if len(urls) >= GOODS_INFO_IMAGE_MAX_URLS:
            break
        product = product_item.get("product")
        if not isinstance(product, dict):
            continue
        attr_map = product.get("attr_key_value_map")
        if not isinstance(attr_map, dict):
            continue
        for key, value in attr_map.items():
            if str(key or "").lower() != GOODS_INFO_IMAGE_FIELD:
                continue
            _collect_image_urls_from_value(value, urls, seen)
            break
    return urls


def _extract_image_urls_from_attr_value(value: Any) -> List[str]:
    urls: List[str] = []
    seen: Set[str] = set()
    _collect_image_urls_from_value(value, urls, seen)
    return urls


def build_goods_item_with_image_ocr_texts(
    goods_item: Dict[str, Any],
    image_ocr_text_by_url: Optional[Dict[str, str]],
) -> Dict[str, Any]:
    """把 image_1v1_list 的 OCR 结果写回商品 JSON，再交给 Doubao 做文本规整。

    OCR 只针对 attr_key_value_map.image_1v1_list 中的图片；Images、image_list、
    environment_image_list 等商品展示图不参与，避免把无关图片内容混进商品详情。
    """
    if not isinstance(goods_item, dict):
        return {}

    enriched = deepcopy(goods_item)
    text_by_url = image_ocr_text_by_url or {}

    for product_item in _extract_goods_product_items(enriched):
        product = product_item.get("product")
        if not isinstance(product, dict):
            continue
        attr_map = product.get("attr_key_value_map")
        if not isinstance(attr_map, dict):
            continue
        image_value = None
        for key, value in attr_map.items():
            if str(key or "").lower() == GOODS_INFO_IMAGE_FIELD:
                image_value = value
                break
        if image_value is None:
            attr_map.pop(GOODS_INFO_IMAGE_OCR_FIELD, None)
            continue

        ocr_items: List[Dict[str, str]] = []
        for image_url in _extract_image_urls_from_attr_value(image_value):
            ocr_text = str(text_by_url.get(image_url) or "").strip()
            if not ocr_text:
                ocr_text = "（OCR未识别到可见中文文字）"
            ocr_items.append(
                {
                    "url": image_url,
                    "ocr_text": ocr_text,
                }
            )
        # 这是传给 Doubao 的临时增强字段，不写回 raw/compressed；直接放列表可读性更好。
        attr_map[GOODS_INFO_IMAGE_OCR_FIELD] = ocr_items
    return enriched


def goods_info_detail_has_required_image_text(
    goods_item: Dict[str, Any],
    detail: Any,
) -> bool:
    if not extract_goods_info_image_urls(goods_item):
        return True
    return isinstance(detail, str) and GOODS_INFO_IMAGE_DETAIL_MARKER in detail


def goods_info_detail_has_required_sections(detail: Any) -> bool:
    if not isinstance(detail, str):
        return False
    return all(marker in detail for marker in GOODS_INFO_REQUIRED_DETAIL_MARKERS)


def append_goods_info_common_purchase_rule(detail: Any) -> str:
    text = detail.strip() if isinstance(detail, str) else ""
    if not text or GOODS_INFO_COMMON_PURCHASE_RULE in text:
        return text
    return f"{text}\n{GOODS_INFO_COMMON_PURCHASE_RULE}"


def resolve_goods_info_ocr_auth_key(client: Any = None) -> str:
    # OCR 网关与 Doubao-seed-2.0-pro 共用 VisionProxy.ApiKey。
    # 这里优先按 MyProxyClient 的配置来源取 key，避免误拿 Azure/OpenAI 客户端上的同名 api_key。
    def _normalize_key(value: Any) -> str:
        return str(value or "").strip()

    if client is not None:
        provider_kwargs = getattr(client, "_provider_kwargs", None)
        if isinstance(provider_kwargs, dict):
            explicit_key = _normalize_key(provider_kwargs.get("api_key"))
            if explicit_key:
                return explicit_key

    try:
        cfg = getVisionProxySetting(use_fresh=True)
        fresh_key = _normalize_key(getattr(cfg, "ApiKey", None))
        if fresh_key:
            return fresh_key
    except Exception:
        # 配置中心短暂不可用时继续尝试已初始化客户端/环境变量，避免 OCR 逻辑影响无图商品解析。
        pass

    try:
        cfg = getVisionProxySetting()
        cached_key = _normalize_key(getattr(cfg, "ApiKey", None))
        if cached_key:
            return cached_key
    except Exception:
        pass

    if client is not None:
        providers = getattr(client, "_providers", None)
        if isinstance(providers, dict):
            for provider in providers.values():
                inner_client = getattr(provider, "_client", None)
                provider_key = _normalize_key(getattr(inner_client, "api_key", None))
                if provider_key:
                    return provider_key

    for env_name in ("VisionProxy.ApiKey", "MY_API_KEY"):
        env_key = _normalize_key(os.getenv(env_name))
        if env_key:
            return env_key
    return ""


def extract_goods_info_ocr_text(response_payload: Any) -> str:
    # 百度 OCR 代理常见返回为 data.parsed_data.words_result；测试/灰度环境也可能再包 result/body。
    # 这里只抽取明确的 words/text/content 字段，避免把 code/message/request_id 误写进商品图片详情。
    lines: List[str] = []
    seen: Set[str] = set()

    def _append(value: Any) -> None:
        if not isinstance(value, str):
            return
        text = value.strip()
        if not text or text in seen:
            return
        seen.add(text)
        lines.append(text)

    def _walk_words_result(value: Any) -> None:
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    _append(item.get("words"))
                    _append(item.get("text"))
                    _append(item.get("content"))
                elif isinstance(item, str):
                    _append(item)
            return
        if isinstance(value, dict):
            _append(value.get("words"))
            _append(value.get("text"))
            _append(value.get("content"))

    def _walk(payload: Any) -> None:
        if isinstance(payload, dict):
            if "words_result" in payload:
                _walk_words_result(payload.get("words_result"))
            # OCR 代理可能会包一层 data/result/body，这里只递归常见业务字段，避免把 code/message 当正文。
            for key in ("data", "parsed_data", "result", "results", "body", "ocr_result", "response"):
                nested = payload.get(key)
                if nested is not None:
                    _walk(nested)
        elif isinstance(payload, list):
            for item in payload:
                _walk(item)

    _walk(response_payload)
    return "\n".join(lines).strip()


def _resolve_goods_info_ocr_urls() -> List[str]:
    # 当前生产可用路径是 /v1/proxy/...；部分文档示例会给 /api/v1/v1/proxy/...。
    # 按配置优先，同时保留真实可用路径兜底，避免网关路径差异导致商品解析整段失败。
    candidates = [
        str(GOODS_INFO_OCR_URL or "").strip(),
        _GOODS_INFO_DEFAULT_OCR_URL,
        _GOODS_INFO_DOCUMENTED_OCR_URL,
    ]
    urls: List[str] = []
    for url in candidates:
        if url and url not in urls:
            urls.append(url)
    return urls


async def fetch_goods_info_image_ocr_texts(
    image_urls: List[str],
    *,
    auth_key: Optional[str] = None,
    request_timeout_seconds: Optional[float] = GOODS_INFO_OCR_TIMEOUT_SECONDS,
) -> Dict[str, str]:
    if not image_urls:
        return {}

    resolved_auth_key = str(auth_key or "").strip() or resolve_goods_info_ocr_auth_key()
    if not resolved_auth_key:
        raise RuntimeError("商品图片 OCR 缺少 VisionProxy.ApiKey/MY_API_KEY")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {resolved_auth_key}",
    }
    timeout = aiohttp.ClientTimeout(total=float(request_timeout_seconds or GOODS_INFO_OCR_TIMEOUT_SECONDS))
    result: Dict[str, str] = {}
    ocr_urls = _resolve_goods_info_ocr_urls()
    async with aiohttp.ClientSession(timeout=timeout) as session:
        for image_url in image_urls:
            # OCR 接口的 image_url 只接受单张图片；多图必须按顺序逐张请求，不能批量塞数组。
            payload = {
                "image_url": image_url,
                "options": {
                    "detect_direction": True,
                    "detect_language": True,
                },
            }
            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            last_error = ""
            got_successful_response = False
            ocr_text = ""
            for attempt in range(1, GOODS_INFO_OCR_MAX_ATTEMPTS + 1):
                for ocr_url in ocr_urls:
                    async with session.post(ocr_url, headers=headers, data=body) as response:
                        response_text = await response.text()
                        if not response.ok:
                            last_error = (
                                f"url={ocr_url}, status={response.status}, body={response_text[:300]}"
                            )
                            continue
                        try:
                            response_payload = json.loads(response_text)
                        except json.JSONDecodeError:
                            last_error = f"url={ocr_url}, 返回非 JSON：{response_text[:300]}"
                            continue
                        got_successful_response = True
                        ocr_text = extract_goods_info_ocr_text(response_payload)
                        if ocr_text:
                            break
                        last_error = f"url={ocr_url}, OCR 返回空文本"
                if ocr_text:
                    break
                if not got_successful_response:
                    break
                if attempt < GOODS_INFO_OCR_MAX_ATTEMPTS:
                    await asyncio.sleep(0.2 * attempt)
            if ocr_text:
                result[image_url] = ocr_text
            elif not got_successful_response:
                raise RuntimeError(f"商品图片 OCR 请求失败 {last_error or '未知错误'}")
            else:
                # 成功响应为空时补一次请求；两次仍为空才认定图片没有可用文字。
                result[image_url] = ""
    return result


def ensure_goods_info_detail_format(goods_item: Dict[str, Any], detail: str) -> str:
    text = detail.strip() if isinstance(detail, str) else ""
    if not text:
        return ""
    if "商品名称" in text:
        return text

    product_name = extract_goods_product_name(goods_item)
    if product_name and text.startswith(product_name):
        rest = text[len(product_name):].lstrip()
        if rest:
            return f"商品名称\n{product_name}\n{rest}".strip()
        return f"商品名称\n{product_name}".strip()

    if product_name:
        return f"商品名称\n{product_name}\n{text}".strip()
    return f"商品名称\n{text}".strip()


def _collect_goods_item_numbers_from_refs(
    refs: Any,
    item_number_by_goods_id: Dict[str, Any],
) -> None:
    # refs 来自 dialogues[].goods 或 dialogue_meta[].goods。
    # 同一个 goods_id 多处出现时保留第一次看到的 item_number，保证序号稳定。
    if not isinstance(refs, list):
        return
    for item in refs:
        if not isinstance(item, dict):
            continue
        goods_id = str(item.get("goods_id") or "").strip()
        if not goods_id or "item_number" not in item or goods_id in item_number_by_goods_id:
            continue
        item_number_by_goods_id[goods_id] = normalize_item_number(item.get("item_number"))


def extract_goods_item_number_map(payload: Any) -> Dict[str, Any]:
    # 从原始 construct_cache 入参或转换后的 raw 结构里提取 goods_id -> item_number。
    # goods_info 本身不带 item_number，必须回看话术上挂载的 goods 引用来补齐。
    if isinstance(payload, dict) and isinstance(payload.get("payload"), dict):
        payload = payload.get("payload")
    if not isinstance(payload, dict):
        return {}

    item_number_by_goods_id: Dict[str, Any] = {}
    # 新协议原始入参：循环话术下的 goods 引用。
    for group in payload.get("round_groups") or []:
        if not isinstance(group, dict):
            continue
        for dialogue in group.get("dialogues") or []:
            if isinstance(dialogue, dict):
                _collect_goods_item_numbers_from_refs(dialogue.get("goods"), item_number_by_goods_id)

    # 新协议原始入参：点位话术下的 goods 引用；转换后的 raw 也可能只有 dialogue_meta。
    for location in payload.get("locations") or []:
        if not isinstance(location, dict):
            continue
        for dialogue in location.get("dialogues") or []:
            if isinstance(dialogue, dict):
                _collect_goods_item_numbers_from_refs(dialogue.get("goods"), item_number_by_goods_id)
        for meta in location.get("dialogue_meta") or []:
            if isinstance(meta, dict):
                _collect_goods_item_numbers_from_refs(meta.get("goods"), item_number_by_goods_id)

    # 转换后的 raw 结构：循环话术 meta 下的聚合 goods 和单条 dialogue goods。
    for group in payload.get("dialogues_flattened_meta") or []:
        if not isinstance(group, dict):
            continue
        _collect_goods_item_numbers_from_refs(group.get("goods"), item_number_by_goods_id)
        for meta in group.get("dialogues") or []:
            if isinstance(meta, dict):
                _collect_goods_item_numbers_from_refs(meta.get("goods"), item_number_by_goods_id)

    return item_number_by_goods_id


def attach_item_numbers_to_goods_info_details(
    descriptions: List[Dict[str, Any]],
    item_number_by_goods_id: Dict[str, Any],
) -> List[Dict[str, Any]]:
    # Doubao 解析结果只负责 goods_id/detail；这里按 goods_id 回填展示序号。
    result: List[Dict[str, Any]] = []
    for item in descriptions:
        if not isinstance(item, dict):
            continue
        next_item = deepcopy(item)
        next_item["detail"] = append_goods_info_common_purchase_rule(next_item.get("detail"))
        goods_id = str(next_item.get("goods_id") or "").strip()
        if goods_id in item_number_by_goods_id:
            next_item["item_number"] = item_number_by_goods_id[goods_id]
        result.append(next_item)
    return result


def dedupe_dialogue_meta_by_goods_id(value: Any) -> List[Dict[str, Any]]:
    # 只处理一个 location 内部的 dialogue_meta 列表：
    # 按 dialogue_meta[].goods[].goods_id 去重，不跨 location，也不处理循环话术 meta。
    if not isinstance(value, list):
        return []

    result: List[Dict[str, Any]] = []
    seen_goods_ids: set[str] = set()
    for item in value:
        if not isinstance(item, dict):
            continue

        goods = item.get("goods")
        if not isinstance(goods, list):
            result.append(deepcopy(item))
            continue

        filtered_goods: List[Dict[str, Any]] = []
        has_valid_goods_id = False
        for goods_item in goods:
            if not isinstance(goods_item, dict):
                continue
            goods_id = str(goods_item.get("goods_id") or "").strip()
            if not goods_id:
                continue
            has_valid_goods_id = True
            if goods_id in seen_goods_ids:
                continue
            seen_goods_ids.add(goods_id)
            filtered_goods.append(deepcopy(goods_item))

        if not has_valid_goods_id:
            result.append(deepcopy(item))
            continue

        # 一个 dialogue_meta 可能挂多个商品；只在当前 location 的 dialogue_meta 列表内，
        # 按 goods[].goods_id 保留首次出现的商品链接。
        # 如果该 meta 里的有效商品都已出现过，则删除整条 meta，避免重复绑定同一商品。
        if filtered_goods:
            next_item = deepcopy(item)
            next_item["goods"] = filtered_goods
            result.append(next_item)
    return result


def is_goods_info_detail_list(
    value: Any,
    expected_count: int,
    expected_goods_ids: Optional[List[str]] = None,
    expected_item_numbers: Optional[List[Any]] = None,
    expected_goods_items: Optional[List[Dict[str, Any]]] = None,
) -> bool:
    if not isinstance(value, list) or len(value) != expected_count:
        return False
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            return False
        if not isinstance(item.get("goods_id"), str):
            return False
        if not isinstance(item.get("detail"), str):
            return False
        if expected_goods_items is not None:
            expected_goods_item = expected_goods_items[index] if index < len(expected_goods_items) else {}
            if not goods_info_detail_has_required_sections(item.get("detail")):
                return False
            if not goods_info_detail_has_required_image_text(expected_goods_item, item.get("detail")):
                return False
        if expected_goods_ids is not None:
            expected_goods_id = expected_goods_ids[index] if index < len(expected_goods_ids) else ""
            if expected_goods_id and item.get("goods_id") != expected_goods_id:
                return False
        if expected_item_numbers is not None:
            expected_item_number = (
                expected_item_numbers[index] if index < len(expected_item_numbers) else None
            )
            if expected_item_number is not None:
                actual_item_number = normalize_item_number(item.get("item_number"))
                if actual_item_number != normalize_item_number(expected_item_number):
                    return False
    return True


def build_goods_info_user_prompt(
    goods_item: Dict[str, Any],
    image_ocr_text_by_url: Optional[Dict[str, str]] = None,
) -> str:
    enriched_goods_item = build_goods_item_with_image_ocr_texts(
        goods_item,
        image_ocr_text_by_url,
    )
    payload = json.dumps(enriched_goods_item, ensure_ascii=False, indent=2, default=str)
    return (
        "将下面这个商品 JSON 解析成固定四段。"
        "JSON 信息只用于商品名称、团购详情、购买须知；"
        f"attr_key_value_map.{GOODS_INFO_IMAGE_OCR_FIELD} 是 image_1v1_list 图片逐张 OCR 后写回的结果，"
        "只允许放到图片详情。"
        "输出格式必须是：\n"
        "商品名称\n"
        "...\n"
        "团购详情：\n"
        "...\n"
        "图片详情：\n"
        "...\n"
        "购买须知：\n"
        "...\n\n"
        f"{payload}"
    )


def build_goods_info_conversation_messages(
    goods_item: Dict[str, Any],
    image_ocr_text_by_url: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    # 图片已在缓存构建阶段先走 OCR，这里只把 OCR 文本交给 Doubao 做结构化规整，不再传 image_url。
    prompt = build_goods_info_user_prompt(goods_item, image_ocr_text_by_url=image_ocr_text_by_url)
    return [{"role": "user", "content": prompt}]


async def parse_goods_info_descriptions(
    *,
    client: Any,
    goods_info: Any,
    model: str = GOODS_INFO_PARSE_MODEL,
    request_timeout_seconds: Optional[float] = 90.0,
    ocr_auth_key: Optional[str] = None,
    ocr_request_timeout_seconds: Optional[float] = GOODS_INFO_OCR_TIMEOUT_SECONDS,
) -> List[Dict[str, str]]:
    normalized = normalize_goods_info(goods_info)
    if not normalized:
        return []

    # 同一批商品常挂同一组详情图。商品解析可并行，但百度 OCR 对并发重复图请求会
    # 返回 HTTP 200 的空 words_result；本次构建按 URL 复用任务，且最多同时请求两张图。
    ocr_tasks_by_url: Dict[str, "asyncio.Task[str]"] = {}
    ocr_task_lock = asyncio.Lock()
    ocr_semaphore = asyncio.Semaphore(GOODS_INFO_OCR_PARALLEL_LIMIT)

    async def _fetch_one_ocr_text(image_url: str) -> str:
        async with ocr_semaphore:
            fetched = await fetch_goods_info_image_ocr_texts(
                [image_url],
                auth_key=ocr_auth_key or resolve_goods_info_ocr_auth_key(client),
                request_timeout_seconds=ocr_request_timeout_seconds,
            )
        # 空结果已由 fetch 函数完成重试；本轮构建内仍复用，避免重复请求同一图片。
        return str(fetched.get(image_url) or "").strip()

    async def _load_item_ocr_texts(image_urls: List[str]) -> Dict[str, str]:
        if not image_urls:
            return {}
        async with ocr_task_lock:
            for image_url in image_urls:
                if image_url not in ocr_tasks_by_url:
                    ocr_tasks_by_url[image_url] = asyncio.create_task(
                        _fetch_one_ocr_text(image_url)
                    )
            requested_tasks = {
                image_url: ocr_tasks_by_url[image_url]
                for image_url in image_urls
            }
        try:
            ocr_texts = await asyncio.gather(*requested_tasks.values())
        except Exception:
            # 失败任务不能被下一次商品解析重试永久复用。
            async with ocr_task_lock:
                for image_url, task in requested_tasks.items():
                    if task.done() and not task.cancelled() and task.exception() is not None:
                        ocr_tasks_by_url.pop(image_url, None)
            raise
        return dict(zip(requested_tasks, ocr_texts))

    async def _parse_one(index: int, item: Dict[str, Any]) -> Dict[str, str]:
        last_error = ""
        image_urls = extract_goods_info_image_urls(item)
        image_ocr_text_by_url: Optional[Dict[str, str]] = None
        for attempt in range(1, GOODS_INFO_PARSE_MAX_ATTEMPTS + 1):
            # 商品解析只需要模型返回中文字符串，不做 JSON 反序列化；图片先经 OCR 变成文本。
            # OCR 成功后会在当前商品的模型重试中复用，避免格式校验失败时重复打 OCR。
            memory = MemoryManager(system_prompt=GOODS_INFO_PARSE_SYSTEM_PROMPT, stateful=False)
            try:
                if image_ocr_text_by_url is None:
                    image_ocr_text_by_url = await _load_item_ocr_texts(image_urls)
                response = await client.send_prompt(
                    memory_manager=memory,
                    conversation_messages=build_goods_info_conversation_messages(
                        item,
                        image_ocr_text_by_url=image_ocr_text_by_url,
                    ),
                    model=model,
                    temperature=0.1,
                    top_p=0.9,
                    max_tokens=3072,
                    request_timeout_seconds=request_timeout_seconds,
                )
                text = extract_response_text(response)
                text = ensure_goods_info_detail_format(item, text)
                if text:
                    if not goods_info_detail_has_required_sections(text):
                        last_error = "模型返回文本缺少商品名称/团购详情/图片详情/购买须知必需段落"
                        continue
                    return build_goods_info_detail(item, text)
                last_error = "模型返回空文本"
            except Exception as exc:  # noqa: BLE001 - 构建缓存不能因单个商品解析失败整体中断
                last_error = str(exc)

            if attempt < GOODS_INFO_PARSE_MAX_ATTEMPTS:
                await asyncio.sleep(0.2 * attempt)

        return build_goods_info_detail(
            item,
            f"商品{index + 1}信息解析失败：{last_error or '未知错误'}",
        )

    # goods_info 是商品详情响应列表。这里必须逐个商品单独请求模型，
    # 商品之间并行执行；单个商品内部最多尝试两次，最终结果仍与入参数量和顺序一一对应。
    results = await asyncio.gather(
        *[_parse_one(index, item) for index, item in enumerate(normalized)]
    )
    return [
        item if isinstance(item, dict) else {"goods_id": "", "detail": ""}
        for item in results
    ]


__all__ = [
    "GOODS_INFO_PARSE_MODEL",
    "GOODS_INFO_PARSE_MAX_ATTEMPTS",
    "GOODS_INFO_CACHE_VERSION",
    "GOODS_INFO_IMAGE_DETAIL_MARKER",
    "GOODS_INFO_IMAGE_OCR_FIELD",
    "GOODS_INFO_IMAGE_MAX_URLS",
    "GOODS_INFO_COMMON_PURCHASE_RULE",
    "GOODS_INFO_OCR_URL",
    "GOODS_INFO_OCR_MAX_ATTEMPTS",
    "GOODS_INFO_OCR_PARALLEL_LIMIT",
    "attach_item_numbers_to_goods_info_details",
    "append_goods_info_common_purchase_rule",
    "build_goods_info_conversation_messages",
    "build_goods_item_with_image_ocr_texts",
    "dedupe_dialogue_meta_by_goods_id",
    "extract_dialogue_goods_content_fallbacks",
    "extract_goods_info_ocr_text",
    "extract_goods_item_number_map",
    "extract_goods_info_image_urls",
    "extract_goods_product_name",
    "extract_goods_product_ids",
    "ensure_goods_info_detail_format",
    "fetch_goods_info_image_ocr_texts",
    "goods_info_detail_has_required_image_text",
    "goods_info_detail_has_required_sections",
    "is_goods_info_detail_list",
    "normalize_item_number",
    "normalize_goods_info",
    "parse_goods_info_descriptions",
    "reusable_goods_info_details_by_product_id",
]
