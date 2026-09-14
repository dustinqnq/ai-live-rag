from __future__ import annotations

import asyncio
from copy import deepcopy
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from common.interfaces.base_agent import BaseCompressionAgent
from common.utils.compression_agent import CompressionAgent as CommonCompressionAgent
from common.utils.cache_integrity import verify_cache_integrity
from common.utils.cache_metadata import (
    extract_industry_from_payload,
    load_cache_industry_doc,
    sync_cache_metadata,
)
from common.utils.cache_file_cache import load_cache_json
from common.utils.data_transform import to_legacy_construct_payload
from common.utils.goods_info_parser import (
    attach_item_numbers_to_goods_info_details,
    GOODS_INFO_CACHE_VERSION,
    dedupe_dialogue_meta_by_goods_id,
    extract_goods_item_number_map,
    extract_goods_product_ids,
    is_goods_info_detail_list,
    normalize_goods_info,
    parse_goods_info_descriptions,
    reusable_goods_info_details_by_product_id,
)

from ..prompts import (
    compression_prompt,
    general_capital_retention_hook_prompt,
    general_core_selling_points_prompt,
    general_lead_capture_channel_prompt,
)

GENERIC_DIMENSIONS: tuple[str, ...] = (
    "产品服务",
    "价格权益",
    "体验场景",
    "品牌口碑",
    "售后保障",
    "活动政策",
    "其他",
)


_CONSTRUCT_CACHE_PASSTHROUGH_FIELDS = (
    "live_conversion",
    "live_mode",
    "dialogues_flattened_meta",
)
# compressed.json 给回答侧消费，live_conversion 在这里从协议枚举转成中文文案。
_LIVE_CONVERSION_LABELS = {
    "xfc": "小风车",
    "xfz": "小房子",
    "undefined": "暂无",
}
_LOCATION_PASSTHROUGH_FIELDS = ("dialogue_meta",)
_DEPRECATED_GOODS_INFO_CACHE_FIELDS = (
    "goods_info_hash",
    "goods_info_count",
    "goods_info_descriptions",
    "goods_info_text",
)


def _format_live_conversion_for_compressed(value: Any) -> Any:
    # 未知值保持原样，避免上游扩展枚举时被这里误删或写成空。
    if value is None:
        return value
    text = str(value).strip()
    return _LIVE_CONVERSION_LABELS.get(text, value)


def _apply_construct_cache_passthrough_fields(
    compressed: Dict[str, Any],
    next_raw: Dict[str, Any],
) -> Dict[str, Any]:
    # 新协议字段不参与压缩模型改写，只在压缩完成后原样回填到 compressed.json。
    for field in _CONSTRUCT_CACHE_PASSTHROUGH_FIELDS:
        if field in next_raw:
            if field == "live_conversion":
                # compressed.json 面向后续消费，直播组件类型在这里转成中文展示值。
                compressed[field] = _format_live_conversion_for_compressed(next_raw.get(field))
            else:
                compressed[field] = deepcopy(next_raw.get(field))
        else:
            compressed.pop(field, None)

    compressed_locations = compressed.get("locations")
    raw_locations = next_raw.get("locations")
    if isinstance(compressed_locations, list):
        for idx, location in enumerate(compressed_locations):
            if not isinstance(location, dict):
                continue
            raw_location = (
                raw_locations[idx]
                if isinstance(raw_locations, list) and idx < len(raw_locations)
                else {}
            )
            if not isinstance(raw_location, dict):
                raw_location = {}
            for field in _LOCATION_PASSTHROUGH_FIELDS:
                if field in raw_location:
                    if field == "dialogue_meta":
                        # 只处理当前 location 自己的 dialogue_meta：
                        # 按 dialogue_meta[].goods[].goods_id 去重，保留每个商品首次出现的 meta。
                        location[field] = dedupe_dialogue_meta_by_goods_id(raw_location.get(field))
                    else:
                        location[field] = deepcopy(raw_location.get(field))
                else:
                    location.pop(field, None)
    return compressed


def _live_conversion_cache_current(
    existing_compressed: Optional[Dict[str, Any]],
    next_raw: Dict[str, Any],
) -> bool:
    # 如果本次入参没有 live_conversion，compressed 里也不应残留旧字段。
    if "live_conversion" not in next_raw:
        return not isinstance(existing_compressed, dict) or "live_conversion" not in existing_compressed
    if not isinstance(existing_compressed, dict):
        return False
    expected = _format_live_conversion_for_compressed(next_raw.get("live_conversion"))
    return existing_compressed.get("live_conversion") == expected


def _dialogue_meta_cache_current(
    existing_compressed: Optional[Dict[str, Any]],
    next_raw: Dict[str, Any],
) -> bool:
    # locations[].dialogue_meta 是压缩后的附加协议字段；如果旧缓存未按 goods_id 去重，
    # 即使 raw 入参未变化，也要触发一次自愈重建。
    raw_locations = next_raw.get("locations")
    if not isinstance(raw_locations, list):
        return True
    if not isinstance(existing_compressed, dict):
        return False
    compressed_locations = existing_compressed.get("locations")
    if not isinstance(compressed_locations, list):
        return False

    for idx, raw_location in enumerate(raw_locations):
        if not isinstance(raw_location, dict) or "dialogue_meta" not in raw_location:
            continue
        expected_meta = dedupe_dialogue_meta_by_goods_id(raw_location.get("dialogue_meta"))
        compressed_location = compressed_locations[idx] if idx < len(compressed_locations) else {}
        if not isinstance(compressed_location, dict):
            return False
        if compressed_location.get("dialogue_meta") != expected_meta:
            return False
    return True


def _goods_info_cache_current(
    existing_compressed: Optional[Dict[str, Any]],
    goods_info: Any,
    existing_raw: Optional[Dict[str, Any]],
    item_number_by_goods_id: Dict[str, Any],
) -> bool:
    normalized = normalize_goods_info(goods_info)
    if not normalized:
        # 当前行业/入参没有 goods_info 时，compressed 里也不应该保留历史商品字段。
        if not isinstance(existing_compressed, dict):
            return True
        return not any(
            field in existing_compressed
            for field in ("goods_info", *_DEPRECATED_GOODS_INFO_CACHE_FIELDS)
        )
    if not isinstance(existing_compressed, dict):
        return False
    if not isinstance(existing_raw, dict):
        return False
    if existing_compressed.get("goods_info_cache_version") != GOODS_INFO_CACHE_VERSION:
        return False
    if normalize_goods_info(existing_raw.get("goods_info")) != normalized:
        return False
    expected_goods_ids = [
        (extract_goods_product_ids(item) or [""])[0]
        for item in normalized
    ]
    expected_item_numbers = [
        item_number_by_goods_id.get(goods_id) if goods_id else None
        for goods_id in expected_goods_ids
    ]
    descriptions = existing_compressed.get("goods_info")
    # 新版 compressed.json 只保留 goods_info: [{"goods_id", "detail"}]。
    # 旧版原始商品 JSON、list[str] 或带 hash/count/text 的结构都不算命中。
    # 如果话术里有 item_number，也必须一并命中，否则重建时回填序号。
    return is_goods_info_detail_list(
        descriptions,
        len(normalized),
        expected_goods_ids,
        expected_item_numbers,
        normalized,
    )


def _reusable_goods_info_details(
    existing_compressed: Optional[Dict[str, Any]],
    goods_info: Any,
    existing_raw: Optional[Dict[str, Any]],
) -> Optional[List[Dict[str, Any]]]:
    # 旧缓存如果 goods_id/detail 已经可用，只是缺 item_number，
    # 可以复用 Doubao 详情文本，不必重新请求模型。
    normalized = normalize_goods_info(goods_info)
    if not normalized or not isinstance(existing_compressed, dict) or not isinstance(existing_raw, dict):
        return None
    expected_goods_ids = [
        (extract_goods_product_ids(item) or [""])[0]
        for item in normalized
    ]
    descriptions = existing_compressed.get("goods_info")
    # 旧缓存如果已有 goods_id/detail，只缺 item_number，则复用详情文本并在写入前补齐序号。
    if is_goods_info_detail_list(
        descriptions,
        len(normalized),
        expected_goods_ids,
        expected_goods_items=normalized,
    ):
        return deepcopy(descriptions)
    return reusable_goods_info_details_by_product_id(
        descriptions=descriptions,
        next_goods_info=goods_info,
        previous_goods_info=existing_raw.get("goods_info"),
    )


def _apply_goods_info_cache_fields(
    compressed: Dict[str, Any],
    *,
    goods_info: Any,
    descriptions: List[Dict[str, Any]],
    item_number_by_goods_id: Dict[str, Any],
) -> Dict[str, Any]:
    normalized = normalize_goods_info(goods_info)
    for field in _DEPRECATED_GOODS_INFO_CACHE_FIELDS:
        compressed.pop(field, None)

    if not normalized:
        compressed.pop("goods_info", None)
        compressed.pop("goods_info_cache_version", None)
        return compressed

    # compressed.json 中只保留模型解析后的轻量商品详情，原始商品 JSON 留在 raw/original_params。
    compressed["goods_info"] = attach_item_numbers_to_goods_info_details(
        descriptions,
        item_number_by_goods_id,
    )
    compressed["goods_info_cache_version"] = GOODS_INFO_CACHE_VERSION
    return compressed


class CompressionAgent(CommonCompressionAgent, BaseCompressionAgent):
    """通用行业压缩代理。"""

    _MARKETING_EXTRACTION_MODEL = "my-openai-model-gpt-5.1"
    _MARKETING_EXTRACTION_MIN_ITEMS = 6

    def _get_compression_prompt(self) -> str:
        return compression_prompt

    def _get_core_selling_points_prompt(self) -> str:
        return general_core_selling_points_prompt

    def _get_capital_retention_hook_prompt(self) -> str:
        return general_capital_retention_hook_prompt

    def _get_lead_capture_channel_prompt(self) -> str:
        return general_lead_capture_channel_prompt

    @staticmethod
    def _default_capital_retention_hooks() -> List[Dict[str, Any]]:
        return []

    # ------------------------------------------------------------------
    # sell_point 标准化：将 LLM 的 category/feature/point 扁平输出 →
    # 嵌套 result {维度: {特征词: [卖点文本]}}，与地产行业结构对齐
    # ------------------------------------------------------------------

    def _normalize_selling_points(self, data: Dict[str, Any]) -> Dict[str, Any]:
        points_raw = data.get("points") if isinstance(data, dict) else None
        points_raw = points_raw if isinstance(points_raw, list) else []

        if not points_raw and isinstance(data, dict):
            result_raw = data.get("result")
            if isinstance(result_raw, list):
                points_raw = [
                    {
                        "category": "其他",
                        "feature": "通用价值",
                        "point": str(t or "").strip(),
                        "scores": {"difference": 10.0, "attraction": 10.0, "credibility": 10.0},
                    }
                    for t in result_raw
                    if str(t or "").strip()
                ]

        by_dim: Dict[str, Dict[str, List[str]]] = {dim: {} for dim in GENERIC_DIMENSIONS}

        for item in points_raw:
            if not isinstance(item, dict):
                continue
            point_text = str(item.get("point") or "").strip()
            if not point_text:
                continue
            category = str(item.get("category") or "").strip()
            if category not in GENERIC_DIMENSIONS:
                category = self._resolve_generic_dimension(category, point_text)
            feature = str(item.get("feature") or item.get("feature_name") or "").strip()
            if not feature:
                feature = "其他"

            bucket = by_dim.setdefault(category, {}).setdefault(feature, [])
            if point_text not in bucket:
                bucket.append(point_text)

        result_obj: Dict[str, Dict[str, List[str]]] = {}
        for dim in GENERIC_DIMENSIONS:
            clean = {f: t for f, t in by_dim.get(dim, {}).items() if t}
            if clean:
                result_obj[dim] = clean

        compat_points: List[Dict[str, Any]] = []
        idx = 1
        for dim in GENERIC_DIMENSIONS:
            for feature, texts in by_dim.get(dim, {}).items():
                for text in texts:
                    compat_points.append(
                        {
                            "id": f"p{idx}",
                            "category": dim,
                            "feature": feature,
                            "point": text,
                            "level": "核心卖点",
                        }
                    )
                    idx += 1

        return {"result": result_obj, "points": compat_points}

    @staticmethod
    def _resolve_generic_dimension(category: str, point_text: str = "") -> str:
        probe = f"{category} {point_text}"
        if any(k in probe for k in ("价格", "费用", "优惠", "折扣", "补贴", "权益", "预算", "套餐")):
            return "价格权益"
        if any(k in probe for k in ("体验", "场景", "案例", "效果", "使用", "试用", "到店", "预约")):
            return "体验场景"
        if any(k in probe for k in ("品牌", "口碑", "资质", "认证", "实力", "信任", "品质", "质量")):
            return "品牌口碑"
        if any(k in probe for k in ("售后", "保修", "质保", "服务", "维护", "交付", "保障")):
            return "售后保障"
        if any(k in probe for k in ("活动", "政策", "福利", "礼品", "限时", "名额")):
            return "活动政策"
        return "其他"

    def _sanitize_sell_point_for_storage(self, data: Dict[str, Any]) -> Dict[str, Any]:
        normalized = self._normalize_selling_points(data if isinstance(data, dict) else {})
        result_obj = normalized.get("result")
        sanitized: Dict[str, Any] = {"result": result_obj if isinstance(result_obj, dict) else {}}
        sanitized.update(self._build_sell_point_generation_fields(normalized))
        return sanitized

    def _selling_point_texts(self, data: Any) -> List[str]:
        if not isinstance(data, dict):
            return []
        collected: List[str] = []

        result = data.get("result")
        if isinstance(result, dict):
            for _, dim_value in result.items():
                if isinstance(dim_value, dict):
                    for _, texts in dim_value.items():
                        if isinstance(texts, list):
                            for t in texts:
                                text = str(t or "").strip()
                                if text:
                                    collected.append(text)
                elif isinstance(dim_value, list):
                    for t in dim_value:
                        text = str(t or "").strip()
                        if text:
                            collected.append(text)

        points = data.get("points")
        if isinstance(points, list):
            for item in points:
                if isinstance(item, dict):
                    text = str(item.get("point") or "").strip()
                    if text:
                        collected.append(text)

        return self._dedupe_text_list(collected)

    @staticmethod
    def _selling_points_cache_ok(path: Path) -> bool:
        try:
            data = load_cache_json(path)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return False
        if not isinstance(data, dict):
            return False
        result = data.get("result")
        if not isinstance(result, dict):
            return False
        has_content = False
        for _, dim_value in result.items():
            if isinstance(dim_value, dict):
                for _, texts in dim_value.items():
                    if isinstance(texts, list) and texts:
                        has_content = True
                        break
            elif isinstance(dim_value, list) and dim_value:
                has_content = True
                break
            if has_content:
                break
        if not has_content:
            return False
        status = str(data.get("generation_status") or "").strip().lower()
        if status in {"failed", "empty"}:
            return False
        point_count = data.get("generation_point_count")
        if isinstance(point_count, int) and point_count <= 0:
            return False
        return True

    async def construct_cache(self, payload: Dict[str, Any], *, force_full_rebuild: bool = False) -> None:
        total_start = time.perf_counter()
        transform_start = time.perf_counter()
        legacy_payload = to_legacy_construct_payload(payload)
        self.verify_input(legacy_payload)
        transform_elapsed = time.perf_counter() - transform_start

        next_trace = self._build_incremental_trace(payload, legacy_payload)
        next_raw = deepcopy(legacy_payload)

        data_id = str(next_raw["id"])
        self._log_construct_cache(data_id, "通用行业：开始构建缓存。")
        self._log_construct_cache(
            data_id,
            f"载荷转换与校验耗时 {transform_elapsed:.3f}s。",
        )
        base_dir = self._cache_root / data_id
        base_dir.mkdir(parents=True, exist_ok=True)

        raw_path = base_dir / "raw.json"
        compressed_path = base_dir / "compressed.json"
        strict_qa_path = base_dir / "strict_qa.json"
        trace_path = base_dir / "trace.json"
        marketing_index_path = base_dir / "marketing_index.json"
        section_extract_cache_path = base_dir / "section_extract_cache.json"
        sell_point_path = base_dir / "sell_point.json"
        capital_retention_hook_path = base_dir / "capital_retention_hook.json"
        lead_capture_channel_path = base_dir / "lead_capture_channel.json"

        read_start = time.perf_counter()
        existing_raw = self._read_json(raw_path)
        existing_compressed = self._read_json(compressed_path)
        existing_trace = self._read_json(trace_path)
        existing_industry_doc = load_cache_industry_doc(base_dir)
        section_extract_cache_raw = self._read_json(section_extract_cache_path)
        if (
            isinstance(section_extract_cache_raw, dict)
            and isinstance(section_extract_cache_raw.get("entries"), dict)
            and isinstance(section_extract_cache_raw.get("section_index"), dict)
        ):
            section_extract_cache = section_extract_cache_raw.get("entries") or {}
            section_cache_index = section_extract_cache_raw.get("section_index") or {}
        elif isinstance(section_extract_cache_raw, dict):
            section_extract_cache = section_extract_cache_raw
            section_cache_index = {}
        else:
            section_extract_cache = {}
            section_cache_index = {}
        self._log_construct_cache(
            data_id,
            f"读取缓存耗时 {(time.perf_counter() - read_start):.3f}s。",
        )

        incoming_industry = extract_industry_from_payload(payload)
        existing_industry = ""
        if isinstance(existing_industry_doc, dict):
            existing_industry = str(existing_industry_doc.get("industry") or "").strip()
        if not existing_industry and isinstance(existing_raw, dict):
            existing_industry = str(existing_raw.get("industry") or "").strip()
        if not existing_industry and isinstance(existing_compressed, dict):
            existing_industry = str(existing_compressed.get("industry") or "").strip()
        industry_changed = bool(
            incoming_industry and existing_industry and incoming_industry != existing_industry
        )
        if industry_changed:
            self._log_construct_cache(
                data_id,
                f"检测到行业变更：{existing_industry} -> {incoming_industry}，继续执行重建。",
            )
        if force_full_rebuild:
            self._log_construct_cache(data_id, "强制执行全量重建。")

        diff_start = time.perf_counter()
        change_lines = self._summarize_change_lines(
            existing_raw=existing_raw,
            next_raw=next_raw,
            existing_trace=existing_trace,
            next_trace=next_trace,
        )
        self._log_construct_cache(
            data_id,
            f"变更对比耗时 {(time.perf_counter() - diff_start):.3f}s。",
        )
        for line in change_lines[:40]:
            self._log_construct_cache(data_id, f"变更点: {line}")
        if len(change_lines) > 40:
            self._log_construct_cache(data_id, f"变更点: ... 其余 {len(change_lines) - 40} 条省略")

        existing_sell_point = self._read_json(sell_point_path)
        existing_capital_retention_hook = self._read_json(capital_retention_hook_path)
        existing_lead_capture_channel = self._read_json(lead_capture_channel_path)
        should_refresh = self._should_refresh_marketing_assets(
            existing_trace=existing_trace,
            next_trace=next_trace,
            sell_point_path=sell_point_path,
            capital_retention_hook_path=capital_retention_hook_path,
            lead_capture_channel_path=lead_capture_channel_path,
        )
        if force_full_rebuild:
            should_refresh = True

        goods_item_number_map = extract_goods_item_number_map(payload)
        if not goods_item_number_map:
            goods_item_number_map = extract_goods_item_number_map(next_raw)
        goods_cache_ok = _goods_info_cache_current(
            existing_compressed,
            next_raw.get("goods_info"),
            existing_raw,
            goods_item_number_map,
        )
        dialogue_meta_cache_ok = _dialogue_meta_cache_current(existing_compressed, next_raw)
        live_conversion_cache_ok = _live_conversion_cache_current(existing_compressed, next_raw)
        if existing_raw is not None and existing_raw == next_raw:
            ok, _details = verify_cache_integrity(self._cache_root, data_id)
            if (
                ok
                and goods_cache_ok
                and dialogue_meta_cache_ok
                and live_conversion_cache_ok
                and not should_refresh
                and not industry_changed
                and not force_full_rebuild
            ):
                if existing_trace != next_trace:
                    self._write_json_atomic(trace_path, next_trace)
                sync_cache_metadata(
                    base_dir,
                    scope_id=data_id,
                    payload=payload,
                    preserve_existing_original_params=True,
                    existing_raw=existing_raw,
                    existing_compressed=existing_compressed,
                )
                self._log_construct_cache(
                    data_id,
                    f"完成（无业务变更，跳过重建），总耗时 {(time.perf_counter() - total_start):.3f}s。",
                )
                return
            if ok and should_refresh:
                self._log_construct_cache(
                    data_id,
                    "无业务变更，但检测到营销资产缺失/失效，继续执行自愈重建。",
                )
            if ok and not goods_cache_ok:
                self._log_construct_cache(
                    data_id,
                    "无业务变更，但检测到商品信息解析缓存缺失/失效，继续执行自愈重建。",
                )
            if ok and not dialogue_meta_cache_ok:
                self._log_construct_cache(
                    data_id,
                    "无业务变更，但检测到点位商品绑定 meta 未去重，继续执行自愈重建。",
                )
            if ok and not live_conversion_cache_ok:
                self._log_construct_cache(
                    data_id,
                    "无业务变更，但检测到 live_conversion 尚未转中文，继续执行自愈重建。",
                )

        strict_qa = self._build_strict_qa_payload(next_raw)
        use_incremental = (
            False
            if force_full_rebuild
            else self._can_do_incremental_update(existing_trace, existing_compressed)
        )

        async def _run_compress() -> tuple[Dict[str, Any], str, float]:
            mode = "incremental" if use_incremental else "full"
            compress_start = time.perf_counter()
            if use_incremental:
                try:
                    self._log_construct_cache(data_id, "【压缩】进入增量压缩流程。")
                    compressed = await self._build_incremental_compressed(
                        existing_trace=existing_trace,  # type: ignore[arg-type]
                        next_trace=next_trace,
                        existing_compressed=existing_compressed,  # type: ignore[arg-type]
                        next_raw=next_raw,
                    )
                except (TypeError, ValueError) as exc:
                    mode = "full_fallback"
                    self._log_construct_cache(
                        data_id,
                        f"【压缩】增量压缩不可用，回退全量压缩。原因: {str(exc)}",
                    )
                    compressed = await self.compress(next_raw)
            else:
                self._log_construct_cache(data_id, "【压缩】进入全量压缩流程。")
                compressed = await self.compress(next_raw)
            compress_elapsed = time.perf_counter() - compress_start
            self._log_construct_cache(data_id, f"【压缩】完成，耗时 {compress_elapsed:.3f}s。")
            return compressed, mode, compress_elapsed

        async def _run_marketing() -> tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], str, float, Dict[str, float]]:
            self._log_construct_cache(data_id, "【营销资产】开始提取流程...")
            marketing_start = time.perf_counter()
            sell_point_data, capital_retention_hook_data, lead_capture_channel_data, extract_mode, asset_timing = await self._extract_marketing_assets_with_delta(
                existing_raw=existing_raw,
                next_raw=next_raw,
                existing_trace=existing_trace,
                next_trace=next_trace,
                existing_sell_point=existing_sell_point,
                existing_capital_retention_hook=existing_capital_retention_hook,
                existing_lead_capture_channel=existing_lead_capture_channel,
                section_extract_cache=section_extract_cache,
                section_cache_index=section_cache_index,
                return_timing=True,
                force_rebuild=force_full_rebuild,
                scope_id=data_id,
            )
            marketing_elapsed = time.perf_counter() - marketing_start
            self._log_construct_cache(data_id, f"【营销资产】提取完成，模式={extract_mode}，耗时 {marketing_elapsed:.3f}s。")
            return sell_point_data, capital_retention_hook_data, lead_capture_channel_data, extract_mode, marketing_elapsed, asset_timing

        async def _run_goods_info_parse() -> tuple[List[Dict[str, Any]], str, float]:
            goods_info = next_raw.get("goods_info")
            normalized_goods = normalize_goods_info(goods_info)
            if not normalized_goods:
                return [], "skipped", 0.0

            goods_start = time.perf_counter()
            if _goods_info_cache_current(
                existing_compressed,
                goods_info,
                existing_raw,
                goods_item_number_map,
            ):
                # 商品原始 JSON 未变化时复用上次逐条解析结果，避免缓存更新重复调模型。
                descriptions = (
                    existing_compressed.get("goods_info")
                    if isinstance(existing_compressed, dict)
                    else []
                )
                goods_elapsed = time.perf_counter() - goods_start
                self._log_construct_cache(
                    data_id,
                    f"【商品信息】解析缓存命中，复用 {len(descriptions or [])} 条，耗时 {goods_elapsed:.3f}s。",
                )
                return deepcopy(descriptions or []), "reused", goods_elapsed
            reusable_descriptions = _reusable_goods_info_details(
                existing_compressed,
                goods_info,
                existing_raw,
            )
            if reusable_descriptions is not None:
                goods_elapsed = time.perf_counter() - goods_start
                self._log_construct_cache(
                    data_id,
                    f"【商品信息】复用已有详情并回填商品序号，条数={len(reusable_descriptions)}，耗时 {goods_elapsed:.3f}s。",
                )
                return reusable_descriptions, "reused", goods_elapsed

            self._log_construct_cache(
                data_id,
                f"【商品信息】开始解析，共 {len(normalized_goods)} 条。",
            )
            # 商品解析和主压缩并行；解析函数内部会按商品逐个请求 Doubao 2.0 Pro。
            descriptions = await parse_goods_info_descriptions(
                client=self._client,
                goods_info=normalized_goods,
            )
            goods_elapsed = time.perf_counter() - goods_start
            self._log_construct_cache(
                data_id,
                f"【商品信息】解析完成，模式=parsed，条数={len(descriptions)}，耗时 {goods_elapsed:.3f}s。",
            )
            return descriptions, "parsed", goods_elapsed

        flow_parts = ["压缩", "商品信息解析"]
        if should_refresh:
            flow_parts.append("营销资产提取")
        self._log_construct_cache(data_id, f"【流程】启动并行任务：{' + '.join(flow_parts)}")
        compress_task = asyncio.create_task(_run_compress())
        goods_task = asyncio.create_task(_run_goods_info_parse())
        if should_refresh:
            marketing_task = asyncio.create_task(_run_marketing())
            (compressed, mode, compress_elapsed), (
                sell_point_data,
                capital_retention_hook_data,
                lead_capture_channel_data,
                extract_mode,
                marketing_elapsed,
                asset_timing,
            ), (
                goods_info_details,
                goods_info_mode,
                goods_info_elapsed,
            ) = await asyncio.gather(compress_task, marketing_task, goods_task)
            self._log_construct_cache(
                data_id,
                f"营销资产提取完成（mode={extract_mode}），耗时 {marketing_elapsed:.3f}s。",
            )
            self._log_construct_cache(
                data_id,
                f"sell_point.json 生成耗时（模型墙钟） {asset_timing.get('sell_point_elapsed', 0.0):.3f}s。",
            )
            self._log_construct_cache(
                data_id,
                f"capital_retention_hook.json 生成耗时（模型墙钟） {asset_timing.get('capital_retention_hook_elapsed', 0.0):.3f}s。",
            )
            self._log_construct_cache(
                data_id,
                f"lead_capture_channel.json 生成耗时（模型墙钟） {asset_timing.get('lead_capture_channel_elapsed', 0.0):.3f}s。",
            )
        else:
            (compressed, mode, compress_elapsed), (
                goods_info_details,
                goods_info_mode,
                goods_info_elapsed,
            ) = await asyncio.gather(compress_task, goods_task)
            sell_point_data = existing_sell_point
            capital_retention_hook_data = existing_capital_retention_hook
            lead_capture_channel_data = existing_lead_capture_channel
            self._log_construct_cache(data_id, "营销资产无变更，跳过提取。")
        if goods_info_mode != "skipped":
            self._log_construct_cache(
                data_id,
                f"商品信息解析完成（mode={goods_info_mode}），耗时 {goods_info_elapsed:.3f}s。",
            )
        compressed = _apply_construct_cache_passthrough_fields(compressed, next_raw)
        compressed = _apply_goods_info_cache_fields(
            compressed,
            goods_info=next_raw.get("goods_info"),
            descriptions=goods_info_details,
            item_number_by_goods_id=goods_item_number_map,
        )

        write_start = time.perf_counter()
        self._write_json_atomic(raw_path, next_raw)
        self._write_json_atomic(strict_qa_path, strict_qa)
        self._write_json_atomic(compressed_path, compressed)
        self._write_json_atomic(trace_path, next_trace)

        sell_point_for_index: Optional[Dict[str, Any]] = None
        if sell_point_data:
            sell_point_for_storage = self._sanitize_sell_point_for_storage(sell_point_data)
            self._write_json_atomic(sell_point_path, sell_point_for_storage)
            sell_point_for_index = self._normalize_selling_points(sell_point_data)
            try:
                sell_point_preview = json.dumps(sell_point_for_storage, ensure_ascii=False, sort_keys=True)
            except (TypeError, ValueError):
                sell_point_preview = str(sell_point_for_storage)
            self._log_construct_cache(
                data_id,
                f"sell_point.json 已写入，point_count={len(self._selling_point_texts(sell_point_for_storage))}, preview={sell_point_preview[:12000]}",
            )
        else:
            self._log_construct_cache(data_id, "sell_point.json 写入前数据为空，跳过写入。")

        if capital_retention_hook_data:
            self._write_json_atomic(capital_retention_hook_path, capital_retention_hook_data)
        if lead_capture_channel_data:
            self._write_json_atomic(lead_capture_channel_path, lead_capture_channel_data)
        if not self._lead_capture_channel_cache_ok(lead_capture_channel_path):
            self._log_construct_cache(
                data_id,
                "lead_capture_channel.json 缺失/失效，开始自愈生成。",
            )
            lead_capture_source = self._build_selling_points_source(next_raw)
            repaired_lead_capture_channel = await self._extract_lead_capture_channels_from_text(
                lead_capture_source,
                scope_id=data_id,
            )
            if not isinstance(repaired_lead_capture_channel, dict):
                repaired_lead_capture_channel = self._empty_lead_capture_channel_doc(
                    fallback_reason="invalid_repair_payload",
                    extractor="empty_v1",
                )
            self._write_json_atomic(lead_capture_channel_path, repaired_lead_capture_channel)
        if sell_point_for_index and capital_retention_hook_data:
            marketing_index = self._build_marketing_index(
                sell_point_data=sell_point_for_index,
                hook_data=capital_retention_hook_data,
                trace=next_trace,
            )
            self._write_json_atomic(marketing_index_path, marketing_index)

        if section_extract_cache or section_cache_index:
            entries_trimmed = (
                dict(list(section_extract_cache.items())[-2000:])
                if len(section_extract_cache) > 2000
                else section_extract_cache
            )
            clean_index: Dict[str, Any] = {}
            for sec_key, meta in section_cache_index.items():
                if not isinstance(meta, dict):
                    continue
                pk = str(meta.get("points_key") or "").strip()
                hk = str(meta.get("hooks_key") or "").strip()
                if pk and pk not in entries_trimmed:
                    pk = ""
                if hk and hk not in entries_trimmed:
                    hk = ""
                clean_index[str(sec_key)] = {
                    "content_hash": str(meta.get("content_hash") or ""),
                    "points_key": pk,
                    "hooks_key": hk,
                }
            self._write_json_atomic(
                section_extract_cache_path,
                {
                    "version": 2,
                    "entries": entries_trimmed,
                    "section_index": clean_index,
                },
            )

        sync_cache_metadata(
            base_dir,
            scope_id=data_id,
            payload=payload,
            preserve_existing_original_params=True,
            existing_raw=next_raw,
            existing_compressed=compressed,
        )
        write_elapsed = time.perf_counter() - write_start
        total_elapsed = time.perf_counter() - total_start
        self._log_construct_cache(
            data_id,
            (
                f"完成（mode={mode}），"
                f"压缩耗时 {compress_elapsed:.3f}s，"
                f"写文件耗时 {write_elapsed:.3f}s，"
                f"总耗时 {total_elapsed:.3f}s。"
            ),
        )
