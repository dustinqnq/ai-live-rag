from __future__ import annotations

import asyncio
from copy import deepcopy
import hashlib
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from common.llm_gateway.unified_client import UnifiedClient
from common.llm_gateway.memory_manager import MemoryManager
from ..prompts import (
    capital_retention_hook_prompt,
    compression_prompt,
    core_selling_points_prompt,
    lead_capture_channel_prompt,
)
from common.utils.data_transform import to_legacy_construct_payload
from common.utils.compression_chunking import (
    DEFAULT_COMPRESSION_CHUNK_CHARS,
    build_medium_text_chunks,
)
from common.utils.compression_fidelity import (
    build_degree_fidelity_retry_prompt,
    find_missing_degree_phrases,
)
from common.utils.cache_integrity import verify_cache_integrity
from common.utils.cache_metadata import (
    extract_industry_from_payload,
    load_cache_industry_doc,
    sync_cache_metadata,
)
from common.utils.cache_file_cache import invalidate_cache_json, load_cache_json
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
from common.utils.marketing_asset_extractor import MarketingAssetExtractorMixin
from common.utils.unified_reply_common import build_json_object_response_format


logger = logging.getLogger(__name__)


_CONSTRUCT_CACHE_PASSTHROUGH_FIELDS = (
    "live_conversion",
    "live_mode",
    "dialogues_flattened_meta",
)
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
    # 商品缓存按整份原始 goods_info 判断；任意商品的任意嵌套字段变化都会使缓存失效。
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


class CompressionAgent(MarketingAssetExtractorMixin):
    """
    压缩代理类，使用预设的`compression_prompt`指令对给定数据结构中的
    `locations[*].dialogues`（地点对话列表）和`dialogues_flattened`（扁平化对话列表）字段进行压缩。

    此类的主要功能是减少大量对话文本的存储空间占用，同时保持语义完整性。
    支持异步操作，可与其他组件协同工作。

    使用方法（异步）：
        agent = CompressionAgent()
        compressed_payload = await agent.compress(payload)
    """

    _TRACE_VERSION = 1
    _COMPRESSION_CHUNK_TARGET_CHARS = DEFAULT_COMPRESSION_CHUNK_CHARS
    _COMPRESSION_PARALLEL_LIMIT = 6

    def __init__(self, model: str = "my-openai-model-gpt-5.1", cache_root: str = ".cache") -> None:
        """
        初始化压缩代理
        
        Args:
            model: 用于压缩的LLM模型名称，默认为"my-openai-model-gpt-5.1"
            cache_root: 缓存目录路径，默认为".cache"
        """
        self.model = model
        # 无状态内存管理器：每次请求都与系统提示词建立全新的对话，确保不混入之前对话的记忆
        self._memory = MemoryManager(system_prompt=compression_prompt, stateful=False)
        # 统一客户端，用于与LLM通信
        self._client = UnifiedClient()
        # 缓存根目录路径对象
        self._cache_root = Path(cache_root)

    def _use_legacy_dialogue_compression(self) -> bool:
        return True

    def _build_construct_cache_shell(self, next_raw: Dict[str, Any]) -> Dict[str, Any]:
        return deepcopy(next_raw)

    def _is_construct_cache_extension_current(
        self,
        *,
        payload: Dict[str, Any],
        existing_compressed: Optional[Dict[str, Any]],
        existing_trace: Optional[Dict[str, Any]],
    ) -> bool:
        return True

    def _preserve_existing_original_params_on_finalize(self) -> bool:
        return True

    def _trace_for_unchanged_construct(
        self,
        existing_trace: Dict[str, Any],
        next_trace: Dict[str, Any],
    ) -> Dict[str, Any]:
        return next_trace

    async def _finalize_compressed_for_construct(
        self,
        *,
        payload: Dict[str, Any],
        next_raw: Dict[str, Any],
        compressed: Dict[str, Any],
        existing_compressed: Optional[Dict[str, Any]],
        existing_trace: Optional[Dict[str, Any]],
        next_trace: Dict[str, Any],
        sell_point_data: Optional[Dict[str, Any]],
        force_full_rebuild: bool,
    ) -> tuple[Dict[str, Any], Dict[str, Any]]:
        return compressed, next_trace

    @staticmethod
    def _strip_code_fences(text: str) -> str:
        if not isinstance(text, str):
            return ""
        stripped = text.strip()
        if stripped.startswith("```"):
            lines = stripped.splitlines()
            if len(lines) >= 2 and lines[0].startswith("```"):
                # remove first and last fence if present
                end = len(lines)
                if lines[-1].startswith("```"):
                    end -= 1
                return "\n".join(lines[1:end]).strip()
        return stripped

    @staticmethod
    def _parse_json_object(text: str) -> Dict[str, Any]:
        if not isinstance(text, str):
            return {}
        content = CompressionAgent._strip_code_fences(text)
        if not content:
            return {}
        try:
            return json.loads(content)
        except (json.JSONDecodeError, TypeError, ValueError):
            # try to extract the first {...} block
            start = content.find("{")
            end = content.rfind("}")
            if start >= 0 and end > start:
                snippet = content[start:end + 1]
                try:
                    return json.loads(snippet)
                except (json.JSONDecodeError, TypeError, ValueError):
                    return {}
        return {}

    @staticmethod
    def _coerce_score(value: Any) -> float:
        if isinstance(value, bool):
            return 0.0
        if isinstance(value, (int, float)):
            v = float(value)
        elif isinstance(value, str):
            try:
                v = float(value.strip())
            except ValueError:
                return 0.0
        else:
            return 0.0
        if v < 0:
            return 0.0
        if v > 10:
            return 10.0
        return v

    def _normalize_selling_points(self, data: Dict[str, Any]) -> Dict[str, Any]:
        # 规范格式（目标）：
        # {
        #   "result": {
        #     "配套价值": {"学校":[...], "地铁":[...], ...},
        #     "户型价值": {"精装修情况":[...], ...},
        #     "社区价值": {"品质":[...], ...},
        #     "区位价值": {"地理位置":[...], ...}
        #   }
        # }
        # 同时向后兼容旧输入结构，并生成 points 供增量链路计数/回退逻辑使用。
        dimension_keys = ("配套价值", "户型价值", "社区价值", "区位价值")
        dimension_subkeys: Dict[str, tuple[str, ...]] = {
            "配套价值": ("学校", "地铁", "商业", "医疗", "公园"),
            "户型价值": ("精装修情况", "得房率", "户型结构", "采光通风", "设计理念", "智能化", "面积大小", "楼层朝向"),
            "社区价值": ("品质", "容积率", "规模", "物业", "建筑标准/质量", "园林", "功能区", "设计亮点"),
            "区位价值": ("地理位置", "规划发展", "产业情况"),
        }
        default_subkey = {
            "配套价值": "商业",
            "户型价值": "户型结构",
            "社区价值": "品质",
            "区位价值": "地理位置",
        }
        by_dimension: Dict[str, Dict[str, List[str]]] = {
            dim: {sub: [] for sub in dimension_subkeys[dim]}
            for dim in dimension_keys
        }

        def _append_unique(dim: str, subkey: str, value: Any) -> None:
            if dim not in by_dimension:
                return
            text = str(value or "").strip()
            if not text:
                return
            normalized_subkey = str(subkey or "").strip() or default_subkey.get(dim, "")
            if not normalized_subkey:
                return
            bucket = by_dimension[dim].setdefault(normalized_subkey, [])
            if text not in bucket:
                bucket.append(text)

        def _classify_dimension(category_text: str, point_text: str) -> str:
            text = f"{category_text} {point_text}"
            if any(k in text for k in ("学校", "学区", "教育", "幼儿园", "小学", "初中", "高中", "地铁", "轨道", "交通", "通勤", "商业", "商圈", "商场", "医疗", "医院", "公园", "配套")):
                return "配套价值"
            if any(k in text for k in ("精装", "得房率", "户型", "采光", "通风", "设计", "智能", "面积", "朝向", "楼层", "横厅", "露台", "私梯")):
                return "户型价值"
            if any(k in text for k in ("品质", "容积率", "规模", "体量", "户数", "物业", "建筑", "质量", "园林", "功能区", "社区", "会所", "绿化")):
                return "社区价值"
            if any(k in text for k in ("区位", "地理位置", "地段", "规划", "发展", "产业", "城市", "板块", "通达")):
                return "区位价值"
            return "配套价值"

        def _classify_subkey(dim: str, category_text: str, point_text: str) -> str:
            text = f"{category_text} {point_text}"
            if dim == "配套价值":
                if any(k in text for k in ("学校", "学区", "教育", "幼儿园", "小学", "初中", "高中")):
                    return "学校"
                if any(k in text for k in ("地铁", "轨道", "交通", "通勤", "站点", "公交")):
                    return "地铁"
                if any(k in text for k in ("商业", "商圈", "商场", "超市", "菜场", "菜市场", "餐饮", "综合体")):
                    return "商业"
                if any(k in text for k in ("医疗", "医院", "门诊", "三甲", "健康")):
                    return "医疗"
                if any(k in text for k in ("公园", "绿地", "生态", "景观", "河道", "自然")):
                    return "公园"
                return default_subkey[dim]
            if dim == "户型价值":
                if "精装" in text:
                    return "精装修情况"
                if "得房率" in text:
                    return "得房率"
                if any(k in text for k in ("户型", "格局", "几房", "动静分区", "功能布局")):
                    return "户型结构"
                if any(k in text for k in ("采光", "通风", "南北")):
                    return "采光通风"
                if any(k in text for k in ("设计", "美学", "风格", "大师")):
                    return "设计理念"
                if any(k in text for k in ("智能", "智控", "科技")):
                    return "智能化"
                if any(k in text for k in ("面积", "㎡", "平米", "建面", "使用面积")):
                    return "面积大小"
                if any(k in text for k in ("楼层", "朝向", "景观朝向")):
                    return "楼层朝向"
                return default_subkey[dim]
            if dim == "社区价值":
                if "容积率" in text:
                    return "容积率"
                if any(k in text for k in ("规模", "体量", "户数")):
                    return "规模"
                if "物业" in text:
                    return "物业"
                if any(k in text for k in ("建筑", "立面", "工艺", "质量", "建标")):
                    return "建筑标准/质量"
                if any(k in text for k in ("园林", "景观", "绿化")):
                    return "园林"
                if any(k in text for k in ("功能区", "会所", "健身", "泳池", "儿童活动")):
                    return "功能区"
                if any(k in text for k in ("设计亮点", "亮点设计", "艺术", "美学")):
                    return "设计亮点"
                if any(k in text for k in ("品质", "社区")):
                    return "品质"
                return default_subkey[dim]
            if dim == "区位价值":
                if any(k in text for k in ("规划", "发展", "利好", "未来", "政策")):
                    return "规划发展"
                if any(k in text for k in ("产业", "园区", "就业", "商务")):
                    return "产业情况"
                if any(k in text for k in ("地理位置", "地段", "位置", "板块", "城市", "区位")):
                    return "地理位置"
                return default_subkey[dim]
            return default_subkey.get(dim, "")

        result_raw = data.get("result") if isinstance(data, dict) else None

        # 新格式：result 为对象（维度 -> 子类对象）
        if isinstance(result_raw, dict):
            for dim in dimension_keys:
                values = result_raw.get(dim)
                if isinstance(values, dict):
                    for subkey, sub_values in values.items():
                        if isinstance(sub_values, list):
                            for item in sub_values:
                                _append_unique(dim, str(subkey or ""), item)
                        else:
                            _append_unique(dim, str(subkey or ""), sub_values)
                    continue
                # 兼容：维度值仍是旧版 list
                if isinstance(values, list):
                    for item in values:
                        text = str(item or "").strip()
                        if not text:
                            continue
                        subkey = _classify_subkey(dim, "", text)
                        _append_unique(dim, subkey, text)

        # 兼容：顶层直接四维度字段
        if isinstance(data, dict):
            for dim in dimension_keys:
                values = data.get(dim)
                if isinstance(values, dict):
                    for subkey, sub_values in values.items():
                        if isinstance(sub_values, list):
                            for item in sub_values:
                                _append_unique(dim, str(subkey or ""), item)
                        else:
                            _append_unique(dim, str(subkey or ""), sub_values)
                    continue
                if isinstance(values, list):
                    for item in values:
                        text = str(item or "").strip()
                        if not text:
                            continue
                        subkey = _classify_subkey(dim, "", text)
                        _append_unique(dim, subkey, text)

        # 兼容：旧格式 result 为扁平列表
        if isinstance(result_raw, list):
            for item in result_raw:
                text = str(item or "").strip()
                if not text:
                    continue
                dim = _classify_dimension("", text)
                subkey = _classify_subkey(dim, "", text)
                _append_unique(dim, subkey, text)

        # 兼容：points 列表（按 category/point 归类）
        points_raw = data.get("points") if isinstance(data, dict) else None
        if isinstance(points_raw, list):
            for item in points_raw:
                if isinstance(item, dict):
                    point_text = str(item.get("point") or "").strip()
                    if not point_text:
                        continue
                    category_text = str(item.get("category") or "").strip()
                    dim = category_text if category_text in dimension_keys else _classify_dimension(category_text, point_text)
                    subkey = _classify_subkey(dim, category_text, point_text)
                    _append_unique(dim, subkey, point_text)
                else:
                    text = str(item or "").strip()
                    if not text:
                        continue
                    dim = _classify_dimension("", text)
                    subkey = _classify_subkey(dim, "", text)
                    _append_unique(dim, subkey, text)

        result_obj: Dict[str, Dict[str, List[str]]] = {}
        for dim in dimension_keys:
            sub_map = by_dimension.get(dim, {})
            dim_result: Dict[str, List[str]] = {}
            ordered_subkeys = list(dimension_subkeys[dim]) + [
                key for key in sub_map.keys() if key not in dimension_subkeys[dim]
            ]
            for subkey in ordered_subkeys:
                values = sub_map.get(subkey)
                dim_result[subkey] = values if isinstance(values, list) else []
            result_obj[dim] = dim_result

        # 生成兼容 points（供增量流程中的计数/回退逻辑使用）
        compat_points: List[Dict[str, Any]] = []
        idx = 1
        for dim in dimension_keys:
            sub_map = result_obj.get(dim, {})
            if not isinstance(sub_map, dict):
                continue
            ordered_subkeys = list(dimension_subkeys[dim]) + [
                key for key in sub_map.keys() if key not in dimension_subkeys[dim]
            ]
            for subkey in ordered_subkeys:
                values = sub_map.get(subkey)
                if not isinstance(values, list):
                    continue
                for value in values:
                    text = str(value or "").strip()
                    if not text:
                        continue
                    compat_points.append(
                        {
                            "id": f"p{idx}",
                            "category": dim,
                            "sub_category": subkey,
                            "point": text,
                            "level": "核心卖点",
                        }
                    )
                    idx += 1

        return {
            "result": result_obj,
            "points": compat_points,
        }

    def _sanitize_sell_point_for_storage(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        对外落盘格式：只保留 result，不写入 points。
        并清理空子类：子类数组为空时，移除该子类键。
        """
        normalized = self._normalize_selling_points(data if isinstance(data, dict) else {})
        result_obj = normalized.get("result")
        dimension_keys = ("配套价值", "户型价值", "社区价值", "区位价值")
        dimension_subkeys: Dict[str, tuple[str, ...]] = {
            "配套价值": ("学校", "地铁", "商业", "医疗", "公园"),
            "户型价值": ("精装修情况", "得房率", "户型结构", "采光通风", "设计理念", "智能化", "面积大小", "楼层朝向"),
            "社区价值": ("品质", "容积率", "规模", "物业", "建筑标准/质量", "园林", "功能区", "设计亮点"),
            "区位价值": ("地理位置", "规划发展", "产业情况"),
        }
        clean_result: Dict[str, Dict[str, List[str]]] = {k: {} for k in dimension_keys}
        if isinstance(result_obj, dict):
            for key in dimension_keys:
                values = result_obj.get(key)
                if not isinstance(values, dict):
                    continue
                ordered_subkeys = list(dimension_subkeys.get(key, ())) + [
                    sk for sk in values.keys() if sk not in dimension_subkeys.get(key, ())
                ]
                clean_dim: Dict[str, List[str]] = {}
                for subkey in ordered_subkeys:
                    sub_values = values.get(subkey)
                    if not isinstance(sub_values, list):
                        continue
                    deduped: List[str] = []
                    for item in sub_values:
                        text = str(item or "").strip()
                        if text and text not in deduped:
                            deduped.append(text)
                    if deduped:
                        clean_dim[str(subkey)] = deduped
                clean_result[key] = clean_dim

        sanitized: Dict[str, Any] = {"result": clean_result}
        for meta_key in ("version", "ok", "meta"):
            if meta_key in data:
                sanitized[meta_key] = data.get(meta_key)
        sanitized.update(self._build_sell_point_generation_fields(data))
        return sanitized

    @staticmethod
    def _selling_points_cache_ok(path: Path) -> bool:
        try:
            data = load_cache_json(path)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return False
        if not isinstance(data, dict):
            return False
        if data.get("ok") is False:
            return False
        result = data.get("result")
        if not isinstance(result, dict):
            return False
        required_keys = ("配套价值", "户型价值", "社区价值", "区位价值")
        has_any_content = False
        for key in required_keys:
            value = result.get(key)
            if isinstance(value, list):
                if value:
                    has_any_content = True
                continue
            if isinstance(value, dict):
                if all(isinstance(v, list) for v in value.values()):
                    if any(v for v in value.values()):
                        has_any_content = True
                    continue
            return False
        status = str(data.get("generation_status") or "").strip().lower()
        point_count = data.get("generation_point_count")
        legacy_generation_status = data.get("generation_status")
        if isinstance(legacy_generation_status, dict):
            legacy_status = str(legacy_generation_status.get("status") or "").strip().lower()
            legacy_point_count = legacy_generation_status.get("point_count")
            if legacy_status in {"failed", "empty"}:
                return False
            if isinstance(legacy_point_count, int) and legacy_point_count <= 0:
                return False
        elif status in {"failed", "empty"}:
            return False
        if isinstance(point_count, int) and point_count <= 0:
            return False
        return has_any_content

    @staticmethod
    def _write_json_atomic(path: Path, data: Any) -> None:
        tmp_path = path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        tmp_path.replace(path)
        # 写入后的目标文件可能已被 /answer 热路径缓存，主动失效避免短 TTL 内读旧值。
        invalidate_cache_json(path)

    @staticmethod
    def _log_construct_cache(scope_id: str, message: str) -> None:
        print(f"[construct_cache][scope_id={scope_id}] {message}", flush=True)

    @staticmethod
    def _preview_text(text: Any, max_len: int = 42) -> str:
        s = "" if text is None else str(text).replace("\n", " ").strip()
        if len(s) <= max_len:
            return s
        return s[:max_len] + "..."

    @staticmethod
    def _diff_indexed(
            label: str,
            old_list: List[Any],
            new_list: List[Any],
            formatter,
    ) -> List[str]:
        lines: List[str] = []
        total = max(len(old_list), len(new_list))
        for idx in range(total):
            if idx >= len(old_list):
                lines.append(f"{label}[{idx}] 新增: {formatter(new_list[idx])}")
            elif idx >= len(new_list):
                lines.append(f"{label}[{idx}] 删除: {formatter(old_list[idx])}")
            elif old_list[idx] != new_list[idx]:
                lines.append(
                    f"{label}[{idx}] 修改: {formatter(old_list[idx])} -> {formatter(new_list[idx])}"
                )
        return lines

    def _extract_source_objects(self, source_payload: Dict[str, Any]) -> Dict[str, Any]:
        src: Dict[str, Any] = {
            "live_subjects": self._norm_text(source_payload.get("live_subjects")),
            "base_dialogue": [],
            "round_groups": [],
            "locations": [],
            "qa_groups": [],
        }

        base_dialogue = source_payload.get("base_dialogue") or []
        if isinstance(base_dialogue, list):
            for item in base_dialogue:
                if not isinstance(item, dict):
                    continue
                content = self._norm_text(item.get("content"))
                if not content:
                    continue
                src["base_dialogue"].append(
                    {
                        "type": item.get("type"),
                        "content": content,
                        "need_rewrite": self._norm_need_rewrite(item.get("need_rewrite"), default=1),
                    }
                )

        round_groups = source_payload.get("round_groups") or []
        if isinstance(round_groups, list):
            for group in round_groups:
                if not isinstance(group, dict):
                    continue
                dialogues_norm = self._norm_dialogue_list(group.get("dialogues"))
                if not dialogues_norm:
                    continue
                src["round_groups"].append(
                    {
                        "name": self._norm_text(group.get("name")),
                        "dialogues": dialogues_norm,
                    }
                )

        locations = source_payload.get("locations") or []
        if isinstance(locations, list):
            for loc in locations:
                if not isinstance(loc, dict):
                    continue
                dialogues_norm = self._norm_dialogue_list(loc.get("dialogues"))
                src["locations"].append(
                    {
                        "name": self._norm_text(loc.get("name")),
                        "trigger_words": self._norm_trigger_words(loc.get("trigger_words")),
                        "dialogues": dialogues_norm,
                    }
                )

        qa_groups = source_payload.get("qa_groups") or []
        if isinstance(qa_groups, list):
            for group in qa_groups:
                if not isinstance(group, dict):
                    continue
                qa_norm: List[Dict[str, Any]] = []
                dialogues = group.get("dialogues") or []
                if isinstance(dialogues, list):
                    for qa in dialogues:
                        if not isinstance(qa, dict):
                            continue
                        qa_norm.append(
                            {
                                "question": self._norm_text(qa.get("question")),
                                "answer": self._norm_text(qa.get("answer")),
                                "need_rewrite": self._norm_need_rewrite(qa.get("need_rewrite"), default=1),
                            }
                        )
                if not qa_norm:
                    continue
                src["qa_groups"].append(
                    {
                        "name": self._norm_text(group.get("name")),
                        "dialogues": qa_norm,
                    }
                )

        return src

    def _extract_source_objects_from_legacy(self, legacy_payload: Dict[str, Any]) -> Dict[str, Any]:
        src: Dict[str, Any] = {
            "live_subjects": self._norm_text(legacy_payload.get("live_subjects")),
            "base_dialogue": [],
            "round_groups": [],
            "locations": [],
            "qa_groups": [],
        }

        start_dialogue = self._norm_text(legacy_payload.get("start_dialogue"))
        if start_dialogue:
            src["base_dialogue"].append(
                {"type": 1, "content": start_dialogue, "need_rewrite": 1}
            )
        for item in legacy_payload.get("fallback_answers") or []:
            if isinstance(item, dict):
                src["base_dialogue"].append(
                    {
                        "type": 6,
                        "content": self._norm_text(item.get("content")),
                        "need_rewrite": self._norm_need_rewrite(item.get("need_rewrite"), default=2),
                    }
                )
            else:
                src["base_dialogue"].append(
                    {"type": 6, "content": self._norm_text(item), "need_rewrite": 2}
                )

        for text in legacy_payload.get("dialogues_flattened") or []:
            content = self._norm_text(text)
            if not content:
                continue
            src["round_groups"].append(
                {"name": "", "dialogues": [content]}
            )

        for loc in legacy_payload.get("locations") or []:
            if not isinstance(loc, dict):
                continue
            dialogues_norm = self._norm_dialogue_list(loc.get("dialogues"))
            src["locations"].append(
                {
                    "name": self._norm_text(loc.get("name")),
                    "trigger_words": self._norm_trigger_words(loc.get("trigger_words")),
                    "dialogues": dialogues_norm,
                }
            )

        qa_items: List[Dict[str, Any]] = []
        for qa in legacy_payload.get("qa") or []:
            if not isinstance(qa, dict):
                continue
            qa_items.append(
                {
                    "question": self._norm_text(qa.get("question")),
                    "answer": self._norm_text(qa.get("answer")),
                    "need_rewrite": self._norm_need_rewrite(qa.get("need_rewrite"), default=1),
                }
            )
        if qa_items:
            src["qa_groups"].append({"name": "", "dialogues": qa_items})
        return src

    def _summarize_change_lines(
            self,
            existing_raw: Optional[Dict[str, Any]],
            next_raw: Dict[str, Any],
            existing_trace: Optional[Dict[str, Any]],
            next_trace: Dict[str, Any],
    ) -> List[str]:
        if not isinstance(existing_raw, dict):
            return ["首次构建：无历史缓存可对比。"]

        if isinstance(existing_trace, dict):
            old_src = existing_trace.get("source_objects")
        else:
            old_src = None
        new_src = next_trace.get("source_objects")
        if isinstance(old_src, dict) and isinstance(new_src, dict):
            src_lines: List[str] = []

            if self._norm_text(old_src.get("live_subjects")) != self._norm_text(new_src.get("live_subjects")):
                src_lines.append(
                    "live_subjects 修改: "
                    f"{self._preview_text(old_src.get('live_subjects'))} -> "
                    f"{self._preview_text(new_src.get('live_subjects'))}"
                )

            src_lines.extend(
                self._diff_indexed(
                    "base_dialogue",
                    old_src.get("base_dialogue") if isinstance(old_src.get("base_dialogue"), list) else [],
                    new_src.get("base_dialogue") if isinstance(new_src.get("base_dialogue"), list) else [],
                    lambda x: (
                        f"type={(x or {}).get('type') if isinstance(x, dict) else ''}, "
                        f"content={self._preview_text((x or {}).get('content') if isinstance(x, dict) else '')}, "
                        f"need_rewrite={(x or {}).get('need_rewrite') if isinstance(x, dict) else ''}"
                    ),
                )
            )

            src_lines.extend(
                self._diff_indexed(
                    "round_groups",
                    old_src.get("round_groups") if isinstance(old_src.get("round_groups"), list) else [],
                    new_src.get("round_groups") if isinstance(new_src.get("round_groups"), list) else [],
                    lambda x: (
                        f"name={self._preview_text((x or {}).get('name') if isinstance(x, dict) else '')}, "
                        f"dialogues={len((x or {}).get('dialogues') if isinstance(x, dict) and isinstance((x or {}).get('dialogues'), list) else [])}"
                    ),
                )
            )
            old_round_groups = old_src.get("round_groups") if isinstance(old_src.get("round_groups"), list) else []
            new_round_groups = new_src.get("round_groups") if isinstance(new_src.get("round_groups"), list) else []
            shared_round = min(len(old_round_groups), len(new_round_groups))
            for idx in range(shared_round):
                old_group = old_round_groups[idx] if isinstance(old_round_groups[idx], dict) else {}
                new_group = new_round_groups[idx] if isinstance(new_round_groups[idx], dict) else {}
                old_dialogues = old_group.get("dialogues") if isinstance(old_group.get("dialogues"), list) else []
                new_dialogues = new_group.get("dialogues") if isinstance(new_group.get("dialogues"), list) else []
                src_lines.extend(
                    self._diff_indexed(
                        f"round_groups[{idx}].dialogues",
                        old_dialogues,
                        new_dialogues,
                        lambda x: self._preview_text(x),
                    )
                )

            src_lines.extend(
                self._diff_indexed(
                    "locations",
                    old_src.get("locations") if isinstance(old_src.get("locations"), list) else [],
                    new_src.get("locations") if isinstance(new_src.get("locations"), list) else [],
                    lambda x: (
                        f"name={self._preview_text((x or {}).get('name') if isinstance(x, dict) else '')}, "
                        f"trigger_words={self._preview_text((x or {}).get('trigger_words') if isinstance(x, dict) else '')}, "
                        f"dialogues={len((x or {}).get('dialogues') if isinstance(x, dict) and isinstance((x or {}).get('dialogues'), list) else [])}"
                    ),
                )
            )
            old_locations = old_src.get("locations") if isinstance(old_src.get("locations"), list) else []
            new_locations = new_src.get("locations") if isinstance(new_src.get("locations"), list) else []
            shared_locations = min(len(old_locations), len(new_locations))
            for idx in range(shared_locations):
                old_loc = old_locations[idx] if isinstance(old_locations[idx], dict) else {}
                new_loc = new_locations[idx] if isinstance(new_locations[idx], dict) else {}
                old_dialogues = old_loc.get("dialogues") if isinstance(old_loc.get("dialogues"), list) else []
                new_dialogues = new_loc.get("dialogues") if isinstance(new_loc.get("dialogues"), list) else []
                src_lines.extend(
                    self._diff_indexed(
                        f"locations[{idx}].dialogues",
                        old_dialogues,
                        new_dialogues,
                        lambda x: self._preview_text(x),
                    )
                )

            src_lines.extend(
                self._diff_indexed(
                    "qa_groups",
                    old_src.get("qa_groups") if isinstance(old_src.get("qa_groups"), list) else [],
                    new_src.get("qa_groups") if isinstance(new_src.get("qa_groups"), list) else [],
                    lambda x: (
                        f"name={self._preview_text((x or {}).get('name') if isinstance(x, dict) else '')}, "
                        f"dialogues={len((x or {}).get('dialogues') if isinstance(x, dict) and isinstance((x or {}).get('dialogues'), list) else [])}"
                    ),
                )
            )
            old_qa_groups = old_src.get("qa_groups") if isinstance(old_src.get("qa_groups"), list) else []
            new_qa_groups = new_src.get("qa_groups") if isinstance(new_src.get("qa_groups"), list) else []
            shared_qa_groups = min(len(old_qa_groups), len(new_qa_groups))
            for idx in range(shared_qa_groups):
                old_group = old_qa_groups[idx] if isinstance(old_qa_groups[idx], dict) else {}
                new_group = new_qa_groups[idx] if isinstance(new_qa_groups[idx], dict) else {}
                old_dialogues = old_group.get("dialogues") if isinstance(old_group.get("dialogues"), list) else []
                new_dialogues = new_group.get("dialogues") if isinstance(new_group.get("dialogues"), list) else []
                src_lines.extend(
                    self._diff_indexed(
                        f"qa_groups[{idx}].dialogues",
                        old_dialogues,
                        new_dialogues,
                        lambda x: (
                            f"Q={self._preview_text((x or {}).get('question') if isinstance(x, dict) else '')}, "
                            f"A={self._preview_text((x or {}).get('answer') if isinstance(x, dict) else '')}, "
                            f"need_rewrite={(x or {}).get('need_rewrite') if isinstance(x, dict) else ''}"
                        ),
                    )
                )

            if src_lines:
                return src_lines

        lines: List[str] = []

        if self._norm_text(existing_raw.get("start_dialogue")) != self._norm_text(next_raw.get("start_dialogue")):
            lines.append("start_dialogue 修改")

        old_fb = []
        for item in existing_raw.get("fallback_answers") or []:
            if isinstance(item, dict):
                old_fb.append(
                    (
                        self._norm_text(item.get("content")),
                        self._norm_need_rewrite(item.get("need_rewrite"), default=2),
                    )
                )
            else:
                old_fb.append((self._norm_text(item), 2))
        new_fb = []
        for item in next_raw.get("fallback_answers") or []:
            if isinstance(item, dict):
                new_fb.append(
                    (
                        self._norm_text(item.get("content")),
                        self._norm_need_rewrite(item.get("need_rewrite"), default=2),
                    )
                )
            else:
                new_fb.append((self._norm_text(item), 2))
        lines.extend(
            self._diff_indexed(
                "fallback_answers",
                old_fb,
                new_fb,
                lambda x: f"content={self._preview_text(x[0])}, need_rewrite={x[1]}",
            )
        )

        old_qa = []
        for item in existing_raw.get("qa") or []:
            if not isinstance(item, dict):
                continue
            old_qa.append(
                (
                    self._norm_text(item.get("question")),
                    self._norm_text(item.get("answer")),
                    self._norm_need_rewrite(item.get("need_rewrite"), default=1),
                )
            )
        new_qa = []
        for item in next_raw.get("qa") or []:
            if not isinstance(item, dict):
                continue
            new_qa.append(
                (
                    self._norm_text(item.get("question")),
                    self._norm_text(item.get("answer")),
                    self._norm_need_rewrite(item.get("need_rewrite"), default=1),
                )
            )
        lines.extend(
            self._diff_indexed(
                "qa",
                old_qa,
                new_qa,
                lambda x: f"Q={self._preview_text(x[0])}, A={self._preview_text(x[1])}, need_rewrite={x[2]}",
            )
        )

        old_locs = []
        if isinstance(existing_trace, dict):
            old_locs = existing_trace.get("locations") or []
        new_locs = next_trace.get("locations") or []
        lines.extend(
            self._diff_indexed(
                "locations",
                old_locs if isinstance(old_locs, list) else [],
                new_locs if isinstance(new_locs, list) else [],
                lambda x: (
                    f"name={self._preview_text((x or {}).get('name') if isinstance(x, dict) else '')}, "
                    f"key={self._preview_text((x or {}).get('key') if isinstance(x, dict) else '', 24)}"
                ),
            )
        )

        old_flat = []
        if isinstance(existing_trace, dict):
            old_flat = existing_trace.get("dialogues_flattened") or []
        new_flat = next_trace.get("dialogues_flattened") or []
        lines.extend(
            self._diff_indexed(
                "dialogues_flattened",
                old_flat if isinstance(old_flat, list) else [],
                new_flat if isinstance(new_flat, list) else [],
                lambda x: (
                    f"key={self._preview_text((x or {}).get('key') if isinstance(x, dict) else '', 24)}, "
                    f"content={self._preview_text((x or {}).get('content') if isinstance(x, dict) else '')}"
                ),
            )
        )

        if not lines:
            lines.append("未检测到业务字段变更。")
        return lines

    def _supports_selling_points(self) -> bool:
        # 已按需求关闭construct_cache中的selling_points生成逻辑。
        return False

    @staticmethod
    def _read_json(path: Path) -> Optional[Dict[str, Any]]:
        try:
            data = load_cache_json(path)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    @staticmethod
    def _norm_text(value: Any) -> str:
        if value is None:
            return ""
        return str(value).strip()

    @staticmethod
    def _norm_need_rewrite(value: Any, default: int = 1) -> int:
        if isinstance(value, int) and value in (1, 2):
            return value
        return default

    @staticmethod
    def _norm_trigger_words(value: Any) -> str:
        if isinstance(value, list):
            normalized = [CompressionAgent._norm_text(x) for x in value]
            return ",".join(x for x in normalized if x)
        return CompressionAgent._norm_text(value)

    @staticmethod
    def _norm_dialogue_content(item: Any) -> str:
        if isinstance(item, dict):
            return CompressionAgent._norm_text(item.get("content"))
        return CompressionAgent._norm_text(item)

    @staticmethod
    def _norm_dialogue_list(dialogues: Any) -> List[str]:
        if not isinstance(dialogues, list):
            return []
        normalized: List[str] = []
        for item in dialogues:
            content = CompressionAgent._norm_dialogue_content(item)
            if content:
                normalized.append(content)
        return normalized

    @staticmethod
    def _unwrap_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
        nested = payload.get("payload")
        if isinstance(nested, dict):
            return nested
        return payload

    @staticmethod
    def _build_entity_key(
            *,
            prefix: str,
            explicit_id: Any,
            signature: str,
            seen: Dict[str, int],
    ) -> str:
        # 优先使用上游稳定 ID；若无 ID 则退回到内容签名。
        if explicit_id is not None:
            explicit_str = str(explicit_id).strip()
            if explicit_str:
                key_base = f"id:{explicit_str}"
                count = seen.get(key_base, 0) + 1
                seen[key_base] = count
                return f"{prefix}:{key_base}:{count}"

        sig = signature if isinstance(signature, str) else str(signature)
        digest = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:16]
        count = seen.get(digest, 0) + 1
        seen[digest] = count
        return f"{prefix}:sig:{digest}:{count}"

    def _build_incremental_trace_from_legacy(self, legacy_payload: Dict[str, Any]) -> Dict[str, Any]:
        trace: Dict[str, Any] = {
            "version": self._TRACE_VERSION,
            "start_dialogue": {"key": "", "content": self._norm_text(legacy_payload.get("start_dialogue"))},
            "fallback_answers": [],
            "locations": [],
            "dialogues_flattened": [],
            "qa": [],
            "source_objects": self._extract_source_objects_from_legacy(legacy_payload),
        }

        start_content = trace["start_dialogue"]["content"]
        if start_content:
            trace["start_dialogue"]["key"] = self._build_entity_key(
                prefix="start_dialogue",
                explicit_id=None,
                signature=start_content,
                seen={},
            )

        fb_seen: Dict[str, int] = {}
        fallback_answers = legacy_payload.get("fallback_answers") or []
        if isinstance(fallback_answers, list):
            for item in fallback_answers:
                if isinstance(item, dict):
                    content = self._norm_text(item.get("content"))
                    nr = self._norm_need_rewrite(item.get("need_rewrite"), default=2)
                else:
                    content = self._norm_text(item)
                    nr = 2
                if not content:
                    continue
                key = self._build_entity_key(
                    prefix="fallback",
                    explicit_id=None,
                    signature=f"{content}|{nr}",
                    seen=fb_seen,
                )
                trace["fallback_answers"].append(
                    {"key": key, "content": content, "need_rewrite": nr}
                )

        loc_seen: Dict[str, int] = {}
        locations = legacy_payload.get("locations") or []
        if isinstance(locations, list):
            for loc in locations:
                if not isinstance(loc, dict):
                    continue
                name = self._norm_text(loc.get("name"))
                trigger_words_raw = loc.get("trigger_words")
                if isinstance(trigger_words_raw, list):
                    trigger_words = ",".join(
                        self._norm_text(x) for x in trigger_words_raw if self._norm_text(x)
                    )
                else:
                    trigger_words = self._norm_text(trigger_words_raw)

                d_seen: Dict[str, int] = {}
                d_entries: List[Dict[str, str]] = []
                d_contents: List[str] = []
                dialogues = loc.get("dialogues") or []
                if isinstance(dialogues, list):
                    for d in dialogues:
                        content = self._norm_text(d)
                        if not content:
                            continue
                        d_key = self._build_entity_key(
                            prefix="loc_dialogue",
                            explicit_id=None,
                            signature=content,
                            seen=d_seen,
                        )
                        d_entries.append({"key": d_key, "content": content})
                        d_contents.append(content)

                loc_key = self._build_entity_key(
                    prefix="location",
                    explicit_id=None,
                    signature=f"{name}|{trigger_words}|{'||'.join(d_contents)}",
                    seen=loc_seen,
                )
                trace["locations"].append(
                    {
                        "key": loc_key,
                        "name": name,
                        "trigger_words": trigger_words,
                        "dialogues": d_entries,
                    }
                )

        round_seen: Dict[str, int] = {}
        flattened = legacy_payload.get("dialogues_flattened") or []
        if isinstance(flattened, list):
            for text in flattened:
                content = self._norm_text(text)
                key = self._build_entity_key(
                    prefix="round_group",
                    explicit_id=None,
                    signature=content,
                    seen=round_seen,
                )
                trace["dialogues_flattened"].append({"key": key, "content": content})

        qa_seen: Dict[str, int] = {}
        qa_list = legacy_payload.get("qa") or []
        if isinstance(qa_list, list):
            for qa in qa_list:
                if not isinstance(qa, dict):
                    continue
                q = self._norm_text(qa.get("question"))
                a = self._norm_text(qa.get("answer"))
                nr = self._norm_need_rewrite(qa.get("need_rewrite"), default=1)
                key = self._build_entity_key(
                    prefix="qa",
                    explicit_id=None,
                    signature=f"{q}|{a}|{nr}",
                    seen=qa_seen,
                )
                trace["qa"].append(
                    {
                        "key": key,
                        "question": q,
                        "answer": a,
                        "need_rewrite": nr,
                    }
                )

        return trace

    def _trace_matches_legacy(self, trace: Dict[str, Any], legacy_payload: Dict[str, Any]) -> bool:
        if not isinstance(trace, dict):
            return False
        trace_start = trace.get("start_dialogue")
        if not isinstance(trace_start, dict):
            return False
        if self._norm_text(trace_start.get("content")) != self._norm_text(legacy_payload.get("start_dialogue")):
            return False

        legacy_fb = legacy_payload.get("fallback_answers") or []
        trace_fb = trace.get("fallback_answers") or []
        if not isinstance(legacy_fb, list) or not isinstance(trace_fb, list):
            return False
        normalized_legacy_fb: List[Dict[str, Any]] = []
        for item in legacy_fb:
            if isinstance(item, dict):
                content = self._norm_text(item.get("content"))
                nr = self._norm_need_rewrite(item.get("need_rewrite"), default=2)
            else:
                content = self._norm_text(item)
                nr = 2
            if content:
                normalized_legacy_fb.append({"content": content, "need_rewrite": nr})
        normalized_trace_fb = [
            {
                "content": self._norm_text(x.get("content")) if isinstance(x, dict) else "",
                "need_rewrite": self._norm_need_rewrite(x.get("need_rewrite"), default=2) if isinstance(x, dict) else 2,
            }
            for x in trace_fb
            if isinstance(x, dict) and self._norm_text(x.get("content"))
        ]
        if normalized_legacy_fb != normalized_trace_fb:
            return False

        legacy_locs = legacy_payload.get("locations") or []
        trace_locs = trace.get("locations") or []
        if not isinstance(legacy_locs, list) or not isinstance(trace_locs, list):
            return False
        if len(legacy_locs) != len(trace_locs):
            return False
        for legacy_loc, trace_loc in zip(legacy_locs, trace_locs):
            if not isinstance(legacy_loc, dict) or not isinstance(trace_loc, dict):
                return False
            if self._norm_text(legacy_loc.get("name")) != self._norm_text(trace_loc.get("name")):
                return False
            legacy_tw = legacy_loc.get("trigger_words")
            if isinstance(legacy_tw, list):
                legacy_tw_norm = ",".join(self._norm_text(x) for x in legacy_tw if self._norm_text(x))
            else:
                legacy_tw_norm = self._norm_text(legacy_tw)
            if legacy_tw_norm != self._norm_text(trace_loc.get("trigger_words")):
                return False

            legacy_dialogues = legacy_loc.get("dialogues") or []
            if not isinstance(legacy_dialogues, list):
                return False
            normalized_legacy_dialogues = [self._norm_text(d) for d in legacy_dialogues if self._norm_text(d)]
            trace_dialogues = trace_loc.get("dialogues") or []
            if not isinstance(trace_dialogues, list):
                return False
            normalized_trace_dialogues = [
                self._norm_text(d.get("content"))
                for d in trace_dialogues
                if isinstance(d, dict) and self._norm_text(d.get("content"))
            ]
            if normalized_legacy_dialogues != normalized_trace_dialogues:
                return False

        legacy_df = legacy_payload.get("dialogues_flattened") or []
        trace_df = trace.get("dialogues_flattened") or []
        if not isinstance(legacy_df, list) or not isinstance(trace_df, list):
            return False
        normalized_legacy_df = [self._norm_text(x) for x in legacy_df if self._norm_text(x)]
        normalized_trace_df = [
            self._norm_text(x.get("content"))
            for x in trace_df
            if isinstance(x, dict) and self._norm_text(x.get("content"))
        ]
        if normalized_legacy_df != normalized_trace_df:
            return False

        legacy_qa = legacy_payload.get("qa") or []
        trace_qa = trace.get("qa") or []
        if not isinstance(legacy_qa, list) or not isinstance(trace_qa, list):
            return False
        if len(legacy_qa) != len(trace_qa):
            return False
        for legacy_item, trace_item in zip(legacy_qa, trace_qa):
            if not isinstance(legacy_item, dict) or not isinstance(trace_item, dict):
                return False
            if self._norm_text(legacy_item.get("question")) != self._norm_text(trace_item.get("question")):
                return False
            if self._norm_text(legacy_item.get("answer")) != self._norm_text(trace_item.get("answer")):
                return False
            if self._norm_need_rewrite(legacy_item.get("need_rewrite"), default=1) != self._norm_need_rewrite(
                    trace_item.get("need_rewrite"), default=1
            ):
                return False

        return True

    def _build_incremental_trace_from_new(self, source_payload: Dict[str, Any], legacy_payload: Dict[str, Any]) -> Dict[str, Any]:
        trace: Dict[str, Any] = {
            "version": self._TRACE_VERSION,
            "start_dialogue": {"key": "", "content": self._norm_text(legacy_payload.get("start_dialogue"))},
            "fallback_answers": [],
            "locations": [],
            "dialogues_flattened": [],
            "qa": [],
            "source_objects": self._extract_source_objects(source_payload),
        }

        base_dialogue = source_payload.get("base_dialogue") or []
        if isinstance(base_dialogue, list):
            start_seen: Dict[str, int] = {}
            start_content = self._norm_text(legacy_payload.get("start_dialogue"))
            for item in base_dialogue:
                if not isinstance(item, dict):
                    continue
                if item.get("type") != 1:
                    continue
                content = self._norm_text(item.get("content"))
                if content != start_content:
                    continue
                trace["start_dialogue"]["key"] = self._build_entity_key(
                    prefix="start_dialogue",
                    explicit_id=item.get("id"),
                    signature=content,
                    seen=start_seen,
                )
                break
            if not trace["start_dialogue"]["key"] and start_content:
                trace["start_dialogue"]["key"] = self._build_entity_key(
                    prefix="start_dialogue",
                    explicit_id=None,
                    signature=start_content,
                    seen=start_seen,
                )

            fb_seen: Dict[str, int] = {}
            for item in base_dialogue:
                if not isinstance(item, dict):
                    continue
                if item.get("type") != 6:
                    continue
                content = self._norm_text(item.get("content"))
                if not content:
                    continue
                nr = self._norm_need_rewrite(item.get("need_rewrite"), default=2)
                key = self._build_entity_key(
                    prefix="fallback",
                    explicit_id=item.get("id"),
                    signature=f"{content}|{nr}",
                    seen=fb_seen,
                )
                trace["fallback_answers"].append(
                    {"key": key, "content": content, "need_rewrite": nr}
                )

        loc_seen: Dict[str, int] = {}
        locations = source_payload.get("locations") or []
        if isinstance(locations, list):
            for loc in locations:
                if not isinstance(loc, dict):
                    continue
                name = self._norm_text(loc.get("name"))
                trigger_words = self._norm_trigger_words(loc.get("trigger_words"))
                dialogues_raw = loc.get("dialogues") or []
                d_seen: Dict[str, int] = {}
                d_entries: List[Dict[str, str]] = []
                d_contents: List[str] = []
                if isinstance(dialogues_raw, list):
                    for d in dialogues_raw:
                        content = self._norm_dialogue_content(d)
                        if not content:
                            continue
                        d_key = self._build_entity_key(
                            prefix="loc_dialogue",
                            explicit_id=d.get("id") if isinstance(d, dict) else None,
                            signature=content,
                            seen=d_seen,
                        )
                        d_entries.append({"key": d_key, "content": content})
                        d_contents.append(content)

                loc_key = self._build_entity_key(
                    prefix="location",
                    explicit_id=loc.get("id"),
                    signature=f"{name}|{trigger_words}|{'||'.join(d_contents)}",
                    seen=loc_seen,
                )
                trace["locations"].append(
                    {
                        "key": loc_key,
                        "name": name,
                        "trigger_words": trigger_words,
                        "dialogues": d_entries,
                    }
                )

        group_seen: Dict[str, int] = {}
        round_groups = source_payload.get("round_groups") or []
        if isinstance(round_groups, list):
            for group in round_groups:
                if not isinstance(group, dict):
                    continue
                group_name = self._norm_text(group.get("name"))
                contents: List[str] = []
                dialogues = group.get("dialogues") or []
                if isinstance(dialogues, list):
                    for d in dialogues:
                        content = self._norm_dialogue_content(d)
                        if content:
                            contents.append(content)
                if not contents:
                    continue
                merged = " ".join(contents)
                key = self._build_entity_key(
                    prefix="round_group",
                    explicit_id=group.get("id"),
                    signature=f"{group_name}|{merged}",
                    seen=group_seen,
                )
                trace["dialogues_flattened"].append({"key": key, "content": merged})

        qa_seen: Dict[str, int] = {}
        qa_groups = source_payload.get("qa_groups") or []
        if isinstance(qa_groups, list):
            for qa_group in qa_groups:
                if not isinstance(qa_group, dict):
                    continue
                dialogues = qa_group.get("dialogues") or []
                if not isinstance(dialogues, list):
                    continue
                for qa in dialogues:
                    if not isinstance(qa, dict):
                        continue
                    q = self._norm_text(qa.get("question"))
                    a = self._norm_text(qa.get("answer"))
                    nr = self._norm_need_rewrite(qa.get("need_rewrite"), default=1)
                    key = self._build_entity_key(
                        prefix="qa",
                        explicit_id=qa.get("id"),
                        signature=f"{q}|{a}|{nr}",
                        seen=qa_seen,
                    )
                    trace["qa"].append(
                        {
                            "key": key,
                            "question": q,
                            "answer": a,
                            "need_rewrite": nr,
                        }
                    )

        if not self._trace_matches_legacy(trace, legacy_payload):
            fallback_trace = self._build_incremental_trace_from_legacy(legacy_payload)
            fallback_trace["source_objects"] = self._extract_source_objects(source_payload)
            return fallback_trace
        return trace

    def _build_incremental_trace(self, payload: Dict[str, Any], legacy_payload: Dict[str, Any]) -> Dict[str, Any]:
        source_payload = self._unwrap_payload(payload if isinstance(payload, dict) else {})
        is_new_style = isinstance(source_payload, dict) and (
                "base_dialogue" in source_payload
                or "round_groups" in source_payload
                or "qa_groups" in source_payload
        )
        if is_new_style:
            return self._build_incremental_trace_from_new(source_payload, legacy_payload)
        return self._build_incremental_trace_from_legacy(legacy_payload)

    def _can_do_incremental_update(
            self,
            existing_trace: Optional[Dict[str, Any]],
            existing_compressed: Optional[Dict[str, Any]],
    ) -> bool:
        if not isinstance(existing_trace, dict) or not isinstance(existing_compressed, dict):
            return False
        if existing_trace.get("version") != self._TRACE_VERSION:
            return False
        raw_locs = existing_trace.get("locations")
        compressed_locs = existing_compressed.get("locations")
        if not isinstance(raw_locs, list) or not isinstance(compressed_locs, list):
            return False
        if len(raw_locs) != len(compressed_locs):
            return False
        raw_df = existing_trace.get("dialogues_flattened")
        compressed_df = existing_compressed.get("dialogues_flattened")
        if not isinstance(raw_df, list) or not isinstance(compressed_df, list):
            return False
        return len(raw_df) == len(compressed_df)

    def _compression_chunk_target_chars(self) -> int:
        value = getattr(self, "_COMPRESSION_CHUNK_TARGET_CHARS", DEFAULT_COMPRESSION_CHUNK_CHARS)
        try:
            return max(int(value), 1)
        except (TypeError, ValueError):
            return DEFAULT_COMPRESSION_CHUNK_CHARS

    def _compression_parallel_limit(self) -> int:
        value = getattr(self, "_COMPRESSION_PARALLEL_LIMIT", 6)
        try:
            return max(int(value), 1)
        except (TypeError, ValueError):
            return 6

    def _get_compression_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        state = getattr(self, "_compression_semaphore_state", None)
        if (
            not isinstance(state, tuple)
            or len(state) != 2
            or state[0] is not loop
        ):
            state = (loop, asyncio.Semaphore(self._compression_parallel_limit()))
            setattr(self, "_compression_semaphore_state", state)
        return state[1]

    def _build_text_chunks_for_compression(self, text: str) -> List[str]:
        return build_medium_text_chunks(
            text,
            target_chars=self._compression_chunk_target_chars(),
        )

    async def _compress_text_safely(self, text: str) -> str:
        if not self._norm_text(text):
            return ""
        semaphore = self._get_compression_semaphore()
        async with semaphore:
            try:
                return await self._compress_text(text)
            except Exception:
                logger.warning("compression chunk failed; returning source chunk", exc_info=True)
                return text

    async def _compress_text_by_chunks(self, text: str, *, compress_short: bool = True) -> str:
        original = text if isinstance(text, str) else self._norm_text(text)
        normalized = self._norm_text(text)
        if not normalized:
            return ""
        chunks = self._build_text_chunks_for_compression(normalized)
        if len(chunks) <= 1:
            if not compress_short and len(normalized) <= self._compression_chunk_target_chars():
                return original
            return await self._compress_text_safely(normalized)
        compressed = await asyncio.gather(
            *[self._compress_text_safely(chunk) for chunk in chunks]
        )
        return "\n\n".join(self._norm_text(chunk) for chunk in compressed if self._norm_text(chunk))

    async def _compress_location_dialogues(self, name: str, dialogues: List[str]) -> List[str]:
        source_text = "\n".join(self._norm_text(item) for item in dialogues if self._norm_text(item))
        if not source_text:
            return []
        chunks = self._build_text_chunks_for_compression(source_text)
        if not chunks:
            return []
        prompts = [self._build_location_chunk(name, [chunk]) for chunk in chunks]
        compressed_chunks = await asyncio.gather(
            *[self._compress_text_safely(prompt) for prompt in prompts]
        )
        dialogues_out: List[str] = []
        for compressed_text in compressed_chunks:
            dialogues_out.extend(self._split_loc_dialogues(compressed_text))
        return dialogues_out

    async def _compress_fallback_answers(self, fallback_answers: List[Any]) -> List[Any]:
        normalized_items: List[Any] = []
        task_indexes: List[int] = []
        task_inputs: List[str] = []

        for item in fallback_answers:
            if isinstance(item, dict):
                copied = deepcopy(item)
                content = self._norm_text(copied.get("content"))
                normalized_items.append(copied)
                if len(content) > self._compression_chunk_target_chars():
                    task_indexes.append(len(normalized_items) - 1)
                    task_inputs.append(content)
            elif isinstance(item, str):
                text = self._norm_text(item)
                normalized_items.append(item)
                if len(text) > self._compression_chunk_target_chars():
                    task_indexes.append(len(normalized_items) - 1)
                    task_inputs.append(text)
            else:
                normalized_items.append(item)

        if task_inputs:
            compressed = await asyncio.gather(
                *[self._compress_text_by_chunks(text, compress_short=False) for text in task_inputs]
            )
            for idx, text in zip(task_indexes, compressed):
                item = normalized_items[idx]
                if isinstance(item, dict):
                    item["content"] = text
                else:
                    normalized_items[idx] = text
        return normalized_items

    async def _compress_location_item(self, location: Dict[str, Any]) -> Dict[str, Any]:
        name = self._norm_text(location.get("name"))
        trigger_words = location.get("trigger_words")
        if isinstance(trigger_words, list):
            normalized_tw = [self._norm_text(x) for x in trigger_words if self._norm_text(x)]
        elif isinstance(trigger_words, str):
            normalized_tw = trigger_words
        else:
            normalized_tw = self._norm_text(trigger_words)

        dialogues = location.get("dialogues") or []
        normalized_dialogues = [self._norm_text(d) for d in dialogues if self._norm_text(d)]
        if normalized_dialogues:
            dialogues_out = await self._compress_location_dialogues(name, normalized_dialogues)
        else:
            dialogues_out = []

        return {
            "name": name,
            "trigger_words": normalized_tw,
            "dialogues": dialogues_out,
        }

    async def _compress_flattened_items(self, items: List[str]) -> List[str]:
        normalized = [self._norm_text(x) for x in items]
        if not normalized:
            return []
        compressed = await asyncio.gather(*[self._compress_text_by_chunks(x) for x in normalized])
        return [x if isinstance(x, str) else "" for x in compressed]

    async def _build_incremental_compressed(
            self,
            *,
            existing_trace: Dict[str, Any],
            next_trace: Dict[str, Any],
            existing_compressed: Dict[str, Any],
            next_raw: Dict[str, Any],
    ) -> Dict[str, Any]:
        old_locs_trace = existing_trace.get("locations") or []
        new_locs_trace = next_trace.get("locations") or []
        old_comp_locs = existing_compressed.get("locations") or []
        new_raw_locs = next_raw.get("locations") or []
        if len(old_locs_trace) != len(old_comp_locs) or len(new_locs_trace) != len(new_raw_locs):
            raise ValueError("locations shape mismatch for incremental update")

        old_df_trace = existing_trace.get("dialogues_flattened") or []
        new_df_trace = next_trace.get("dialogues_flattened") or []
        old_comp_df = existing_compressed.get("dialogues_flattened") or []
        new_raw_df = next_raw.get("dialogues_flattened") or []
        if len(old_df_trace) != len(old_comp_df) or len(new_df_trace) != len(new_raw_df):
            raise ValueError("dialogues_flattened shape mismatch for incremental update")

        old_loc_entry_map = {
            item.get("key"): item for item in old_locs_trace if isinstance(item, dict)
        }
        old_loc_comp_map = {}
        for idx, item in enumerate(old_locs_trace):
            if not isinstance(item, dict):
                continue
            key = item.get("key")
            if isinstance(key, str):
                old_loc_comp_map[key] = deepcopy(old_comp_locs[idx])

        updated_locations: List[Optional[Dict[str, Any]]] = [None] * len(new_locs_trace)
        location_tasks: List[tuple[int, asyncio.Task]] = []
        for idx, new_entry in enumerate(new_locs_trace):
            if not isinstance(new_entry, dict):
                location_tasks.append((idx, asyncio.create_task(self._compress_location_item(new_raw_locs[idx]))))
                continue
            key = new_entry.get("key")
            old_entry = old_loc_entry_map.get(key)
            if (
                    isinstance(key, str)
                    and isinstance(old_entry, dict)
                    and old_entry == new_entry
                    and key in old_loc_comp_map
            ):
                updated_locations[idx] = old_loc_comp_map[key]
                continue
            location_tasks.append((idx, asyncio.create_task(self._compress_location_item(new_raw_locs[idx]))))

        if location_tasks:
            loc_results = await asyncio.gather(
                *[task for _, task in location_tasks],
                return_exceptions=True,
            )
            for (idx, _task), result in zip(location_tasks, loc_results):
                if isinstance(result, Exception):
                    raise result
                updated_locations[idx] = result

        if any(loc is None for loc in updated_locations):
            raise ValueError("incremental location update produced invalid result")

        old_df_entry_map = {
            item.get("key"): item for item in old_df_trace if isinstance(item, dict)
        }
        old_df_comp_map = {}
        for idx, item in enumerate(old_df_trace):
            if not isinstance(item, dict):
                continue
            key = item.get("key")
            if isinstance(key, str):
                old_df_comp_map[key] = old_comp_df[idx]

        updated_df: List[Optional[str]] = [None] * len(new_df_trace)
        df_task_indexes: List[int] = []
        df_task_inputs: List[str] = []
        for idx, new_entry in enumerate(new_df_trace):
            if not isinstance(new_entry, dict):
                df_task_indexes.append(idx)
                df_task_inputs.append(self._norm_text(new_raw_df[idx]))
                continue
            key = new_entry.get("key")
            old_entry = old_df_entry_map.get(key)
            if (
                    isinstance(key, str)
                    and isinstance(old_entry, dict)
                    and old_entry == new_entry
                    and key in old_df_comp_map
            ):
                updated_df[idx] = self._norm_text(old_df_comp_map[key])
                continue
            df_task_indexes.append(idx)
            df_task_inputs.append(self._norm_text(new_raw_df[idx]))

        if df_task_inputs:
            compressed_changed_df = await self._compress_flattened_items(df_task_inputs)
            if len(compressed_changed_df) != len(df_task_inputs):
                raise ValueError("incremental flattened update produced invalid result")
            for idx, compressed_text in zip(df_task_indexes, compressed_changed_df):
                updated_df[idx] = compressed_text

        if any(item is None for item in updated_df):
            raise ValueError("incremental dialogues_flattened update produced invalid result")

        next_compressed = deepcopy(existing_compressed)
        next_compressed["id"] = next_raw.get("id", "")
        next_compressed["live_subjects"] = next_raw.get("live_subjects", "")
        next_compressed["start_dialogue"] = await self._compress_text_by_chunks(
            next_raw.get("start_dialogue", ""),
            compress_short=False,
        )
        next_compressed["fallback_answers"] = await self._compress_fallback_answers(
            next_raw.get("fallback_answers") or []
        )
        next_compressed["locations"] = [loc for loc in updated_locations if isinstance(loc, dict)]
        next_compressed["dialogues_flattened"] = [x for x in updated_df if isinstance(x, str)]
        next_compressed["qa"] = deepcopy(next_raw.get("qa") or [])
        return next_compressed


    def _build_selling_points_source(self, payload: Dict[str, Any]) -> str:
        parts: List[str] = []
        live_subjects = payload.get("live_subjects")
        if isinstance(live_subjects, str) and live_subjects.strip():
            parts.append(f"【直播主体】{live_subjects.strip()}")

        start_dialogue = payload.get("start_dialogue")
        if isinstance(start_dialogue, str) and start_dialogue.strip():
            parts.append(f"【开场话术】\n{start_dialogue.strip()}")

        fallback_answers = payload.get("fallback_answers") or []
        if isinstance(fallback_answers, list):
            fb_texts = []
            for item in fallback_answers:
                if isinstance(item, dict):
                    content = item.get("content")
                else:
                    content = item
                if isinstance(content, str) and content.strip():
                    fb_texts.append(content.strip())
            if fb_texts:
                parts.append("【互动兜底】\n" + "\n".join(fb_texts))

        locations = payload.get("locations") or []
        if isinstance(locations, list):
            for loc in locations:
                if not isinstance(loc, dict):
                    continue
                name = loc.get("name")
                dialogues = loc.get("dialogues") or []
                if not isinstance(dialogues, list):
                    continue
                texts = [d.strip() for d in dialogues if isinstance(d, str) and d.strip()]
                if not texts:
                    continue
                title = f"【点位】{name}".strip() if isinstance(name, str) and name.strip() else "【点位】"
                parts.append(title + "\n" + "\n".join(texts))

        flattened = payload.get("dialogues_flattened") or []
        if isinstance(flattened, list):
            texts = [d.strip() for d in flattened if isinstance(d, str) and d.strip()]
            if texts:
                parts.append("【循环话术】\n" + "\n".join(texts))

        qa_list = payload.get("qa") or []
        if isinstance(qa_list, list):
            qa_texts = []
            for qa in qa_list:
                if not isinstance(qa, dict):
                    continue
                q = qa.get("question")
                a = qa.get("answer")
                if isinstance(q, str) and q.strip():
                    qa_texts.append(f"Q: {q.strip()}")
                    if isinstance(a, str) and a.strip():
                        qa_texts.append(f"A: {a.strip()}")
            if qa_texts:
                parts.append("【QA】\n" + "\n".join(qa_texts))

        return "\n\n".join(parts).strip()

    def _get_core_selling_points_prompt(self) -> str:
        return core_selling_points_prompt

    def _get_capital_retention_hook_prompt(self) -> str:
        return capital_retention_hook_prompt

    def _get_lead_capture_channel_prompt(self) -> str:
        return lead_capture_channel_prompt

    async def _extract_core_selling_points_from_text(self, source_text: str, *, scope_id: Optional[str] = None) -> Dict[str, Any]:
        """
        覆写通用提取逻辑：
        - 不再强制“至少10条”补提取；
        - 输出统一为 result 下的四维度结构。
        """
        if not source_text:
            return self._normalize_selling_points({})
        prompt = self._get_core_selling_points_prompt()
        if not (isinstance(prompt, str) and prompt.strip()):
            return self._normalize_selling_points({})

        content = await self._call_marketing_model(system_prompt=prompt, user_prompt=source_text)
        parsed = self._parse_json_object(content)
        if not parsed:
            normalized = self._normalize_selling_points({})
            normalized.update(
                {
                    "version": 1,
                    "ok": False,
                    "error": "invalid_json",
                    "raw": content,
                    "meta": {"model": self._get_marketing_extraction_model()},
                }
            )
            return normalized

        normalized = self._normalize_selling_points(parsed)
        normalized.update(
            {
                "version": 1,
                "ok": True,
                "meta": {"model": self._get_marketing_extraction_model()},
            }
        )
        return normalized

    async def _extract_core_selling_points(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        source_text = self._build_selling_points_source(payload)
        if not source_text:
            normalized = self._normalize_selling_points({})
            normalized.update({"version": 1, "ok": True, "meta": {"model": self.model}})
            return normalized

        memory = MemoryManager(system_prompt=self._get_core_selling_points_prompt(), stateful=False)
        response_format = build_json_object_response_format(self.model)
        response = await self._client.send_prompt(
            memory_manager=memory,
            user_prompt=source_text,
            model=self.model,
            temperature=0.2,
            top_p=0.9,
            max_tokens=2048,
            response_format=response_format,
        )

        try:
            message = (response.get("choices") or [{}])[0].get("message") or {}
            content = (message.get("content") or "").strip()
        except (KeyError, IndexError, AttributeError, TypeError):
            content = ""

        parsed = self._parse_json_object(content)
        if not parsed:
            normalized = self._normalize_selling_points({})
            normalized.update(
                {
                    "version": 1,
                    "ok": False,
                    "error": "invalid_json",
                    "raw": content,
                    "meta": {"model": self.model},
                }
            )
            return normalized

        normalized = self._normalize_selling_points(parsed)
        normalized.update({"version": 1, "ok": True, "meta": {"model": self.model}})
        return normalized

    @staticmethod
    def _build_strict_qa_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        根据输入的payload构建strict_qa.json的载荷格式：
        {"version": 1, "items": [{"id": "q1", "question": "...", "answer": "..."}, ...]}

        处理规则：
        - 仅包含need_rewrite == 2（表示2=false：不需要二次创作）的QA项目
        - 忽略所有空问题（问题字段为空或只包含空白字符）
        - 忽略重复的问题（保留第一次出现的问题），保证提示词中"首次匹配ID"的一致性
        - 为每个有效的QA对分配唯一的ID（如q1, q2...）

        Args:
            payload: 包含QA数据的原始载荷字典

        Returns:
            符合strict_qa格式的字典，包含版本号和处理后的QA项列表
        """
        qa = payload.get("qa") or []
        items: List[Dict[str, str]] = []
        if not isinstance(qa, list):
            return {"version": 1, "items": []}

        # 用于跟踪已见过的问题，避免重复
        seen_q: set[str] = set()
        idx = 0
        for item in qa:
            if not isinstance(item, dict):
                continue
            # 只处理need_rewrite值为2的项（表示不需要二次创作）
            if item.get("need_rewrite") != 2:
                continue
            q = item.get("question")
            a = item.get("answer")
            if not isinstance(q, str):
                continue
            q = q.strip()
            if not q:
                continue
            # 检查是否已经见过此问题
            if q in seen_q:
                continue
            seen_q.add(q)
            if not isinstance(a, str):
                a = "" if a is None else str(a)

            idx += 1
            # 添加带唯一ID的问题答案对
            items.append({"id": f"q{idx}", "question": q, "answer": a})

        return {"version": 1, "items": items}

    def verify_input(self, payload: Dict[str, Any]) -> None:
        """
        验证输入载荷的结构和类型是否符合预期的schema。
        这是一个严格的验证函数，确保后续处理的数据格式正确。

        Raises:
            ValueError: 如果载荷结构或类型不符合预期，则抛出此异常
        """
        if not isinstance(payload, dict):
            raise ValueError("CompressionAgent expects `payload` to be a dict.")

        # 定义必需的顶级键，这些键在载荷中必须存在
        required_keys = [
            "id",  # 数据ID
            "live_subjects",  # 直播主体
            "start_dialogue",  # 开关播话术
            "fallback_answers",  # 后备答案列表
            "locations",  # 点位列表
            "dialogues_flattened",  # 循环话术-扁平化的对话列表
            "qa",  # 问题-答案对列表
        ]
        for key in required_keys:
            if key not in payload:
                raise ValueError(f"缺少必需的字段 '{key}' 在载荷中。")

        if not isinstance(payload["id"], str):
            raise ValueError("字段 'id' 必须是字符串。")
        if not isinstance(payload["live_subjects"], str):
            raise ValueError("字段 'live_subjects' 必须是字符串。")
        if not isinstance(payload["start_dialogue"], str):
            raise ValueError("字段 'start_dialogue' 必须是字符串。")

        # 验证fallback_answers字段
        # 兼容两种格式：
        # - 旧版: 简单字符串列表 List[str]
        # - 新版: 包含content和need_rewrite的对象列表 List[{"content": str, "need_rewrite":1|2}]
        fallback_answers = payload["fallback_answers"]
        if not isinstance(fallback_answers, list):
            raise ValueError("字段 'fallback_answers' 必须是列表。")
        for idx, x in enumerate(fallback_answers):
            if isinstance(x, str):
                continue
            if isinstance(x, dict):
                content = x.get("content")
                nr = x.get("need_rewrite")
                if not isinstance(content, str):
                    raise ValueError(
                        f"fallback_answers[{idx}].content 必须是字符串。"
                    )
                if not isinstance(nr, int) or nr not in (1, 2):
                    raise ValueError(
                        f"fallback_answers[{idx}].need_rewrite 必须是 1 或 2。"
                    )
                continue
            raise ValueError(
                f"fallback_answers[{idx}] 必须是字符串或包含 content/need_rewrite 的对象。"
            )

        # 验证locations字段: List[dict]，每个字典包含 name:str, trigger_words, dialogues:List[str]
        locations = payload["locations"]
        if not isinstance(locations, list):
            raise ValueError("字段 'locations' 必须是列表。")
        for idx, loc in enumerate(locations):
            if not isinstance(loc, dict):
                raise ValueError(f"locations[{idx}] 必须是字典。")
            if "name" not in loc or not isinstance(loc["name"], str):
                raise ValueError(f"locations[{idx}].name 必须是字符串。")
            # trigger_words可以是字符串或字符串列表
            if "trigger_words" in loc:
                tw = loc["trigger_words"]
                if isinstance(tw, list):
                    if any(not isinstance(t, str) for t in tw):
                        raise ValueError(
                            f"locations[{idx}].trigger_words 列表必须只包含字符串。"
                        )
                elif not isinstance(tw, str):
                    raise ValueError(
                        f"locations[{idx}].trigger_words 必须是字符串或字符串列表。"
                    )
            # dialogues是字符串列表（可以为空）
            if "dialogues" in loc:
                dlg = loc["dialogues"]
                if not isinstance(dlg, list) or any(
                        not isinstance(d, str) for d in dlg
                ):
                    raise ValueError(
                        f"locations[{idx}].dialogues 必须是字符串列表。"
                    )

        # 验证dialogues_flattened字段: List[str]
        df = payload["dialogues_flattened"]
        if not isinstance(df, list) or any(not isinstance(x, str) for x in df):
            raise ValueError(
                "字段 'dialogues_flattened' 必须是字符串列表。"
            )

        # 验证qa字段: List[dict]，每个字典包含 question:str, answer:str, need_rewrite:int/bool
        qa_list = payload["qa"]
        if not isinstance(qa_list, list):
            raise ValueError("字段 'qa' 必须是列表。")
        for idx, qa in enumerate(qa_list):
            if not isinstance(qa, dict):
                raise ValueError(f"qa[{idx}] 必须是字典。")
            if "question" in qa and not isinstance(qa["question"], str):
                raise ValueError(f"qa[{idx}].question 必须是字符串。")
            if "answer" in qa and not isinstance(qa["answer"], str):
                raise ValueError(f"qa[{idx}].answer 必须是字符串。")
            if "need_rewrite" in qa and not isinstance(
                    qa["need_rewrite"], (int, bool)
            ):
                raise ValueError(
                    f"qa[{idx}].need_rewrite 必须是整数或布尔值 (0/1)。"
                )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    async def construct_cache(self, payload: Dict[str, Any], *, force_full_rebuild: bool = False) -> None:
        """
        转换（如有必要）、验证、持久化并重新生成给定载荷的压缩缓存。

        此方法执行以下操作：
        - 将新的ConstructCacheReq风格的载荷转换为内部使用的传统schema格式
        - 验证转换后的传统输入格式
        - 创建或更新`.cache/{id}/raw.json`，保存（传统）原始JSON数据
        - 生成`.cache/{id}/compressed.json`，包含完整压缩版本（包括未压缩的字段）
        - 生成`.cache/{id}/strict_qa.json`，包含特定格式的QA数据

        如果新的载荷与现有的`raw.json`相同，则不执行任何操作，提高效率。

        Args:
            payload: 需要处理的原始载荷字典
        """
        total_start = time.perf_counter()
        transform_start = time.perf_counter()
        legacy_payload = to_legacy_construct_payload(payload)
        self.verify_input(legacy_payload)
        transform_elapsed = time.perf_counter() - transform_start

        next_trace = self._build_incremental_trace(payload, legacy_payload)
        next_raw = deepcopy(legacy_payload)

        data_id = str(next_raw["id"])
        self._log_construct_cache(data_id, "开始构建缓存。")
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

        read_start = time.perf_counter()
        existing_raw = self._read_json(raw_path)
        existing_compressed = self._read_json(compressed_path)
        existing_trace = self._read_json(trace_path)
        existing_industry_doc = load_cache_industry_doc(base_dir)
        section_extract_cache_raw = self._read_json(section_extract_cache_path)
        section_extract_cache: Dict[str, Any]
        section_cache_index: Dict[str, Any]
        if (
            isinstance(section_extract_cache_raw, dict)
            and isinstance(section_extract_cache_raw.get("entries"), dict)
            and isinstance(section_extract_cache_raw.get("section_index"), dict)
        ):
            section_extract_cache = section_extract_cache_raw.get("entries") or {}
            section_cache_index = section_extract_cache_raw.get("section_index") or {}
        elif isinstance(section_extract_cache_raw, dict):
            # 兼容旧格式：整个文件就是 entries
            section_extract_cache = section_extract_cache_raw
            section_cache_index = {}
        else:
            section_extract_cache = {}
            section_cache_index = {}
        read_elapsed = time.perf_counter() - read_start
        self._log_construct_cache(
            data_id,
            f"读取缓存耗时 {read_elapsed:.3f}s。",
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
            self._log_construct_cache(
                data_id,
                "检测到接口入参与已落盘行业不匹配，强制执行全量重建。",
            )

        diff_start = time.perf_counter()
        change_lines = self._summarize_change_lines(
            existing_raw=existing_raw,
            next_raw=next_raw,
            existing_trace=existing_trace,
            next_trace=next_trace,
        )
        diff_elapsed = time.perf_counter() - diff_start
        self._log_construct_cache(
            data_id,
            f"变更对比耗时 {diff_elapsed:.3f}s。",
        )
        for line in change_lines[:40]:
            self._log_construct_cache(data_id, f"变更点: {line}")
        if len(change_lines) > 40:
            self._log_construct_cache(data_id, f"变更点: ... 其余 {len(change_lines) - 40} 条省略")

        sell_point_path = base_dir / "sell_point.json"
        capital_retention_hook_path = base_dir / "capital_retention_hook.json"
        lead_capture_channel_path = base_dir / "lead_capture_channel.json"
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
        extension_cache_ok = self._is_construct_cache_extension_current(
            payload=payload,
            existing_compressed=existing_compressed,
            existing_trace=existing_trace,
        )
        if existing_raw is not None and existing_raw == next_raw:
            ok, _details = verify_cache_integrity(self._cache_root, data_id)
            if (
                ok
                and goods_cache_ok
                and dialogue_meta_cache_ok
                and live_conversion_cache_ok
                and extension_cache_ok
                and not should_refresh
                and not industry_changed
                and not force_full_rebuild
            ):
                unchanged_trace = self._trace_for_unchanged_construct(
                    existing_trace,
                    next_trace,
                )
                if existing_trace != unchanged_trace:
                    self._write_json_atomic(trace_path, unchanged_trace)
                sync_cache_metadata(
                    base_dir,
                    scope_id=data_id,
                    payload=payload,
                    preserve_existing_original_params=(
                        self._preserve_existing_original_params_on_finalize()
                    ),
                    existing_raw=existing_raw,
                    existing_compressed=existing_compressed,
                )
                total_elapsed = time.perf_counter() - total_start
                self._log_construct_cache(
                    data_id,
                    f"完成（无业务变更，跳过重建），总耗时 {total_elapsed:.3f}s。",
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
            if ok and not extension_cache_ok:
                self._log_construct_cache(
                    data_id,
                    "无传统业务字段变更，但行业扩展缓存需要同步，继续执行重建。",
                )

        strict_qa = self._build_strict_qa_payload(next_raw)

        use_incremental = (
            False
            if force_full_rebuild
            else self._can_do_incremental_update(existing_trace, existing_compressed)
        )

        async def _run_compress() -> tuple[Dict[str, Any], str, float]:
            if not self._use_legacy_dialogue_compression():
                compress_start = time.perf_counter()
                self._log_construct_cache(data_id, "【压缩】已由行业知识提取流程替代旧话术压缩。")
                compressed = self._build_construct_cache_shell(next_raw)
                compress_elapsed = time.perf_counter() - compress_start
                return compressed, "knowledge", compress_elapsed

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
            self._log_construct_cache(
                data_id,
                f"【压缩】完成（仅压缩子任务），耗时 {compress_elapsed:.3f}s。若营销资产仍在提取，作业状态仍为 running。"
            )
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
            # 当前缓存粒度是整份 goods_info，而非单个商品；一处字段变化会重新解析列表中的全部商品。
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
            self._log_construct_cache(data_id, "【并行】等待压缩和营销资产提取任务完成...")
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
            self._log_construct_cache(data_id, "【并行】压缩和营销资产提取任务已完成")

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
            self._log_construct_cache(
                data_id,
                f"卖点+福利并行模型调用总耗时（墙钟） {asset_timing.get('parallel_wall_elapsed', 0.0):.3f}s。",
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
        finalize_start = time.perf_counter()
        compressed, next_trace = await self._finalize_compressed_for_construct(
            payload=payload,
            next_raw=next_raw,
            compressed=compressed,
            existing_compressed=existing_compressed,
            existing_trace=existing_trace,
            next_trace=next_trace,
            sell_point_data=sell_point_data if isinstance(sell_point_data, dict) else None,
            force_full_rebuild=force_full_rebuild,
        )
        finalize_elapsed = time.perf_counter() - finalize_start
        if finalize_elapsed > 0.001:
            self._log_construct_cache(
                data_id,
                f"行业扩展缓存最终化完成，耗时 {finalize_elapsed:.3f}s。",
            )
        compress_elapsed += finalize_elapsed

        write_start = time.perf_counter()
        self._write_json_atomic(raw_path, next_raw)
        self._write_json_atomic(strict_qa_path, strict_qa)
        self._write_json_atomic(compressed_path, compressed)
        self._write_json_atomic(trace_path, next_trace)
        sell_point_for_storage: Optional[Dict[str, Any]] = None
        sell_point_for_index: Optional[Dict[str, Any]] = None
        if sell_point_data:
            sell_point_for_storage = self._sanitize_sell_point_for_storage(sell_point_data)
            try:
                sell_point_preview = json.dumps(sell_point_for_storage, ensure_ascii=False, sort_keys=True)
            except (TypeError, ValueError):
                sell_point_preview = str(sell_point_for_storage)
            sell_point_preview_total = len(sell_point_preview)
            if sell_point_preview_total > 12000:
                sell_point_preview = f"{sell_point_preview[:12000]}...<truncated, total_chars={sell_point_preview_total}>"
            sell_point_text_count = len(self._selling_point_texts(sell_point_for_storage))
            self._log_construct_cache(
                data_id,
                (
                    "sell_point.json 写入前数据，"
                    f"point_count={sell_point_text_count}, "
                    f"preview={sell_point_preview}"
                ),
            )
            self._write_json_atomic(sell_point_path, sell_point_for_storage)
            sell_point_for_index = self._normalize_selling_points(sell_point_data)
        else:
            self._log_construct_cache(
                data_id,
                "sell_point.json 写入前数据为空，跳过写入。",
            )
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
        # section_extract_cache 同步写回：
        # - entries: hash -> points/hooks
        # - section_index: section_key -> {content_hash, points_key, hooks_key}
        if section_extract_cache or section_cache_index:
            # 简单上限控制：仅保留最近写入的 2000 条 entries
            if len(section_extract_cache) > 2000:
                entries_trimmed = dict(list(section_extract_cache.items())[-2000:])
            else:
                entries_trimmed = section_extract_cache

            # 清理索引中悬挂引用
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
            preserve_existing_original_params=(
                self._preserve_existing_original_params_on_finalize()
            ),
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
        self._log_construct_cache(
            data_id,
            f"compressed.json 生成耗时（模型墙钟） {compress_elapsed:.3f}s。",
        )

    async def compress(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        压缩`locations.dialogues`和`dialogues_flattened`字段，
        并返回具有相同整体结构的新字典。

        此方法不会修改原始数据，而是返回一个深拷贝的压缩版本。

        Args:
            payload: 需要压缩的载荷字典

        Returns:
            压缩后的新字典，保持原有的整体结构
        """
        # 在执行任何操作前验证输入结构
        self.verify_input(payload)
        data = deepcopy(payload)  # 不要修改调用方的数据

        # 1) 并行压缩locations.[*].dialogues
        locations = data.get("locations") or []
        start_task = asyncio.create_task(
            self._compress_text_by_chunks(
                data.get("start_dialogue", ""),
                compress_short=False,
            )
        )
        fallback_task = asyncio.create_task(
            self._compress_fallback_answers(data.get("fallback_answers") or [])
        )
        flattened = data.get("dialogues_flattened") or []
        flattened = [d for d in flattened if isinstance(d, str)]
        flattened_task = (
            asyncio.create_task(self._compress_flattened_items(flattened))
            if flattened
            else None
        )

        async def _compress_loc(loc: Dict[str, Any]) -> None:
            """
            压缩单个地点的对话
            
            Args:
                loc: 单个地点字典
            """
            if not isinstance(loc, dict):
                return
            name = loc.get("name", "")
            dialogues = loc.get("dialogues") or []
            # 过滤掉非字符串类型的对话
            dialogues = [d for d in dialogues if isinstance(d, str)]
            if not dialogues:
                return
            loc["dialogues"] = await self._compress_location_dialogues(name, dialogues)

        if locations:
            # 并行处理所有地点的对话压缩
            await asyncio.gather(*[_compress_loc(loc) for loc in locations])
        data["locations"] = locations

        # 2) 按条目并行压缩dialogues_flattened，保持一一对应，便于增量更新
        data["start_dialogue"], data["fallback_answers"] = await asyncio.gather(
            start_task,
            fallback_task,
        )

        if flattened_task is not None:
            data["dialogues_flattened"] = await flattened_task

        return data

    # ------------------------------------------------------------------
    # 内部辅助方法
    # ------------------------------------------------------------------
    @staticmethod
    def _build_location_chunk(name: str, dialogues: List[str]) -> str:
        """
        为单个位置构建文本块，格式如下：

        ## {name}

        dialogue_0

        dialogue_1

        Args:
            name: 位置名称
            dialogues: 该位置的对话列表

        Returns:
            格式化的文本块字符串
        """
        title = f"## {name}".strip()
        # 连接所有非空对话，用双换行符分隔
        body = "\n\n".join(d.strip() for d in dialogues if d.strip())
        if body:
            return f"{title}\n\n{body}"
        return title

    @staticmethod
    def _split_loc_dialogues(compressed: str) -> List[str]:
        """
        将压缩的位置文本块转换回对话列表。

        处理策略：
        - 如果第一行看起来像markdown标题（"## "），则将其删除
        - 在剩余文本上按双换行符分割

        Args:
            compressed: 压缩后的位置文本

        Returns:
            分割后的对话列表
        """
        if not compressed:
            return []

        lines = compressed.splitlines()
        # 检查是否有markdown标题并移除
        if lines and lines[0].lstrip().startswith("## "):
            body = "\n".join(lines[1:]).lstrip()
        else:
            body = compressed.strip()

        if not body:
            return []

        # 按双换行符分割，过滤空字符串
        parts = [p.strip() for p in body.split("\n\n") if p.strip()]
        # 如果没有找到双换行符分割，返回整个内容作为单个项目
        return parts or [body]

    @staticmethod
    def _count_chinese_chars(text: str) -> int:
        """
        计算文本中中文字符的大致数量。
        涵盖常见的CJK（中日韩统一汉字）字符范围。

        Args:
            text: 需要计算的文本

        Returns:
            文本中中文字符的数量
        """
        count = 0
        for ch in text:
            code = ord(ch)
            # 检查Unicode码位是否在常见中文字符范围内
            if (
                    0x4E00 <= code <= 0x9FFF  # CJK统一汉字
                    or 0x3400 <= code <= 0x4DBF  # CJK统一汉字扩展A
                    or 0x20000 <= code <= 0x2A6DF  # 扩展B
                    or 0x2A700 <= code <= 0x2B73F  # 扩展C
                    or 0x2B740 <= code <= 0x2B81F  # 扩展D
                    or 0x2B820 <= code <= 0x2CEAF  # 扩展E
                    or 0xF900 <= code <= 0xFAFF  # CJK兼容汉字
            ):
                count += 1
        return count

    def _chunk_dialogues_flattened(
            self, items: List[str], max_chinese_chars: int = 200
    ) -> List[str]:
        """
        将`dialogues_flattened`中的相邻项组合成块，直到近似的中文字符数超过`max_chinese_chars`。

        这个方法用于将大段文本分成较小的块，以便于LLM处理，同时考虑中文字符数量。

        Args:
            items: 需要分块的对话项列表
            max_chinese_chars: 每个块的最大中文字符数，默认为200

        Returns:
            分块后的文本列表
        """
        chunks: List[str] = []
        current_items: List[str] = []
        current_count = 0

        for item in items:
            item = item.strip()
            if not item:
                continue

            # 计算当前项的中文字符数
            item_count = self._count_chinese_chars(item)

            # 如果加上当前项会超过限制，则先保存当前块
            if current_items and current_count + item_count > max_chinese_chars:
                chunks.append("\n\n".join(current_items))
                current_items = [item]
                current_count = item_count
            else:
                current_items.append(item)
                current_count += item_count

        # 添加最后一个块（如果有内容）
        if current_items:
            chunks.append("\n\n".join(current_items))

        return chunks

    async def _compress_text(self, text: str) -> str:
        """
        使用底层LLM和压缩提示词作为系统指令调用，并返回压缩后的文本。

        此方法负责与语言模型通信，发送待压缩的文本并获取压缩结果。

        Args:
            text: 需要压缩的文本

        Returns:
            压缩后的文本，如果压缩失败则返回原始文本
        """
        if not text.strip():
            return text

        async def _request(user_prompt: str) -> str:
            memory = MemoryManager(system_prompt=compression_prompt, stateful=False)
            response = await self._client.send_prompt(
                memory_manager=memory,
                user_prompt=user_prompt,
                model=self.model,
                temperature=0.1,
            )
            try:
                message = (response.get("choices") or [{}])[0].get("message") or {}
                return (message.get("content") or "").strip()
            except (KeyError, IndexError, AttributeError, TypeError):
                return ""

        candidate = await _request(text)
        if not candidate:
            return text

        missing_phrases = find_missing_degree_phrases(text, candidate)
        if not missing_phrases:
            return candidate

        logger.warning(
            "compression weakened degree information; retrying with protected phrases: %s",
            missing_phrases,
        )
        try:
            retry_candidate = await _request(
                build_degree_fidelity_retry_prompt(text, missing_phrases)
            )
        except Exception:
            logger.warning(
                "degree-fidelity compression retry failed; returning source text",
                exc_info=True,
            )
            return text

        retry_missing = find_missing_degree_phrases(text, retry_candidate)
        if not retry_candidate or retry_missing:
            logger.warning(
                "degree-fidelity retry still missing phrases; returning source text: %s",
                retry_missing,
            )
            return text
        return retry_candidate


__all__ = ["CompressionAgent"]

if __name__ == '__main__':
    payload = {
        "scope_id": "DE790EB7-EEEA-4B55-913A-F1C9617D5B7D",
        "live_subjects": "运营主体：中海地产",
        "base_dialogue": [
            {
                "id": "3d0c27b3-b013-469f-b5ad-08a0d5136e27",
                "type": 1,
                "content": "屏幕前的各位老板总裁们！欢迎来到咱们中海地产官方直播间！您现在看到的就是由我们央企中海独资打造的高端改善项目月陇云岚项目！一个位于西湖区4A级景区龙坞板块内的纯低密墅居产品，三面都是咱们正宗西湖龙井茶山，而且咱们项目还特别通过十几个不同高度的高台设计，将建筑抬升至3到九米，让建筑仿佛在茶山间生长一般，全部都是四层上下叠的低密墅院，关键容积率只有1.1啊，板块内屈指可数，产品面积段也是十分适中，都是在210-348㎡之间，非常适合您这样三代同堂，多口之家的纯改善家庭选择，而且有天、有地、有花园、有露台，是主城少有的四层叠院，同时还是独门独户，户型在整个杭州都相当'抗打'，千万起的总价，更是把性价比直接拉满，更是要知道，放几年前，这里没有个五六个W根本不用想，而现在，在中海月陇云岚，你就可以在杭州西湖，买到纯低密的【景区房】，而且还是直面咱们一级龙井产区的茶山产地的，住在这里，每天早上推开门，拉开窗，就是一副站立的江南山水画卷，每一面视角都是一张流动的私属风光，而现在已经进入清盘时刻，只剩最后不到十套了，还是限价销售，这样的产品，这样的地段，尤其当限价退出历史舞台的当下，以后可能都很难再有",
                "need_rewrite": 1
            },
            {
                "id": "ef6c43fb-077e-4bc4-881e-6c5b059021b0",
                "type": 6,
                "content": "说真的，现在人不缺房子，缺的是好房子，像月陇云岚，这样位于西湖茶山间的纯低密院墅产品，更何况还是中海继黄龙云起，望庐之后的，第三号'云起系'作品，它的产品想象力,可谓是没有'天花板'！真心推荐您带着家人来我们实景样板间实际感受一下，像我们这样三面西湖茶山，独门独户独梯独院的精装叠墅，既能够推开窗看到我们万亩茶田的一个自然风貌，又能够享受到我们自己主城区的核心配套，家人们，大家关注的同时一定要预约到访哦，我们项目在清盘了，不是刚刚开盘，咱们现在是清盘直播，最后的话给大家宣传一波，就剩不足十套了，我们卖完之后，你再想要在我们的龙坞茶山这边买到一个限价的，品质这么高的一个项目，基本上的话是不太可能了，现在全都是准现房状态，真正的，今年买明年住，现在只要点击下方小风车链接，输入您的11位阿拉伯数字，成功预约后，就会有专属顾问给您1对1服务，我们是中海官方直播间，不用担心您的隐私遭到泄露，日常也不会骚扰到您，放心预约，大家有问题也可以扣在我们的公屏上，我为大家详细解答",
                "need_rewrite": 1
            }
        ],
        "round_groups": [
            {
                "id": "b3d684f4-60f3-4ea8-8202-edf23ea2981c",
                "name": "直播间介绍",
                "dialogues": [
                    {
                        "id": "45739aee-f6b4-4c81-80bb-9477322bf3dc",
                        "type": 7,
                        "content": "屏幕前的各位老板总裁们！欢迎来到咱们中海地产官方直播间！您现在看到的就是由我们央企中海独资打造的高端改善项目月陇云岚项目！一个位于西湖区4A级景区龙坞板块内的纯低密墅居产品，三面都是咱们正宗西湖龙井茶山，而且咱们项目还特别通过十几个不同高度的高台设计，将建筑抬升至3到九米，让建筑仿佛在茶山间生长一般，全部都是四层上下叠的低密墅院，关键容积率只有1.1啊，板块内屈指可数，产品面积段也是十分适中，都是在210-348㎡之间，非常适合您这样三代同堂，多口之家的纯改善家庭选择，而且有天、有地、有花园、有露台，是主城少有的四层叠院，同时还是独门独户，户型在整个杭州都相当'抗打'，千万起的总价，更是把性价比直接拉满，更是要知道，放几年前，这里没有个五六个W根本不用想，而现在，在中海月陇云岚，你就可以在杭州西湖，买到纯低密的【景区房】，而且还是直面咱们一级龙井产区的茶山产地的，住在这里，每天早上推开门，拉开窗，就是一副站立的江南山水画卷，每一面视角都是一张流动的私属风光，而现在已经进入清盘时刻，只剩最后不到十套了，还是限价销售，这样的产品，这样的地段，尤其当限价退出历史舞台的当下，以后可能都很难再有，所以真的，屏幕前每一位对西湖有向往的小伙伴，相信我们的产品一定是你的梦中情屋，感兴趣的家人抓紧时间点击右下角小风车预约！",
                        "need_rewrite": 1
                    }
                ]
            },
            {
                "id": "bfb0ebb8-42bc-47ba-9232-31d49e5e3af3",
                "name": "项目介绍",
                "dialogues": [
                    {
                        "id": "76f33a41-44c0-4be6-9634-8620903eb669",
                        "type": 7,
                        "content": "咱们项目整体的工程进度已经接近尾声了，就差我们套内的一个硬装了，只要等到明年四月份，就可以交付给您和样板间一样精致的硬装品质了，项目销售也是进入到一个尾声阶段，目前项目房源也就还剩不到十套了，估计再过一个月，您就再也找不到这样三面茶山，独门独户的茶陇墅院，其实像我们这个地段，不仅仅有我们中海地产有在做，一些其他开发商也有在做，但是同级别的产品里，我们可以说是卖的最快的了，咱们项目之所以能卖的这么快，真的是品质各方面都应该是做的非常不错的，因为我们是真的很用心，很下成本去打造这个项目的，我们总共的话，光室内的设计大师就有4位，然后我们的外立面各方面的一个景观，请到的是我们GOA大象设计来给大家设计的外立面，整体的话都是给大家做到了中式现代风，整个项目由我们的双轴一心一环七廊道的景观格局，通过重重美景的营造，给到您备有排面的归家仪式感，同时还给您打造了我们踏山峰的独立健身会所，整个面积的话有800方的空间，您后续就可以在我们的园区里面，像去健身跑步啦，约约老友喝茶什么的，都是没有问题的，然后会所里面还做到了非常多的高品质的休闲和客区，饮品吧台全部都有，感兴趣的话可以点点小风车预约到访，我们可以直接带您去到你喜欢的那一幢实景体验。",
                        "need_rewrite": 1
                    }
                ]
            },
            {
                "id": "fbeeedee-45dd-4a85-9508-73ea7477bd9f",
                "name": "项目周边",
                "dialogues": [
                    {
                        "id": "468abc22-4827-450d-b351-27a446f6a2f1",
                        "type": 7,
                        "content": "生活在杭州的家人们应该都知道，之江板块内的纯低密产品的价值与地位所在，三面环山一面城，占据着绝佳自然山水风光，这里一直都是各行业翘楚大佬，明星大咖，心中的白月光，公认的'杭州老钱大本营'，像九溪玫瑰园、云溪玫瑰园、高尔夫等高端院墅，他们在二手市场的每次成交都刷新人们的认知，一旦有新房入市，中签率也是屡创新低，一房难求，我们项目所在的龙坞，更是位于西湖群山之间，迄今仍占西湖龙井茶总产量的七成左右，周边山峦起伏，森林覆盖率高达93.4%，市区内难以再找到第二片这样纯粹的生态谧境，而且我们这个项目周边就是龙坞茶镇，是休闲度假的好去处，平常周末节假日的时候，无论是网红还是游客都会选择来这里游玩放松，咱们的龙坞茶山就是一个天然氧吧，在这边不仅可以吸吸氧，还可以来咱们这边万亩茶田这边拍拍美照，后续的话，您选择到我们这个项目，无论选择哪一套都能看到美丽的万亩茶山，这也是我们的优势之一，同时我们又是限价的，总价千万起，具体位置可以地图搜索月陇云岚，目前剩余的房源最后不足十套，项目现在全面清盘中，感兴趣的家人们可以小风车预约一下，领取我们的资料包",
                        "need_rewrite": 1
                    }
                ]
            },
            {
                "id": "33862284-83ff-460b-b5b4-bbfcc4b9ee9b",
                "name": "引导话术",
                "dialogues": [
                    {
                        "id": "f82f4ee2-4247-4661-b754-23f6638c08f0",
                        "type": 7,
                        "content": "刚刚刷到我们直播间的家人们千万不要走开，欢迎左上角关注点一点，另外，我们还有官方直播间专属的羊毛可以薅，大家点击右下角小风车预约，到访有到访礼，成交有成交礼。像咱们今年打算买套低密院墅做改善的，千万不要错过这样难得的纯品质院墅！现在只剩下不足十套房源了，数量真的不多！如果说错过我们这个项目，没有买在咱们龙坞茶山这边，你后续的话买在一些其他的板块，你可能只能说是去到某一个位置会比较近，你没有办法像我们中海月陇云岚一样，从紫之隧道可通往城西紫金港、武林广场，走彩虹快速路可直达滨江，项目旁边已经开建的地铁12号线，未来到钱江新城、滨江、未来科技城三大中心，也只要半个小时左右，不管是第一，第二，第三中心都近，这个是没有办法的，我们这边的话是C位，所以说我们的地理位置的话，也是占据了很大优势的，我们项目周边的话，像彩虹快速路，隧道什么的，周边都是有的",
                        "need_rewrite": 1
                    }
                ]
            },
            {
                "id": "7cba9adf-da30-4881-8cbf-9c75d4641a3b",
                "name": "引导互动",
                "dialogues": [
                    {
                        "id": "d593205a-76a9-4eab-83c6-727727f46499",
                        "type": 7,
                        "content": "说真的，现在人不缺房子，缺的是好房子，像月陇云岚，这样位于西湖茶山间的纯低密院墅产品，更何况还是中海继黄龙云起，望庐之后的，第三号'云起系'作品，它的产品想象力,可谓是没有'天花板'！真心推荐您带着家人来我们实景样板间实际感受一下，像我们这样三面西湖茶山，独门独户独梯独院的精装叠墅，既能够推开窗看到我们万亩茶田的一个自然风貌，又能够享受到我们自己主城区的核心配套，家人们，大家关注的同时一定要预约到访哦，我们项目在清盘了，不是刚刚开盘，咱们现在是清盘直播，最后的话给大家宣传一波，就剩不足十套了，我们卖完之后，你再想要在我们的龙坞茶山这边买到一个限价的，品质这么高的一个项目，基本上的话是不太可能了，现在全都是准现房状态，真正的，今年买明年住，现在只要点击下方小风车链接，输入您的11位阿拉伯数字，成功预约后，就会有专属顾问给您1对1服务，我们是中海官方直播间，不用担心您的隐私遭到泄露，日常也不会骚扰到您，放心预约，大家有问题也可以扣在我们的公屏上，我为大家详细解答",
                        "need_rewrite": 1
                    }
                ]
            },
            {
                "id": "2f993495-0187-4512-9afa-25e3df4abcfc",
                "name": "互动引导",
                "dialogues": [
                    {
                        "id": "ca0fe778-55a0-44f3-a835-d78b278e1439",
                        "type": 7,
                        "content": "点点小赞，点点小关注。欢迎老板们随时把您想要问的问题打在公屏上啊，咱们随时互动，主播都会为您一一解答的。说到开发商的品质与实力这一块，肯定现在大家买房子肯定都是越来越注重的，那作为咱们500强的央企，自从入驻杭州以来，以往打造过的作品，那口碑一直都是不错的，品质和销量也是业内认可的优秀，因为我们真的是有在做用心做产品啊，像三年前的黄龙云起、两年前的望庐，交付力都经过了市场检验，好评如潮，都是家喻户晓的文脉豪宅，咱们这次的月陇云岚项目更是中海地产高端序列'云起系'的三号作品，您能在项目的每一处造景细节，看到来自于全球大师的原创手笔，像我们的建筑设计，就特邀了曾打造'桃花源、湖境云庐、留庄'等经典墅作的goa事务所，在规划方面，我们利用龙坞天然的地形优势，由十级台地构成整体规划形制，整体地势南低北高，三面环山，270度被自然茶山环抱，山水与建筑围合，地块南北高差约20米，后排房屋相比前排地势高，每一处房屋皆能最大程度获得日照的采光，完全不必担心下叠的采光问题，行到水穷处，坐看云起时，当你走进这片云山之时，心里想的早已不是霓虹摩天楼的喧嚣，花园洋房的西洋画境，而是一份独属中国人的东方墅居之梦，山居西湖，茶陇叠院，在月陇云岚的露台、阳台、房间推开窗就是毫无遮挡、绵延不绝的万亩茶山，你可以在这里，找到诗句里所描绘的一切意向，千百年来那些诗人梦寐以求的向往，也成为了你当代生活的日常",
                        "need_rewrite": 1
                    }
                ]
            }
        ],
        "locations": [
            {
                "id": "d2d9eb3a-339d-453a-97cd-2d887ecf2da7",
                "name": "厨房",
                "trigger_words": "厨房,做饭的地方",
                "dialogues": [
                    {
                        "id": "aae0a833-ff3f-483a-a562-70824f599f02",
                        "type": 9,
                        "content": "在定制装修方面，我们更是推出了为目标客户量身定制的'创享家'柔性定制全屋精装解决方案，为业主提供从全屋设计、选材、施工、家具软装、全屋家电等一站式拎包入住服务，更省力、省心、省钱、安全，交付后待通好风后，您就可以直接入住啦，作为当红的墅居红盘，咱们实景示范区每天都有大量，来自杭州各区域想改善的老板，前来预约参观，如果屏幕前的您，对这座楼盘也感兴趣的话，现在就抓紧点击下方小风车链接，输入您的11位阿拉伯数字，联系我们的专属顾问，为您提前预留预约名额！预约成功的朋友，我们还为您准备直播间专属的到访小惊喜哦！先到先得！",
                        "need_rewrite": 1
                    }
                ]
            },
            {
                "id": "e8c84422-3f7c-486a-96ce-6ca5431a1d82",
                "name": "电梯",
                "trigger_words": "门厅",
                "dialogues": [
                    {
                        "id": "25a1b896-58d5-4ae3-80e8-b124981a5e93",
                        "type": 9,
                        "content": "主播现在的位置，就在中海月陇云岚目前在售的249方上叠户型实景样板间，大家可以看到，我正对面的就是我们每一户都有的独立电梯门厅，这在全杭州都是非常难得的，我们所有上叠做到了独门独院设计，虽说花一个电梯的钱就可以办到，但是这样的独立空间、私密性的规划设计，可不是用钱可以买到的，像我们上叠产品卖的好，有很大的原因就是因为这样的私梯入户，您可以在这个位置，定制一个属于您的归家门牌，坐着这部独立电梯，就可以直接通往地下车库，也能从地库直达三、四楼，出家门，入车门，不过一部电梯的距离，在保证出行高效便捷的同时，也能保护您和家人的私密性。",
                        "need_rewrite": 1
                    }
                ]
            },
            {
                "id": "c76447bc-c4f6-4df6-8b8d-5eb135fe9618",
                "name": "餐厅",
                "trigger_words": "餐厅,吃饭的地方",
                "dialogues": [
                    {
                        "id": "8260d932-01d1-4d3c-b96e-2a898bef1715",
                        "type": 9,
                        "content": "餐厅旁边是我们规划的中西厨平台，满足当代人对国际化生活的日益渴望，特别设计了西厨中岛以满足多种家庭交流生活场景。通过不限于烹饪、就餐过程的互相陪伴，创造情感高频互动的家庭中心。中岛柜体全部配置的进口德国柏丽橱柜。同时，我们在市面上厨房三件套（油烟机、灶台、洗碗机）的基础上，我们升级到了博世五件套，额外配置了嵌入式烤箱与蒸箱。另外，配置到两台嘉格纳嵌入式冰箱。水槽与龙头我们采用的是铂浪高，其中水槽用的是铂浪高黑金花岗岩台盆。厨房的橱柜同样采用全套德国柏丽橱柜，玻璃移门采用的则是四联- 上吊轨- 移门的设计，材质选用双面瓦楞玻璃，单方造价近2000，内侧是用光面处理便于清洁，外侧水波纹设计，彰显质感。做饭的时候您可以把门关上，有效阻挡油烟，不做饭的时候您就可以把门打开，形成公共的聚会空间，所以，我们中海在产品营造的用心，真的还有很多细节可以现场来看，感兴趣的家人们抓紧点击右下角小风车预约哦！",
                        "need_rewrite": 1
                    }
                ]
            },
            {
                "id": "11165aa7-fce0-4ff8-bd1a-714a754ebc3e",
                "name": "客厅",
                "trigger_words": "客厅",
                "dialogues": [
                    {
                        "id": "8b5be94a-f2b7-43cf-943c-00e9ee21fb40",
                        "type": 9,
                        "content": "很多客户来到我们样板间，都会惊讶为何总感觉空间感十分宽绰，这就不得不提到我们月陇云岚另一个硬核亮点了，您现在可以抬头看一下，在我们顶部是独特的坡屋顶设计，设计师正是巧妙的利用了这个点，让餐客厅层高最高点达到了3米58的高度，让人直观感觉非常舒适的同时，让客餐厅空间的层次能够更丰富、有趣，打破一成不变的空间感，同时我们针对餐客厅的我们做了精装提升，像我们看到的天花、地面、电视背景墙与墙面均为交标，其中墙面用材为白色木饰面与墙布，电视背景墙材质为岩板，省去您未来很大的装修时间成本，质感非常好，符合您对未来家的艺术品味需求。",
                        "need_rewrite": 1
                    },
                    {
                        "id": "77578963-7924-4b99-9ff2-ff1150bb1a1f",
                        "type": 9,
                        "content": "作为业界素有户型大师之称的中海地产，我们的户型设计历来是业界内最为擅⻓的，汲取'云起系'大平层的精髓，我们在月陇云岚里，更是融入了家庭平权、场域平权的现代产品理念，户户'全套房'设计，保证每个家庭成员都能享受独立舒适的私人空间，可以看到，我们的整体户型格局非常的方正，八十多平的LDKB空间，有一半，都是附带的，整个客餐厅空间加上270°环幕露台，面积达到了近80㎡，而且我们还连带270度环幕露台！后续您完全可以在我们南面这个露台搭建茶室，秋冬时节约上两三好友围炉煮茶，夏天夜里陪孩子赏花观星，一定是您和家人留下许多美好回忆的地方；您可以打造成阳光健身房，伴着草木的芳香，做一系列有氧运动，这不仅是身体的元气氧吧，更是治愈心灵的SPA，同时加上我们大平层感的横厅设计，连接这样超尺度的双露台，更使得您的活动区域无限放大，生活方式让您无限设计延展。",
                        "need_rewrite": 2
                    }
                ]
            },
            {
                "id": "da6c810e-8d93-47d2-8090-8905333b20bd",
                "name": "沙发",
                "trigger_words": "沙发",
                "dialogues": [
                    {
                        "id": "0a0d810a-2cc2-4e0b-99cb-b851caa05c7e",
                        "type": 9,
                        "content": "屏幕前的家人们，有没有被这座超级客厅所吸引呢？是不是有种大平层的既视感？一眼望去，视野相当开阔，采光通风都是无缝隙！没错，这就是我们月陇云岚的独到之处了，我们正是汲取'云起系'大平层的精髓，为空间注入LDBK无界陪伴的设计理念，将客、餐、厨、露台四大公区融为一体，南北通透式布局，洄游动线带来同屋不同界的陪伴，实现'通透、高效、互动'三大优点，解决传统户型'单独区分、视线有限'的痛点，巨幕观景客餐厅，全落地通透超大玻璃，辅以270°跑道阳台，共享茶山、日落与晚风，观景客餐厅每一面都是独一无二的风景，真的非常建议大家来实地看一看，真实感受一下这种'大平层'感的叠墅生活品位。",
                        "need_rewrite": 2
                    }
                ]
            }
        ],
        "qa_groups": [
            {
                "id": "9f7dee3b-a2f2-42eb-bcef-05f04b49e9b9",
                "name": "通用",
                "dialogues": [
                    {
                        "id": "8f3d5179-3e92-47ec-9c83-b66d8601246a",
                        "question": "装修",
                        "answer": "是的，我们都是全系精装修",
                        "need_rewrite": 2
                    },
                    {
                        "id": "8f3d5179-3e92-47ec-9c83-b66d8601246a",
                        "question": "你好呀，请问你是A I吗？",
                        "answer": "我不是AI 呢",
                        "need_rewrite": 1
                    },
                    {
                        "id": "8f3d5179-3e92-47ec-9c83-b66d8601246a",
                        "question": "今天天气好吗？",
                        "answer": "是的，今天的天气非常好",
                        "need_rewrite": 1
                    },


                    {
                        "id": "f6069e21-f641-4008-872f-bbe645a1b48d",
                        "question": "精装",
                        "answer": "是的，我们都是全系精装修",
                        "need_rewrite": 1
                    },
                    {
                        "id": "baab4a77-d094-43ce-9426-6477b40992dc",
                        "question": "容积率",
                        "answer": "我们容积率的话只有1.1，而且每一幢的楼间距其实也蛮开阔的，同时整体给到您一个斜坡式的台地叠墅，是由10个微低台组成的，微高台组成的，所以我们的一楼，是相当于我们相邻地块其他项目的三楼，层高比人家高出了个2~9米吧，因为大家要知道南向阳光它照过来的话，它这样均匀的洒过来，您后续不论是买到我们前排的下叠上叠也好，还是买到后排的，都能充分享阳光的照射",
                        "need_rewrite": 2
                    },
                    {
                        "id": "7b5a415d-2dd0-4b2b-b321-1e4f41685a75",
                        "question": "采光",
                        "answer": "我们容积率的话只有1.1，而且每一幢的楼间距其实也蛮开阔的，同时整体给到您一个斜坡式的台地叠墅，是由10个微低台组成的，微高台组成的，所以我们的一楼，是相当于我们相邻地块其他项目的三楼，层高比人家高出了个2~9米吧，因为大家要知道南向阳光它照过来的话，它这样均匀的洒过来，您后续不论是买到我们前排的下叠上叠也好，还是买到后排的，都能充分享阳光的照射",
                        "need_rewrite": 1
                    },
                    {
                        "id": "0379b9a6-62d7-46ad-9425-039285df8982",
                        "question": "录播",
                        "answer": "咱们这边不是录播哈，是实景探盘直播间，咱们如果有疑问可以点下小风车，联系专属顾问跟您讲解",
                        "need_rewrite": 1
                    },
                    {
                        "id": "7c7c7485-d762-4baf-8371-e8fe25013475",
                        "question": "爆雷烂尾",
                        "answer": "这个您放心，作为世界500强的央企，我们中海地产自成立至今以来，口碑一直都是不错的，而且我们不管是在杭州还是在上海，还是在一些其他的城市，一线二线什么也好，我们基本上只要我们中海地产做的项目口碑的话，大家到处去打听一下都，基本上我们做的项目品质都很高，销量都很好，因为各方面我们真的是有在做用心做产品的，给到大家一个500强央企的品质保证的，感兴趣的家人们可以拿下我们的资料包。",
                        "need_rewrite": 1
                    },
                    {
                        "id": "1b8e9732-3517-4796-8916-35ff02e7411f",
                        "question": "样板间",
                        "answer": "样板间已经开放，欢迎随时来看房，可以留下你的联系方式，我给您预约下",
                        "need_rewrite": 1
                    },
                    {
                        "id": "dc854cf3-b19a-47ea-b8dd-1b807a34fd3c",
                        "question": "学位",
                        "answer": "首先，要向您说明的是杭州市期房在销售过程中不承诺书包划分，所在书包要等到交付后相关部门统一划定。但周边已有的书包资源，您可以先了解一下：<br>中海月陇云岚 2KM 范围内，龙坞幼儿园和西湖第一实验学校早<br>已建成。尤其后者，西湖区强教育资源的优势发挥的淋漓尽致。另外，项目不远处<br>还有美院和音乐学院，给项目增添不少人文气息",
                        "need_rewrite": 1
                    },
                    {
                        "id": "87b29b02-1343-4a30-b778-6e7049f2ed66",
                        "question": "学区",
                        "answer": "首先，要向您说明的是杭州市期房在销售过程中不承诺书包划分，所在书包要等到交付后相关部门统一划定。但周边已有的书包资源，您可以先了解一下：<br>中海月陇云岚 2KM 范围内，龙坞幼儿园和西湖第一实验学校早<br>已建成。尤其后者，西湖区强教育资源的优势发挥的淋漓尽致。另外，项目不远处<br>还有美院和音乐学院，给项目增添不少人文气息",
                        "need_rewrite": 1
                    },
                    {
                        "id": "99098b0a-6aa1-459d-9b92-b363f8fe44ce",
                        "question": "学校",
                        "answer": "首先，要向您说明的是杭州市期房在销售过程中不承诺书包划分，所在书包要等到交付后相关部门统一划定。但周边已有的书包资源，您可以先了解一下：<br>中海月陇云岚 2KM 范围内，龙坞幼儿园和西湖第一实验学校早<br>已建成。尤其后者，西湖区强教育资源的优势发挥的淋漓尽致。另外，项目不远处<br>还有美院和音乐学院，给项目增添不少人文气息",
                        "need_rewrite": 1
                    },
                    {
                        "id": "6f9e20cd-c131-41e9-b462-3b2e54cebbc7",
                        "question": "贷款",
                        "answer": "如果您是商贷，目前无论首套二套首付最低都可以做到15%",
                        "need_rewrite": 1
                    },
                    {
                        "id": "7ca4ef9d-3ee3-48d9-8d9c-1cff2dd44ef9",
                        "question": "限购",
                        "answer": "没有限购的哦",
                        "need_rewrite": 1
                    },
                    {
                        "id": "a5e4dacf-662b-4167-abbf-2b966a63f20d",
                        "question": "交通",
                        "answer": "有在建的12号线龙坞站，距离项目差不多1公里，预计27年年底将会全面通车，30分钟畅达全城，开车的话，走紫之隧道半小时就到城西，彩虹快速路和之江路也可以直通滨江和钱江新城",
                        "need_rewrite": 1
                    },
                    {
                        "id": "99a6f316-3288-4cdc-83dc-31839f4df572",
                        "question": "车位",
                        "answer": "车位45万/个。可以来现场实地看下哦",
                        "need_rewrite": 1
                    },
                    {
                        "id": "d1254e29-cee2-4893-9493-37978ec7bd40",
                        "question": "现房",
                        "answer": "目前我们是准现房的状态，我们合同交付时间是2026年4月。",
                        "need_rewrite": 1
                    },
                    {
                        "id": "2b3d9f1a-d5f2-4956-ba04-f9006764fb42",
                        "question": "交付",
                        "answer": "目前我们是准现房的状态，我们合同交付时间是2026年4月。",
                        "need_rewrite": 1
                    },
                    {
                        "id": "760d3551-26f6-431e-8975-0bcdfc93ad8e",
                        "question": "几层",
                        "answer": "在我们的杭州主城区西湖龙坞茶山景点这边，你买到的不仅仅是地上一二层，你买到的更是我们的地下两层，总共四层空间，还有我们的100多方的花园，这个是非常非常香的",
                        "need_rewrite": 1
                    },
                    {
                        "id": "cdf8c681-43ae-4444-ab4c-01df868bb4fc",
                        "question": "休闲",
                        "answer": "除了基础配套设施，居住在月陇，您还可以享受到最顶级的生活方式：<br>项目约 1 公里就是第十九届亚运会高尔夫球项目比赛<br>用地——西湖高尔夫俱乐部，占地约 1700 亩， 由 1993 年大满贯冠军、高尔夫传奇人物'金熊'杰克·尼克劳斯倾心打造，是浙江省最具历史的 18 洞球<br>场。住在月陇，您可以随时随地约上 2-3 好友，来一场酣畅淋漓的高尔夫运动。<br>我们项目约 800 米就是熙熙马术，占地100 余亩，也是国家马术队的训练基地，拥有三块超大标准、专业马术场地。您也可以给孩子在家门口体验马术。",
                        "need_rewrite": 1
                    },
                    {
                        "id": "af22cfde-92da-4e70-876e-15096ff8821b",
                        "question": "娱乐",
                        "answer": "除了基础配套设施，居住在月陇，您还可以享受到最顶级的生活方式：<br>项目约 1 公里就是第十九届亚运会高尔夫球项目比赛<br>用地——西湖高尔夫俱乐部，占地约 1700 亩， 由 1993 年大满贯冠军、高尔夫传奇人物'金熊'杰克·尼克劳斯倾心打造，是浙江省最具历史的 18 洞球<br>场。住在月陇，您可以随时随地约上 2-3 好友，来一场酣畅淋漓的高尔夫运动。<br>我们项目约 800 米就是熙熙马术，占地100 余亩，也是国家马术队的训练基地，拥有三块超大标准、专业马术场地。您也可以给孩子在家门口体验马术。",
                        "need_rewrite": 1
                    },
                    {
                        "id": "81ace26a-823d-4a45-a98a-53825bce7035",
                        "question": "好看",
                        "answer": "小区绿化率35%， 270 度龙井茶山环抱，每一面窗都是绝版风景",
                        "need_rewrite": 1
                    },
                    {
                        "id": "89909bf5-856f-4160-ad8e-8783f4d2b8a1",
                        "question": "美",
                        "answer": "小区绿化率35%， 270 度龙井茶山环抱，每一面窗都是绝版风景",
                        "need_rewrite": 1
                    },
                    {
                        "id": "5e70b4e7-e680-4462-8fe0-7cc15af21657",
                        "question": "美丽",
                        "answer": "小区绿化率35%， 270 度龙井茶山环抱，每一面窗都是绝版风景",
                        "need_rewrite": 1
                    },
                    {
                        "id": "e3a6a313-3297-45f7-844b-40f9b84a7654",
                        "question": "绿化",
                        "answer": "小区绿化率35%， 270 度龙井茶山环抱，每一面窗都是绝版风景",
                        "need_rewrite": 1
                    },
                    {
                        "id": "99501053-3603-42e2-9898-50aa43004eb1",
                        "question": "风景",
                        "answer": "小区绿化率35%， 270 度龙井茶山环抱，每一面窗都是绝版风景",
                        "need_rewrite": 1
                    },
                    {
                        "id": "a62a192a-d9ce-4711-af36-e587d9140d74",
                        "question": "物业",
                        "answer": "后期物业拟将由中海物业服务",
                        "need_rewrite": 1
                    },
                    {
                        "id": "373963ce-7a80-475e-85a1-a8061177925d",
                        "question": "会所",
                        "answer": "会所的话有800方的空间，您后续在我们的园区里面去健身跑步什么的都是没有问题的，然后会所里面还做到了非常多的高品质的休闲和客区，饮品吧台全部都有的",
                        "need_rewrite": 1
                    },
                    {
                        "id": "bbc60d42-2246-4379-9f3a-d7a22dd0986b",
                        "question": "总价",
                        "answer": "不同房源价格不同，您大概的购房预算多少呢？可以私信主播或者点击小风车填写一下信息，主播下播之后安排专人为您详细解答",
                        "need_rewrite": 1
                    },
                    {
                        "id": "36b0bced-bc44-4b14-a9d7-193a79ffd715",
                        "question": "下叠",
                        "answer": "我们的下叠产品一共有四大亮点，都是板块内再难找的：<br>1.私享大庭院空间，最小也有60方<br>2.下沉式庭院，直通地下室，采光最大化<br>3.大平层客厅设计，公共空间最大互动化<br>4.户户私家电梯入户<br>由于时间问题就不带您线上看了，您看您对哪个户型感兴趣，可以点击下方小风车预约，主播安排专属顾问与您联系",
                        "need_rewrite": 1
                    },
                    {
                        "id": "2f605e6f-b9a0-45b4-8df0-43f3f09b3ff6",
                        "question": "位置",
                        "answer": "就在西湖景区龙坞，是杭州公认的低密豪宅区，您后续去到第一第二第三中心，去到卫科，去到我们的一个钱江新城，去到奥体，去到拱墅也好，我们的一个距离都是很合适的，在C位位置，基本上都是半个小时，大家可以了解一下我们这个定位啊",
                        "need_rewrite": 1
                    },
                    {
                        "id": "e44d9bec-f7ba-49d9-9738-5ad2ae63c3d0",
                        "question": "哪里",
                        "answer": "就在西湖景区龙坞，是杭州公认的低密豪宅区，您后续去到第一第二第三中心，去到卫科，去到我们的一个钱江新城，去到奥体，去到拱墅也好，我们的一个距离都是很合适的，在C位位置，基本上都是半个小时，大家可以了解一下我们这个定位啊",
                        "need_rewrite": 1
                    },
                    {
                        "id": "d2bc13ab-dd95-4a5f-aab2-28122ae2aab8",
                        "question": "周边",
                        "answer": "就在西湖景区龙坞，是杭州公认的低密豪宅区，您后续去到第一第二第三中心，去到卫科，去到我们的一个钱江新城，去到奥体，去到拱墅也好，我们的一个距离都是很合适的，在C位位置，基本上都是半个小时，大家可以了解一下我们这个定位啊",
                        "need_rewrite": 1
                    },
                    {
                        "id": "a4c2fbe9-eede-4045-8ec9-b689ef7149ab",
                        "question": "那里",
                        "answer": "就在西湖景区龙坞，是杭州公认的低密豪宅区，您后续去到第一第二第三中心，去到卫科，去到我们的一个钱江新城，去到奥体，去到拱墅也好，我们的一个距离都是很合适的，在C位位置，基本上都是半个小时，大家可以了解一下我们这个定位啊",
                        "need_rewrite": 1
                    },
                    {
                        "id": "59bd4f54-a602-4919-9bca-ebf67d8f9e24",
                        "question": "哪",
                        "answer": "就在西湖景区龙坞，是杭州公认的低密豪宅区，您后续去到第一第二第三中心，去到卫科，去到我们的一个钱江新城，去到奥体，去到拱墅也好，我们的一个距离都是很合适的，在C位位置，基本上都是半个小时，大家可以了解一下我们这个定位啊",
                        "need_rewrite": 1
                    },
                    {
                        "id": "a43e834d-fad3-4b6c-9a25-5ed97d07a616",
                        "question": "在哪",
                        "answer": "就在西湖景区龙坞，是杭州公认的低密豪宅区，您后续去到第一第二第三中心，去到卫科，去到我们的一个钱江新城，去到奥体，去到拱墅也好，我们的一个距离都是很合适的，在C位位置，基本上都是半个小时，大家可以了解一下我们这个定位啊",
                        "need_rewrite": 1
                    },
                    {
                        "id": "3d4035f6-b877-43e7-b955-6df2016359a0",
                        "question": "在那",
                        "answer": "就在西湖景区龙坞，是杭州公认的低密豪宅区，您后续去到第一第二第三中心，去到卫科，去到我们的一个钱江新城，去到奥体，去到拱墅也好，我们的一个距离都是很合适的，在C位位置，基本上都是半个小时，大家可以了解一下我们这个定位啊",
                        "need_rewrite": 1
                    },
                    {
                        "id": "a8b6f1dc-aceb-4ccc-8970-3f9e18289e85",
                        "question": "地址",
                        "answer": "就在西湖景区龙坞，是杭州公认的低密豪宅区，您后续去到第一第二第三中心，去到卫科，去到我们的一个钱江新城，去到奥体，去到拱墅也好，我们的一个距离都是很合适的，在C位位置，基本上都是半个小时，大家可以了解一下我们这个定位啊",
                        "need_rewrite": 1
                    },
                    {
                        "id": "45d86861-49bb-45f7-ad5c-fc457a6baa48",
                        "question": "资料",
                        "answer": "项目位置、详细资料和样板间视频整体资料包，但是平台发不了资料包，您留个联系方式，我给您发",
                        "need_rewrite": 1
                    },
                    {
                        "id": "85d4ba3f-32db-4d75-a803-b045910a4632",
                        "question": "开发商",
                        "answer": "我们是中海地产，连续21年获得'2024可持续价值蓝筹企业'，作为城市发展共建者，中海在全球参建了众多地标性建筑：香港迪士尼乐园、千年大计雄安市民中心、世界第一跨海大桥港珠澳大桥等等，选择中海就是选择了更有品质的生活",
                        "need_rewrite": 1
                    },
                    {
                        "id": "eedaed09-6cc2-4e5a-8150-92aa7d1152b2",
                        "question": "便宜/特价",
                        "answer": "小优小惠这块，主播不方便在直播间回复，感兴趣的家人们可以小风车预约一下，领取我们具体资料详情",
                        "need_rewrite": 1
                    },
                    {
                        "id": "a64ab5d0-8e14-47eb-8885-0577a91a0305",
                        "question": "贵",
                        "answer": "理解您的心情，我们有多种付款方案和优惠，可以留个联系方式，我帮您看看有没有更合适的选择哦",
                        "need_rewrite": 1
                    },
                    {
                        "id": "bb2e529a-b99d-4eb8-9d61-5ff9d48e1293",
                        "question": "物业费",
                        "answer": "7.3元/㎡哦",
                        "need_rewrite": 1
                    },
                    {
                        "id": "22817d12-3fa9-4444-acd3-5e6dd09ed39e",
                        "question": "打电话/要电话/留电话就不用了，我先了解下",
                        "answer": "亲，要您电话是想分配专业顾问加下您，给您推荐下楼盘资料和优惠，不会打扰您的哦，方便发下联系方式吗？",
                        "need_rewrite": 1
                    },
                    {
                        "id": "7a61a5ec-b378-4d18-a2e1-bf68e10b1a22",
                        "question": "开盘",
                        "answer": "目前是最后清盘时刻，还剩不到十套了，错过月陇云岚，真没有这样的叠墅了",
                        "need_rewrite": 1
                    },
                    {
                        "id": "a9afd149-333e-4096-b017-afbd7bc1cec2",
                        "question": "多少钱",
                        "answer": "价格的话您可以小风车点一下，输入您的11位号码，主播这边安排专人跟您对接，详细解答",
                        "need_rewrite": 1
                    },
                    {
                        "id": "a5dcba7b-042c-42ff-aa36-adae1a389837",
                        "question": "价格",
                        "answer": "价格的话您可以小风车点一下，输入您的11位号码，主播这边安排专人跟您对接，详细解答",
                        "need_rewrite": 1
                    },
                    {
                        "id": "749c2771-092e-4cf7-a140-52708d68c5c8",
                        "question": "配套",
                        "answer": "项目周边的话，其实不仅有我们的万亩茶田景点，然后的话给到大家学校的话，教育资源也有很多，小学中学幼儿园都有，像什么音乐学院啊什么的都在我们这个项目周边，大家后续的话，如果说宝宝需要上学什么的，其实没有太大问题的，而且的话还比较近，后续爷爷奶奶接送起来也方便的，真正能够让大家做到在我们的航程里面闹中取静！",
                        "need_rewrite": 1
                    },
                    {
                        "id": "0a64180e-28d1-4b5b-b565-4eab5028506a",
                        "question": "周边",
                        "answer": "项目周边的话，其实不仅有我们的万亩茶田景点，然后的话给到大家学校的话，教育资源也有很多，小学中学幼儿园都有，像什么音乐学院啊什么的都在我们这个项目周边，大家后续的话，如果说宝宝需要上学什么的，其实没有太大问题的，而且的话还比较近，后续爷爷奶奶接送起来也方便的，真正能够让大家做到在我们的航程里面闹中取静！",
                        "need_rewrite": 1
                    },
                    {
                        "id": "fc7dfcf8-5e3c-44f6-a5d7-c263d6b18907",
                        "question": "工地",
                        "answer": "这个咱们可以点下小风车哈，联系专属顾问跟您具体讲解项目周边",
                        "need_rewrite": 1
                    },
                    {
                        "id": "72892920-b648-424b-86b1-0db15c9f2dee",
                        "question": "墓地",
                        "answer": "这个咱们可以点下小风车哈，联系专属顾问跟您具体讲解项目周边",
                        "need_rewrite": 1
                    },
                    {
                        "id": "d780a380-89a4-49c4-b36b-14389dba43f6",
                        "question": "项目",
                        "answer": "我们项目在杭州主城区，西湖龙坞茶山景区这里，具体可以地图搜索月陇云岚，给大家做的全部都是容积率1.1的四层的上下叠的中式现代风韵叠墅，目前200多套房源卖到现在就剩下十来套了，明年的四月份全屋精装交付，大家如果说想要趁着我们项目还没有售罄之前，想要来捡一波漏的，想要来这边的话，赶一下末班车的家人们就赶紧预约一下",
                        "need_rewrite": 1
                    },
                    {
                        "id": "f230c55f-ceda-492b-891a-45407beddab6",
                        "question": "得房率",
                        "answer": "得房率加赠送90%+，不同户型不太一样，具体可以来我们实地看看哦",
                        "need_rewrite": 1
                    },
                    {
                        "id": "42809f4a-5f0a-4722-bf9f-9db7f807ed4b",
                        "question": "套",
                        "answer": "一共256套，现在马上清盘尾声了，还剩不到十套了，房源很紧俏的，错过真的不再有了",
                        "need_rewrite": 1
                    },
                    {
                        "id": "c631c96b-d975-41ed-a42f-7f727863aaed",
                        "question": "户",
                        "answer": "一共256套，现在马上清盘尾声了，还剩不到十套了，房源很紧俏的，错过真的不再有了",
                        "need_rewrite": 1
                    },
                    {
                        "id": "71508aa6-e0de-41e4-811b-8350cf201332",
                        "question": "剩下几栋",
                        "answer": "一共256套，现在马上清盘尾声了，还剩不到十套了，房源很紧俏的，错过真的不再有了",
                        "need_rewrite": 1
                    },
                    {
                        "id": "2083a93e-6481-4d72-8239-704f88d39f0e",
                        "question": "亮点",
                        "answer": "区别其他项目，我们的房子都是依据地势而建，保证每面窗都能享受到茶山的一线视野，270度自然茶山环抱，⽐相邻地块地势⾼出约2-9⽶，我们项目的一楼相当于相邻地块的三楼，整体地势从南往北渐高，地块整体南北高差约20米，部分楼幢后排房屋相比前排地势高，向阳而立，最大程度获得日照的采光，真正的独门独户独院，还有一点特别重要的是，我们的每一套房子都做到了私梯入户，目前在主城区叠院产品中，仅月陇云岚独有",
                        "need_rewrite": 1
                    },
                    {
                        "id": "ee3a3df0-f482-4a55-85f9-4096d8b043c1",
                        "question": "采光",
                        "answer": "这个我们是台地别墅，南北高差20米，每一幢都是向阳而立，每户采光都很好。",
                        "need_rewrite": 1
                    },
                    {
                        "id": "ece3cf5f-1b38-475b-8593-82d2a57dcba2",
                        "question": "上叠",
                        "answer": "我们的上叠产品一共有四大亮点，都是板块内再难找的：<br>1.独门独院私梯入户，门口还可以为您设置定制牌匾<br>2.单层均做到南北双露台，完全南北通风  <br>3.私家坡屋顶设计，采光效果最大化<br>4.层高高，通风采光效果都更佳<br>由于时间问题就不带您线上看了，您看您对哪个户型感兴趣，可以点击下方小风车预约，主播安排专属顾问与您联系",
                        "need_rewrite": 1
                    },
                    {
                        "id": "2803419d-2abf-49a1-bbea-9077873799ee",
                        "question": "房间",
                        "answer": "每个户型设计不同，想要了解更多信息，可以点击小风车预约，会有专人跟咱讲解的",
                        "need_rewrite": 1
                    },
                    {
                        "id": "c0a99027-9c3c-470f-a588-6897a516ef4c",
                        "question": "医疗",
                        "answer": "项目约 3 公里浙江省人民医院（望江山院区）、浙一医院（之江院区），两家三级甲等医院，为您和您的家人健康保驾护航",
                        "need_rewrite": 1
                    },
                    {
                        "id": "25e814a8-d5cf-446d-b39d-60d36c39219b",
                        "question": "医院",
                        "answer": "项目约 3 公里浙江省人民医院（望江山院区）、浙一医院（之江院区），两家三级甲等医院，为您和您的家人健康保驾护航",
                        "need_rewrite": 1
                    },
                    {
                        "id": "33a61f00-3da6-431f-a43a-b183d9eb0263",
                        "question": "交付",
                        "answer": "我们合同交付时间是2026年4月。",
                        "need_rewrite": 1
                    },
                    {
                        "id": "d9042a0e-1479-4b91-9921-9a46f8f7daad",
                        "question": "交房",
                        "answer": "我们合同交付时间是2026年4月。",
                        "need_rewrite": 1
                    },
                    {
                        "id": "e5846d49-5112-4e3e-94b3-fd1ebffaf659",
                        "question": "还有房源在售吗",
                        "answer": "目前不足十套，所剩不多，感兴趣的抓紧小风车预约，具体房源消息主播安排专属服务人员为您详细解答",
                        "need_rewrite": 1
                    },
                    {
                        "id": "cf3ffbb8-4907-46a4-a7fb-ff0c265bf726",
                        "question": "在售",
                        "answer": "目前不足十套，所剩不多，感兴趣的抓紧小风车预约，具体房源消息主播安排专属服务人员为您详细解答",
                        "need_rewrite": 1
                    },
                    {
                        "id": "0f8c7da7-eb59-469b-b1b9-12d248396f13",
                        "question": "在卖",
                        "answer": "目前不足十套，所剩不多，感兴趣的抓紧小风车预约，具体房源消息主播安排专属服务人员为您详细解答",
                        "need_rewrite": 1
                    },
                    {
                        "id": "a6336dae-6d2a-4664-a115-a35d5fb7e4ca",
                        "question": "还剩什么",
                        "answer": "目前不足十套，所剩不多，感兴趣的抓紧小风车预约，具体房源消息主播安排专属服务人员为您详细解答",
                        "need_rewrite": 1
                    },
                    {
                        "id": "9d4b4a7b-3959-44bf-9456-03a05ce5cb71",
                        "question": "卖",
                        "answer": "目前不足十套，所剩不多，感兴趣的抓紧小风车预约，具体房源消息主播安排专属服务人员为您详细解答",
                        "need_rewrite": 1
                    },
                    {
                        "id": "001eddad-5db7-4bb3-8cdb-ea004d07fbdf",
                        "question": "卖完",
                        "answer": "目前不足十套，所剩不多，感兴趣的抓紧小风车预约，具体房源消息主播安排专属服务人员为您详细解答",
                        "need_rewrite": 1
                    },
                    {
                        "id": "1eda3528-ada6-4039-b731-6a0c3e1808cc",
                        "question": "你联系方式多少，我加你",
                        "answer": "我发出来会被平台屏蔽噢，您发一下您联系方式，我加您",
                        "need_rewrite": 1
                    },
                    {
                        "id": "6817c566-d2b7-4d99-873e-958bb82ae38b",
                        "question": "看房",
                        "answer": "您这边方便什么时候来看房呢，可以留下联系方式我帮您登记下，会有专属的顾问接待您噢",
                        "need_rewrite": 1
                    },
                    {
                        "id": "4b3cf04f-5d1d-481c-bb4d-7b92d4123af6",
                        "question": "中西厨房",
                        "answer": "是的，这边设计的是中西厨房",
                        "need_rewrite": 1
                    },
                    {
                        "id": "97ac368b-d355-4ba3-a7ec-dab526678a94",
                        "question": "看看其他层",
                        "answer": "现在可能没有办法，把我们的地下室，二楼的空间给大家走进去看，因为我们这边没有信号，我们的二楼三楼包括地下室信号比较差，大家可以预约一下，我们这边的话可以给大家发送视频，全部都是有高清视频的，大家可以到时候预约之后领完视频自己在线上看",
                        "need_rewrite": 1
                    },
                    {
                        "id": "ff7d3bdf-1f26-4b14-b89a-a8cd576f579c",
                        "question": "其他",
                        "answer": "现在可能没有办法，把我们的地下室，二楼的空间给大家走进去看，因为我们这边没有信号，我们的二楼三楼包括地下室信号比较差，大家可以预约一下，我们这边的话可以给大家发送视频，全部都是有高清视频的，大家可以到时候预约之后领完视频自己在线上看",
                        "need_rewrite": 1
                    },
                    {
                        "id": "f44b2c4e-632f-4694-9504-4104936e2e12",
                        "question": "看看别的",
                        "answer": "现在可能没有办法，把我们的地下室，二楼的空间给大家走进去看，因为我们这边没有信号，我们的二楼三楼包括地下室信号比较差，大家可以预约一下，我们这边的话可以给大家发送视频，全部都是有高清视频的，大家可以到时候预约之后领完视频自己在线上看",
                        "need_rewrite": 1
                    },
                    {
                        "id": "82b7afd5-6780-47eb-a110-5c4ab57a8871",
                        "question": "露台",
                        "answer": "现在可能没有办法，把我们的地下室，二楼的空间给大家走进去看，因为我们这边没有信号，我们的二楼三楼包括地下室信号比较差，大家可以预约一下，我们这边的话可以给大家发送视频，全部都是有高清视频的，大家可以到时候预约之后领完视频自己在线上看",
                        "need_rewrite": 1
                    },
                    {
                        "id": "c0263a0d-d900-4d5b-8ee2-673a61edc82b",
                        "question": "地下室看看",
                        "answer": "现在可能没有办法，把我们的地下室，二楼的空间给大家走进去看，因为我们这边没有信号，我们的二楼三楼包括地下室信号比较差，大家可以预约一下，我们这边的话可以给大家发送视频，全部都是有高清视频的，大家可以到时候预约之后领完视频自己在线上看",
                        "need_rewrite": 1
                    },
                    {
                        "id": "8d3f214a-e950-4e5f-92c4-cf1659dc44d5",
                        "question": "产权",
                        "answer": "纯住宅产权，70年的哦",
                        "need_rewrite": 1
                    }
                ]
            }
        ]
    }
    agent = CompressionAgent()
    import asyncio
    asyncio.run(agent.construct_cache(payload))
