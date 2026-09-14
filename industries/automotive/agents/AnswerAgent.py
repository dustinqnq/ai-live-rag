from __future__ import annotations

import json
import logging
import re
import time
import traceback
from copy import deepcopy
from typing import Any, Dict, List, Optional

from common.llm_gateway.langfuse_config import configure_langfuse_env

configure_langfuse_env()

try:
    from langfuse import observe
except ImportError:  # pragma: no cover - runtime compatibility fallback
    try:
        from langfuse.decorators import observe
    except ImportError:
        def observe(*args, **kwargs):
            if args and callable(args[0]) and len(args) == 1 and not kwargs:
                return args[0]

            def _decorator(func):
                return func

            return _decorator

from common.llm_gateway.langfuse_trace import log_langfuse_trace_context_async
from common.llm_gateway.unified_client import DEFAULT_ANSWER_MODEL
from common.utils.cache_file_cache import load_cache_json
from common.service.proactive_question_service import (
    generate_proactive_question_reply,
    normalize_proactive_trigger_reason,
)
from common.utils.conversion_policy import build_conversion_policy, is_product_conversion
from common.utils.identity_meta_policy import count_recent_identity_meta_replies
from common.utils.request_preprocess import is_emoji_only_comment
from common.utils import (
    build_combined_answer_agent_timing_metrics,
    build_default_answer_agent_timing_metrics,
    build_standard_answer_agent_result,
    normalize_location_result_name,
)
from industries.real_estate.agents.AnswerAgent import AnswerAgent as RealEstateAnswerAgent
from .agent_utils import unified_fc
from .agent_utils.runtime_no_location import unified_fc as unified_fc_no_location
# 小房子（xfz）商品链路专用 runtime：无点位版本
from .agent_utils.runtime_no_location_xfz import unified_fc as unified_fc_no_location_xfz
# 小房子（xfz）商品链路专用 runtime：有点位版本
from .agent_utils.runtime_xfz import unified_fc as unified_fc_xfz
from ..prompts import DEFAULT_REMOTE_PROMPT_CODES
from ..prompts.script_knowledge_runtime import build_location_dialogue_meta

logger = logging.getLogger(__name__)


def _elapsed_ms_since(start_perf: float) -> float:
    """计算从某个 perf_counter 起点到当前的耗时（毫秒）。"""
    return (time.perf_counter() - start_perf) * 1000.0


class AnswerAgent(RealEstateAnswerAgent):
    """
    汽车行业回答代理。

    架构完全复用地产行业 AnswerAgent（统一运行时控制 + unified_fc 链路），
    仅替换为汽车行业的 unified_prompt_agent_v2 提示词构建器。
    """

    _AUTOMOTIVE_POINT_PART_ALIASES: Dict[str, tuple[str, ...]] = {
        "车头": ("车头", "前脸", "前面", "前部", "机盖", "引擎盖"),
        "座舱": ("座舱", "内饰", "车内", "驾驶舱", "中控", "座椅", "方向盘", "屏幕"),
        "后备箱": ("后备箱", "尾箱", "后舱", "行李箱"),
        "车尾": ("车尾", "尾部", "后面"),
        "侧面": ("侧面", "侧身", "车侧"),
    }
    # 汽车直播间身份质疑一律前置静默，避免未静默时进入主 prompt 后自称 AI。
    _IDENTITY_META_REPLY_PROBABILITY = 0.0
    _AUTOMOTIVE_IDENTITY_META_FORCE_PATTERNS = (
        re.compile(r"你是.{0,8}(ai助手|ai助理|ai直播|机器人|ai|人工智能|大模型|真人|客服|主播)"),
        re.compile(r"^(ai直播|ai主播|ai助理|ai助手|机器人直播)(吧|吗|啊|呢|呀|了|\?)?$"),
        re.compile(r"(不像|不太像|不像是|不是|感觉不是).{0,6}(真人|主播本人|人)"),
    )
    _AUTOMOTIVE_DEFAULT_POINT_PART_PRIORITY = ("车头", "前脸")
    _PRODUCT_LINK_LOCATION_GUARD_WORDS = ("号链接", "链接", "这个券", "团购券", "商品")

    def __init__(
        self,
        *,
        model: str = DEFAULT_ANSWER_MODEL,
        cache_root: str = ".cache",
    ) -> None:
        super().__init__(model=model, cache_root=cache_root)

    def _load_sell_point_doc(self, data_id: str) -> Dict[str, Any]:
        """汽车行业保留原始 sell_point 结构，避免地产维度兼容污染车型特征池。"""
        base_dir = self._cache_root / str(data_id)
        sell_point_path = base_dir / "sell_point.json"
        try:
            doc = load_cache_json(sell_point_path)
        except (OSError, json.JSONDecodeError):
            return {}
        return doc if isinstance(doc, dict) else {}

    def _normalize_live_conversion(self, data: Dict[str, Any]) -> str:
        """兼容当前字段 live_conversion 以及早期文档里误写的 live_conversation。"""
        return self._to_str(data.get("live_conversion")) or self._to_str(data.get("live_conversation"))

    def _normalize_goods_info(self, goods_info: Any) -> List[Dict[str, Any]]:
        """商品详情是新增可选字段；旧缓存没有时返回空列表，不影响原评论回复链路。"""
        if not isinstance(goods_info, list):
            return []
        normalized: List[Dict[str, Any]] = []
        for item in goods_info:
            if isinstance(item, dict):
                normalized.append(dict(item))
        return normalized

    def _normalize_dialogue_meta(self, value: Any) -> List[Any]:
        """点位话术元信息由缓存构建侧去重，这里只做安全拷贝与类型兜底。"""
        if isinstance(value, list):
            return deepcopy(value)
        if isinstance(value, dict):
            return [deepcopy(value)]
        return []

    def _load_answer_knowledge_location_dialogue_meta(
        self,
        data_id: str,
    ) -> Optional[List[Dict[str, Any]]]:
        """Schema v2 直接从 answer_knowledge 读取话术级绑定，旧缓存继续走 compressed。"""
        answer_knowledge_path = self._cache_root / str(data_id) / "answer_knowledge.json"
        try:
            answer_knowledge = load_cache_json(answer_knowledge_path)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return None
        return build_location_dialogue_meta(answer_knowledge)

    def _is_product_conversion(self, value: Any) -> bool:
        """商品转化路由：小房子和小黄车共用商品 Prompt。"""
        return is_product_conversion(value)

    @classmethod
    def _detect_identity_meta_question(cls, text: str) -> Optional[str]:
        """汽车身份质疑先于产品 AI 助手排除规则，避免自称 AI。"""
        content = cls._to_str(text).lower()
        if not content:
            return None
        compact_content = cls._normalize_match_text(content)
        for pattern in cls._AUTOMOTIVE_IDENTITY_META_FORCE_PATTERNS:
            if pattern.search(content) or pattern.search(compact_content):
                return pattern.pattern
        return super()._detect_identity_meta_question(text)

    def _is_product_conversion_scene(self, *, live_conversion: Any, cache_dir: Any, goods_info: Any = None) -> bool:
        """按统一转化策略判断是否进入商品 Prompt。"""
        try:
            from common.service.unified_reply_service import _build_runtime_lead_capture_policy
            lead_capture_policy = _build_runtime_lead_capture_policy(cache_dir)
        except Exception:
            lead_capture_policy = {}
        conversion_policy = build_conversion_policy(
            live_conversion=live_conversion,
            lead_capture_policy=lead_capture_policy,
            goods_info=goods_info,
            cache_dir=cache_dir,
        )
        return bool(conversion_policy.get("is_product_conversion"))

    def _resolve_location_capability_mode(self, *, live_mode: Any, detected_mode: str) -> str:
        """汽车新缓存优先使用 live_mode；旧缓存缺字段时回退到原点位话术检测。"""
        text = self._to_str(live_mode)
        if text == "1":
            return self._LOCATION_CAPABILITY_NO_DIALOGUES
        if text in {"2", "3"}:
            return self._LOCATION_CAPABILITY_FULL
        return detected_mode

    def _collect_location_names_for_fallback(
        self,
        *,
        locations: Any,
        location_capability_mode: str,
    ) -> List[str]:
        """为点位兜底保留点位名列表。

        Prompt 里使用的是拼接后的 locations 字符串；出口兜底只需要点位名称，
        因此这里把结构化名称单独留下，避免后面再从大段 prompt 文本里反解析。
        """
        if location_capability_mode != self._LOCATION_CAPABILITY_FULL or not isinstance(locations, list):
            return []
        names: List[str] = []
        for loc in locations:
            if not isinstance(loc, dict):
                continue
            name = self._to_str(loc.get("name"))
            if name:
                names.append(name)
        return names

    @classmethod
    def _is_product_link_like_text(cls, text: str) -> bool:
        """商品链接/券类问题不允许被点位兜底抢走。"""
        compact = cls._normalize_match_text(text)
        if not compact:
            return False
        return any(cls._normalize_match_text(word) in compact for word in cls._PRODUCT_LINK_LOCATION_GUARD_WORDS)

    @classmethod
    def _extract_requested_location_part(cls, text: str) -> str:
        """从用户话里抽取想看的汽车部位，如“车头/座舱/后备箱”。"""
        compact = cls._normalize_match_text(text)
        if not compact:
            return ""
        for canonical_part, aliases in cls._AUTOMOTIVE_POINT_PART_ALIASES.items():
            if any(cls._normalize_match_text(alias) in compact for alias in aliases):
                return canonical_part
        return ""

    @classmethod
    def _vehicle_keys_from_location_name(cls, location_name: str) -> List[str]:
        """从点位名里推导车型匹配 key，例如“小米YU7 车头” -> “小米YU7”。"""
        name_key = cls._normalize_match_text(location_name)
        if not name_key:
            return []

        keys: List[str] = []
        for aliases in cls._AUTOMOTIVE_POINT_PART_ALIASES.values():
            for alias in aliases:
                alias_key = cls._normalize_match_text(alias)
                if not alias_key or alias_key not in name_key:
                    continue
                vehicle_key = name_key.replace(alias_key, "")
                if vehicle_key and vehicle_key not in keys:
                    keys.append(vehicle_key)
        return keys

    @classmethod
    def _vehicle_keys_from_runtime_controls(cls, runtime_controls: Any) -> List[str]:
        """从当前车型上下文里提取车型 key，供“看看车头”这类省略车型的问题使用。"""
        if not isinstance(runtime_controls, dict):
            return []

        keys: List[str] = []
        context_candidates = [
            runtime_controls.get("current_vehicle_context"),
            runtime_controls.get("current_subject_context"),
            runtime_controls.get("current_car_series_context"),
        ]
        field_names = (
            "current_vehicle_name",
            "current_subject_name",
            "subject_name",
            "vehicle_name",
            "name",
        )

        for context in context_candidates:
            if not isinstance(context, dict):
                continue
            for field_name in field_names:
                value_key = cls._normalize_match_text(context.get(field_name))
                if value_key and value_key not in keys:
                    keys.append(value_key)
                for derived_key in cls._vehicle_keys_from_location_name(cls._to_str(context.get(field_name))):
                    if derived_key and derived_key not in keys:
                        keys.append(derived_key)
            for list_field in ("car_series_names", "vehicle_names", "subject_names"):
                values = context.get(list_field)
                if not isinstance(values, list):
                    continue
                for value in values:
                    value_key = cls._normalize_match_text(value)
                    if value_key and value_key not in keys:
                        keys.append(value_key)
        return keys

    @classmethod
    def _vehicle_keys_from_question(cls, *, latest_user_text: str, location_names: List[str]) -> List[str]:
        """用已有点位名反推出用户明说的车型，例如“看看小米YU7”。"""
        compact_question = cls._normalize_match_text(latest_user_text)
        if not compact_question:
            return []

        keys: List[str] = []
        for location_name in location_names:
            for vehicle_key in cls._vehicle_keys_from_location_name(location_name):
                if vehicle_key and vehicle_key in compact_question and vehicle_key not in keys:
                    keys.append(vehicle_key)
        return keys

    @classmethod
    def _pick_preferred_location_for_vehicle(
        cls,
        *,
        location_names: List[str],
        vehicle_key: str,
        requested_part: str = "",
    ) -> str:
        """按车型和部位从点位列表里挑一个最合适的点位名。"""
        if not vehicle_key:
            return ""
        matches = [
            name for name in location_names
            if vehicle_key in cls._normalize_match_text(name)
        ]
        if not matches:
            return ""

        if requested_part:
            part_key = cls._normalize_match_text(requested_part)
            for name in matches:
                if part_key and part_key in cls._normalize_match_text(name):
                    return name
            return ""

        # 用户只说“看看小米YU7”时，优先锚定该车型车头/前脸点位。
        for preferred_part in cls._AUTOMOTIVE_DEFAULT_POINT_PART_PRIORITY:
            preferred_key = cls._normalize_match_text(preferred_part)
            for name in matches:
                if preferred_key and preferred_key in cls._normalize_match_text(name):
                    return name
        return matches[0]

    def _resolve_point_detail_location_fallback(
        self,
        *,
        latest_user_text: str,
        unified_input: Dict[str, Any],
        runtime_controls: Any,
    ) -> str:
        """当模型识别为点位细节但漏吐 location 时，用结构化上下文补点位。

        这个兜底只处理“看看车头/看看小米YU7”这类明确看点位的请求；
        商品链接、券、普通商品问题会先被 guard 排除，继续走产品咨询。
        """
        if not isinstance(runtime_controls, dict):
            return ""
        action_policy = runtime_controls.get("action_policy_control")
        if not isinstance(action_policy, dict):
            return ""
        if self._to_str(action_policy.get("action_intent")) != "point_detail":
            return ""
        if self._is_product_link_like_text(latest_user_text):
            return ""

        location_names = unified_input.get("location_names")
        if not isinstance(location_names, list):
            return ""
        normalized_location_names = [self._to_str(name) for name in location_names if self._to_str(name)]
        if not normalized_location_names:
            return ""

        intent_classification = runtime_controls.get("intent_classification")
        configured_location = self._to_str(
            intent_classification.get("matched_location")
            if isinstance(intent_classification, dict)
            else ""
        )
        configured_key = self._normalize_match_text(configured_location)
        for location_name in normalized_location_names:
            if configured_key and configured_key == self._normalize_match_text(location_name):
                return location_name

        requested_part = self._extract_requested_location_part(latest_user_text)
        explicit_vehicle_keys = self._vehicle_keys_from_question(
            latest_user_text=latest_user_text,
            location_names=normalized_location_names,
        )
        runtime_vehicle_keys = self._vehicle_keys_from_runtime_controls(runtime_controls)

        if requested_part:
            for vehicle_key in [*explicit_vehicle_keys, *runtime_vehicle_keys]:
                location_name = self._pick_preferred_location_for_vehicle(
                    location_names=normalized_location_names,
                    vehicle_key=vehicle_key,
                    requested_part=requested_part,
                )
                if location_name:
                    return location_name
            return ""

        # 未明说部位但明说车型时，按业务约定默认锚定该车型车头。
        for vehicle_key in explicit_vehicle_keys:
            location_name = self._pick_preferred_location_for_vehicle(
                location_names=normalized_location_names,
                vehicle_key=vehicle_key,
            )
            if location_name:
                return location_name
        return ""

    def _resolve_explicit_vehicle_location_correction(
        self,
        *,
        latest_user_text: str,
        unified_input: Dict[str, Any],
        current_location: Any,
    ) -> str:
        """用户点名车型时，防止宽泛现场点位覆盖车型默认展示点位。"""
        current_location_text = self._to_str(current_location)
        location_names = unified_input.get("location_names")
        if not isinstance(location_names, list):
            return current_location_text
        normalized_location_names = [self._to_str(name) for name in location_names if self._to_str(name)]
        if not normalized_location_names:
            return current_location_text

        requested_part = self._extract_requested_location_part(latest_user_text)
        explicit_vehicle_keys = self._vehicle_keys_from_question(
            latest_user_text=latest_user_text,
            location_names=normalized_location_names,
        )
        for vehicle_key in explicit_vehicle_keys:
            # 只在用户文本显式包含车型 key 时纠偏，避免把“店门口/展车”等泛点位请求误改到某台车。
            preferred_location = self._pick_preferred_location_for_vehicle(
                location_names=normalized_location_names,
                vehicle_key=vehicle_key,
                requested_part=requested_part,
            )
            if preferred_location:
                return preferred_location
            if not requested_part:
                preferred_location = self._pick_preferred_location_for_vehicle(
                    location_names=normalized_location_names,
                    vehicle_key=vehicle_key,
                )
                if preferred_location:
                    return preferred_location
        return current_location_text

    def _normalize_from_compressed(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """在地产基类归一化结果上追加汽车评论回复需要的新缓存字段。"""
        normalized = super()._normalize_from_compressed(data)
        raw_location_meta: List[List[Any]] = []
        raw_locations = data.get("locations") or []
        if isinstance(raw_locations, list):
            for loc in raw_locations:
                if not isinstance(loc, dict):
                    continue
                if not self._to_str(loc.get("name")):
                    continue
                raw_location_meta.append(self._normalize_dialogue_meta(loc.get("dialogue_meta")))

        locations = normalized.get("locations") if isinstance(normalized.get("locations"), list) else []
        for idx, loc in enumerate(locations):
            if isinstance(loc, dict):
                loc["dialogue_meta"] = raw_location_meta[idx] if idx < len(raw_location_meta) else []

        normalized["live_mode"] = data.get("live_mode")
        normalized["live_conversion"] = self._normalize_live_conversion(data)
        normalized["goods_info"] = self._normalize_goods_info(data.get("goods_info"))
        normalized["location_dialogue_meta"] = [
            # 汽车 xfz 本地兜底 prompt 会把该字段作为独立的“点位话术元信息”注入，
            # 因此这里保留点位名，避免只有 dialogue_meta 时丢失它和点位的对应关系。
            {"name": loc.get("name"), "dialogue_meta": loc.get("dialogue_meta") or []}
            for loc in locations
            if isinstance(loc, dict) and (loc.get("dialogue_meta") or [])
        ]
        return normalized

    def _build_unified_prompt_input(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """构建汽车评论回复输入，并让新缓存优先按 live_mode 选择有无点位链路。"""
        normalized = self._normalize_from_compressed(data)
        detected_location_mode = self._detect_location_capability_mode(normalized["locations"])
        location_capability_mode = self._resolve_location_capability_mode(
            live_mode=normalized.get("live_mode"),
            detected_mode=detected_location_mode,
        )

        location_blocks: List[str] = []
        # live_mode=2/3 明确表示走有点位链路；旧缓存没有 live_mode 时仍沿用点位话术检测。
        if location_capability_mode == self._LOCATION_CAPABILITY_FULL:
            for loc in normalized["locations"]:
                name = self._to_str(loc.get("name"))
                if not name:
                    continue
                trigger_words = loc.get("trigger_words") or []
                trigger_str = "，".join(self._to_str(t) for t in trigger_words if self._to_str(t))
                dialogues = loc.get("dialogues") or []
                dialogue_lines = [self._to_str(d) for d in dialogues if self._to_str(d)]
                block = f"{name}：{trigger_str}"
                if dialogue_lines:
                    block += "\n" + "\n".join(dialogue_lines)
                location_blocks.append(block)

        fallback_answers = normalized["fallback_answers"]
        picked_fallback, picked_need_rewrite = self._pick_fallback(
            {"fallback_answers": fallback_answers}
        )

        return {
            "live_subjects": normalized["live_subjects"],
            "start_dialogue": normalized["start_dialogue"],
            "live_mode": normalized.get("live_mode"),
            "live_conversion": normalized.get("live_conversion", ""),
            "goods_info": normalized.get("goods_info", []),
            "locations": "\n\n\n".join(location_blocks),
            "location_names": self._collect_location_names_for_fallback(
                locations=normalized["locations"],
                location_capability_mode=location_capability_mode,
            ),
            "location_dialogue_meta": normalized.get("location_dialogue_meta", []),
            "dialogues_flattened": normalized["dialogues_flattened"],
            "qa": normalized["qa"],
            "strict_qa": [],
            "fallback_answers": fallback_answers,
            "picked_fallback": picked_fallback,
            "picked_need_rewrite": picked_need_rewrite,
            "location_capability_mode": location_capability_mode,
        }

    @observe(name="answer")
    async def run_async(
        self,
        *,
        question: str,
        messages: Optional[List[Dict[str, str]]] = None,
        user_nick_name: str = "",
        data_id: str,
        proactive_trigger_reason: str = "",
        live_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        主入口（异步）- 汽车行业统一单次 Prompt 版本。
        """
        start_time = time.time()
        run_perf_start = time.perf_counter()
        timing_metrics: Dict[str, float] = build_default_answer_agent_timing_metrics()

        def _build_combined_timing_metrics(
            extra_metrics: Optional[Dict[str, Any]] = None,
        ) -> Dict[str, Any]:
            return build_combined_answer_agent_timing_metrics(
                answer_agent_timing=timing_metrics,
                total_ms=_elapsed_ms_since(run_perf_start),
                extra_metrics=extra_metrics,
            )

        def _log_timing_summary(result_type: str) -> None:
            logger.info(
                "[AutomotiveAnswerAgent][timing] run_async summary - data_id: %s, result_type: %s, input_prepare_ms: %.2f, input_prepare_breakdown(log_langfuse:%.2f, normalize_trigger:%.2f, normalize_nickname:%.2f, strip_question_nickname:%.2f, normalize_messages:%.2f, sanitize_user_messages:%.2f, append_question:%.2f), user_prompt_prepare_ms: %.2f, identity_meta_precheck_ms: %.2f, proactive_generation_ms: %.2f, payload_load_ms: %.2f, strict_qa_load_ms: %.2f, sell_point_load_ms: %.2f, unified_input_build_ms: %.2f, unified_fc_ms: %.2f, result_transform_ms: %.2f, total_ms: %.2f",
                data_id,
                result_type,
                timing_metrics["input_prepare_ms"],
                timing_metrics["input_prepare_breakdown_log_langfuse_ms"],
                timing_metrics["input_prepare_breakdown_normalize_trigger_ms"],
                timing_metrics["input_prepare_breakdown_normalize_nickname_ms"],
                timing_metrics["input_prepare_breakdown_strip_question_nickname_ms"],
                timing_metrics["input_prepare_breakdown_normalize_messages_ms"],
                timing_metrics["input_prepare_breakdown_sanitize_user_messages_ms"],
                timing_metrics["input_prepare_breakdown_append_question_ms"],
                timing_metrics["user_prompt_prepare_ms"],
                timing_metrics["identity_meta_precheck_ms"],
                timing_metrics["proactive_generation_ms"],
                timing_metrics["payload_load_ms"],
                timing_metrics["strict_qa_load_ms"],
                timing_metrics["sell_point_load_ms"],
                timing_metrics["unified_input_build_ms"],
                timing_metrics["unified_fc_ms"],
                timing_metrics["result_transform_ms"],
                _elapsed_ms_since(run_perf_start),
            )

        input_prepare_start = time.perf_counter()
        input_prepare_step_start = time.perf_counter()
        log_langfuse_trace_context_async(
            logger,
            "AutomotiveAnswerAgent.run_async",
            data_id=data_id,
            model=self._model,
        )
        timing_metrics["input_prepare_breakdown_log_langfuse_ms"] = _elapsed_ms_since(input_prepare_step_start)

        input_prepare_step_start = time.perf_counter()
        normalized_proactive_trigger = normalize_proactive_trigger_reason(proactive_trigger_reason)
        timing_metrics["input_prepare_breakdown_normalize_trigger_ms"] = _elapsed_ms_since(input_prepare_step_start)

        input_prepare_step_start = time.perf_counter()
        normalized_user_nick_name = self._to_str(user_nick_name)
        timing_metrics["input_prepare_breakdown_normalize_nickname_ms"] = _elapsed_ms_since(input_prepare_step_start)

        input_prepare_step_start = time.perf_counter()
        sanitized_question = self._strip_prefixed_nickname(
            text=question,
            user_nick_name=normalized_user_nick_name,
        )
        timing_metrics["input_prepare_breakdown_strip_question_nickname_ms"] = _elapsed_ms_since(input_prepare_step_start)

        input_prepare_step_start = time.perf_counter()
        conversation_messages = self._normalize_conversation_messages(messages=messages)
        timing_metrics["input_prepare_breakdown_normalize_messages_ms"] = _elapsed_ms_since(input_prepare_step_start)

        input_prepare_step_start = time.perf_counter()
        conversation_messages = self._sanitize_user_messages_with_nickname(
            messages=conversation_messages,
            user_nick_name=normalized_user_nick_name,
        )
        timing_metrics["input_prepare_breakdown_sanitize_user_messages_ms"] = _elapsed_ms_since(input_prepare_step_start)

        if not normalized_proactive_trigger:
            input_prepare_step_start = time.perf_counter()
            conversation_messages = self._append_question_if_needed(
                question=sanitized_question,
                conversation_messages=conversation_messages,
            )
            timing_metrics["input_prepare_breakdown_append_question_ms"] = _elapsed_ms_since(input_prepare_step_start)
        question_mode = "multi_turn" if conversation_messages else "single_turn"
        timing_metrics["input_prepare_ms"] = _elapsed_ms_since(input_prepare_start)
        logger.info(
            "[AutomotiveAnswerAgent] run_async started - mode: %s, user_nick_name: %s, question: %s..., data_id: %s, proactive_trigger: %s",
            question_mode,
            normalized_user_nick_name,
            self._question_preview(question=sanitized_question, conversation_messages=conversation_messages),
            data_id,
            normalized_proactive_trigger or "none",
        )
        logger.info(
            "[AutomotiveAnswerAgent][timing] input prepared - data_id: %s, input_prepare_ms: %.2f, mode: %s",
            data_id,
            timing_metrics["input_prepare_ms"],
            question_mode,
        )
        logger.info(
            "[AutomotiveAnswerAgent][timing] input prepare breakdown - data_id: %s, log_langfuse_ms: %.2f, normalize_trigger_ms: %.2f, normalize_nickname_ms: %.2f, strip_question_nickname_ms: %.2f, normalize_messages_ms: %.2f, sanitize_user_messages_ms: %.2f, append_question_ms: %.2f",
            data_id,
            timing_metrics["input_prepare_breakdown_log_langfuse_ms"],
            timing_metrics["input_prepare_breakdown_normalize_trigger_ms"],
            timing_metrics["input_prepare_breakdown_normalize_nickname_ms"],
            timing_metrics["input_prepare_breakdown_strip_question_nickname_ms"],
            timing_metrics["input_prepare_breakdown_normalize_messages_ms"],
            timing_metrics["input_prepare_breakdown_sanitize_user_messages_ms"],
            timing_metrics["input_prepare_breakdown_append_question_ms"],
        )

        user_prompt_prepare_start = time.perf_counter()
        user_prompt = self._build_dialogue_user_prompt(
            question=sanitized_question,
            conversation_messages=conversation_messages,
        )
        latest_user_text = self._extract_latest_user_utterance(
            question=sanitized_question,
            conversation_messages=conversation_messages,
        )
        timing_metrics["user_prompt_prepare_ms"] = _elapsed_ms_since(user_prompt_prepare_start)
        logger.info(
            "[AutomotiveAnswerAgent] user prompt prepared - mode: %s, raw_question_len: %s, merged_prompt_len: %s, latest_user_text: %s",
            question_mode,
            self._question_text_length(conversation_messages=conversation_messages),
            len(user_prompt),
            latest_user_text[:80],
        )
        logger.info(
            "[AutomotiveAnswerAgent][timing] user prompt prepared - data_id: %s, user_prompt_prepare_ms: %.2f, merged_prompt_len: %s",
            data_id,
            timing_metrics["user_prompt_prepare_ms"],
            len(user_prompt),
        )

        # 汽车行业同样沿用本地规则识别身份闲聊；当前行业概率配置为 0，
        # 命中身份质疑时直接静默，避免主链路生成自称 AI 的回答。
        identity_meta_precheck_start = time.perf_counter()
        if is_emoji_only_comment(latest_user_text):
            timing_metrics["identity_meta_precheck_ms"] = _elapsed_ms_since(identity_meta_precheck_start)
            total_elapsed = time.time() - start_time
            logger.info(
                "[AutomotiveAnswerAgent] emoji-only comment filtered - latest_user_text: %s, total_time: %.3fs",
                latest_user_text[:80],
                total_elapsed,
            )
            timing_metrics["result_transform_ms"] = 0.0
            _log_timing_summary("emoji_only_comment")
            return build_standard_answer_agent_result(
                result_type="irrelevant",
                intent="其他",
                result_class="其他",
                answer="",
                location="",
                is_rewrite_fallback=False,
                runtime_controls={
                    "emoji_only_comment_hit": True,
                    "emoji_only_comment_reason": "bracketed_emoji_only",
                    "emoji_only_comment_filtered": True,
                },
                llm_metrics={},
                timing_metrics=_build_combined_timing_metrics(),
            )
        # 当前问题和历史问题统一复用现有身份咨询规则；若近 5 个 user 轮次内
        # 已经出现过一次非空回复，则本轮直接静默，不再执行 50% 随机判断。
        recent_identity_reply_count = count_recent_identity_meta_replies(
            messages=conversation_messages,
            identity_matcher=self._detect_identity_meta_question,
            user_turn_window=self._IDENTITY_META_USER_TURN_WINDOW,
        )
        identity_reply_limit_hit = (
            recent_identity_reply_count >= 1
            and bool(self._detect_identity_meta_question(latest_user_text))
        )
        should_silence_meta, meta_hit_reason, meta_probability = self._should_silence_identity_meta_question(
            latest_user_text=latest_user_text,
            force_silence=identity_reply_limit_hit,
        )
        timing_metrics["identity_meta_precheck_ms"] = _elapsed_ms_since(identity_meta_precheck_start)
        logger.info(
            "[AutomotiveAnswerAgent] identity_meta precheck - hit: %s, should_silence: %s, probability: %.2f, recent_reply_count: %s, reply_limit_hit: %s, reason: %s",
            bool(meta_hit_reason),
            should_silence_meta,
            meta_probability,
            recent_identity_reply_count,
            identity_reply_limit_hit,
            meta_hit_reason or "none",
        )
        logger.info(
            "[AutomotiveAnswerAgent][timing] identity_meta precheck completed - data_id: %s, identity_meta_precheck_ms: %.2f",
            data_id,
            timing_metrics["identity_meta_precheck_ms"],
        )
        if should_silence_meta:
            total_elapsed = time.time() - start_time
            logger.info(
                "[AutomotiveAnswerAgent] identity_meta silence applied - latest_user_text: %s, total_time: %.3fs",
                latest_user_text[:80],
                total_elapsed,
            )
            timing_metrics["result_transform_ms"] = 0.0
            _log_timing_summary("identity_meta_silence")
            return build_standard_answer_agent_result(
                result_type="irrelevant",
                intent="其他",
                result_class="其他",
                answer="",
                location="",
                is_rewrite_fallback=False,
                runtime_controls={
                    "identity_meta_hit": True,
                    "identity_meta_hit_reason": meta_hit_reason,
                    "identity_meta_silenced": True,
                    "identity_meta_reply_probability": meta_probability,
                    "identity_meta_recent_reply_count": recent_identity_reply_count,
                    "identity_meta_reply_limit_hit": identity_reply_limit_hit,
                },
                llm_metrics={},
                timing_metrics=_build_combined_timing_metrics(),
            )

        if normalized_proactive_trigger:
            logger.info(
                "[AutomotiveAnswerAgent] proactive_question branch started - trigger: %s",
                normalized_proactive_trigger,
            )
            proactive_generation_start = time.perf_counter()
            proactive_reply, llm_metrics, used_fallback = await generate_proactive_question_reply(
                model=self._model,
                cache_dir=self._cache_root / str(data_id),
                trigger_reason=normalized_proactive_trigger,
                user_nick_name=normalized_user_nick_name,
                latest_user_text=latest_user_text,
                question=sanitized_question,
                conversation_messages=conversation_messages,
            )
            timing_metrics["proactive_generation_ms"] = _elapsed_ms_since(proactive_generation_start)
            total_elapsed = time.time() - start_time
            logger.info(
                "[AutomotiveAnswerAgent] proactive_question completed - answer_length: %s, fallback: %s, total_time: %.3fs",
                len(proactive_reply),
                used_fallback,
                total_elapsed,
            )
            logger.info(
                "[AutomotiveAnswerAgent][timing] proactive question generated - data_id: %s, proactive_generation_ms: %.2f",
                data_id,
                timing_metrics["proactive_generation_ms"],
            )
            _log_timing_summary("proactive_question")
            return build_standard_answer_agent_result(
                result_type="proactive_question",
                intent="主动提问",
                result_class="主动提问",
                answer=self._normalize_answer_user_anchor(
                    answer=proactive_reply,
                    user_nick_name=normalized_user_nick_name,
                ),
                location="",
                is_rewrite_fallback=used_fallback,
                runtime_controls={
                    "proactive_trigger_reason": normalized_proactive_trigger,
                },
                llm_metrics=llm_metrics,
                timing_metrics=_build_combined_timing_metrics(),
            )

        try:
            logger.info("[AutomotiveAnswerAgent] Loading compressed payload for data_id: %s", data_id)
            payload_load_start = time.perf_counter()
            payload = self._load_compressed_payload(data_id)
            timing_metrics["payload_load_ms"] = _elapsed_ms_since(payload_load_start)
            logger.info("[AutomotiveAnswerAgent] Payload loaded successfully")
            logger.info(
                "[AutomotiveAnswerAgent][timing] compressed payload loaded - data_id: %s, payload_load_ms: %.2f",
                data_id,
                timing_metrics["payload_load_ms"],
            )
        except Exception as exc:
            logger.error("[AutomotiveAnswerAgent] Failed to load payload: %s", str(exc))
            logger.error("[AutomotiveAnswerAgent] Traceback: %s", traceback.format_exc())
            raise

        try:
            logger.info("[AutomotiveAnswerAgent] Loading strict QA items for data_id: %s", data_id)
            strict_qa_load_start = time.perf_counter()
            strict_items = self._load_strict_qa_items(data_id)
            timing_metrics["strict_qa_load_ms"] = _elapsed_ms_since(strict_qa_load_start)
            logger.info("[AutomotiveAnswerAgent] Loaded %s strict QA items", len(strict_items))
            logger.info(
                "[AutomotiveAnswerAgent][timing] strict QA loaded - data_id: %s, strict_qa_load_ms: %.2f, strict_qa_count: %s",
                data_id,
                timing_metrics["strict_qa_load_ms"],
                len(strict_items),
            )
        except Exception as exc:
            logger.error("[AutomotiveAnswerAgent] Failed to load strict QA: %s", str(exc))
            logger.error("[AutomotiveAnswerAgent] Traceback: %s", traceback.format_exc())
            raise

        sell_point_load_start = time.perf_counter()
        sell_point_doc = self._load_sell_point_doc(data_id)
        timing_metrics["sell_point_load_ms"] = _elapsed_ms_since(sell_point_load_start)
        logger.info(
            "[AutomotiveAnswerAgent] Loaded sell_point document - has_result: %s",
            isinstance(sell_point_doc.get("result"), dict),
        )
        logger.info(
            "[AutomotiveAnswerAgent][timing] sell_point loaded - data_id: %s, sell_point_load_ms: %.2f, has_result: %s",
            data_id,
            timing_metrics["sell_point_load_ms"],
            isinstance(sell_point_doc.get("result"), dict),
        )

        try:
            logger.info("[AutomotiveAnswerAgent] Building unified prompt input")
            unified_input_build_start = time.perf_counter()
            unified_input = self._build_unified_prompt_input(payload)
            location_dialogue_meta = self._load_answer_knowledge_location_dialogue_meta(data_id)
            if location_dialogue_meta is not None:
                unified_input["location_dialogue_meta"] = location_dialogue_meta
            unified_input["question"] = user_prompt
            unified_input["conversation_messages"] = conversation_messages
            unified_input["strict_qa"] = strict_items
            timing_metrics["unified_input_build_ms"] = _elapsed_ms_since(unified_input_build_start)
            logger.info(
                "[AutomotiveAnswerAgent] Unified input built - qa_count: %s, strict_qa_count: %s, fallback_count: %s",
                len(unified_input.get("qa", [])),
                len(strict_items),
                len(unified_input.get("fallback_answers", [])),
            )
            logger.info(
                "[AutomotiveAnswerAgent][timing] unified input built - data_id: %s, unified_input_build_ms: %.2f",
                data_id,
                timing_metrics["unified_input_build_ms"],
            )
        except Exception as exc:
            logger.error("[AutomotiveAnswerAgent] Failed to build unified input: %s", str(exc))
            logger.error("[AutomotiveAnswerAgent] Traceback: %s", traceback.format_exc())
            raise

        try:
            logger.info("[AutomotiveAnswerAgent] Calling unified_fc with model: %s", self._model)
            llm_start = time.time()
            unified_fc_start = time.perf_counter()
            cache_dir = self._cache_root / str(data_id)
            location_capability_mode = self._to_str(unified_input.get("location_capability_mode"))
            is_product_conversion_scene = self._is_product_conversion_scene(
                live_conversion=unified_input.get("live_conversion"),
                cache_dir=cache_dir,
                goods_info=unified_input.get("goods_info"),
            )
            # 先按 live_mode 决定有无点位，再按 conversion_policy 决定是否走商品链路。
            # 商品链路覆盖小房子与小黄车，入口名称由 conversion_policy 控制，不在路由处写死。
            if location_capability_mode == self._LOCATION_CAPABILITY_NO_DIALOGUES:
                no_location_runtime = unified_fc_no_location_xfz if is_product_conversion_scene else unified_fc_no_location
                unified_result = await no_location_runtime(
                    question=unified_input["question"],
                    conversation_messages=unified_input["conversation_messages"],
                    user_nick_name=normalized_user_nick_name,
                    live_subjects=unified_input["live_subjects"],
                    start_dialogue=unified_input["start_dialogue"],
                    locations=unified_input["locations"],
                    dialogues_flattened=unified_input["dialogues_flattened"],
                    qa=unified_input["qa"],
                    strict_qa=unified_input["strict_qa"],
                    fallback_answers=unified_input["fallback_answers"],
                    sell_point_doc=sell_point_doc,
                    live_context=live_context or {},
                    live_mode=unified_input.get("live_mode"),
                    live_conversion=unified_input.get("live_conversion", ""),
                    goods_info=unified_input.get("goods_info", []),
                    location_dialogue_meta=unified_input.get("location_dialogue_meta", []),
                    picked_fallback=unified_input["picked_fallback"],
                    picked_need_rewrite=unified_input["picked_need_rewrite"],
                    cache_dir=cache_dir,
                    model=self._model,
                )
                unified_result = self._coerce_no_location_unified_result(
                    unified_result,
                    fallback_reply=self._to_str(unified_input.get("picked_fallback")),
                    fallback_need_rewrite=int(unified_input.get("picked_need_rewrite") or 2),
                )
            else:
                full_runtime = unified_fc_xfz if is_product_conversion_scene else unified_fc
                prompt_code_kwargs = {} if is_product_conversion_scene else {"prompt_codes": list(DEFAULT_REMOTE_PROMPT_CODES)}
                unified_result = await full_runtime(
                    question=unified_input["question"],
                    conversation_messages=unified_input["conversation_messages"],
                    user_nick_name=normalized_user_nick_name,
                    live_subjects=unified_input["live_subjects"],
                    start_dialogue=unified_input["start_dialogue"],
                    locations=unified_input["locations"],
                    dialogues_flattened=unified_input["dialogues_flattened"],
                    qa=unified_input["qa"],
                    strict_qa=unified_input["strict_qa"],
                    fallback_answers=unified_input["fallback_answers"],
                    sell_point_doc=sell_point_doc,
                    live_context=live_context or {},
                    live_mode=unified_input.get("live_mode"),
                    live_conversion=unified_input.get("live_conversion", ""),
                    goods_info=unified_input.get("goods_info", []),
                    location_dialogue_meta=unified_input.get("location_dialogue_meta", []),
                    picked_fallback=unified_input["picked_fallback"],
                    picked_need_rewrite=unified_input["picked_need_rewrite"],
                    cache_dir=cache_dir,
                    model=self._model,
                    **prompt_code_kwargs,
                )
            llm_elapsed = time.time() - llm_start
            timing_metrics["unified_fc_ms"] = _elapsed_ms_since(unified_fc_start)
            logger.info("[AutomotiveAnswerAgent] unified_fc completed in %.3fs", llm_elapsed)
            logger.info(
                "[AutomotiveAnswerAgent][timing] unified_fc completed - data_id: %s, unified_fc_ms: %.2f",
                data_id,
                timing_metrics["unified_fc_ms"],
            )
            logger.info(
                "[AutomotiveAnswerAgent] unified_result summary - type: %s, class: %s, answer_len: %s, has_location: %s",
                unified_result.get("type"),
                unified_result.get("class"),
                len(self._to_str(unified_result.get("reply_content"))),
                bool(self._to_str(unified_result.get("location"))),
            )
        except Exception as exc:
            logger.error("[AutomotiveAnswerAgent] unified_fc failed: %s", str(exc))
            logger.error("[AutomotiveAnswerAgent] Traceback: %s", traceback.format_exc())
            raise

        inner_type = unified_result.get("type", "")
        raw_class = unified_result.get("class", "")
        raw_intent = self._to_str(unified_result.get("intent"))
        raw_answer = unified_result.get("reply_content", "")
        loc = unified_result.get("location")
        need_rewrite = unified_result.get("need_rewrite")
        runtime_controls = unified_result.get("runtime_controls")
        nickname_safety_control = (
            runtime_controls.get("nickname_safety")
            if isinstance(runtime_controls, dict)
            else None
        )
        llm_metrics = unified_result.get("llm_metrics")
        downstream_timing_metrics = (
            unified_result.get("timing_metrics")
            if isinstance(unified_result.get("timing_metrics"), dict)
            else {}
        )
        result_transform_start = time.perf_counter()

        logger.info(
            "[AutomotiveAnswerAgent] Processing result - type: %s, class: %s, runtime_controls: %s",
            inner_type,
            raw_class,
            runtime_controls,
        )

        if inner_type == "location" and loc:
            corrected_loc = self._resolve_explicit_vehicle_location_correction(
                latest_user_text=latest_user_text,
                unified_input=unified_input,
                current_location=loc,
            )
            if corrected_loc != self._to_str(loc):
                logger.info(
                    "[AutomotiveAnswerAgent] corrected location by explicit vehicle - from: %s, to: %s",
                    loc,
                    corrected_loc,
                )
            corrected_loc = normalize_location_result_name(corrected_loc, payload.get("locations"))
            timing_metrics["result_transform_ms"] = _elapsed_ms_since(result_transform_start)
            _log_timing_summary("location")
            return build_standard_answer_agent_result(
                result_type="location",
                intent="点位问题",
                result_class=raw_class or "C",
                answer="",
                location=corrected_loc,
                is_rewrite_fallback=False,
                runtime_controls=runtime_controls,
                llm_metrics=llm_metrics,
                timing_metrics=_build_combined_timing_metrics(downstream_timing_metrics),
            )

        fallback_location = self._resolve_point_detail_location_fallback(
            latest_user_text=latest_user_text,
            unified_input=unified_input,
            runtime_controls=runtime_controls,
        )
        if fallback_location:
            logger.info(
                "[AutomotiveAnswerAgent] point_detail fallback resolved location: %s",
                fallback_location,
            )
            timing_metrics["result_transform_ms"] = _elapsed_ms_since(result_transform_start)
            _log_timing_summary("location_fallback")
            return build_standard_answer_agent_result(
                result_type="location",
                intent="点位问题",
                result_class=raw_class or "C",
                answer="",
                location=fallback_location,
                is_rewrite_fallback=False,
                runtime_controls=runtime_controls,
                llm_metrics=llm_metrics,
                timing_metrics=_build_combined_timing_metrics(downstream_timing_metrics),
            )

        if inner_type == "irrelevant":
            timing_metrics["result_transform_ms"] = _elapsed_ms_since(result_transform_start)
            _log_timing_summary("irrelevant")
            return build_standard_answer_agent_result(
                result_type="irrelevant",
                intent=raw_intent,
                result_class="其他",
                answer="",
                location="",
                is_rewrite_fallback=False,
                runtime_controls=runtime_controls,
                llm_metrics=llm_metrics,
                timing_metrics=_build_combined_timing_metrics(downstream_timing_metrics),
            )

        if inner_type == "ans_gut":
            timing_metrics["result_transform_ms"] = _elapsed_ms_since(result_transform_start)
            _log_timing_summary("ans_gut")
            return build_standard_answer_agent_result(
                result_type="ans_gut",
                intent=raw_intent,
                result_class=raw_class or "A",
                answer=self._normalize_answer_user_anchor(
                    answer=raw_answer,
                    user_nick_name=normalized_user_nick_name,
                    conversation_messages=conversation_messages,
                    nickname_safety_control=nickname_safety_control,
                ),
                location="",
                is_rewrite_fallback=False,
                runtime_controls=runtime_controls,
                llm_metrics=llm_metrics,
                timing_metrics=_build_combined_timing_metrics(downstream_timing_metrics),
            )

        if inner_type == "ans_context":
            final_answer = raw_answer

            total_elapsed = time.time() - start_time
            logger.info(
                "[AutomotiveAnswerAgent] Returning ans_context result - class: %s, is_rewrite_fallback: %s, total_time: %.3fs",
                raw_class or "B",
                need_rewrite == 1,
                total_elapsed,
            )
            timing_metrics["result_transform_ms"] = _elapsed_ms_since(result_transform_start)
            _log_timing_summary("ans_context")
            return build_standard_answer_agent_result(
                result_type="ans_context",
                intent=raw_intent,
                result_class=raw_class or "B",
                answer=self._normalize_answer_user_anchor(
                    answer=final_answer,
                    user_nick_name=normalized_user_nick_name,
                    conversation_messages=conversation_messages,
                    nickname_safety_control=nickname_safety_control,
                ),
                location="",
                is_rewrite_fallback=need_rewrite == 1,
                runtime_controls=runtime_controls,
                llm_metrics=llm_metrics,
                timing_metrics=_build_combined_timing_metrics(downstream_timing_metrics),
            )

        logger.warning("[AutomotiveAnswerAgent] Unknown inner_type: %s, returning default ans_context", inner_type)
        total_elapsed = time.time() - start_time
        logger.info("[AutomotiveAnswerAgent] run_async completed in %.3fs", total_elapsed)
        timing_metrics["result_transform_ms"] = _elapsed_ms_since(result_transform_start)
        _log_timing_summary("ans_context_default")
        return build_standard_answer_agent_result(
            result_type="ans_context",
            intent=raw_intent,
            result_class="B",
            answer="",
            location="",
            is_rewrite_fallback=False,
            runtime_controls=runtime_controls,
            llm_metrics=llm_metrics,
            timing_metrics=_build_combined_timing_metrics(downstream_timing_metrics),
        )


__all__ = ["AnswerAgent"]
