from __future__ import annotations

import json
import logging
import os
import shutil
import time
import traceback
import uuid
from typing import Any, Dict, List, Optional

from common.models import ApiResponse
from common.utils.cache_file_cache import invalidate_cache_json, invalidate_cache_tree


logger = logging.getLogger(__name__)


def build_effective_messages(question: str, messages: Optional[List[Dict[str, str]]]) -> List[Dict[str, str]]:
    """标准化请求中的 question/messages（严格二选一）。"""
    normalized: List[Dict[str, str]] = []
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role_raw = str(msg.get("role") or "").strip().lower()
            role = "user" if role_raw == "users" else role_raw
            content = str(msg.get("content") or "").strip()
            if role in {"user", "assistant"} and content:
                normalized.append({"role": role, "content": content})
    if normalized:
        return normalized

    q_text = str(question or "").strip()
    if q_text:
        return [{"role": "user", "content": q_text}]
    return []


def safe_json_preview(value: Any, limit: int = 2000) -> str:
    """用于日志打印的安全 JSON 预览，超长时截断。"""
    try:
        text = json.dumps(value, ensure_ascii=False)
    except TypeError:
        text = str(value)
    if len(text) <= limit:
        return text
    return f"{text[:limit]}...(truncated, total={len(text)} chars)"


def format_question_preview(messages: List[Dict[str, str]], limit: int = 120) -> str:
    """提取最近三条消息作为问题预览日志。"""
    snippets: List[str] = []
    for msg in messages[-3:]:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "").strip()
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        snippets.append(f"{role}: {content}")
    merged = " | ".join(snippets)
    return merged[:limit]


def normalize_location_result_name(location: Any, locations: Any) -> str:
    """将模型误回传的“点位名称：触发词”映射为配置中的点位名称。"""
    value = str(location or "").strip()
    if not value or not isinstance(locations, list):
        return value

    for item in locations:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        raw_trigger_words = item.get("trigger_words")
        trigger_words = raw_trigger_words if isinstance(raw_trigger_words, list) else [raw_trigger_words]
        for raw_trigger_word in trigger_words:
            for trigger_word in str(raw_trigger_word or "").replace("，", ",").split(","):
                trigger_word = trigger_word.strip()
                if trigger_word and value in {
                    f"{name}：{trigger_word}",
                    f"{name}:{trigger_word}",
                }:
                    return name
    return value


def reconcile_empty_intent_location_result(
    intent: Any,
    location: Any,
    locations: Any,
) -> tuple[str, str, bool]:
    """校验意图缺失时的点位结果，避免把非脚本点位下发给前端。"""
    intent_text = str(intent or "").strip()
    location_text = str(location or "").strip()
    if intent_text or not location_text:
        return intent_text, location_text, False

    normalized_location = normalize_location_result_name(location_text, locations)
    configured_names = {
        str(item.get("name") or "").strip()
        for item in locations
        if isinstance(item, dict) and str(item.get("name") or "").strip()
    } if isinstance(locations, list) else set()
    if normalized_location in configured_names:
        return "点位问题", normalized_location, True
    return "", "", True


def elapsed_ms_since(start_perf: float) -> float:
    """计算从某个 perf_counter 起点到当前的耗时（毫秒）。"""
    return (time.perf_counter() - start_perf) * 1000.0


def round_timing_ms(value: Any) -> float:
    """统一格式化耗时指标，便于日志和返回结构直接阅读。"""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        numeric = 0.0
    return round(max(numeric, 0.0), 2)


_TIMING_FIELD_LABELS = {
    "request_log_ms": "请求日志记录",
    "input_preprocess_ms": "输入预处理",
    "request_preprocess_ms": "请求预处理",
    "industry_resolve_ms": "行业解析",
    "industry_parse_ms": "行业解析",
    "cache_integrity_ms": "缓存校验",
    "cache_validate_ms": "缓存校验",
    "answer_agent_prepare_ms": "AnswerAgent构造",
    "answer_agent_construct_ms": "AnswerAgent构造",
    "answer_agent_run_ms": "AnswerAgent执行",
    "response_mapping_ms": "结果映射",
    "outside_answer_agent_ms": "AnswerAgent外主流程耗时",
    "local_stage_total_ms": "本地阶段汇总",
    "stage_total_ms": "已统计阶段总耗时",
    "untracked_overhead_ms": "未归类耗时",
    "llm_total_latency_ms": "LLM总耗时",
    "total_ms": "answer接口总耗时",
    "total_lantency": "answer接口总耗时",
    "total_latency_ms": "answer接口总耗时",
    "local_stage_budget_ok": "本地阶段是否低于100ms",
    "user_prompt_prepare_ms": "用户问题拼装",
    "identity_meta_precheck_ms": "身份类闲聊预检查",
    "proactive_generation_ms": "主动提问生成",
    "payload_load_ms": "压缩结果加载",
    "strict_qa_load_ms": "严格问答加载",
    "sell_point_load_ms": "卖点文档加载",
    "cached_industry_load_ms": "缓存行业加载",
    "unified_input_build_ms": "统一输入构造",
    "unified_fc_ms": "统一回复主链路",
    "result_transform_ms": "结果转换",
    "main_flow_other_ms": "主流程其它耗时",
    "answer_agent_non_runtime_llm_ms": "AnswerAgent除控制并行与LLM流式外耗时",
    "answer_agent_local_ms": "AnswerAgent本地处理耗时",
    "answer_agent_local_other_ms": "AnswerAgent本地其它耗时",
    "unified_fc_non_runtime_llm_ms": "统一回复非控制非LLM耗时",
    "concurrent_prepare_non_runtime_ms": "并行准备非控制耗时",
    "llm_non_stream_overhead_ms": "LLM非流式外层耗时",
    "unified_fc_other_ms": "统一回复其它耗时",
    "followup_control_ms": "追问控制",
    "lead_contact_control_ms": "留资识别",
    "resistance_control_ms": "抗性识别",
    "competitor_precheck_ms": "竞品预判",
    "external_object_context_ms": "外部对象上下文",
    "feature_topic_control_ms": "追特征话题识别",
    "live_context_control_ms": "直播上下文解析",
    "current_subject_control_ms": "当前主体识别",
    "current_vehicle_control_ms": "当前车型识别",
    "qa_qq_match_local_signal_ms": "QQ匹配本地强规则",
    "qa_qq_match_model_call_ms": "QQ匹配模型接口",
    "qa_qq_match_total_ms": "QQ匹配总耗时",
    "qa_qq_match_ms": "QQ匹配总耗时",
    "feature_pool_prepare_ms": "特征词池准备",
    "post_process_ms": "控制后处理",
    "parallel_total_ms": "controls并行总耗时",
    "provider_overhead_ms": "LLM外层包装耗时",
    "pre_llm_overhead_ms": "主模型前置耗时",
    "other_overhead_ms": "其它耗时",
}


_ANSWER_AGENT_TIMING_FIELDS = (
    "input_prepare_ms",
    "input_prepare_breakdown_log_langfuse_ms",
    "input_prepare_breakdown_normalize_trigger_ms",
    "input_prepare_breakdown_normalize_nickname_ms",
    "input_prepare_breakdown_strip_question_nickname_ms",
    "input_prepare_breakdown_normalize_messages_ms",
    "input_prepare_breakdown_sanitize_user_messages_ms",
    "input_prepare_breakdown_append_question_ms",
    "user_prompt_prepare_ms",
    "identity_meta_precheck_ms",
    "proactive_generation_ms",
    "payload_load_ms",
    "strict_qa_load_ms",
    "sell_point_load_ms",
    "cached_industry_load_ms",
    "unified_input_build_ms",
    "unified_fc_ms",
    "result_transform_ms",
)


def build_default_answer_agent_timing_metrics() -> Dict[str, float]:
    """返回统一的 AnswerAgent 耗时模板，避免各行业字段漂移。"""
    return {field: 0.0 for field in _ANSWER_AGENT_TIMING_FIELDS}


def timing_field_with_desc(field_name: str) -> str:
    """为耗时字段补充中文描述，便于直接看日志。"""
    label = _TIMING_FIELD_LABELS.get(field_name, "")
    return f"{field_name}({label})" if label else field_name


def format_timing_overview_for_log(metrics: Dict[str, Any]) -> str:
    """将耗时概览格式化为带中文描述的日志字符串。"""

    def _append_parts(value: Any, prefix: str, parts: List[str]) -> None:
        if isinstance(value, dict):
            for child_key, child_value in value.items():
                if child_key == "unit":
                    continue
                next_prefix = f"{prefix}.{child_key}" if prefix else child_key
                _append_parts(child_value, next_prefix, parts)
            return
        field_name = prefix.split(".")[-1] if prefix else ""
        rendered_key = prefix
        desc = _TIMING_FIELD_LABELS.get(field_name, "")
        if desc:
            rendered_key = f"{prefix}({desc})"
        parts.append(f"{rendered_key}={value}")

    parts: List[str] = []
    _append_parts(metrics, "", parts)
    return ", ".join(parts)


def _normalize_extra_timing_metrics(value: Any) -> Any:
    """递归规范化附加耗时指标，保证数字统一保留两位小数。"""
    if isinstance(value, dict):
        normalized: Dict[str, Any] = {}
        for key, child in value.items():
            if key == "unit":
                continue
            normalized[key] = _normalize_extra_timing_metrics(child)
        return normalized
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return round_timing_ms(value)
    return value


def build_answer_timing_metrics(
    *,
    stage_metrics: Dict[str, float],
    total_latency_ms: float,
    llm_metrics: Optional[Dict[str, Any]] = None,
    extra_timing_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """构建 /answer 接口统一耗时视图。

    返回两层结构：
    1) summary: 面向接口调用方，尽量少且可相加
    2) breakdown: 面向排障，保留必要细项
    """
    request_log_ms = float(stage_metrics.get("request_log_ms") or 0.0)
    request_preprocess_ms = float(stage_metrics.get("input_preprocess_ms") or 0.0)
    industry_parse_ms = float(stage_metrics.get("industry_resolve_ms") or 0.0)
    cache_validate_ms = float(stage_metrics.get("cache_integrity_ms") or 0.0)
    answer_agent_construct_ms = float(stage_metrics.get("answer_agent_prepare_ms") or 0.0)
    answer_agent_run_ms = float(stage_metrics.get("answer_agent_run_ms") or 0.0)
    result_mapping_ms = float(stage_metrics.get("response_mapping_ms") or 0.0)

    local_stage_total_ms = (
        request_preprocess_ms
        + industry_parse_ms
        + cache_validate_ms
        + answer_agent_construct_ms
        + result_mapping_ms
    )
    stage_total_ms = request_log_ms + local_stage_total_ms + answer_agent_run_ms
    normalized_extra = (
        _normalize_extra_timing_metrics(extra_timing_metrics)
        if isinstance(extra_timing_metrics, dict) and extra_timing_metrics
        else {}
    )

    answer_agent_timing = (
        normalized_extra.get("answer_agent_timing")
        if isinstance(normalized_extra.get("answer_agent_timing"), dict)
        else {}
    )
    legacy_automotive_timing = (
        normalized_extra.get("automotive_answer_timing")
        if isinstance(normalized_extra.get("automotive_answer_timing"), dict)
        else {}
    )
    if not answer_agent_timing and legacy_automotive_timing:
        answer_agent_timing = legacy_automotive_timing
    unified_fc = (
        normalized_extra.get("unified_fc_timing")
        if isinstance(normalized_extra.get("unified_fc_timing"), dict)
        else {}
    )
    runtime_control = (
        normalized_extra.get("runtime_control_timing")
        if isinstance(normalized_extra.get("runtime_control_timing"), dict)
        else {}
    )

    llm_total_latency = llm_metrics.get("total_latency") if isinstance(llm_metrics, dict) else None
    llm_total_latency_ms = (
        float(llm_total_latency) * 1000.0
        if isinstance(llm_total_latency, (int, float))
        else 0.0
    )

    input_prepare_breakdown: Dict[str, Any] = {}
    answer_agent_details: Dict[str, Any] = {}
    for key, value in answer_agent_timing.items():
        if key.startswith("input_prepare_breakdown_"):
            prefix = "input_prepare_breakdown_"
            input_prepare_breakdown[key[len(prefix):]] = value
            continue
        answer_agent_details[key] = value
    if input_prepare_breakdown:
        answer_agent_details["input_prepare_breakdown"] = input_prepare_breakdown

    answer_agent_input_prepare_ms = float(answer_agent_timing.get("input_prepare_ms") or 0.0)
    answer_agent_unified_fc_ms = float(answer_agent_timing.get("unified_fc_ms") or 0.0)
    runtime_control_parallel_ms = float(runtime_control.get("parallel_total_ms") or 0.0)
    qa_qq_match_total_ms = float(
        runtime_control.get("qa_qq_match_total_ms")
        or runtime_control.get("qa_qq_match_ms")
        or 0.0
    )
    qa_qq_match_local_signal_ms = float(runtime_control.get("qa_qq_match_local_signal_ms") or 0.0)
    qa_qq_match_model_call_ms = float(runtime_control.get("qa_qq_match_model_call_ms") or 0.0)
    llm_primary_call_ms = float(unified_fc.get("llm_primary_call_ms") or 0.0)
    llm_recovery_retry_ms = float(unified_fc.get("llm_recovery_retry_ms") or 0.0)
    unified_fc_input_prepare_ms = float(unified_fc.get("input_prepare_ms") or 0.0)
    concurrent_prepare_ms = float(unified_fc.get("concurrent_prepare_ms") or 0.0)
    system_prompt_build_ms = float(unified_fc.get("system_prompt_build_ms") or 0.0)
    memory_prepare_ms = float(unified_fc.get("memory_prepare_ms") or 0.0)
    result_normalize_ms = float(unified_fc.get("result_normalize_ms") or 0.0)
    provider_overhead_ms = max(llm_primary_call_ms - llm_total_latency_ms, 0.0)
    pre_llm_overhead_ms = max(answer_agent_unified_fc_ms - runtime_control_parallel_ms - llm_primary_call_ms, 0.0)

    outside_answer_agent_ms = max(total_latency_ms - answer_agent_run_ms, 0.0)
    request_overhead_ms = local_stage_total_ms + request_log_ms
    main_flow_other_ms = max(outside_answer_agent_ms - request_overhead_ms, 0.0)

    answer_agent_local_ms = max(answer_agent_run_ms - answer_agent_unified_fc_ms, 0.0)
    answer_agent_local_known_ms = (
        float(answer_agent_timing.get("input_prepare_ms") or 0.0)
        + float(answer_agent_timing.get("user_prompt_prepare_ms") or 0.0)
        + float(answer_agent_timing.get("identity_meta_precheck_ms") or 0.0)
        + float(answer_agent_timing.get("proactive_generation_ms") or 0.0)
        + float(answer_agent_timing.get("payload_load_ms") or 0.0)
        + float(answer_agent_timing.get("strict_qa_load_ms") or 0.0)
        + float(answer_agent_timing.get("sell_point_load_ms") or 0.0)
        + float(answer_agent_timing.get("cached_industry_load_ms") or 0.0)
        + float(answer_agent_timing.get("unified_input_build_ms") or 0.0)
        + float(answer_agent_timing.get("result_transform_ms") or 0.0)
    )
    answer_agent_local_other_ms = max(answer_agent_local_ms - answer_agent_local_known_ms, 0.0)

    answer_agent_non_runtime_llm_ms = max(
        answer_agent_run_ms - runtime_control_parallel_ms - llm_total_latency_ms,
        0.0,
    )
    unified_fc_non_runtime_llm_ms = max(
        answer_agent_unified_fc_ms - runtime_control_parallel_ms - llm_total_latency_ms,
        0.0,
    )
    concurrent_prepare_non_runtime_ms = max(concurrent_prepare_ms - runtime_control_parallel_ms, 0.0)
    llm_non_stream_overhead_ms = max(
        llm_primary_call_ms + llm_recovery_retry_ms - llm_total_latency_ms,
        0.0,
    )
    unified_fc_non_runtime_known_ms = (
        unified_fc_input_prepare_ms
        + concurrent_prepare_non_runtime_ms
        + system_prompt_build_ms
        + memory_prepare_ms
        + llm_non_stream_overhead_ms
        + result_normalize_ms
    )
    unified_fc_other_ms = max(
        unified_fc_non_runtime_llm_ms - unified_fc_non_runtime_known_ms,
        0.0,
    )
    other_overhead_ms = max(
        total_latency_ms
        - local_stage_total_ms
        - request_log_ms
        - answer_agent_input_prepare_ms
        - runtime_control_parallel_ms
        - llm_total_latency_ms
        - provider_overhead_ms
        - pre_llm_overhead_ms,
        0.0,
    )

    return {
        "unit": "ms",
        "summary": {
            "total_latency_ms": round_timing_ms(total_latency_ms),
            "request_overhead_ms": round_timing_ms(request_overhead_ms),
            "answer_agent_total_ms": round_timing_ms(answer_agent_run_ms),
            "outside_answer_agent_ms": round_timing_ms(outside_answer_agent_ms),
            "answer_agent_non_runtime_llm_ms": round_timing_ms(answer_agent_non_runtime_llm_ms),
            "answer_agent_input_prepare_ms": round_timing_ms(answer_agent_input_prepare_ms),
            "runtime_control_parallel_ms": round_timing_ms(runtime_control_parallel_ms),
            "qa_qq_match_local_signal_ms": round_timing_ms(qa_qq_match_local_signal_ms),
            "qa_qq_match_model_call_ms": round_timing_ms(qa_qq_match_model_call_ms),
            "qa_qq_match_total_ms": round_timing_ms(qa_qq_match_total_ms),
            "qa_qq_match_ms": round_timing_ms(qa_qq_match_total_ms),
            "llm_total_latency_ms": round_timing_ms(llm_total_latency_ms),
            "provider_overhead_ms": round_timing_ms(provider_overhead_ms),
            "pre_llm_overhead_ms": round_timing_ms(pre_llm_overhead_ms),
            "other_overhead_ms": round_timing_ms(other_overhead_ms),
        },
        "details": {
            "request": {
                "request_log_ms": round_timing_ms(request_log_ms),
                "request_preprocess_ms": round_timing_ms(request_preprocess_ms),
                "industry_parse_ms": round_timing_ms(industry_parse_ms),
                "cache_validate_ms": round_timing_ms(cache_validate_ms),
                "answer_agent_construct_ms": round_timing_ms(answer_agent_construct_ms),
                "result_mapping_ms": round_timing_ms(result_mapping_ms),
                "outside_answer_agent_ms": round_timing_ms(outside_answer_agent_ms),
                "main_flow_other_ms": round_timing_ms(main_flow_other_ms),
            },
            "answer_agent": {
                **answer_agent_details,
                "answer_agent_local_ms": round_timing_ms(answer_agent_local_ms),
                "answer_agent_local_other_ms": round_timing_ms(answer_agent_local_other_ms),
                "answer_agent_non_runtime_llm_ms": round_timing_ms(answer_agent_non_runtime_llm_ms),
            },
            "unified_fc": {
                **unified_fc,
                "unified_fc_non_runtime_llm_ms": round_timing_ms(unified_fc_non_runtime_llm_ms),
                "concurrent_prepare_non_runtime_ms": round_timing_ms(concurrent_prepare_non_runtime_ms),
                "llm_non_stream_overhead_ms": round_timing_ms(llm_non_stream_overhead_ms),
                "unified_fc_other_ms": round_timing_ms(unified_fc_other_ms),
                "provider_overhead_ms": round_timing_ms(provider_overhead_ms),
                "llm_stream_latency_ms": round_timing_ms(llm_total_latency_ms),
            },
            "runtime_control": runtime_control,
        },
    }


def build_combined_answer_agent_timing_metrics(
    *,
    answer_agent_timing: Dict[str, Any],
    total_ms: float,
    extra_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """统一拼装行业 AnswerAgent 的 timing_metrics 结构。"""
    normalized_agent_timing = {
        key: round_timing_ms(value)
        for key, value in build_default_answer_agent_timing_metrics().items()
    }
    for key, value in (answer_agent_timing or {}).items():
        normalized_agent_timing[key] = round_timing_ms(value)
    normalized_agent_timing["total_ms"] = round_timing_ms(total_ms)

    combined: Dict[str, Any] = {
        "answer_agent_timing": normalized_agent_timing,
    }
    if isinstance(extra_metrics, dict):
        for key, value in extra_metrics.items():
            if key == "unit":
                continue
            combined[key] = value
    return combined


def build_standard_answer_agent_result(
    *,
    result_type: str,
    intent: str,
    answer: str = "",
    location: str = "",
    result_class: str = "",
    is_rewrite_fallback: bool = False,
    runtime_controls: Optional[Dict[str, Any]] = None,
    llm_metrics: Optional[Dict[str, Any]] = None,
    timing_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """统一行业 AnswerAgent 对外返回结构，确保关键字段始终存在。"""
    return {
        "type": str(result_type or "").strip(),
        "intent": str(intent or "").strip(),
        "class": str(result_class or "").strip(),
        "answer": str(answer or ""),
        "location": str(location or ""),
        "is_rewrite_fallback": bool(is_rewrite_fallback),
        "runtime_controls": runtime_controls if isinstance(runtime_controls, dict) else {},
        "llm_metrics": llm_metrics if isinstance(llm_metrics, dict) else {},
        "timing_metrics": timing_metrics if isinstance(timing_metrics, dict) else {},
    }
def map_answer_type_for_api(*, intent: Any) -> str:
    """按 prompt 返回的 intent 映射 API 对外 type。"""
    intent_text = str(intent or "").strip()

    if intent_text == "主动提问":
        return "主动提问"
    if intent_text in {"点位问题", "点位"}:
        return "点位"
    if intent_text == "闲聊":
        return "闲聊"
    if intent_text in {"竞品", "竞品咨询"}:
        return "竞品"
    if intent_text == "其他":
        return "其他"
    if intent_text in {"产品咨询", "价格咨询"}:
        return "产品咨询"
    return ""


def resolve_upload_target_name(raw_target_name: Optional[str], source_dir: Optional[str] = None) -> str:
    if raw_target_name:
        normalized_target_name = os.path.normpath(raw_target_name)
        target_name = os.path.basename(normalized_target_name)
        if normalized_target_name != target_name or target_name in {"", ".", ".."}:
            raise ValueError("target_directory_name must be a plain directory name")
        return target_name

    if source_dir:
        target_name = os.path.basename(os.path.normpath(source_dir))
        if target_name and target_name not in {".", ".."}:
            return target_name

    raise ValueError("failed to resolve target directory name")


def resolve_upload_target_file_name(raw_file_name: Optional[str]) -> str:
    if not raw_file_name:
        raise ValueError("target_file_name must be provided")
    normalized_file_name = os.path.normpath(raw_file_name)
    file_name = os.path.basename(normalized_file_name)
    if normalized_file_name != file_name or file_name in {"", ".", ".."}:
        raise ValueError("target_file_name must be a plain file name")
    return file_name


def write_cache_file(
    *,
    body: bytes,
    cache_root: str,
    directory_name: str,
    target_file_name: str,
    source_label: str,
) -> ApiResponse:
    if not body:
        return ApiResponse(
            code=500,
            msg="Empty upload body",
            err_details="single file upload body must not be empty",
            data={"uploaded": False, "directory_name": directory_name, "target_file_name": target_file_name},
        )

    cache_root = os.path.abspath(os.path.expanduser(cache_root))
    try:
        os.makedirs(cache_root, exist_ok=True)
    except Exception as exc:
        return ApiResponse(
            code=500,
            msg="Failed to prepare cache root",
            err_details=str(exc),
            data={"uploaded": False, "cache_root": cache_root},
        )

    target_dir = os.path.abspath(os.path.join(cache_root, directory_name))
    if os.path.commonpath([cache_root, target_dir]) != cache_root:
        return ApiResponse(
            code=500,
            msg="Invalid target directory path",
            err_details="target directory must be inside cache_root",
            data={"uploaded": False, "cache_root": cache_root, "directory_name": directory_name},
        )
    if not os.path.isdir(target_dir):
        return ApiResponse(
            code=500,
            msg="Target directory not found",
            err_details=f"target scope directory does not exist: {target_dir}",
            data={"uploaded": False, "target_dir": target_dir},
        )

    target_file = os.path.abspath(os.path.join(target_dir, target_file_name))
    if os.path.commonpath([target_dir, target_file]) != target_dir:
        return ApiResponse(
            code=500,
            msg="Invalid target file path",
            err_details="target file must be inside target scope directory",
            data={"uploaded": False, "target_dir": target_dir, "target_file_name": target_file_name},
        )

    tmp_file = os.path.join(target_dir, f".upload_tmp_{target_file_name}_{uuid.uuid4().hex}")
    action = "replaced" if os.path.exists(target_file) else "created"
    try:
        with open(tmp_file, "wb") as f:
            f.write(body)
        os.replace(tmp_file, target_file)
        invalidate_cache_json(target_file)
    except Exception as exc:
        logger.error("[upload] single file upload failed: %s", str(exc))
        logger.error("[upload] traceback: %s", traceback.format_exc())
        if os.path.exists(tmp_file):
            os.remove(tmp_file)
        return ApiResponse(
            code=500,
            msg="Failed to upload file",
            err_details=str(exc),
            data={
                "uploaded": False,
                "directory_name": directory_name,
                "target_file_name": target_file_name,
                "target_file": target_file,
                "cache_root": cache_root,
            },
        )

    return ApiResponse(
        code=0,
        msg="",
        err_details="",
        data={
            "uploaded": True,
            "action": action,
            "directory_name": directory_name,
            "target_file_name": target_file_name,
            "target_file": target_file,
            "cache_root": cache_root,
            "source_dir": source_label,
            "bytes": len(body),
        },
    )


def replace_cache_directory(
    *,
    source_dir: str,
    cache_root: str,
    target_name: str,
    source_label: str,
) -> ApiResponse:
    if not os.path.exists(source_dir):
        return ApiResponse(
            code=500,
            msg="Source directory not found",
            err_details=f"source_dir={source_label} not found",
            data={"uploaded": False, "source_dir": source_label},
        )

    if not os.path.isdir(source_dir):
        return ApiResponse(
            code=500,
            msg="Source path is not a directory",
            err_details=f"source_dir={source_label} is not a directory",
            data={"uploaded": False, "source_dir": source_label},
        )

    try:
        os.makedirs(cache_root, exist_ok=True)
    except Exception as exc:
        return ApiResponse(
            code=500,
            msg="Failed to prepare cache root",
            err_details=str(exc),
            data={"uploaded": False, "cache_root": cache_root},
        )

    target_dir = os.path.abspath(os.path.join(cache_root, target_name))
    if os.path.commonpath([cache_root, target_dir]) != cache_root:
        return ApiResponse(
            code=500,
            msg="Invalid target directory path",
            err_details="target directory must be inside cache_root",
            data={"uploaded": False, "cache_root": cache_root, "target_directory_name": target_name},
        )

    if os.path.exists(target_dir) and not os.path.isdir(target_dir):
        return ApiResponse(
            code=500,
            msg="Target path exists but is not a directory",
            err_details=f"target_dir={target_dir} is not a directory",
            data={"uploaded": False, "target_dir": target_dir},
        )

    source_real = os.path.realpath(source_dir)
    target_real = os.path.realpath(target_dir)
    if source_real == target_real:
        return ApiResponse(
            code=0,
            msg="Source directory is already the target cache directory",
            err_details="",
            data={
                "uploaded": True,
                "action": "skipped",
                "directory_name": target_name,
                "source_dir": source_label,
                "target_dir": target_dir,
                "cache_root": cache_root,
            },
        )

    tmp_dir = os.path.join(cache_root, f".upload_tmp_{target_name}_{uuid.uuid4().hex}")
    backup_dir = ""
    action = "created"

    try:
        shutil.copytree(source_dir, tmp_dir)
        if os.path.exists(target_dir):
            action = "replaced"
            backup_dir = os.path.join(cache_root, f".upload_backup_{target_name}_{uuid.uuid4().hex}")
            os.replace(target_dir, backup_dir)
        os.replace(tmp_dir, target_dir)
        invalidate_cache_tree(target_dir)
        if backup_dir and os.path.exists(backup_dir):
            shutil.rmtree(backup_dir)
    except Exception as exc:
        logger.error("[upload] failed: %s", str(exc))
        logger.error("[upload] traceback: %s", traceback.format_exc())
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)
        if backup_dir and os.path.exists(backup_dir) and not os.path.exists(target_dir):
            os.replace(backup_dir, target_dir)
        return ApiResponse(
            code=500,
            msg="Failed to upload directory",
            err_details=str(exc),
            data={
                "uploaded": False,
                "directory_name": target_name,
                "source_dir": source_label,
                "target_dir": target_dir,
                "cache_root": cache_root,
            },
        )

    return ApiResponse(
        code=0,
        msg="",
        err_details="",
        data={
            "uploaded": True,
            "action": action,
            "directory_name": target_name,
            "source_dir": source_label,
            "target_dir": target_dir,
            "cache_root": cache_root,
        },
    )


__all__ = [
    "build_combined_answer_agent_timing_metrics",
    "build_default_answer_agent_timing_metrics",
    "build_answer_timing_metrics",
    "build_effective_messages",
    "build_standard_answer_agent_result",
    "elapsed_ms_since",
    "format_question_preview",
    "format_timing_overview_for_log",
    "map_answer_type_for_api",
    "replace_cache_directory",
    "resolve_upload_target_file_name",
    "resolve_upload_target_name",
    "safe_json_preview",
    "write_cache_file",
]
