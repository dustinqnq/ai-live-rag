from __future__ import annotations

"""common.utils 对外统一导出。

采用懒加载，避免导入包时执行高成本或强依赖模块。
"""

from importlib import import_module
from typing import Any


_EXPORTS = {
    "getVisionProxySetting": ("common.utils.fetch_api", "getVisionProxySetting"),
    "getRedisSetting": ("common.utils.fetch_api", "getRedisSetting"),
    "getAnswerSetting": ("common.utils.fetch_api", "getAnswerSetting"),
    "verify_cache_integrity": ("common.utils.cache_integrity", "verify_cache_integrity"),
    "_get_cache_root": ("common.utils.cache_utils", "_get_cache_root"),
    "log_answer_event": ("common.utils.answer_log", "log_answer_event"),
    "log_answer_request_params": ("common.utils.answer_log", "log_answer_request_params"),
    "log_construct_cache_input": ("common.utils.cache_utils", "log_construct_cache_input"),
    "log_construct_cache_event": ("common.utils.cache_utils", "log_construct_cache_event"),
    "extract_industry_from_payload": ("common.utils.cache_metadata", "extract_industry_from_payload"),
    "extract_scope_id_from_payload": ("common.utils.cache_metadata", "extract_scope_id_from_payload"),
    "resolve_cache_industry": ("common.utils.cache_metadata", "resolve_cache_industry"),
    "sync_cache_metadata": ("common.utils.cache_metadata", "sync_cache_metadata"),
    "sync_cache_metadata_with_report": ("common.utils.cache_metadata", "sync_cache_metadata_with_report"),
    "normalize_industry_for_storage": ("common.utils.industry", "normalize_industry_for_storage"),
    "normalize_construct_cache_industry": ("common.utils.industry", "normalize_construct_cache_industry"),
    "resolve_agent_industry": ("common.utils.industry", "resolve_agent_industry"),
    "resolve_construct_cache_requested_industry": ("common.utils.industry", "resolve_construct_cache_requested_industry"),
    "resolve_live_context_for_answer": ("common.utils.live_context", "resolve_live_context_for_answer"),
    "MarketingAssetExtractorMixin": ("common.utils.marketing_asset_extractor", "MarketingAssetExtractorMixin"),
    "build_answer_timing_metrics": ("common.utils.api_helpers", "build_answer_timing_metrics"),
    "build_combined_answer_agent_timing_metrics": ("common.utils.api_helpers", "build_combined_answer_agent_timing_metrics"),
    "build_default_answer_agent_timing_metrics": ("common.utils.api_helpers", "build_default_answer_agent_timing_metrics"),
    "build_effective_messages": ("common.utils.api_helpers", "build_effective_messages"),
    "build_standard_answer_agent_result": ("common.utils.api_helpers", "build_standard_answer_agent_result"),
    "elapsed_ms_since": ("common.utils.api_helpers", "elapsed_ms_since"),
    "format_question_preview": ("common.utils.api_helpers", "format_question_preview"),
    "format_timing_overview_for_log": ("common.utils.api_helpers", "format_timing_overview_for_log"),
    "map_answer_type_for_api": ("common.utils.api_helpers", "map_answer_type_for_api"),
    "normalize_location_result_name": ("common.utils.api_helpers", "normalize_location_result_name"),
    "reconcile_empty_intent_location_result": ("common.utils.api_helpers", "reconcile_empty_intent_location_result"),
    "replace_cache_directory": ("common.utils.api_helpers", "replace_cache_directory"),
    "resolve_upload_target_file_name": ("common.utils.api_helpers", "resolve_upload_target_file_name"),
    "resolve_upload_target_name": ("common.utils.api_helpers", "resolve_upload_target_name"),
    "safe_json_preview": ("common.utils.api_helpers", "safe_json_preview"),
    "write_cache_file": ("common.utils.api_helpers", "write_cache_file"),
    "sanitize_user_nick_name": ("common.utils.request_preprocess", "sanitize_user_nick_name"),
    "build_user_nickname_profile": ("common.utils.request_preprocess", "build_user_nickname_profile"),
    "normalize_reply_user_anchor": ("common.utils.request_preprocess", "normalize_reply_user_anchor"),
    "apply_nick_name_to_user_messages": ("common.utils.request_preprocess", "apply_nick_name_to_user_messages"),
    "_get_redis": ("common.utils.redis_utils", "_get_redis"),
    "CONSTRUCT_JOB_NAMESPACE": ("common.utils.redis_utils", "CONSTRUCT_JOB_NAMESPACE"),
    "ORALIZE_JOB_NAMESPACE": ("common.utils.redis_utils", "ORALIZE_JOB_NAMESPACE"),
    "SCRIPT_GENERATION_JOB_NAMESPACE": ("common.utils.redis_utils", "SCRIPT_GENERATION_JOB_NAMESPACE"),
    "_set_job_status_redis": ("common.utils.redis_utils", "_set_job_status_redis"),
    "_set_job_status_redis_with_meta": ("common.utils.redis_utils", "_set_job_status_redis_with_meta"),
    "_set_job_callback_status_redis": ("common.utils.redis_utils", "_set_job_callback_status_redis"),
    "_get_job_status_redis": ("common.utils.redis_utils", "_get_job_status_redis"),
}


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(name)
    module_name, attr_name = _EXPORTS[name]
    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))


__all__ = list(_EXPORTS.keys())
