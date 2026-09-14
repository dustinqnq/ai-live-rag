from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from typing import Any, Dict, List, Optional
import asyncio
import inspect
import tarfile
import io
import os
import logging
import traceback
import time
import json
import shutil
import uuid
import industries
from common.models import (
    ApiResponse,
    AnswerRequest,
    ConstructCacheRequest,
    DownloadRequest,
    ScriptInterruptRequest,
    ScriptGenerateRequest,
    UploadRequest,
    UpdateCacheRequest,
    OralizeRequest,
)
from common.factory import IndustryFactory
from common.llm_gateway.langfuse_config import configure_langfuse_env
from common.llm_gateway.langfuse_trace import create_langfuse_trace_id
from common.llm_gateway.memory_manager import MemoryManager
from common.llm_gateway.unified_client import DEFAULT_ANSWER_MODEL, MODEL_VENDOR_MAP, UnifiedClient, normalize_model_name
from common.service import start_construct_cache_job, start_oralize_job, start_update_cache_job
from common.service.qa_qq_match_service import (
    _extract_json_object as extract_qa_qq_match_json_object,
    _extract_text_from_response as extract_qa_qq_match_text_from_response,
    infer_local_strong_signal_matches,
    map_matched_indices_to_source_indices,
    merge_unique_indices,
    normalize_matched_indices,
    DEFAULT_QA_QQ_MATCH_MAX_COUNT,
)
from common.service.proactive_question_service import generate_proactive_question_reply
from common.utils import (
    ORALIZE_JOB_NAMESPACE,
    SCRIPT_GENERATION_JOB_NAMESPACE,
    verify_cache_integrity,
    _get_cache_root,
    _get_job_status_redis,
    log_construct_cache_input,
    extract_scope_id_from_payload,
    normalize_industry_for_storage,
    resolve_agent_industry,
    resolve_cache_industry,
    sanitize_user_nick_name,
    sync_cache_metadata_with_report,
    log_answer_event as _answer_log,
    log_answer_request_params,
    resolve_construct_cache_requested_industry,
    build_effective_messages,
    safe_json_preview,
    format_question_preview,
    elapsed_ms_since,
    build_answer_timing_metrics,
    map_answer_type_for_api,
    reconcile_empty_intent_location_result,
    format_timing_overview_for_log,
    resolve_upload_target_name,
    resolve_upload_target_file_name,
    replace_cache_directory,
    write_cache_file,
)
from common.utils.cache_metadata import load_cache_industry_doc
from common.utils.cache_file_cache import load_cache_json, preload_cache_json_tree
from common.utils.goods_matcher import (
    extract_model_matched_goods_from_result,
    resolve_answer_matched_goods,
    sanitize_non_product_runtime_goods,
    select_answer_matched_goods,
)
from common.utils.industry import AUTOMOTIVE_INDUSTRY, DEFAULT_INDUSTRY
from common.utils.detect_risk import oralize_with_risk_handling
from voxRefine.vox_pipeline import VoxPipeline
from scriptDesign import (
    ScriptGenerationPipeline,
    interrupt_script_generate_job,
    reconcile_interrupted_script_generate_jobs,
    start_script_generate_job,
)
from scriptDesign.script_generate_state_helpers import build_script_generate_state_data

configure_langfuse_env()


# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(title="AI Live RAG – Multi-Industry Service")
vox_pipeline = VoxPipeline()
script_generation_pipeline = ScriptGenerationPipeline()


@app.exception_handler(RequestValidationError)
async def handle_request_validation_error(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    if request.url.path != "/script_generate_async":
        return await request_validation_exception_handler(request, exc)

    error_details = [
        {
            "type": error.get("type", ""),
            "loc": error.get("loc", ()),
            "msg": error.get("msg", ""),
        }
        for error in exc.errors()
    ]
    response = ApiResponse(
        code=422,
        msg="Request validation failed",
        err_details=json.dumps(error_details, ensure_ascii=False),
        data=None,
    )
    return JSONResponse(status_code=422, content=jsonable_encoder(response))


def _cache_json_preload_enabled() -> bool:
    value = os.getenv("CACHE_JSON_PRELOAD_ON_STARTUP", "1").strip().lower()
    return value not in {"0", "false", "off", "no"}


def _format_bytes_for_log(value: Any) -> str:
    try:
        size = float(value)
    except (TypeError, ValueError):
        return "unknown"
    if size <= 0:
        return "unknown"
    units = ("B", "KB", "MB", "GB", "TB")
    idx = 0
    while size >= 1024 and idx < len(units) - 1:
        size /= 1024
        idx += 1
    return f"{size:.2f}{units[idx]}"


def _cache_json_worker_count_for_log() -> int:
    for name in ("CACHE_JSON_WORKER_COUNT", "WORKERS", "WEB_CONCURRENCY"):
        try:
            value = int(str(os.getenv(name, "")).strip())
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return 1


def _log_cache_json_preload_stats(stats: Dict[str, Any]) -> None:
    worker_count = _cache_json_worker_count_for_log()
    cached_bytes = int(stats.get("cached_bytes") or 0)
    all_worker_estimated_bytes = cached_bytes * worker_count
    system_available_bytes = int(stats.get("system_mem_available_bytes") or 0)
    logger.info(
        "[cache_json_preload] completed: pid=%s cache_root=%s attempted=%s loaded=%s failed=%s "
        "cached_entries=%s cached_memory=%s max_per_worker=%s usage=%s%% "
        "process_rss=%s system_available=%s system_total=%s worker_count=%s "
        "estimated_all_workers_cache=%s elapsed_ms=%s failed_paths=%s",
        os.getpid(),
        stats.get("cache_root"),
        stats.get("attempted"),
        stats.get("loaded"),
        stats.get("failed"),
        stats.get("cached_entries"),
        _format_bytes_for_log(cached_bytes),
        _format_bytes_for_log(stats.get("max_bytes")),
        stats.get("usage_percent"),
        _format_bytes_for_log(stats.get("process_rss_bytes")),
        _format_bytes_for_log(system_available_bytes),
        _format_bytes_for_log(stats.get("system_mem_total_bytes")),
        worker_count,
        _format_bytes_for_log(all_worker_estimated_bytes),
        stats.get("elapsed_ms"),
        stats.get("failed_paths"),
    )
    if stats.get("limit_reached"):
        logger.warning(
            "[cache_json_preload] 当前 worker 的 JSON 缓存已接近/达到上限，或预热期间发生 LRU 淘汰。"
            " cached_memory=%s max_per_worker=%s usage=%s%% evicted_entries=%s evicted_bytes=%s "
            "rejected_too_large=%s rejected_bytes=%s system_available=%s。"
            "如果线上持续出现该日志，说明 /nas/.cache 数据量已接近当前机器承载边界，"
            "建议增加机器内存、降低 WORKERS，或调大 CACHE_JSON_MAX_BYTES。",
            _format_bytes_for_log(cached_bytes),
            _format_bytes_for_log(stats.get("max_bytes")),
            stats.get("usage_percent"),
            stats.get("evicted_entries"),
            _format_bytes_for_log(stats.get("evicted_bytes")),
            stats.get("rejected_too_large"),
            _format_bytes_for_log(stats.get("rejected_too_large_bytes")),
            _format_bytes_for_log(system_available_bytes),
        )
    if system_available_bytes and all_worker_estimated_bytes and system_available_bytes < all_worker_estimated_bytes:
        logger.warning(
            "[cache_json_preload] 机器剩余可用内存低于按 worker_count 估算的 JSON 缓存总占用。"
            " system_available=%s estimated_all_workers_cache=%s worker_count=%s。"
            "建议增加机器内存或降低 WORKERS。",
            _format_bytes_for_log(system_available_bytes),
            _format_bytes_for_log(all_worker_estimated_bytes),
            worker_count,
        )


@app.on_event("startup")
async def _preload_cache_json_on_startup() -> None:
    """启动后后台预热 cache JSON，降低 /nas/.cache 偶发慢读对首轮回复的影响。"""

    if not _cache_json_preload_enabled():
        logger.info("[cache_json_preload] disabled by CACHE_JSON_PRELOAD_ON_STARTUP")
        return

    cache_root = _get_cache_root()

    async def _run_preload() -> None:
        try:
            stats = await asyncio.to_thread(preload_cache_json_tree, cache_root)
            _log_cache_json_preload_stats(stats)
        except Exception as exc:
            logger.warning("[cache_json_preload] failed: %s", exc)

    # 不阻塞 FastAPI 启动；请求先到时仍会走懒加载缓存。
    asyncio.create_task(_run_preload())


@app.on_event("shutdown")
async def _close_llm_clients_on_shutdown() -> None:
    await UnifiedClient.aclose_shared_providers()


@app.on_event("startup")
async def reconcile_script_generation_jobs_on_startup() -> None:
    reconciled_count = await reconcile_interrupted_script_generate_jobs()
    if reconciled_count:
        logger.warning(
            "Script generation startup reconciliation marked %s stale job(s) as interrupted",
            reconciled_count,
        )


def _extract_qa_match_debug_context(user_prompt: str) -> Dict[str, Any]:
    """从 QQ 调试 user_prompt 中还原本地强信号所需的最小上下文。"""
    try:
        payload = json.loads(user_prompt)
    except json.JSONDecodeError:
        return {"last_user_comment": "", "qa_questions": []}
    if not isinstance(payload, dict):
        return {"last_user_comment": "", "qa_questions": []}

    qa_questions: List[Dict[str, Any]] = []
    raw_questions = payload.get("qa_questions")
    if isinstance(raw_questions, list):
        for fallback_index, item in enumerate(raw_questions, start=1):
            if not isinstance(item, dict):
                continue
            question = str(item.get("q") or item.get("question") or "").strip()
            if not question:
                continue
            try:
                source_index = int(item.get("index") or item.get("source_index") or fallback_index)
            except (TypeError, ValueError):
                source_index = fallback_index
            qa_questions.append(
                {
                    "index": source_index,
                    "q": question,
                    "source_index": source_index,
                }
            )
    return {
        "last_user_comment": str(payload.get("last_user_comment") or "").strip(),
        "qa_questions": qa_questions,
    }


def _drop_automotive_only_construct_fields(payload: Dict[str, Any]) -> None:
    """非汽车行业构建缓存时，丢弃汽车专属入参，避免进入缓存元数据。"""
    payload.pop("car_series_specs", None)
    payload.pop("car_series_specs_db", None)
    nested_payload = payload.get("payload")
    if isinstance(nested_payload, dict):
        nested_payload.pop("car_series_specs", None)
        nested_payload.pop("car_series_specs_db", None)


def _drop_deprecated_construct_fields(payload: Dict[str, Any]) -> None:
    """清理已废弃的构建入参，避免继续进入缓存元数据或后台任务。"""
    payload.pop("industry_knowledge", None)
    payload.pop("industry_knowledge_db", None)
    nested_payload = payload.get("payload")
    if isinstance(nested_payload, dict):
        nested_payload.pop("industry_knowledge", None)
        nested_payload.pop("industry_knowledge_db", None)


@app.get("/", tags=["health"], response_model=ApiResponse)
@app.get("/health", tags=["health"], response_model=ApiResponse)
async def health_check() -> ApiResponse:
    """基础健康检查端点，用于存活性和就绪性检查。"""
    return ApiResponse(
        code=0,
        msg="",
        err_details="",
        data={"status": "ok"},
    )


@app.get("/debug/vars", tags=["health"], response_model=ApiResponse)
async def debug_vars() -> ApiResponse:
    """
    轻量级调试/变量端点，用于满足K8s探针检查。

    可以在需要时扩展此端点以包含实际的调试信息。
    """
    return ApiResponse(
        code=0,
        msg="",
        err_details="",
        data={
            "status": "ok",
            "service": "ai-live-rag",
        },
    )


@app.post("/debug/qq-match/send", tags=["debug"], response_model=ApiResponse)
async def debug_qq_match_send(request: Request) -> ApiResponse:
    """前端 QQ 匹配调试专用：在常驻 FastAPI 进程内调用 UnifiedClient。"""
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("request body must be a JSON object")
        llm_request = body.get("llm_request")
        if not isinstance(llm_request, dict):
            raise ValueError("missing llm_request")

        model = normalize_model_name(str(llm_request.get("model") or "").strip())
        system_prompt = str(llm_request.get("system_prompt") or "").strip()
        user_prompt = str(llm_request.get("user_prompt") or "").strip()
        if not user_prompt:
            raise ValueError("llm_request.user_prompt must not be empty")

        max_tokens = max(16, min(int(llm_request.get("max_tokens") or 128), 1024))
        temperature_raw = llm_request.get("temperature")
        top_p_raw = llm_request.get("top_p")
        response_format = llm_request.get("response_format")
        request_timeout_seconds = llm_request.get("request_timeout_seconds")
        if request_timeout_seconds is None:
            timeout_ms = body.get("timeout_ms")
            request_timeout_seconds = max(1, int(float(timeout_ms) / 1000)) if timeout_ms else None
        max_index = int(body.get("max_index") or 10000)
        debug_context = _extract_qa_match_debug_context(user_prompt)
        debug_qa_questions = debug_context.get("qa_questions") or []
        debug_last_user_comment = debug_context.get("last_user_comment") or ""
        local_started = time.perf_counter()
        local_strong_indices: List[int] = []
        local_meta: Dict[str, Any] = {}
        if debug_last_user_comment and debug_qa_questions:
            local_strong_indices, local_meta = infer_local_strong_signal_matches(
                last_user_comment=debug_last_user_comment,
                qa_questions=debug_qa_questions,
                max_count=DEFAULT_QA_QQ_MATCH_MAX_COUNT,
            )
        local_signal_latency_ms = (time.perf_counter() - local_started) * 1000.0

        memory = MemoryManager(system_prompt=system_prompt or None, stateful=False)
        client = UnifiedClient()
        call_started = time.perf_counter()
        response = await client.send_prompt(
            memory_manager=memory,
            user_prompt=user_prompt,
            model=model,
            temperature=float(temperature_raw) if temperature_raw is not None else 0.0,
            max_tokens=max_tokens,
            top_p=float(top_p_raw) if top_p_raw is not None else None,
            response_format=response_format if isinstance(response_format, dict) else None,
            request_timeout_seconds=(
                float(request_timeout_seconds) if request_timeout_seconds is not None else None
            ),
        )
        model_call_latency_ms = (time.perf_counter() - call_started) * 1000.0
        raw_content = extract_qa_qq_match_text_from_response(response)
        parsed = extract_qa_qq_match_json_object(raw_content)
        model_matched_indices = normalize_matched_indices(
            parsed.get("matched_indices") or parsed.get("indices") or parsed.get("matched") or parsed.get("ids"),
            max_index=max_index,
            max_count=DEFAULT_QA_QQ_MATCH_MAX_COUNT,
        )
        model_matched_source_indices = (
            map_matched_indices_to_source_indices(debug_qa_questions, model_matched_indices)
            if debug_qa_questions
            else model_matched_indices
        )
        matched_indices = merge_unique_indices(
            local_strong_indices,
            model_matched_source_indices,
            max_count=DEFAULT_QA_QQ_MATCH_MAX_COUNT,
        )

        return ApiResponse(
            code=0,
            msg="",
            err_details="",
            data={
                "model": model,
                "provider": MODEL_VENDOR_MAP.get(model, ""),
                "matched_indices": matched_indices,
                "matched_source_indices": matched_indices,
                "matched_count": len(matched_indices),
                "match_source": "local_strong_plus_model",
                "local_strong_indices": local_strong_indices,
                "local_strong_count": len(local_strong_indices),
                "model_matched_indices": model_matched_indices,
                "model_matched_source_indices": model_matched_source_indices,
                "model_matched_count": len(model_matched_source_indices),
                "local_signal_latency_ms": round(local_signal_latency_ms, 2),
                **local_meta,
                "parsed": parsed,
                "raw_content": raw_content,
                "response": response,
                "model_call_latency_ms": round(model_call_latency_ms, 2),
                "outbound_llm_request": {
                    "model": model,
                    "temperature": float(temperature_raw) if temperature_raw is not None else 0.0,
                    "max_tokens": max_tokens,
                    "top_p": float(top_p_raw) if top_p_raw is not None else None,
                    "response_format": response_format if isinstance(response_format, dict) else None,
                    "request_timeout_seconds": (
                        float(request_timeout_seconds) if request_timeout_seconds is not None else None
                    ),
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt,
                },
            },
        )
    except Exception as exc:
        logger.warning("[debug_qq_match] failed: %s", exc)
        return ApiResponse(
            code=500,
            msg="debug qq match failed",
            err_details=f"{type(exc).__name__}: {exc}",
            data=None,
        )


@app.post("/debug/automotive-intent-classify/send", tags=["debug"], response_model=ApiResponse)
async def debug_automotive_intent_classify_send(request: Request) -> ApiResponse:
    """意图分类调试接口：按行业分发到对应分类器，当前仅实现 automotive。"""
    endpoint_started = time.perf_counter()
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("request body must be a JSON object")

        # industry 先做成分发字段；当前只接汽车，后续可在这里路由到其它行业分类器。
        raw_industry = body.get("industry") or AUTOMOTIVE_INDUSTRY
        industry = normalize_industry_for_storage(raw_industry)
        if industry != AUTOMOTIVE_INDUSTRY:
            return ApiResponse(
                code=400,
                msg=f"Unsupported intent classification industry: {industry}",
                err_details="only automotive intent classification is implemented currently",
                data={
                    "industry": industry,
                    "supported": False,
                    "supported_industries": [AUTOMOTIVE_INDUSTRY],
                    "total_latency_ms": round((time.perf_counter() - endpoint_started) * 1000.0, 2),
                },
            )

        question = str(body.get("question") or "").strip()
        messages = body.get("messages")
        if messages is not None and not isinstance(messages, list):
            raise ValueError("messages must be a list when provided")
        if not question and not messages:
            raise ValueError("either question or messages must be provided")

        # prompt 允许前端/人工测试时覆盖内置分类提示词，方便快速评估准确率。
        prompt = str(body.get("prompt") or "").strip()
        model = str(body.get("model") or "").strip()
        scope_id = str(body.get("scope_id") or "").strip()
        cache_root = body.get("cache_root")
        if cache_root is not None:
            cache_root = str(cache_root).strip() or None
        temperature_raw = body.get("temperature")
        max_tokens_raw = body.get("max_tokens")
        temperature = float(temperature_raw) if temperature_raw is not None else 0.0
        max_tokens = int(max_tokens_raw) if max_tokens_raw is not None else 180

        from industries.automotive.agents.agent_utils.controls import (
            AUTOMOTIVE_INTENT_LABELS,
            classify_automotive_intent_with_llm,
        )

        client = UnifiedClient()
        result = await classify_automotive_intent_with_llm(
            client=client,
            question=question,
            messages=messages,
            scope_id=scope_id,
            cache_root=cache_root,
            prompt=prompt or None,
            model=model or None,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        total_latency_ms = (time.perf_counter() - endpoint_started) * 1000.0
        # 单独返回模型调用耗时和接口总耗时，方便观察小模型分类的额外开销。
        model_call_latency_ms = float(result.get("latency_ms") or 0.0)
        logger.info(
            "[debug_intent_classify][timing] industry: %s, intent: %s, parse_success: %s, model_call_latency_ms: %.2f, total_latency_ms: %.2f",
            industry,
            result.get("intent"),
            result.get("parse_success"),
            model_call_latency_ms,
            total_latency_ms,
        )
        return ApiResponse(
            code=0,
            msg="",
            err_details="",
            data={
                "industry": industry,
                "supported": True,
                "allowed_intents": list(AUTOMOTIVE_INTENT_LABELS),
                "classification": {
                    "intent": result.get("intent"),
                },
                "parse_success": bool(result.get("parse_success")),
                "raw_text": result.get("raw_text") or "",
                "model": result.get("model") or model,
                "timing": {
                    "model_call_latency_ms": round(model_call_latency_ms, 2),
                    "total_latency_ms": round(total_latency_ms, 2),
                },
                "outbound_llm_request": {
                    "model": result.get("model") or model,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "prompt": prompt,
                    "scope_id": scope_id,
                    "cache_root": cache_root,
                    "question": question,
                    "messages_count": len(messages or []),
                },
            },
        )
    except Exception as exc:
        logger.warning("[debug_intent_classify] failed: %s", exc)
        return ApiResponse(
            code=500,
            msg="debug automotive intent classify failed",
            err_details=f"{type(exc).__name__}: {exc}",
            data={
                "total_latency_ms": round((time.perf_counter() - endpoint_started) * 1000.0, 2),
            },
        )


@app.get("/metrics", tags=["health"])
async def metrics() -> str:
    """
    最小化的指标端点，避免探针看到404错误。

    如果后续集成Prometheus，可以用真实的指标输出替换此内容。
    """
    return "ai_live_rag_up 1\n"


@app.get("/industries", tags=["info"])
async def list_industries() -> ApiResponse:
    """
    列出所有支持的行业。

    返回所有已注册的行业标识符列表。
    """
    return ApiResponse(
        code=0,
        msg="",
        err_details="",
        data={
            "industries": IndustryFactory.list_industries(),
        },
    )


@app.post("/construct_cache", response_model=ApiResponse)
async def construct_cache(req: ConstructCacheRequest) -> ApiResponse:
    """
    异步启动压缩作业。

    由于压缩操作较慢（平均超过5秒），
    此接口会立即返回一个job_id，具体状态需要通过
    /get_cache_state?job_id={job_id}轮询获取。
    
    请求参数：
        - industry: 行业标识符（必填）
        - 其他字段：各行业特定的数据载荷
    """
    requested_industry = resolve_construct_cache_requested_industry(req)
    industry = normalize_industry_for_storage(requested_industry)
    agent_industry = resolve_agent_industry(industry)

    if not IndustryFactory.is_industry_registered(agent_industry):
        return ApiResponse(
            code=500,
            msg=f"Unsupported industry: {industry}",
            err_details=f"Supported industries: {IndustryFactory.list_industries()}",
            data={
                "accepted": False,
                "job_started": False,
                "job_id": None,
                "cache_metadata": None,
                "request_error": {
                    "type": "unsupported_industry",
                    "message": f"Unsupported industry: {industry}",
                },
            },
        )

    payload = req.model_dump()
    payload["industry"] = industry
    original_params_payload = req.model_dump(exclude_unset=True)
    _drop_deprecated_construct_fields(payload)
    _drop_deprecated_construct_fields(original_params_payload)
    if industry != AUTOMOTIVE_INDUSTRY:
        _drop_automotive_only_construct_fields(payload)
        _drop_automotive_only_construct_fields(original_params_payload)
    scope_id = extract_scope_id_from_payload(payload)
    if not scope_id:
        return ApiResponse(
            code=500,
            msg="Missing required field 'scope_id'",
            err_details="construct_cache requires a non-empty scope_id to persist cache metadata",
            data={
                "accepted": False,
                "job_started": False,
                "job_id": None,
                "cache_metadata": None,
                "request_error": {
                    "type": "missing_scope_id",
                    "message": "construct_cache requires a non-empty scope_id to persist cache metadata",
                },
            },
        )

    cache_dir = os.path.join(_get_cache_root(), scope_id)
    existing_industry_doc = load_cache_industry_doc(cache_dir)
    existing_industry = ""
    if isinstance(existing_industry_doc, dict):
        existing_industry = str(existing_industry_doc.get("industry") or "").strip()
    force_full_rebuild = bool(existing_industry and existing_industry != industry)
    # 汽车缓存缺 answer_knowledge.json（schema v2 标记）即视为旧缓存，强制全量重构
    if industry == AUTOMOTIVE_INDUSTRY and not os.path.exists(
        os.path.join(cache_dir, "answer_knowledge.json")
    ):
        force_full_rebuild = True
        logger.info(
            "[construct_cache] scope_id=%s 缺 answer_knowledge.json，强制全量重构",
            scope_id,
        )

    metadata_report: Dict[str, Any]
    try:
        metadata_report = sync_cache_metadata_with_report(
            cache_dir,
            scope_id=scope_id,
            payload=payload,
            original_params_payload=original_params_payload,
            persist=industry != AUTOMOTIVE_INDUSTRY,
        )
    except Exception as exc:
        return ApiResponse(
            code=500,
            msg="Failed to sync cache metadata",
            err_details=str(exc),
            data={
                "accepted": False,
                "job_started": False,
                "job_id": None,
                "cache_metadata": None,
                "metadata_error": {
                    "type": "metadata_sync_exception",
                    "message": str(exc),
                },
            },
        )

    if not metadata_report.get("success"):
        return ApiResponse(
            code=500,
            msg="Failed to sync cache metadata",
            err_details=json.dumps(metadata_report.get("errors") or [], ensure_ascii=False),
            data={
                "accepted": False,
                "job_started": False,
                "job_id": None,
                "cache_metadata": metadata_report,
            },
        )

    log_construct_cache_input(payload)
    job_id: Optional[str] = None
    job_started = False
    job_error: Optional[Dict[str, str]] = None
    try:
        job_id = await start_construct_cache_job(
            agent_industry,
            payload,
            force_full_rebuild=force_full_rebuild,
        )
    except Exception as exc:
        job_error = {
            "type": "job_start_failed",
            "message": str(exc),
        }
    else:
        job_started = True

    return ApiResponse(
        code=0,
        msg="" if job_started else "Failed to start job",
        err_details="" if job_started else str(job_error.get("message") if job_error else ""),
        data={
            "accepted": job_started,
            "job_started": job_started,
            "job_id": job_id,
            "cache_metadata": metadata_report,
            "job_error": job_error,
        },
    )


@app.post("/update_cache", response_model=ApiResponse)
async def update_cache(req: UpdateCacheRequest) -> ApiResponse:
    """
    异步批量更新缓存：
    - 从`cache_root`下扫描缓存scope目录
    - 严格读取各scope目录中的`original_params.json`作为重建输入
    - 先删除对应scope目录
    - 再重放construct_cache入参并重建缓存

    若scope目录缺少`original_params.json`，会直接报错，
    提示调用方先执行一次完整的construct_cache重建。

    支持单个/多个scope_id更新，或`update_all=true`全量更新。
    接口立即返回job_id，进度请通过/get_cache_state轮询。
    """
    agent_industry = resolve_agent_industry(req.industry)
    if not IndustryFactory.is_industry_registered(agent_industry):
        return ApiResponse(
            code=400,
            msg=f"Unsupported industry: {req.industry}",
            err_details=f"Supported industries: {IndustryFactory.list_industries()}",
            data=None,
        )

    try:
        job_id = await start_update_cache_job(req)
    except Exception as exc:
        logger.error("[update_cache] failed: %s", str(exc))
        logger.error("[update_cache] traceback: %s", traceback.format_exc())
        return ApiResponse(
            code=500,
            msg="Failed to update cache",
            err_details=str(exc),
            data=None,
        )

    return ApiResponse(
        code=0,
        msg="",
        err_details="",
        data={"job_id": job_id},
    )


@app.get("/get_cache_state", response_model=ApiResponse)
async def get_cache_state(job_id: Optional[str] = None) -> ApiResponse:
    """
    轮询之前启动的异步作业状态（construct_cache / update_cache）。

    需要查询参数：/get_cache_state?job_id=<uuid>。
    """
    if not job_id:
        return ApiResponse(
            code=400,
            msg="Missing required query parameter 'job_id'",
            err_details="You must provide job_id as a query parameter, e.g. /get_cache_state?job_id=<uuid>",
            data=None,
        )

    # 仅从Redis读取作业状态
    try:
        job = await _get_job_status_redis(job_id)
    except Exception as exc:
        return ApiResponse(
            code=500,
            msg="Failed to read job status from Redis",
            err_details=str(exc),
            data=None,
        )

    if not job:
        # 统一返回格式（不抛HTTPException）
        return ApiResponse(
            code=404,
            msg="Job not found",
            err_details=f"job_id={job_id} not found in cache",
            data=None,
        )

    return ApiResponse(
        code=0,
        msg="",
        err_details="",
        data={"job_id": job_id, **job},
    )


@app.post("/answer", response_model=ApiResponse)
async def answer(request: Request, req: AnswerRequest) -> ApiResponse:
    """
    根据用户问题，从已构建的缓存中检索并生成回答。

    请求参数：
        - question: 单轮问题字符串（与 messages 二选一）
        - messages: 多轮消息列表[{role, content}, ...]（与 question 二选一）
        - user_nick_name: 用户昵称（字符串）
        - scope_id: 项目ID
        - proactive_trigger_reason: 主动提问触发开关（传任意非空字符串即触发；传 followup_no_reply 表示显式追问未回复场景）

    响应字段：
      - type:
          * 基于提示词返回的 intent 映射：
            - "闲聊" -> "闲聊"
            - "产品咨询"/"价格咨询" -> "产品咨询"
            - "竞品"/"竞品咨询" -> "竞品"
            - "点位问题" -> "点位"
            - "其他" -> "其他"
      - answer: 回答内容
      - location: 点位信息（如果有）
    """
    request_id = str(uuid.uuid4())[:8]
    answer_trace_id = create_langfuse_trace_id()
    start_time = time.time()
    pipeline_perf_start = time.perf_counter()
    stage_metrics: Dict[str, float] = {
        "request_log_ms": 0.0,
        "input_preprocess_ms": 0.0,
        "industry_resolve_ms": 0.0,
        "cache_integrity_ms": 0.0,
        "answer_agent_prepare_ms": 0.0,
        "answer_agent_run_ms": 0.0,
        "response_mapping_ms": 0.0,
    }
    request_log_start = time.perf_counter()
    await log_answer_request_params(request, req, request_id, answer_trace_id)
    stage_metrics["request_log_ms"] = elapsed_ms_since(request_log_start)

    # 第一步：清洗昵称，避免下游拼接和提示词中出现异常字符。
    preprocess_start = time.perf_counter()
    raw_user_nick_name = req.user_nick_name
    user_nick_name = sanitize_user_nick_name(raw_user_nick_name)

    # 第二步：构建有效对话，保留 user 原始评论文本（不注入“昵称:原文”前缀）。
    base_messages = build_effective_messages(req.question, req.messages)
    logger.info(
        "[%s] user_nick_name preprocess - before: %s, after: %s",
        request_id,
        raw_user_nick_name,
        user_nick_name,
    )
    logger.info(
        "[%s] messages preprocess - before: %s",
        request_id,
        safe_json_preview(base_messages),
    )
    effective_messages = base_messages
    # 记录 messages 预处理后的完整预览，便于线上排查是否按预期生效。
    logger.info(
        "[%s] messages preprocess - after: %s",
        request_id,
        safe_json_preview(effective_messages),
    )

    question_mode = "multi_turn" if len(effective_messages) > 1 else "single_turn"
    question_preview = format_question_preview(effective_messages)
    stage_metrics["input_preprocess_ms"] = elapsed_ms_since(preprocess_start)

    logger.info(
        f"[{request_id}] Answer request started - mode: {question_mode}, user_nick_name: {user_nick_name}, "
        f"question: {question_preview}..., scope_id: {req.scope_id}, model: {req.model}"
    )
    logger.info(
        "[%s][timing] answer request preprocessing completed - request_log_ms(请求日志记录): %.2f, input_preprocess_ms(输入预处理): %.2f, messages_count: %s",
        request_id,
        stage_metrics["request_log_ms"],
        stage_metrics["input_preprocess_ms"],
        len(effective_messages),
    )
    _answer_log(
        logging.INFO,
        request_id,
        "answer_request_started",
        question_mode=question_mode,
        scope_id=req.scope_id,
        model=req.model,
        raw_user_nick_name=raw_user_nick_name,
        sanitized_user_nick_name=user_nick_name,
        question_preview=question_preview,
        messages_count=len(effective_messages),
        proactive_trigger_reason=str(req.proactive_trigger_reason or "").strip(),
        langfuse={"trace_id": answer_trace_id, "source": "precreated"},
    )

    cache_root = _get_cache_root()
    logger.info(f"[{request_id}] Cache root: {cache_root}")
    _answer_log(logging.INFO, request_id, "cache_root_resolved", cache_root=cache_root)

    resolved_industry = ""
    try:
        industry_resolve_start = time.perf_counter()
        resolved_industry = resolve_cache_industry(
            cache_root,
            req.scope_id,
            default_if_missing=DEFAULT_INDUSTRY,
        )
        stage_metrics["industry_resolve_ms"] = elapsed_ms_since(industry_resolve_start)
        logger.info(
            "[%s] Resolved industry from cache metadata - scope_id: %s, industry: %s",
            request_id,
            req.scope_id,
            resolved_industry,
        )
        logger.info(
            "[%s][timing] cache industry resolved - industry_resolve_ms(行业解析): %.2f, industry: %s",
            request_id,
            stage_metrics["industry_resolve_ms"],
            resolved_industry,
        )
        _answer_log(
            logging.INFO,
            request_id,
            "industry_resolved",
            scope_id=req.scope_id,
            industry=resolved_industry,
        )
        answer_input_snapshot = req.model_dump()
        answer_input_snapshot["sanitized_user_nick_name"] = user_nick_name
        answer_input_snapshot["effective_messages"] = effective_messages
        answer_input_snapshot["question_mode"] = question_mode
        answer_input_snapshot["resolved_industry"] = resolved_industry
        logger.info(
            "[%s][answer] input params: %s",
            request_id,
            safe_json_preview(answer_input_snapshot, limit=8000),
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.error(
            "[%s] Cache industry metadata invalid for scope_id: %s, details: %s",
            request_id,
            req.scope_id,
            str(exc),
        )
        _answer_log(
            logging.ERROR,
            request_id,
            "industry_metadata_invalid",
            scope_id=req.scope_id,
            error_type=type(exc).__name__,
            error=str(exc),
        )
        return ApiResponse(
            code=410,
            msg=f"The cache for scope_id: {req.scope_id} has invalid industry metadata, please call construct_cache again!",
            err_details=str(exc),
            data={
                "type": "",
                "answer": "",
                "location": "",
            },
        )

    agent_industry = resolve_agent_industry(resolved_industry)
    if not IndustryFactory.is_industry_registered(agent_industry):
        logger.warning(
            "[%s] Unsupported answer agent route - cached_industry: %s, agent_industry: %s",
            request_id,
            resolved_industry,
            agent_industry,
        )
        _answer_log(
            logging.WARNING,
            request_id,
            "unsupported_cached_industry",
            scope_id=req.scope_id,
            industry=resolved_industry,
            agent_industry=agent_industry,
            supported_industries=IndustryFactory.list_industries(),
        )
        return ApiResponse(
            code=410,
            msg=f"The cache for scope_id: {req.scope_id} has invalid industry metadata, please call construct_cache again!",
            err_details=(
                f"Unsupported answer agent route for {req.scope_id}/industry.json: {resolved_industry}. "
                f"Supported industries: {IndustryFactory.list_industries()}"
            ),
            data={
                "type": "",
                "answer": "",
                "location": "",
            },
        )

    cache_integrity_start = time.perf_counter()
    ok, details = verify_cache_integrity(cache_root, req.scope_id)
    stage_metrics["cache_integrity_ms"] = elapsed_ms_since(cache_integrity_start)
    logger.info(
        "[%s][timing] cache integrity checked - cache_integrity_ms(缓存校验): %.2f, ok: %s",
        request_id,
        stage_metrics["cache_integrity_ms"],
        ok,
    )
    if not ok:
        logger.error(f"[{request_id}] Cache integrity check failed for scope_id: {req.scope_id}, details: {details}")
        _answer_log(
            logging.ERROR,
            request_id,
            "cache_integrity_failed",
            scope_id=req.scope_id,
            details=details,
        )
        return ApiResponse(
            code=410,
            msg=f"The cache for scope_id: {req.scope_id} has been deprecated, please call construct_cache again!",
            err_details=details,
            data={
                "type": "",
                "answer": "",
                "location": "",
            },
        )
    logger.info(f"[{request_id}] Cache integrity check passed")
    _answer_log(logging.INFO, request_id, "cache_integrity_passed", scope_id=req.scope_id)

    try:
        answer_agent_prepare_start = time.perf_counter()
        logger.info(
            "[%s] Getting industry agent - cached_industry: %s, agent_industry: %s",
            request_id,
            resolved_industry,
            agent_industry,
        )
        industry_agent = IndustryFactory.get_industry_agent(agent_industry, cache_root=cache_root)
        answer_agent = industry_agent.get_answer_agent(req.model)
        logger.info(f"[{request_id}] Answer agent obtained, preparing run_async kwargs...")
        _answer_log(
            logging.INFO,
            request_id,
            "answer_agent_obtained",
            industry=resolved_industry,
            agent_industry=agent_industry,
            answer_agent_type=type(answer_agent).__name__,
            answer_agent_model=str(getattr(answer_agent, "_model", "") or ""),
        )

        run_kwargs: Dict[str, Any] = {
            "question": req.question,
            "messages": effective_messages,
            "user_nick_name": user_nick_name,
            "data_id": req.scope_id,
        }
        if answer_trace_id:
            run_kwargs["langfuse_trace_id"] = answer_trace_id
        proactive_reason = str(req.proactive_trigger_reason or "").strip().lower()
        live_context_payload = req.live_context.model_dump() if req.live_context is not None else {}
        run_async_signature = inspect.signature(answer_agent.run_async)
        if "live_context" in run_async_signature.parameters:
            run_kwargs["live_context"] = live_context_payload
            logger.info(
                "[%s] raw live_context passed to AnswerAgent - keys: %s",
                request_id,
                sorted(live_context_payload.keys()),
            )
            logger.info(
                "[%s][answer] live_context input: %s",
                request_id,
                safe_json_preview(live_context_payload, limit=4000),
            )
        supports_proactive_param = "proactive_trigger_reason" in run_async_signature.parameters
        _answer_log(
            logging.INFO,
            request_id,
            "answer_agent_run_prepared",
            run_kwargs_keys=sorted(run_kwargs.keys()),
            live_context_keys=sorted(live_context_payload.keys()),
            supports_proactive_param=supports_proactive_param,
            proactive_reason=proactive_reason,
            langfuse={"trace_id": answer_trace_id, "source": "precreated"},
        )
        stage_metrics["answer_agent_prepare_ms"] = elapsed_ms_since(answer_agent_prepare_start)
        logger.info(
            "[%s][timing] answer agent prepared - answer_agent_prepare_ms(AnswerAgent构造): %.2f, industry: %s, agent_industry: %s, agent_type: %s",
            request_id,
            stage_metrics["answer_agent_prepare_ms"],
            resolved_industry,
            agent_industry,
            type(answer_agent).__name__,
        )

        answer_agent_run_start = time.perf_counter()
        if proactive_reason and supports_proactive_param:
            run_kwargs["proactive_trigger_reason"] = proactive_reason
            logger.info(
                "[%s] proactive mode via industry AnswerAgent - industry: %s",
                request_id,
                resolved_industry,
            )
            res = await answer_agent.run_async(**run_kwargs)
        elif proactive_reason and not supports_proactive_param:
            logger.info(
                "[%s] proactive mode via common fallback service - industry: %s",
                request_id,
                resolved_industry,
            )
            latest_user_text = ""
            for msg in reversed(effective_messages):
                if str(msg.get("role") or "").strip().lower() == "user":
                    latest_user_text = str(msg.get("content") or "").strip()
                    if latest_user_text:
                        break
            proactive_model = str(getattr(answer_agent, "_model", "") or DEFAULT_ANSWER_MODEL).strip()
            proactive_answer, proactive_metrics, proactive_fallback = await generate_proactive_question_reply(
                model=proactive_model,
                cache_dir=os.path.join(cache_root, req.scope_id),
                trigger_reason=proactive_reason,
                user_nick_name=user_nick_name,
                latest_user_text=latest_user_text,
                question=req.question,
                conversation_messages=effective_messages,
            )
            res = {
                "type": "proactive_question",
                "intent": "主动提问",
                "class": "主动提问",
                "answer": proactive_answer,
                "location": "",
                "is_rewrite_fallback": proactive_fallback,
                "runtime_controls": {"proactive_trigger_reason": proactive_reason},
                "llm_metrics": proactive_metrics,
            }
        else:
            logger.info(f"[{request_id}] standard answer mode via industry AnswerAgent")
            res = await answer_agent.run_async(**run_kwargs)
        stage_metrics["answer_agent_run_ms"] = elapsed_ms_since(answer_agent_run_start)
        logger.info(f"[{request_id}] Answer agent returned result: {type(res)}")
        logger.info(
            "[%s][timing] answer agent completed - answer_agent_run_ms(AnswerAgent执行): %.2f, proactive_mode: %s",
            request_id,
            stage_metrics["answer_agent_run_ms"],
            bool(proactive_reason),
        )
        _answer_log(
            logging.INFO,
            request_id,
            "answer_agent_returned",
            result_type=type(res).__name__,
            result_keys=sorted(res.keys()) if isinstance(res, dict) else [],
            langfuse={"trace_id": answer_trace_id, "source": "precreated"},
        )
    except FileNotFoundError as e:
        logger.error(f"[{request_id}] FileNotFoundError: {str(e)}")
        logger.error(f"[{request_id}] Traceback: {traceback.format_exc()}")
        logger.error(
            "[%s][timing] answer pipeline aborted - request_log_ms(请求日志记录): %.2f, input_preprocess_ms(输入预处理): %.2f, industry_resolve_ms(行业解析): %.2f, cache_integrity_ms(缓存校验): %.2f, answer_agent_prepare_ms(AnswerAgent构造): %.2f, answer_agent_run_ms(AnswerAgent执行): %.2f, total_ms(answer接口总耗时): %.2f",
            request_id,
            stage_metrics["request_log_ms"],
            stage_metrics["input_preprocess_ms"],
            stage_metrics["industry_resolve_ms"],
            stage_metrics["cache_integrity_ms"],
            stage_metrics["answer_agent_prepare_ms"],
            stage_metrics["answer_agent_run_ms"],
            elapsed_ms_since(pipeline_perf_start),
        )
        _answer_log(
            logging.ERROR,
            request_id,
            "answer_file_not_found",
            scope_id=req.scope_id,
            error_type=type(e).__name__,
            error=str(e),
            traceback=traceback.format_exc(),
        )
        return ApiResponse(
            code=410,
            msg=f"The cache for scope_id: {req.scope_id} has been deprecated, please call construct_cache again!",
            err_details=f"scope_id={req.scope_id} cache files missing",
            data={
                "type": "",
                "answer": "",
                "location": "",
            },
        )
    except Exception as exc:
        logger.error(f"[{request_id}] Exception during answer processing: {str(exc)}")
        logger.error(f"[{request_id}] Exception type: {type(exc).__name__}")
        logger.error(f"[{request_id}] Traceback: {traceback.format_exc()}")
        logger.error(
            "[%s][timing] answer pipeline aborted - request_log_ms(请求日志记录): %.2f, input_preprocess_ms(输入预处理): %.2f, industry_resolve_ms(行业解析): %.2f, cache_integrity_ms(缓存校验): %.2f, answer_agent_prepare_ms(AnswerAgent构造): %.2f, answer_agent_run_ms(AnswerAgent执行): %.2f, total_ms(answer接口总耗时): %.2f",
            request_id,
            stage_metrics["request_log_ms"],
            stage_metrics["input_preprocess_ms"],
            stage_metrics["industry_resolve_ms"],
            stage_metrics["cache_integrity_ms"],
            stage_metrics["answer_agent_prepare_ms"],
            stage_metrics["answer_agent_run_ms"],
            elapsed_ms_since(pipeline_perf_start),
        )
        _answer_log(
            logging.ERROR,
            request_id,
            "answer_processing_exception",
            scope_id=req.scope_id,
            industry=locals().get("resolved_industry"),
            error_type=type(exc).__name__,
            error=str(exc),
            traceback=traceback.format_exc(),
            langfuse={"trace_id": answer_trace_id, "source": "precreated"},
        )
        return ApiResponse(
            code=500,
            msg="Internal server error",
            err_details=str(exc),
            data={
                "type": "",
                "answer": "",
                "location": "",
            },
        )

    if not isinstance(res, dict):
        logger.error(f"[{request_id}] Invalid answer format: expected dict, got {type(res)}")
        _answer_log(
            logging.ERROR,
            request_id,
            "invalid_answer_format",
            result_type=type(res).__name__,
        )
        return ApiResponse(
            code=500,
            msg="Invalid answer format",
            err_details="AnswerAgent did not return a dict",
            data={
                "type": "",
                "answer": "",
                "location": "",
            },
        )

    response_mapping_start = time.perf_counter()
    inner_type = res.get("type")
    prompt_intent = res.get("intent") if isinstance(res.get("intent"), str) else ""
    raw_ans = res.get("answer") if isinstance(res.get("answer"), str) else ""
    loc = res.get("location") if isinstance(res.get("location"), str) else ""
    llm_metrics = res.get("llm_metrics") if isinstance(res.get("llm_metrics"), dict) else None
    answer_side_timing_metrics = res.get("timing_metrics") if isinstance(res.get("timing_metrics"), dict) else None
    runtime_controls = res.get("runtime_controls") if isinstance(res.get("runtime_controls"), dict) else {}

    location_reconciled = False
    if not prompt_intent and loc:
        try:
            compressed_doc = load_cache_json(os.path.join(cache_root, req.scope_id, "compressed.json"))
        except (OSError, json.JSONDecodeError):
            compressed_doc = {}
        configured_locations = compressed_doc.get("locations") if isinstance(compressed_doc, dict) else []
        prompt_intent, loc, location_reconciled = reconcile_empty_intent_location_result(
            prompt_intent,
            loc,
            configured_locations,
        )
        if location_reconciled:
            raw_ans = ""

    logger.info(
        f"[{request_id}] Processing result - intent: {prompt_intent}, inner_type: {inner_type}, has_location: {bool(loc)}, answer_length: {len(raw_ans)}")

    mapped_type = map_answer_type_for_api(
        intent=prompt_intent,
    )

    if mapped_type == "其他":
        mapped_type = "其他"
        raw_ans = ""
        loc = ""
    elif not mapped_type:
        logger.warning(
            f"[{request_id}] Unknown type mapping - intent: {prompt_intent}, inner_type: {inner_type}"
        )

    stage_metrics["response_mapping_ms"] = elapsed_ms_since(response_mapping_start)
    total_latency_ms = elapsed_ms_since(pipeline_perf_start)
    timing_metrics = build_answer_timing_metrics(
        stage_metrics=stage_metrics,
        total_latency_ms=total_latency_ms,
        llm_metrics=llm_metrics,
        extra_timing_metrics=answer_side_timing_metrics,
    )
    elapsed_time = time.time() - start_time
    logger.info(f"[{request_id}] Answer request completed - type: {mapped_type}, elapsed_time: {elapsed_time:.3f}s")
    logger.info(
        "[%s][timing] answer pipeline summary - request_log_ms(请求日志记录): %.2f, input_preprocess_ms(输入预处理): %.2f, industry_resolve_ms(行业解析): %.2f, cache_integrity_ms(缓存校验): %.2f, answer_agent_prepare_ms(AnswerAgent构造): %.2f, answer_agent_run_ms(AnswerAgent执行): %.2f, response_mapping_ms(结果映射): %.2f, total_ms(answer接口总耗时): %.2f",
        request_id,
        stage_metrics["request_log_ms"],
        stage_metrics["input_preprocess_ms"],
        stage_metrics["industry_resolve_ms"],
        stage_metrics["cache_integrity_ms"],
        stage_metrics["answer_agent_prepare_ms"],
        stage_metrics["answer_agent_run_ms"],
        stage_metrics["response_mapping_ms"],
        total_latency_ms,
    )
    logger.info(
        "[%s][timing] answer timing overview: %s",
        request_id,
        format_timing_overview_for_log(timing_metrics),
    )
    _answer_log(
        logging.INFO,
        request_id,
        "answer_request_completed",
        scope_id=req.scope_id,
        industry=resolved_industry,
        model=req.model,
        mapped_type=mapped_type,
        prompt_intent=prompt_intent,
        inner_type=inner_type,
        has_location=bool(loc),
        answer_length=len(raw_ans),
        elapsed_time=round(elapsed_time, 3),
        llm_metrics=llm_metrics,
        timing_metrics=timing_metrics,
        langfuse={"trace_id": answer_trace_id, "source": "precreated"},
    )

    response_data: Dict[str, Any] = {
        "type": mapped_type,
        "answer": raw_ans,
        "location": loc,
        "timing_metrics": timing_metrics,
    }
    latest_user_text_for_goods = ""
    for msg in reversed(effective_messages):
        if str(msg.get("role") or "").strip().lower() != "user":
            continue
        latest_user_text_for_goods = str(msg.get("content") or "").strip()
        if latest_user_text_for_goods:
            break
    conversion_policy = runtime_controls.get("conversion_policy") if isinstance(runtime_controls, dict) else {}
    allow_goods_output = bool(
        isinstance(conversion_policy, dict)
        and conversion_policy.get("is_product_conversion")
    )
    # 商品 ID 只在小房子/小黄车这类商品转化链路对外透出。小风车属于留资入口，
    # 按协议不会接商品信息；即使模型或规则异常命中商品，也不能返回 goods_id。
    # 在商品转化链路内，模型结构化输出优先，规则只做兜底与校验。
    model_matched_goods = extract_model_matched_goods_from_result(res, runtime_controls)
    rule_matched_goods = resolve_answer_matched_goods(
        latest_user_text=latest_user_text_for_goods,
        cache_dir=os.path.join(cache_root, req.scope_id),
        runtime_controls=runtime_controls,
    )
    matched_goods, matched_goods_validation = select_answer_matched_goods(
        model_matched_goods=model_matched_goods,
        rule_matched_goods=rule_matched_goods,
        allow_goods_output=allow_goods_output,
    )
    if not allow_goods_output:
        sanitize_non_product_runtime_goods(runtime_controls)
    if matched_goods.get("matched"):
        response_data["matched_goods"] = matched_goods
        if matched_goods.get("goods_id"):
            response_data["goods_id"] = matched_goods["goods_id"]
    if matched_goods_validation.get("selected_source") != "none":
        response_data["matched_goods_validation"] = matched_goods_validation
    # 三条行业链路都会产出 controls 调试信息；只在非空时透出，避免旧缓存/异常分支制造噪声。
    if runtime_controls:
        response_data["runtime_controls"] = runtime_controls
    if llm_metrics:
        response_data["llm_metrics"] = llm_metrics

    return ApiResponse(
        code=0,
        msg="",
        err_details="",
        data=response_data,
    )


@app.post("/oralize", response_model=ApiResponse)
async def oralize(req: OralizeRequest) -> ApiResponse:
    """
    将输入文本交给指定的口播pipeline处理后输出。

    请求参数：
        - text: 待处理的输入文本
        - pipeline_name: 兼容保留字段，当前无论传入什么值均使用default
        - speech_type: 话术类型，整数格式，范围 1 到 9，默认 7
        - speech_group: 话术组，字符串格式，默认空字符串
        - add_effects: 是否开启音效，布尔类型，默认 false
        - add_effects_probability: 当 add_effects 为 true 时，执行 add_effects 的概率，范围 0 到 1，默认值与共享常量 DEFAULT_ADD_EFFECTS_PROBABILITY 一致
        - orgcode：租户号，用于风控词检测，如果不指定则不进行检测
        - risk_scene_code：风控场景码，用于风控词检测，如果不指定则不进行检测
    """
    try:
        pipeline_name = getattr(req, "pipeline_name", vox_pipeline.DEFAULT_PIPELINE_NAME)
        output_text = await oralize_with_risk_handling(
            vox_pipeline,
            req.text,
            pipeline_name=pipeline_name,
            speech_type=req.speech_type,
            speech_group=req.speech_group,
            add_effects=req.add_effects,
            add_effects_probability=req.add_effects_probability,
            orgcode=req.orgcode,
            scene_code=req.risk_scene_code,
        )
    except Exception as exc:
        return ApiResponse(
            code=500,
            msg="Internal server error",
            err_details=str(exc),
            data={"text": ""},
        )

    return ApiResponse(
        code=0,
        msg="",
        err_details="",
        data={"text": output_text},
    )


@app.post("/oralize_async", response_model=ApiResponse)
async def oralize_async(req: OralizeRequest) -> ApiResponse:
    """
    异步启动口播任务，并立即返回request_id。

    请求参数：
        - text: 待处理的输入文本
        - pipeline_name: 兼容保留字段，当前无论传入什么值均使用default
        - speech_type: 话术类型，整数格式，范围 1 到 9，默认 7
        - speech_group: 话术组，字符串格式，默认空字符串
        - add_effects: 是否开启音效，布尔类型，默认 false
        - add_effects_probability: 当 add_effects 为 true 时，执行 add_effects 的概率，范围 0 到 1，默认值与共享常量 DEFAULT_ADD_EFFECTS_PROBABILITY 一致
    """
    callback_url = (req.callback_url or "").strip() or None

    try:
        pipeline_name = getattr(req, "pipeline_name", vox_pipeline.DEFAULT_PIPELINE_NAME)
        request_id = await start_oralize_job(
            vox_pipeline,
            req.text,
            pipeline_name=pipeline_name,
            speech_type=req.speech_type,
            speech_group=req.speech_group,
            add_effects=req.add_effects,
            add_effects_probability=req.add_effects_probability,
            callback_url=callback_url,
            orgcode=req.orgcode,
            scene_code=req.risk_scene_code,
        )
    except Exception as exc:
        return ApiResponse(
            code=500,
            msg="Failed to start oralize job",
            err_details=str(exc),
            data=None,
        )

    return ApiResponse(
        code=0,
        msg="",
        err_details="",
        data={"request_id": request_id},
    )


@app.get("/get_oralize_state", response_model=ApiResponse)
async def get_oralize_state(request_id: Optional[str] = None) -> ApiResponse:
    """
    轮询之前启动的oralize异步作业状态。

    需要查询参数：/get_oralize_state?request_id=<uuid>。
    """
    if not request_id:
        return ApiResponse(
            code=400,
            msg="Missing required query parameter 'request_id'",
            err_details="You must provide request_id as a query parameter, e.g. /get_oralize_state?request_id=<uuid>",
            data=None,
        )

    try:
        job = await _get_job_status_redis(
            request_id,
            namespace=ORALIZE_JOB_NAMESPACE,
        )
    except Exception as exc:
        return ApiResponse(
            code=500,
            msg="Failed to read oralize job status from Redis",
            err_details=str(exc),
            data=None,
        )

    if not job:
        return ApiResponse(
            code=404,
            msg="Job not found",
            err_details=f"request_id={request_id} not found in cache",
            data=None,
        )
        
    result = job.get("result")
    text = result if isinstance(result, str) else ("" if result is None else str(result))

    return ApiResponse(
        code=0,
        msg="",
        err_details="",
        data={
            "request_id": request_id,
            "status": job.get("status"),
            "error": job.get("error"),
            "text": job.get("result") or "",
            "error_category": job.get("error_category"),
            "error_type": job.get("error_type"),
            "root_cause_type": job.get("root_cause_type"),
            "error_chain": job.get("error_chain"),
            "upstream_status_code": job.get("upstream_status_code"),
            "upstream_endpoint": job.get("upstream_endpoint"),
            "upstream_config_source": job.get("upstream_config_source"),
            "upstream_model": job.get("upstream_model"),
        },
    )



@app.post(
    "/script_generate_async",
    response_model=ApiResponse,
    responses={422: {"model": ApiResponse, "description": "Request validation error"}},
)
async def script_generate_async(req: ScriptGenerateRequest) -> ApiResponse:
    callback_url = req.callback.strip()
    payload = req.model_dump(exclude_none=True)
    try:
        task_id = await start_script_generate_job(
            script_generation_pipeline,
            payload,
            callback_url=callback_url,
        )
    except Exception as exc:
        return ApiResponse(
            code=500,
            msg="Failed to start script generate job",
            err_details=str(exc),
            data=None,
        )

    return ApiResponse(
        code=0,
        msg="",
        err_details="",
        data={"task_id": task_id},
    )


@app.get("/get_script_generate_state", response_model=ApiResponse)
async def get_script_generate_state(task_id: Optional[str] = None) -> ApiResponse:
    if not task_id:
        return ApiResponse(
            code=400,
            msg="Missing required query parameter 'task_id'",
            err_details="You must provide task_id as a query parameter, e.g. /get_script_generate_state?task_id=<uuid>. This endpoint is intended for diagnostics and callback fallback checks.",
            data=None,
        )

    try:
        job = await _get_job_status_redis(
            task_id,
            namespace=SCRIPT_GENERATION_JOB_NAMESPACE,
        )
    except Exception as exc:
        return ApiResponse(
            code=500,
            msg="Failed to read script generate job status from Redis",
            err_details=str(exc),
            data=None,
        )

    if not job:
        return ApiResponse(
            code=404,
            msg="Job not found",
            err_details=f"task_id={task_id} not found in cache",
            data=None,
        )

    state_data = build_script_generate_state_data(task_id, job)

    return ApiResponse(
        code=0,
        msg="",
        err_details="",
        data=state_data,
    )


@app.post("/interrupt_script_generate", response_model=ApiResponse)
async def interrupt_script_generate(req: ScriptInterruptRequest) -> ApiResponse:
    try:
        interrupted = await interrupt_script_generate_job(req.task_id)
    except Exception as exc:
        return ApiResponse(
            code=500,
            msg="Failed to interrupt script generate job",
            err_details=str(exc),
            data=None,
        )

    if not interrupted:
        return ApiResponse(
            code=404,
            msg="Task not found or cannot be interrupted",
            err_details=(
                f"task_id={req.task_id} does not exist, or the task has already finished"
            ),
            data={"task_id": req.task_id, "interrupted": False},
        )

    return ApiResponse(
        code=0,
        msg="",
        err_details="",
        data={"task_id": req.task_id, "interrupted": True},
    )


@app.post("/download", response_class=StreamingResponse)
async def download_directory(req: DownloadRequest):
    """
    下载指定目录的tar压缩包。

    请求参数：
        - directory_name: 要下载的目录名称
        - cache_root: 缓存根目录（默认为 "/nas/.cache"）

    返回：
        - tar格式的压缩包文件流
    """
    # 分支：下载 /nas/.cache 下所有 .log 文件
    if str(req.directory_name).strip().lower() in {"log", "logs"}:
        log_root = "/nas/.cache"
        if not os.path.exists(log_root):
            return StreamingResponse(
                io.BytesIO(b"Log root not found"),
                media_type="application/octet-stream",
                headers={"Content-Disposition": "attachment; filename=logs_error.txt"}
            )

        log_files = []
        for root, _dirs, files in os.walk(log_root):
            for file in files:
                if file.lower().endswith(".log"):
                    log_files.append(os.path.join(root, file))

        if not log_files:
            return StreamingResponse(
                io.BytesIO(b"No .log files found in /nas/.cache"),
                media_type="application/octet-stream",
                headers={"Content-Disposition": "attachment; filename=logs_error.txt"}
            )

        tar_buffer = io.BytesIO()
        with tarfile.open(fileobj=tar_buffer, mode="w:gz") as tar:
            for file_path in log_files:
                arcname = os.path.relpath(file_path, log_root)
                tar.add(file_path, arcname=arcname)

        tar_buffer.seek(0)
        return StreamingResponse(
            io.BytesIO(tar_buffer.getvalue()),
            media_type="application/gzip",
            headers={
                "Content-Disposition": "attachment; filename=nas_cache_logs.tar.gz"
            }
        )

    target_dir = os.path.join(req.cache_root, req.directory_name)

    if not os.path.exists(target_dir):
        return StreamingResponse(
            io.BytesIO(b"Directory not found"),
            media_type="application/octet-stream",
            headers={"Content-Disposition": f"attachment; filename={req.directory_name}_error.txt"}
        )

    if not os.path.isdir(target_dir):
        return StreamingResponse(
            io.BytesIO(b"Path is not a directory"),
            media_type="application/octet-stream",
            headers={"Content-Disposition": f"attachment; filename={req.directory_name}_error.txt"}
        )

    tar_buffer = io.BytesIO()
    with tarfile.open(fileobj=tar_buffer, mode="w:gz") as tar:
        for root, _dirs, files in os.walk(target_dir):
            for file in files:
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, req.cache_root)
                tar.add(file_path, arcname=arcname)
    tar_buffer.seek(0)

    return StreamingResponse(
        io.BytesIO(tar_buffer.getvalue()),
        media_type="application/gzip",
        headers={
            "Content-Disposition": f"attachment; filename={req.directory_name}.tar.gz"
        }
    )


@app.post("/upload", response_model=ApiResponse)
async def upload_directory(
    request: Request,
    directory_name: Optional[str] = None,
    cache_root: str = "/nas/.cache",
    target_directory_name: Optional[str] = None,
    target_file_name: Optional[str] = None,
) -> ApiResponse:
    """
    上传缓存目录或 scope 目录下的单个文件。

    请求参数：
        - JSON模式：directory_name/source_dir 指向服务端本机目录
        - tar.gz模式：请求体直接传tar.gz，directory_name/cache_root/target_directory_name通过query传入
        - 单文件模式：请求体直接传文件内容，directory_name为scope_id，target_file_name为scope内目标文件名

    处理规则：
        - cache_root下存在同名目录时，全量替换
        - cache_root下不存在同名目录时，新增
        - 传入target_file_name时，仅替换scope目录下的该文件，不替换整个scope目录
    """
    content_type = str(request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()

    if target_file_name:
        if not directory_name:
            return ApiResponse(
                code=500,
                msg="Missing required query parameter 'directory_name'",
                err_details="single file upload requires directory_name as scope_id",
                data={"uploaded": False},
            )
        try:
            target_name = resolve_upload_target_name(target_directory_name or directory_name)
            safe_file_name = resolve_upload_target_file_name(target_file_name)
        except ValueError as exc:
            return ApiResponse(
                code=500,
                msg="Invalid upload target",
                err_details=str(exc),
                data={
                    "uploaded": False,
                    "directory_name": target_directory_name or directory_name,
                    "target_file_name": target_file_name,
                },
            )

        cache_root_abs = os.path.abspath(os.path.expanduser(cache_root))
        body = await request.body()
        return write_cache_file(
            body=body,
            cache_root=cache_root_abs,
            directory_name=target_name,
            target_file_name=safe_file_name,
            source_label=f"uploaded_file:{directory_name}/{target_file_name}",
        )

    if content_type in {"application/gzip", "application/x-gzip", "application/octet-stream"}:
        if not directory_name:
            return ApiResponse(
                code=500,
                msg="Missing required query parameter 'directory_name'",
                err_details="tar.gz upload requires directory_name as a query parameter",
                data={"uploaded": False},
            )

        try:
            target_name = resolve_upload_target_name(target_directory_name or directory_name)
        except ValueError as exc:
            return ApiResponse(
                code=500,
                msg="Invalid target directory name",
                err_details=str(exc),
                data={"uploaded": False, "target_directory_name": target_directory_name or directory_name},
            )

        cache_root_abs = os.path.abspath(os.path.expanduser(cache_root))
        extract_parent = os.path.join(cache_root_abs, f".upload_extract_{target_name}_{uuid.uuid4().hex}")
        try:
            body = await request.body()
            if not body:
                return ApiResponse(
                    code=500,
                    msg="Empty upload body",
                    err_details="tar.gz upload body must not be empty",
                    data={"uploaded": False, "directory_name": target_name},
                )

            os.makedirs(extract_parent, exist_ok=True)
            with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as tar:
                for member in tar.getmembers():
                    if member.islnk() or member.issym():
                        return ApiResponse(
                            code=500,
                            msg="Invalid upload archive",
                            err_details="tar.gz upload must not contain links",
                            data={"uploaded": False, "directory_name": target_name},
                        )
                    member_path = os.path.abspath(os.path.join(extract_parent, member.name))
                    if os.path.commonpath([extract_parent, member_path]) != extract_parent:
                        return ApiResponse(
                            code=500,
                            msg="Invalid upload archive",
                            err_details="tar.gz upload contains an unsafe path",
                            data={"uploaded": False, "directory_name": target_name},
                        )
                tar.extractall(extract_parent)

            extracted_source_dir = os.path.join(extract_parent, target_name)
            if not os.path.isdir(extracted_source_dir):
                child_dirs = [
                    os.path.join(extract_parent, item)
                    for item in os.listdir(extract_parent)
                    if os.path.isdir(os.path.join(extract_parent, item))
                ]
                if len(child_dirs) == 1:
                    extracted_source_dir = child_dirs[0]

            return replace_cache_directory(
                source_dir=extracted_source_dir,
                cache_root=cache_root_abs,
                target_name=target_name,
                source_label=f"uploaded_archive:{directory_name}",
            )
        except tarfile.TarError as exc:
            return ApiResponse(
                code=500,
                msg="Invalid upload archive",
                err_details=str(exc),
                data={"uploaded": False, "directory_name": target_name},
            )
        except Exception as exc:
            logger.error("[upload] tar upload failed: %s", str(exc))
            logger.error("[upload] traceback: %s", traceback.format_exc())
            return ApiResponse(
                code=500,
                msg="Failed to upload archive",
                err_details=str(exc),
                data={"uploaded": False, "directory_name": target_name, "cache_root": cache_root_abs},
            )
        finally:
            if os.path.exists(extract_parent):
                shutil.rmtree(extract_parent, ignore_errors=True)

    body = await request.json()
    req = UploadRequest.model_validate(body)

    raw_source_dir = req.source_dir or req.directory_name
    if not raw_source_dir:
        return ApiResponse(
            code=500,
            msg="Missing upload source directory",
            err_details="directory_name or source_dir must be provided",
            data={"uploaded": False},
        )

    source_dir = os.path.abspath(os.path.expanduser(raw_source_dir))

    raw_target_name = req.target_directory_name
    if not raw_target_name and req.source_dir:
        raw_target_name = req.directory_name

    try:
        target_name = resolve_upload_target_name(raw_target_name, source_dir)
    except ValueError as exc:
        return ApiResponse(
            code=500,
            msg="Invalid directory name",
            err_details=str(exc),
            data={"uploaded": False, "source_dir": source_dir},
        )

    cache_root = os.path.abspath(os.path.expanduser(req.cache_root))
    return replace_cache_directory(
        source_dir=source_dir,
        cache_root=cache_root,
        target_name=target_name,
        source_label=source_dir,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)
