from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import shutil
import time
import urllib.parse
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

from common.factory import IndustryFactory
from common.models import UpdateCacheRequest
from common.utils.cache_file_cache import invalidate_cache_tree
from common.utils.cache_metadata import extract_industry_from_payload, load_original_params_doc_strict
from common.utils.industry import resolve_agent_industry
from common.utils.redis_utils import _get_redis, _set_job_status_redis_with_meta

logger = logging.getLogger(__name__)

UPDATE_SCOPE_TTL_SECONDS = 2 * 24 * 60 * 60
CACHE_JOB_TIMEOUT_SECONDS = 300
ProgressCallback = Callable[[Dict[str, Any]], Optional[Awaitable[None]]]
_scope_redis_client: Optional[Any] = None
_scope_redis_disabled = False


def _cache_job_timeout_error() -> str:
    return f"cache job timed out after {CACHE_JOB_TIMEOUT_SECONDS} seconds"


def _safe_json_preview(value: Any, limit: int = 4000) -> str:
    """将对象转为日志可读字符串，超长时截断，避免日志爆量。"""
    try:
        text = json.dumps(value, ensure_ascii=False)
    except TypeError:
        text = str(value)
    if len(text) <= limit:
        return text
    return f"{text[:limit]}...(truncated, total={len(text)} chars)"


def _collect_requested_scope_ids(
    scope_id: Optional[str | List[str]],
    scope_ids: List[str],
) -> List[str]:
    """
    合并并去重请求中的scope_id参数。

    支持：
    - scope_id 为单个字符串
    - scope_id 为字符串数组
    - scope_ids 为字符串数组
    """
    merged: List[str] = []
    if isinstance(scope_id, str):
        normalized = scope_id.strip()
        if normalized:
            merged.append(normalized)
    elif isinstance(scope_id, list):
        for idx, item in enumerate(scope_id):
            if not isinstance(item, str):
                raise ValueError(f"scope_id[{idx}] must be a string")
            normalized = item.strip()
            if normalized:
                merged.append(normalized)

    for item in scope_ids:
        normalized = str(item or "").strip()
        if normalized:
            merged.append(normalized)

    deduped: List[str] = []
    seen: set[str] = set()
    for scope in merged:
        if scope not in seen:
            seen.add(scope)
            deduped.append(scope)
    return deduped


_SCOPE_MARKER_FILENAMES = (
    "original_params.json",
    "raw.json",
    "compressed.json",
    "answer_knowledge.json",
    "strict_qa.json",
    "trace.json",
    "industry.json",
    "sell_point.json",
    "capital_retention_hook.json",
    "lead_capture_channel.json",
    "marketing_index.json",
    "section_extract_cache.json",
)


def _looks_like_cache_scope_dir(path: Path) -> bool:
    # update_all 需要尽可能识别历史scope目录；是否允许重建，由
    # original_params.json 的严格校验统一决定。
    return any((path / filename).exists() for filename in _SCOPE_MARKER_FILENAMES)


def _list_scope_ids_for_update(cache_root: str) -> List[str]:
    """
    扫描缓存目录，返回看起来属于缓存scope的目录名列表。
    """
    root = Path(cache_root)
    if not root.exists() or not root.is_dir():
        return []
    scope_ids: List[str] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        if _looks_like_cache_scope_dir(entry):
            scope_ids.append(entry.name)
    return scope_ids


def _hash_payload(payload: Dict[str, Any]) -> str:
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _normalize_rebuild_payload(
    *,
    payload: Dict[str, Any],
    scope_id: str,
    industry: str,
) -> Dict[str, Any]:
    normalized = deepcopy(payload)
    industry_override = str(industry or "").strip()
    if industry_override:
        normalized["industry"] = industry_override

    nested = normalized.get("payload")
    if isinstance(nested, dict):
        nested_copy = dict(nested)
        if industry_override:
            nested_copy["industry"] = industry_override
        if "scope_id" in nested_copy or "id" not in nested_copy:
            nested_copy["scope_id"] = scope_id
        else:
            nested_copy["id"] = scope_id
        normalized["payload"] = nested_copy
        return normalized

    if "scope_id" in normalized or "id" not in normalized:
        normalized["scope_id"] = scope_id
    else:
        normalized["id"] = scope_id
    return normalized


def _select_rebuild_payload(
    *,
    scope_id: str,
    industry: str,
    original_params: Dict[str, Any],
) -> Dict[str, Any]:
    return _normalize_rebuild_payload(
        payload=original_params,
        scope_id=scope_id,
        industry=industry,
    )


def _scope_state_redis_key(industry: str, cache_root: str, scope_id: str) -> str:
    encoded_root = urllib.parse.quote_plus(str(cache_root or "").strip())
    return f"update_cache_scope:{industry}:{encoded_root}:{scope_id}"


async def _get_scope_state_redis(industry: str, cache_root: str, scope_id: str) -> Optional[Dict[str, str]]:
    global _scope_redis_client, _scope_redis_disabled
    if _scope_redis_disabled:
        return None
    try:
        if _scope_redis_client is None:
            _scope_redis_client = _get_redis()
        data = await _scope_redis_client.hgetall(_scope_state_redis_key(industry, cache_root, scope_id))
        if not data:
            return None
        return {str(k): str(v) for k, v in data.items()}
    except Exception as exc:  # noqa: BLE001
        _scope_redis_disabled = True
        logger.warning(
            "[update_cache] Redis不可用，scope去重将自动降级为本地处理。error=%s",
            str(exc),
        )
        logger.warning(
            "[update_cache][scope_id=%s] 读取Redis scope状态失败，忽略并继续。",
            scope_id,
        )
        return None


async def _set_scope_state_redis(
    *,
    industry: str,
    cache_root: str,
    scope_id: str,
    status: str,
    payload_hash: str,
    error: str = "",
    job_id: str = "",
) -> None:
    global _scope_redis_client, _scope_redis_disabled
    if _scope_redis_disabled:
        return
    try:
        if _scope_redis_client is None:
            _scope_redis_client = _get_redis()
        key = _scope_state_redis_key(industry, cache_root, scope_id)
        await _scope_redis_client.hset(
            key,
            mapping={
                "status": status,
                "payload_hash": payload_hash,
                "error": error,
                "job_id": job_id,
                "updated_at": str(int(time.time())),
            },
        )
        await _scope_redis_client.expire(key, UPDATE_SCOPE_TTL_SECONDS)
    except Exception as exc:  # noqa: BLE001
        _scope_redis_disabled = True
        logger.warning(
            "[update_cache] Redis不可用，scope去重写入已降级。error=%s",
            str(exc),
        )


async def _rebuild_single_scope_from_original_params(
    *,
    scope_id: str,
    industry: str,
    cache_root: str,
    index: int,
    job_id: str = "",
) -> Dict[str, Any]:
    """
    重建单个scope缓存：
    1) 读取original_params.json
    2) 删除原scope目录
    3) 还原construct_cache入参并重建
    """
    started_at = time.perf_counter()
    scope_dir = Path(cache_root) / scope_id
    result: Dict[str, Any] = {
        "index": index,
        "scope_id": scope_id,
        "status": "failed",
        "error": "",
        "skip_reason": "",
        "duration_ms": 0,
    }

    payload_hash = ""
    try:
        logger.info(
            "[update_cache][scope_id=%s] 开始处理，index=%s，cache_root=%s，industry_override=%s",
            scope_id,
            index,
            cache_root,
            industry or "<original_params>",
        )
        if not scope_dir.exists() or not scope_dir.is_dir():
            raise FileNotFoundError(f"scope directory not found: {scope_dir}")
        original_params = load_original_params_doc_strict(scope_dir, scope_id=scope_id)
        logger.info(
            "[update_cache][scope_id=%s] 已读取original_params.json，keys=%s",
            scope_id,
            sorted(original_params.keys()),
        )
        logger.info(
            "[update_cache][scope_id=%s] original_params.json内容预览: %s",
            scope_id,
            _safe_json_preview(original_params),
        )

        payload = _select_rebuild_payload(
            scope_id=scope_id,
            industry=industry,
            original_params=original_params,
        )
        effective_industry = extract_industry_from_payload(payload) or "general"
        payload_hash = _hash_payload(payload)
        logger.info(
            "[update_cache][scope_id=%s] 重建载荷来源=original_params，industry=%s，payload_hash=%s",
            scope_id,
            effective_industry,
            payload_hash,
        )

        # Redis去重：若当前有效重建载荷已处理完成，则直接跳过。
        scope_state = await _get_scope_state_redis(effective_industry, cache_root, scope_id)
        if (
            isinstance(scope_state, dict)
            and scope_state.get("status") == "finished"
            and scope_state.get("payload_hash") == payload_hash
        ):
            result["status"] = "skipped"
            result["skip_reason"] = "already_processed_in_redis"
            logger.info(
                "[update_cache][scope_id=%s] Redis命中已处理记录（payload_hash一致），本次跳过。",
                scope_id,
            )
            return result

        logger.info(
            "[update_cache][scope_id=%s] 重建入参准备完成：scope_id=%s，industry=%s，payload_source=original_params",
            scope_id,
            scope_id,
            effective_industry,
        )
        # 按需求记录construct_cache逆向后的入参内容（完整）。
        logger.info(
            "[update_cache][scope_id=%s] construct_cache入参(完整): %s",
            scope_id,
            json.dumps(payload, ensure_ascii=False),
        )

        # 先删除旧目录，再触发重建。
        logger.info("[update_cache][scope_id=%s] 开始删除旧目录: %s", scope_id, scope_dir)
        # 删除前先清掉进程内缓存，避免重建期间其它请求继续命中旧 JSON 对象。
        invalidate_cache_tree(scope_dir)
        shutil.rmtree(scope_dir)
        logger.info("[update_cache][scope_id=%s] 旧目录删除完成", scope_id)

        logger.info("[update_cache][scope_id=%s] 开始调用construct_cache重建", scope_id)
        agent_industry = resolve_agent_industry(effective_industry)
        industry_agent = IndustryFactory.get_industry_agent(agent_industry, cache_root=cache_root)
        compression_agent = industry_agent.get_compression_agent()
        await compression_agent.construct_cache(payload, force_full_rebuild=True)
        logger.info("[update_cache][scope_id=%s] construct_cache调用完成", scope_id)

        rebuilt_dir = Path(cache_root) / scope_id
        required_files = (
            "original_params.json",
            "raw.json",
            "compressed.json",
            "strict_qa.json",
            "lead_capture_channel.json",
        )
        if resolve_agent_industry(effective_industry) == "automotive":
            required_files += ("answer_knowledge.json",)
        missing = [name for name in required_files if not (rebuilt_dir / name).exists()]
        if missing:
            raise RuntimeError(f"rebuild finished but files missing: {missing}")

        # 重建完成后再次失效，确保后续请求不会复用重建过程中的旧快照。
        invalidate_cache_tree(rebuilt_dir)
        result["status"] = "success"
        logger.info("[update_cache][scope_id=%s] 重建成功", scope_id)
        if payload_hash:
            await _set_scope_state_redis(
                industry=effective_industry,
                cache_root=cache_root,
                scope_id=scope_id,
                status="finished",
                payload_hash=payload_hash,
                job_id=job_id,
            )
    except Exception as exc:
        result["error"] = str(exc)
        logger.exception("[update_cache][scope_id=%s] 重建失败: %s", scope_id, str(exc))
        if payload_hash:
            await _set_scope_state_redis(
                industry=str(locals().get("effective_industry") or industry or "general"),
                cache_root=cache_root,
                scope_id=scope_id,
                status="error",
                payload_hash=payload_hash,
                error=str(exc),
                job_id=job_id,
            )
    finally:
        result["duration_ms"] = int((time.perf_counter() - started_at) * 1000)
        logger.info(
            "[update_cache][scope_id=%s] 处理结束，status=%s，duration_ms=%s",
            scope_id,
            result["status"],
            result["duration_ms"],
        )
    return result


def _build_progress_snapshot(results: List[Dict[str, Any]], total: int) -> Dict[str, Any]:
    processed_count = len(results)
    success_count = sum(1 for item in results if item.get("status") == "success")
    skipped_count = sum(1 for item in results if item.get("status") == "skipped")
    failed_count = sum(1 for item in results if item.get("status") == "failed")
    return {
        "total": total,
        "processed_count": processed_count,
        "success_count": success_count,
        "skipped_count": skipped_count,
        "failed_count": failed_count,
    }


async def update_cache_from_original_params(
    req: UpdateCacheRequest,
    *,
    progress_callback: Optional[ProgressCallback] = None,
    job_id: str = "",
) -> Dict[str, Any]:
    """
    按请求执行批量缓存重建，统一以 original_params.json 作为权威输入，
    支持指定scope和全量扫描，并发可配置。
    """
    started_at = time.perf_counter()
    requested_fields = getattr(req, "model_fields_set", set()) or set()
    industry_override = req.industry if "industry" in requested_fields else ""
    logger.info(
        "[update_cache] 收到请求: %s",
        _safe_json_preview(req.model_dump()),
    )
    requested_scope_ids = _collect_requested_scope_ids(req.scope_id, req.scope_ids)

    if req.update_all:
        target_scope_ids = _list_scope_ids_for_update(req.cache_root)
    else:
        target_scope_ids = requested_scope_ids
    logger.info(
        "[update_cache] 目标scope统计 - requested=%s, target=%s, update_all=%s, max_concurrency=%s",
        len(requested_scope_ids),
        len(target_scope_ids),
        req.update_all,
        req.max_concurrency,
    )
    logger.info(
        "[update_cache] 目标scope列表: %s",
        _safe_json_preview(target_scope_ids),
    )

    sem = asyncio.Semaphore(req.max_concurrency)

    async def _run_one(idx: int, scope: str) -> Dict[str, Any]:
        async with sem:
            return await _rebuild_single_scope_from_original_params(
                scope_id=scope,
                industry=industry_override,
                cache_root=req.cache_root,
                index=idx,
                job_id=job_id,
            )

    tasks = [
        asyncio.create_task(_run_one(idx, scope))
        for idx, scope in enumerate(target_scope_ids, start=1)
    ]
    results: List[Dict[str, Any]] = []
    for task in asyncio.as_completed(tasks):
        item = await task
        results.append(item)
        if progress_callback is not None:
            snapshot = _build_progress_snapshot(results, len(target_scope_ids))
            try:
                maybe = progress_callback(snapshot)
                if inspect.isawaitable(maybe):
                    await maybe
            except Exception as exc:  # noqa: BLE001
                logger.warning("[update_cache] 进度回调失败，已忽略。error=%s", str(exc))

    results.sort(key=lambda x: int(x.get("index", 0)))
    progress = _build_progress_snapshot(results, len(target_scope_ids))
    success_count = int(progress["success_count"])
    skipped_count = int(progress["skipped_count"])
    failed_count = int(progress["failed_count"])
    logger.info(
        "[update_cache] 批量执行完成 - total=%s, success=%s, skipped=%s, failed=%s, elapsed_seconds=%.3f",
        len(target_scope_ids),
        success_count,
        skipped_count,
        failed_count,
        (time.perf_counter() - started_at),
    )

    return {
        "cache_root": req.cache_root,
        "industry": req.industry,
        "update_all": req.update_all,
        "requested_scope_ids": requested_scope_ids,
        "target_scope_ids": target_scope_ids,
        "max_concurrency": req.max_concurrency,
        "total": len(target_scope_ids),
        "processed_count": len(results),
        "success_count": success_count,
        "skipped_count": skipped_count,
        "failed_count": failed_count,
        "results": results,
        "elapsed_seconds": round(time.perf_counter() - started_at, 3),
    }


async def _run_update_cache_job(job_id: str, req: UpdateCacheRequest) -> None:
    started_at = time.perf_counter()
    try:
        await _set_job_status_redis_with_meta(
            job_id,
            "running",
            None,
            meta={
                "job_type": "update_cache",
                "industry": req.industry,
                "cache_root": req.cache_root,
                "update_all": req.update_all,
                "max_concurrency": req.max_concurrency,
                "processed_count": 0,
            },
        )

        async def _on_progress(snapshot: Dict[str, Any]) -> None:
            await _set_job_status_redis_with_meta(
                job_id,
                "running",
                None,
                meta={
                    "job_type": "update_cache",
                    "industry": req.industry,
                    "cache_root": req.cache_root,
                    "update_all": req.update_all,
                    "max_concurrency": req.max_concurrency,
                    **snapshot,
                    "elapsed_seconds": round(time.perf_counter() - started_at, 3),
                },
            )

        data = await asyncio.wait_for(
            update_cache_from_original_params(
                req,
                progress_callback=_on_progress,
                job_id=job_id,
            ),
            timeout=CACHE_JOB_TIMEOUT_SECONDS,
        )

        failed_scope_ids = [
            str(item.get("scope_id"))
            for item in data.get("results", [])
            if item.get("status") == "failed"
        ][:50]
        await _set_job_status_redis_with_meta(
            job_id,
            "finished",
            None,
            meta={
                "job_type": "update_cache",
                "industry": req.industry,
                "cache_root": req.cache_root,
                "update_all": req.update_all,
                "max_concurrency": req.max_concurrency,
                "total": data.get("total", 0),
                "processed_count": data.get("processed_count", 0),
                "success_count": data.get("success_count", 0),
                "skipped_count": data.get("skipped_count", 0),
                "failed_count": data.get("failed_count", 0),
                "failed_scope_ids": failed_scope_ids,
                "elapsed_seconds": data.get("elapsed_seconds", round(time.perf_counter() - started_at, 3)),
            },
        )
    except asyncio.TimeoutError:
        await _set_job_status_redis_with_meta(
            job_id,
            "error",
            _cache_job_timeout_error(),
            meta={
                "job_type": "update_cache",
                "elapsed_seconds": round(time.perf_counter() - started_at, 3),
            },
        )
    except Exception as exc:  # noqa: BLE001
        await _set_job_status_redis_with_meta(
            job_id,
            "error",
            str(exc),
            meta={
                "job_type": "update_cache",
                "elapsed_seconds": round(time.perf_counter() - started_at, 3),
            },
        )


async def start_update_cache_job(req: UpdateCacheRequest) -> str:
    job_id = str(uuid.uuid4())
    req_copy = req.model_copy(deep=True)
    await _set_job_status_redis_with_meta(
        job_id,
        "pending",
        None,
        meta={
            "job_type": "update_cache",
            "industry": req_copy.industry,
            "cache_root": req_copy.cache_root,
            "update_all": req_copy.update_all,
            "max_concurrency": req_copy.max_concurrency,
        },
    )
    asyncio.create_task(_run_update_cache_job(job_id, req_copy))
    return job_id


update_cache_from_raw = update_cache_from_original_params


__all__ = [
    "update_cache_from_original_params",
    "update_cache_from_raw",
    "start_update_cache_job",
]
