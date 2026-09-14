"""话术生成后台任务的生命周期管理。

Redis 持久化任务状态和阶段性结果；进程内任务映射仅用于当前工作进程取消正在执行的协程。
回调投递与状态持久化相互独立，并单独记录重试信息。
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any, Dict, Optional

import aiohttp

from common.utils.redis_utils import (
    SCRIPT_GENERATION_JOB_NAMESPACE,
    _get_redis,
    _get_job_status_redis,
    _set_job_callback_status_redis,
    _set_job_status_redis,
)

from .pipeline import EXTERNAL_MODULE_NAMES, ScriptGenerationCancelledError
from .pipeline_helpers import resolve_module_keys


CALLBACK_MAX_ATTEMPTS = 3
CALLBACK_BACKOFF_SECONDS = (1, 2, 4)
CALLBACK_TIMEOUT_SECONDS = 3
CALLBACK_PROGRESS_ENABLED = False
RESTART_INTERRUPTED_ERROR = "服务重启导致任务中断，请重新发起"
_SCRIPT_JOB_TASKS: Dict[str, asyncio.Task[Any]] = {}
_SCRIPT_JOB_TASKS_LOCK: asyncio.Lock | None = None
logger = logging.getLogger(__name__)


def _get_script_job_tasks_lock() -> asyncio.Lock:
    global _SCRIPT_JOB_TASKS_LOCK
    if _SCRIPT_JOB_TASKS_LOCK is None:
        _SCRIPT_JOB_TASKS_LOCK = asyncio.Lock()
    return _SCRIPT_JOB_TASKS_LOCK


def _build_job_extra(
    *,
    completed_modules: Optional[list[str]] = None,
    total_modules: Optional[int] = None,
    pending_modules: Optional[list[str]] = None,
    current_module: Optional[str] = None,
    interrupt_requested: Optional[bool] = None,
    started_at_ts: Optional[float] = None,
    finished_at_ts: Optional[float] = None,
    duration_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    progress = None
    if total_modules:
        progress = round(len(completed_modules or []) / total_modules, 4)
    return {
        "completed_modules": completed_modules or [],
        "total_modules": total_modules or 0,
        "pending_modules": pending_modules or [],
        "current_module": current_module or "",
        "progress": progress if progress is not None else 0.0,
        "interrupt_requested": bool(interrupt_requested),
        "started_at_ts": round(started_at_ts, 3) if started_at_ts is not None else None,
        "finished_at_ts": round(finished_at_ts, 3) if finished_at_ts is not None else None,
        "duration_seconds": round(duration_seconds, 3) if duration_seconds is not None else None,
    }


def _extract_exception_diagnostics(exc: Exception) -> Optional[Dict[str, Any]]:
    diagnostics = getattr(exc, "script_generation_diagnostics", None)
    if isinstance(diagnostics, dict):
        return diagnostics
    return None


async def _register_script_job_task(task_id: str, task: asyncio.Task[Any]) -> None:
    async with _get_script_job_tasks_lock():
        _SCRIPT_JOB_TASKS[task_id] = task


async def _pop_script_job_task(task_id: str) -> Optional[asyncio.Task[Any]]:
    async with _get_script_job_tasks_lock():
        return _SCRIPT_JOB_TASKS.pop(task_id, None)


async def _get_script_job_task(task_id: str) -> Optional[asyncio.Task[Any]]:
    async with _get_script_job_tasks_lock():
        return _SCRIPT_JOB_TASKS.get(task_id)


async def _is_script_job_interrupt_requested(task_id: str) -> bool:
    job = await _get_job_status_redis(task_id, namespace=SCRIPT_GENERATION_JOB_NAMESPACE)
    return bool(job and job.get("interrupt_requested"))


async def _post_script_callback(
    task_id: str,
    callback_url: str,
    payload: Dict[str, Any],
) -> None:
    timeout = aiohttp.ClientTimeout(total=CALLBACK_TIMEOUT_SECONDS)
    last_error = ""

    async with aiohttp.ClientSession(timeout=timeout) as session:
        for attempt in range(1, CALLBACK_MAX_ATTEMPTS + 1):
            try:
                async with session.post(callback_url, json=payload) as response:
                    if 200 <= response.status < 300:
                        await _set_job_callback_status_redis(
                            task_id,
                            callback_delivered=True,
                            callback_attempts=attempt,
                            callback_last_error="",
                            namespace=SCRIPT_GENERATION_JOB_NAMESPACE,
                        )
                        return
                    body = (await response.text()).strip()
                    if len(body) > 500:
                        body = body[:500]
                    last_error = f"HTTP {response.status}: {body or '<empty body>'}"
            except Exception as exc:
                last_error = str(exc)

            await _set_job_callback_status_redis(
                task_id,
                callback_delivered=False,
                callback_attempts=attempt,
                callback_last_error=last_error,
                namespace=SCRIPT_GENERATION_JOB_NAMESPACE,
            )
            if attempt < CALLBACK_MAX_ATTEMPTS:
                backoff = CALLBACK_BACKOFF_SECONDS[
                    min(attempt - 1, len(CALLBACK_BACKOFF_SECONDS) - 1)
                ]
                await asyncio.sleep(backoff)


def _build_running_callback_payload(
    task_id: str,
    progress_payload: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "task_id": task_id,
        "status": "running",
        "error": None,
        "data": progress_payload.get("data") or {},
        "completed_modules": list(progress_payload.get("completed_modules") or []),
        "pending_modules": list(progress_payload.get("pending_modules") or []),
        "current_module": str(progress_payload.get("current_module") or ""),
        "total_modules": progress_payload.get("total_modules") or 0,
        "is_final": False,
    }


def _resolve_completed_modules_from_result(
    result: Any,
    module_keys: list[str],
) -> list[str]:
    if not isinstance(result, dict):
        return []
    data = result.get("data")
    if not isinstance(data, dict):
        return []
    completed_external_names = set(data.keys())
    return [
        module_key
        for module_key in module_keys
        if EXTERNAL_MODULE_NAMES.get(module_key, module_key) in completed_external_names
    ]


async def _run_script_generate_job(
    task_id: str,
    pipeline: Any,
    payload: Dict[str, Any],
    callback_url: str,
    started_at_ts: float,
) -> None:
    """执行一次生成请求，并持久化全部进度和终态。

    保留阶段性结果，使取消或失败的任务仍可返回中断前已经完成的模块。
    """

    callback_url_value = str(callback_url or "").strip()
    if not callback_url_value:
        raise ValueError("callback_url is required for script generation jobs")
    module_keys = resolve_module_keys(payload)
    total_modules = len(module_keys)
    latest_result_payload: Optional[Dict[str, Any]] = None

    try:
        await _set_job_status_redis(
            task_id,
            "running",
            namespace=SCRIPT_GENERATION_JOB_NAMESPACE,
            callback_mode="callback",
            callback_url=callback_url_value,
            callback_delivered=False,
            callback_attempts=0,
            callback_last_error="",
            extra=_build_job_extra(
                completed_modules=[],
                pending_modules=module_keys,
                total_modules=total_modules,
                current_module="",
                interrupt_requested=False,
                started_at_ts=started_at_ts,
                duration_seconds=max(time.time() - started_at_ts, 0.0),
            ),
        )

        async def cancel_checker() -> bool:
            return await _is_script_job_interrupt_requested(task_id)

        async def progress_callback(progress_payload: Dict[str, Any]) -> None:
            nonlocal latest_result_payload
            latest_result_payload = {
                "task_id": task_id,
                "data": progress_payload.get("data") or {},
            }
            if isinstance(progress_payload.get("diagnostics"), dict):
                latest_result_payload["diagnostics"] = progress_payload["diagnostics"]
            await _set_job_status_redis(
                task_id,
                "running",
                result=json.dumps(latest_result_payload, ensure_ascii=False),
                namespace=SCRIPT_GENERATION_JOB_NAMESPACE,
                callback_mode="callback",
                callback_url=callback_url_value,
                extra=_build_job_extra(
                    completed_modules=list(progress_payload.get("completed_modules") or []),
                    total_modules=progress_payload.get("total_modules") or total_modules,
                    pending_modules=list(progress_payload.get("pending_modules") or []),
                    current_module=str(progress_payload.get("current_module") or ""),
                    interrupt_requested=await cancel_checker(),
                    started_at_ts=started_at_ts,
                    duration_seconds=max(time.time() - started_at_ts, 0.0),
                ),
            )
            if CALLBACK_PROGRESS_ENABLED:
                await _post_script_callback(
                    task_id,
                    callback_url_value,
                    _build_running_callback_payload(task_id, progress_payload),
                )

        result = await pipeline.generate(
            payload,
            progress_callback=progress_callback,
            cancel_checker=cancel_checker,
        )
        latest_result_payload = result if isinstance(result, dict) else None
        finished_at_ts = time.time()
        completed_modules = _resolve_completed_modules_from_result(result, module_keys)
        pending_modules = [
            module_key for module_key in module_keys if module_key not in completed_modules
        ]
        await _set_job_status_redis(
            task_id,
            "finished",
            result=json.dumps(result, ensure_ascii=False),
            namespace=SCRIPT_GENERATION_JOB_NAMESPACE,
            callback_mode="callback",
            callback_url=callback_url_value,
            extra=_build_job_extra(
                completed_modules=completed_modules,
                pending_modules=pending_modules,
                total_modules=total_modules,
                current_module="",
                interrupt_requested=await cancel_checker(),
                started_at_ts=started_at_ts,
                finished_at_ts=finished_at_ts,
                duration_seconds=max(finished_at_ts - started_at_ts, 0.0),
            ),
        )
        status = "finished"
        error = None
        callback_payload = {
            "task_id": task_id,
            "status": status,
            "error": error,
            "data": result.get("data") if isinstance(result, dict) else None,
            "completed_modules": list(completed_modules),
            "pending_modules": list(pending_modules),
            "current_module": "",
            "total_modules": total_modules,
            "is_final": True,
        }
    except (asyncio.CancelledError, ScriptGenerationCancelledError):
        interrupt_requested = await _is_script_job_interrupt_requested(task_id)
        partial_data = (
            latest_result_payload.get("data")
            if isinstance(latest_result_payload, dict)
            else None
        )
        finished_at_ts = time.time()
        await _set_job_status_redis(
            task_id,
            "cancelled",
            "任务已中断",
            result=(
                json.dumps(latest_result_payload, ensure_ascii=False)
                if latest_result_payload is not None
                else None
            ),
            namespace=SCRIPT_GENERATION_JOB_NAMESPACE,
            callback_mode="callback",
            callback_url=callback_url_value,
            extra=_build_job_extra(
                completed_modules=list(
                    ((await _get_job_status_redis(
                        task_id,
                        namespace=SCRIPT_GENERATION_JOB_NAMESPACE,
                    )) or {}).get("completed_modules")
                    or []
                ),
                pending_modules=list(
                    ((await _get_job_status_redis(
                        task_id,
                        namespace=SCRIPT_GENERATION_JOB_NAMESPACE,
                    )) or {}).get("pending_modules")
                    or []
                ),
                total_modules=total_modules,
                current_module="",
                interrupt_requested=interrupt_requested or True,
                started_at_ts=started_at_ts,
                finished_at_ts=finished_at_ts,
                duration_seconds=max(finished_at_ts - started_at_ts, 0.0),
            ),
        )
        callback_payload = {
            "task_id": task_id,
            "status": "cancelled",
            "error": "任务已中断",
            "data": partial_data,
            "completed_modules": list(
                ((await _get_job_status_redis(
                    task_id,
                    namespace=SCRIPT_GENERATION_JOB_NAMESPACE,
                )) or {}).get("completed_modules")
                or []
            ),
            "pending_modules": list(
                ((await _get_job_status_redis(
                    task_id,
                    namespace=SCRIPT_GENERATION_JOB_NAMESPACE,
                )) or {}).get("pending_modules")
                or []
            ),
            "current_module": "",
            "total_modules": total_modules,
            "is_final": True,
        }
        if (
            isinstance(latest_result_payload, dict)
            and isinstance(latest_result_payload.get("diagnostics"), dict)
        ):
            callback_payload["diagnostics"] = latest_result_payload["diagnostics"]
    except Exception as exc:
        exception_diagnostics = _extract_exception_diagnostics(exc)
        if exception_diagnostics:
            latest_result_payload = latest_result_payload or {"task_id": task_id, "data": None}
            latest_result_payload["diagnostics"] = exception_diagnostics
        finished_at_ts = time.time()
        await _set_job_status_redis(
            task_id,
            "error",
            str(exc),
            namespace=SCRIPT_GENERATION_JOB_NAMESPACE,
            callback_mode="callback",
            callback_url=callback_url_value,
            result=(
                json.dumps(latest_result_payload, ensure_ascii=False)
                if latest_result_payload is not None
                else None
            ),
            extra=_build_job_extra(
                completed_modules=list(
                    ((await _get_job_status_redis(
                        task_id,
                        namespace=SCRIPT_GENERATION_JOB_NAMESPACE,
                    )) or {}).get("completed_modules")
                    or []
                ),
                pending_modules=list(
                    ((await _get_job_status_redis(
                        task_id,
                        namespace=SCRIPT_GENERATION_JOB_NAMESPACE,
                    )) or {}).get("pending_modules")
                    or []
                ),
                total_modules=total_modules,
                current_module="",
                interrupt_requested=await _is_script_job_interrupt_requested(task_id),
                started_at_ts=started_at_ts,
                finished_at_ts=finished_at_ts,
                duration_seconds=max(finished_at_ts - started_at_ts, 0.0),
            ),
        )
        callback_payload = {
            "task_id": task_id,
            "status": "error",
            "error": str(exc),
            "data": None,
            "completed_modules": list(
                ((await _get_job_status_redis(
                    task_id,
                    namespace=SCRIPT_GENERATION_JOB_NAMESPACE,
                )) or {}).get("completed_modules")
                or []
            ),
            "pending_modules": list(
                ((await _get_job_status_redis(
                    task_id,
                    namespace=SCRIPT_GENERATION_JOB_NAMESPACE,
                )) or {}).get("pending_modules")
                or []
            ),
            "current_module": "",
            "total_modules": total_modules,
            "is_final": True,
        }
        if exception_diagnostics:
            callback_payload["diagnostics"] = exception_diagnostics
    finally:
        await _pop_script_job_task(task_id)

    await _post_script_callback(task_id, callback_url_value, callback_payload)


async def start_script_generate_job(
    pipeline: Any,
    payload: Dict[str, Any],
    *,
    callback_url: str,
) -> str:
    """持久化待执行任务，在当前事件循环中调度，并返回任务 ID。"""

    task_id = str(payload.get("task_id") or uuid.uuid4())
    started_at_ts = time.time()
    payload_with_task_id = dict(payload)
    payload_with_task_id["task_id"] = task_id
    callback_url_value = str(callback_url or "").strip()
    if not callback_url_value:
        raise ValueError("callback_url is required for script generation jobs")
    module_keys = resolve_module_keys(payload_with_task_id)

    await _set_job_status_redis(
        task_id,
        "pending",
        namespace=SCRIPT_GENERATION_JOB_NAMESPACE,
        callback_mode="callback",
        callback_url=callback_url_value,
        callback_delivered=False,
        callback_attempts=0,
        callback_last_error="",
        extra=_build_job_extra(
            completed_modules=[],
            pending_modules=module_keys,
            total_modules=len(module_keys),
            current_module="",
            interrupt_requested=False,
            started_at_ts=started_at_ts,
            duration_seconds=0.0,
        ),
    )
    job_task = asyncio.create_task(
        _run_script_generate_job(
            task_id,
            pipeline,
            payload_with_task_id,
            callback_url,
            started_at_ts,
        )
    )
    await _register_script_job_task(task_id, job_task)
    return task_id


async def reconcile_interrupted_script_generate_jobs() -> int:
    """将工作进程重启后遗留在 Redis 中的活动任务标记为失败。"""

    redis = _get_redis()
    pattern = f"{SCRIPT_GENERATION_JOB_NAMESPACE}:*"
    reconciled_count = 0
    finished_at_ts = time.time()

    async for key in redis.scan_iter(match=pattern, count=100):
        key_text = str(key or "").strip()
        if not key_text.startswith(f"{SCRIPT_GENERATION_JOB_NAMESPACE}:"):
            continue
        task_id = key_text.split(":", 1)[1]
        if not task_id:
            continue

        job = await _get_job_status_redis(
            task_id,
            namespace=SCRIPT_GENERATION_JOB_NAMESPACE,
        )
        if not job:
            continue

        status = str(job.get("status") or "").strip().lower()
        if status not in {"pending", "running", "cancelling"}:
            continue

        started_at_ts = job.get("started_at_ts")
        try:
            started_at_value = float(started_at_ts) if started_at_ts not in (None, "") else None
        except (TypeError, ValueError):
            started_at_value = None
        duration_seconds = (
            max(finished_at_ts - started_at_value, 0.0)
            if started_at_value is not None
            else None
        )

        existing_result = job.get("result")
        if existing_result is not None and not isinstance(existing_result, str):
            existing_result = json.dumps(existing_result, ensure_ascii=False)

        await _set_job_status_redis(
            task_id,
            "error",
            RESTART_INTERRUPTED_ERROR,
            result=existing_result,
            namespace=SCRIPT_GENERATION_JOB_NAMESPACE,
            callback_mode=job.get("callback_mode"),
            callback_url=job.get("callback_url"),
            callback_delivered=job.get("callback_delivered"),
            callback_attempts=job.get("callback_attempts"),
            callback_last_error=job.get("callback_last_error"),
            extra=_build_job_extra(
                completed_modules=list(job.get("completed_modules") or []),
                pending_modules=list(job.get("pending_modules") or []),
                total_modules=job.get("total_modules") or 0,
                current_module="",
                interrupt_requested=bool(job.get("interrupt_requested")),
                started_at_ts=started_at_value,
                finished_at_ts=finished_at_ts,
                duration_seconds=duration_seconds,
            ),
        )
        reconciled_count += 1

    if reconciled_count:
        logger.warning(
            "Reconciled %s interrupted script generation job(s) after restart",
            reconciled_count,
        )
    return reconciled_count


async def interrupt_script_generate_job(task_id: str) -> bool:
    """持久化取消请求，并在本地任务存在时取消该任务。"""

    job = await _get_job_status_redis(task_id, namespace=SCRIPT_GENERATION_JOB_NAMESPACE)
    if not job:
        return False

    status = str(job.get("status") or "").strip().lower()
    if status in {"finished", "error", "cancelled"}:
        return False

    existing_result = job.get("result")
    if existing_result is not None and not isinstance(existing_result, str):
        existing_result = json.dumps(existing_result, ensure_ascii=False)

    await _set_job_status_redis(
        task_id,
        "cancelling",
        job.get("error"),
        result=existing_result,
        namespace=SCRIPT_GENERATION_JOB_NAMESPACE,
        callback_mode=job.get("callback_mode"),
        callback_url=job.get("callback_url"),
        callback_delivered=job.get("callback_delivered"),
        callback_attempts=job.get("callback_attempts"),
        callback_last_error=job.get("callback_last_error"),
        extra=_build_job_extra(
            completed_modules=list(job.get("completed_modules") or []),
            pending_modules=list(job.get("pending_modules") or []),
            total_modules=job.get("total_modules") or 0,
            current_module=str(job.get("current_module") or ""),
            interrupt_requested=True,
        ),
    )
    task = await _get_script_job_task(task_id)
    if task is not None and not task.done():
        task.cancel()
    return True
