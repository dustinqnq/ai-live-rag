from __future__ import annotations

import asyncio
import logging
from pathlib import Path
import uuid
from typing import Any, Dict, Optional

import aiohttp

from common.factory import IndustryFactory
from common.utils.detect_risk import oralize_with_risk_handling
from common.utils.cache_metadata import extract_industry_from_payload, extract_scope_id_from_payload
from common.utils.cache_file_cache import invalidate_cache_tree
from common.utils.cache_utils import _get_cache_root
from common.utils.industry import resolve_agent_industry
from common.utils.exception_diagnostics import (
    build_exception_diagnostics,
    format_exception_diagnostics,
)
from common.utils.redis_utils import (
    ORALIZE_JOB_NAMESPACE,
    _set_job_callback_status_redis,
    _set_job_status_redis,
)

CALLBACK_MAX_ATTEMPTS = 3
CALLBACK_BACKOFF_SECONDS = (1, 2, 4)
CALLBACK_TIMEOUT_SECONDS = 3

CACHE_JOB_TIMEOUT_SECONDS = 300
CONSTRUCT_CACHE_REQUIRED_FILES = ("lead_capture_channel.json",)

logger = logging.getLogger(__name__)


def _cache_job_timeout_error() -> str:
    return f"cache job timed out after {CACHE_JOB_TIMEOUT_SECONDS} seconds"


def _assert_construct_cache_required_outputs(cache_root: str, payload: Dict[str, Any]) -> None:
    scope_id = extract_scope_id_from_payload(payload)
    if not scope_id:
        raise RuntimeError("construct_cache finished but scope_id is missing")

    scope_dir = Path(cache_root) / scope_id
    required_files = CONSTRUCT_CACHE_REQUIRED_FILES
    if resolve_agent_industry(extract_industry_from_payload(payload)) == "automotive":
        required_files += ("answer_knowledge.json",)
    missing = [
        filename
        for filename in required_files
        if not (scope_dir / filename).exists()
    ]
    if missing:
        raise RuntimeError(
            f"construct_cache finished but required files missing: {missing}"
        )


async def _run_construct_cache_job(
    job_id: str,
    industry: str,
    payload: Dict[str, Any],
    *,
    force_full_rebuild: bool = False,
) -> None:
    """
    Run construct_cache in background and store status in Redis.
    """
    try:
        await _set_job_status_redis(job_id, "running")

        cache_root = _get_cache_root()
        agent_industry = resolve_agent_industry(industry)
        industry_agent = IndustryFactory.get_industry_agent(agent_industry, cache_root=cache_root)
        compression_agent = industry_agent.get_compression_agent()
        await asyncio.wait_for(
            compression_agent.construct_cache(payload, force_full_rebuild=force_full_rebuild),
            timeout=CACHE_JOB_TIMEOUT_SECONDS,
        )
        _assert_construct_cache_required_outputs(cache_root, payload)
        scope_id = extract_scope_id_from_payload(payload)
        if scope_id:
            # 构建完成后主动清理该 scope 的进程内 JSON 缓存，下一次读取必须拿新文件。
            invalidate_cache_tree(Path(cache_root) / scope_id)

        await _set_job_status_redis(job_id, "finished", None)
    except asyncio.TimeoutError:
        await _set_job_status_redis(job_id, "error", _cache_job_timeout_error())
    except Exception as exc:
        await _set_job_status_redis(job_id, "error", str(exc))


async def start_construct_cache_job(
    industry: str,
    payload: Dict[str, Any],
    *,
    force_full_rebuild: bool = False,
) -> str:
    """
    Start a construct_cache job and return its job_id.
    """
    job_id = str(uuid.uuid4())
    await _set_job_status_redis(job_id, "pending", None)
    asyncio.create_task(
        _run_construct_cache_job(
            job_id,
            industry,
            payload,
            force_full_rebuild=force_full_rebuild,
        )
    )
    return job_id


async def _post_oralize_callback(
    request_id: str,
    callback_url: str,
    payload: Dict[str, Any],
) -> None:
    """
    Deliver callback payload with retries and callback delivery tracking.
    """
    timeout = aiohttp.ClientTimeout(total=CALLBACK_TIMEOUT_SECONDS)
    last_error = ""

    async with aiohttp.ClientSession(timeout=timeout) as session:
        for attempt in range(1, CALLBACK_MAX_ATTEMPTS + 1):
            try:
                async with session.post(callback_url, json=payload) as response:
                    if 200 <= response.status < 300:
                        await _set_job_callback_status_redis(
                            request_id,
                            callback_delivered=True,
                            callback_attempts=attempt,
                            callback_last_error="",
                            namespace=ORALIZE_JOB_NAMESPACE,
                        )
                        return

                    resp_body = (await response.text()).strip()
                    if len(resp_body) > 500:
                        resp_body = resp_body[:500]
                    last_error = f"HTTP {response.status}: {resp_body or '<empty body>'}"
            except Exception as exc:
                last_error = str(exc)

            await _set_job_callback_status_redis(
                request_id,
                callback_delivered=False,
                callback_attempts=attempt,
                callback_last_error=last_error,
                namespace=ORALIZE_JOB_NAMESPACE,
            )

            if attempt < CALLBACK_MAX_ATTEMPTS:
                backoff = CALLBACK_BACKOFF_SECONDS[min(attempt - 1, len(CALLBACK_BACKOFF_SECONDS) - 1)]
                await asyncio.sleep(backoff)


async def _run_oralize_job(
    request_id: str,
    pipeline: Any,
    text: str,
    pipeline_name: str,
    speech_type: int,
    speech_group: str,
    add_effects: bool,
    add_effects_probability: float,
    callback_url: Optional[str],
    orgcode: Optional[str],
    scene_code: Optional[str],
) -> None:
    """
    Run oralize in background, write status in Redis, and optionally callback.
    """
    callback_enabled = bool(callback_url)
    callback_mode = "callback" if callback_enabled else "poll"
    callback_url_value = callback_url or ""
    diagnostics: Dict[str, str] = {}

    try:
        await _set_job_status_redis(
            request_id,
            "running",
            namespace=ORALIZE_JOB_NAMESPACE,
            callback_mode=callback_mode,
            callback_url=callback_url_value if callback_enabled else "",
            callback_delivered=False if callback_enabled else None,
            callback_attempts=0 if callback_enabled else None,
            callback_last_error="" if callback_enabled else None,
        )

        output_text = await oralize_with_risk_handling(
            pipeline,
            text,
            pipeline_name=pipeline_name,
            speech_type=speech_type,
            speech_group=speech_group,
            add_effects=add_effects,
            add_effects_probability=add_effects_probability,
            orgcode=orgcode,
            scene_code=scene_code,
        )
        status = "finished"
        error = None
        result = output_text
        await _set_job_status_redis(
            request_id,
            status,
            result=result,
            namespace=ORALIZE_JOB_NAMESPACE,
            callback_mode=callback_mode,
            callback_url=callback_url_value if callback_enabled else "",
        )
    except Exception as exc:
        status = "error"
        diagnostics = build_exception_diagnostics(exc)
        error = format_exception_diagnostics(diagnostics)
        result = ""
        logger.exception(
            "Oralize job failed: request_id=%s pipeline_name=%s "
            "error_category=%s error_type=%s root_cause_type=%s error_chain=%s",
            request_id,
            pipeline_name,
            diagnostics["error_category"],
            diagnostics["error_type"],
            diagnostics["root_cause_type"],
            diagnostics["error_chain"],
        )
        await _set_job_status_redis(
            request_id,
            status,
            error,
            namespace=ORALIZE_JOB_NAMESPACE,
            callback_mode=callback_mode,
            callback_url=callback_url_value if callback_enabled else "",
            extra=diagnostics,
        )

    if callback_enabled:
        callback_payload = {
            "request_id": request_id,
            "status": status,
            "error": error,
            "text": result,
            **diagnostics,
        }
        await _post_oralize_callback(
            request_id=request_id,
            callback_url=callback_url_value,
            payload=callback_payload,
        )


async def start_oralize_job(
    pipeline: Any,
    text: str,
    *,
    pipeline_name: str,
    speech_type: int,
    speech_group: str,
    add_effects: bool,
    add_effects_probability: float,
    callback_url: Optional[str] = None,
    orgcode: Optional[str] = None,
    scene_code: Optional[str] = None,
) -> str:
    """
    Start an oralize job and return request_id.
    """
    request_id = str(uuid.uuid4())
    callback_enabled = bool(callback_url)
    callback_mode = "callback" if callback_enabled else "poll"
    callback_url_value = callback_url or ""

    await _set_job_status_redis(
        request_id,
        "pending",
        namespace=ORALIZE_JOB_NAMESPACE,
        callback_mode=callback_mode,
        callback_url=callback_url_value if callback_enabled else "",
        callback_delivered=False if callback_enabled else None,
        callback_attempts=0 if callback_enabled else None,
        callback_last_error="" if callback_enabled else None,
    )
    asyncio.create_task(
        _run_oralize_job(
            request_id,
            pipeline,
            text,
            pipeline_name,
            speech_type,
            speech_group,
            add_effects,
            add_effects_probability,
            callback_url,
            orgcode,
            scene_code,
        )
    )
    return request_id


__all__ = [
    "start_construct_cache_job",
    "start_oralize_job",
]
