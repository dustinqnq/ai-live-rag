from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Dict, Optional


_LANGFUSE_FLUSH_EXECUTOR = ThreadPoolExecutor(
    max_workers=1,
    thread_name_prefix="langfuse-flush",
)


def get_langfuse_trace_context() -> Dict[str, Optional[str]]:
    """Return the active Langfuse trace identifiers without breaking LLM calls."""
    try:
        from langfuse import get_client
    except Exception as exc:  # pragma: no cover - depends on runtime SDK version
        log_langfuse_failure_to_answer_log(
            location="get_langfuse_trace_context.import",
            operation="get_client_import",
            exc=exc,
        )
        return {
            "trace_id": None,
            "observation_id": None,
            "trace_url": None,
            "status": "get_client_import_error",
            "error": f"{type(exc).__name__}: {exc}",
        }

    try:
        langfuse = get_client()
    except Exception as exc:  # pragma: no cover - depends on runtime config
        log_langfuse_failure_to_answer_log(
            location="get_langfuse_trace_context.client",
            operation="get_client",
            exc=exc,
        )
        return {
            "trace_id": None,
            "observation_id": None,
            "trace_url": None,
            "status": "get_client_error",
            "error": f"{type(exc).__name__}: {exc}",
        }

    trace_id = _call_optional(langfuse, "get_current_trace_id")
    observation_id = (
        _call_optional(langfuse, "get_current_observation_id") if trace_id else None
    )
    trace_url = _get_trace_url(langfuse, trace_id) if trace_id else None

    return {
        "trace_id": trace_id,
        "observation_id": observation_id,
        "trace_url": trace_url,
        "status": "active" if trace_id else "no_active_trace",
        "error": None,
    }


def create_langfuse_trace_id() -> Optional[str]:
    """Create a Langfuse trace id without starting an extra observation."""
    try:
        from langfuse import get_client

        langfuse = get_client()
        create_trace_id = getattr(langfuse, "create_trace_id", None)
        if callable(create_trace_id):
            value = create_trace_id()
            return str(value) if value else None
    except Exception as exc:
        log_langfuse_failure_to_answer_log(
            location="create_langfuse_trace_id",
            operation="create_trace_id",
            exc=exc,
        )
        return None
    return None


def log_langfuse_failure_to_answer_log(
    *,
    location: str,
    operation: str,
    exc: BaseException,
    **metadata: Any,
) -> None:
    """Write Langfuse upload/config failures to answer.log without raising."""
    error_type = type(exc).__name__
    error = str(exc)
    fields: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "level": "WARNING",
        "request_id": "langfuse",
        "event": "langfuse_upload_failed",
        "location": location,
        "operation": operation,
        "error_type": error_type,
        "error": error,
        "langfuse_public_key_set": bool(os.getenv("LANGFUSE_PUBLIC_KEY")),
        "langfuse_secret_key_set": bool(os.getenv("LANGFUSE_SECRET_KEY")),
        "langfuse_base_url": os.getenv("LANGFUSE_BASE_URL") or os.getenv("LANGFUSE_HOST"),
        **metadata,
    }
    message = (
        "[answer][langfuse_upload_failed] "
        f"{_json_dumps_safe(fields)}"
    )
    print(message, flush=True)

    try:
        from common.utils.answer_log import _append_answer_log_line

        _append_answer_log_line(message)
    except Exception as log_exc:  # pragma: no cover - diagnostics must not break LLM calls
        print(
            "[answer][langfuse_upload_failed][log_error] "
            f"failed to write answer log: {type(log_exc).__name__}: {log_exc}; "
            f"original_error={error_type}: {error}",
            flush=True,
        )


def _json_dumps_safe(value: Dict[str, Any]) -> str:
    import json

    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except Exception:
        fallback = {
            "timestamp": value.get("timestamp"),
            "level": value.get("level"),
            "request_id": value.get("request_id"),
            "event": value.get("event"),
            "location": value.get("location"),
            "operation": value.get("operation"),
            "error_type": value.get("error_type"),
            "error": value.get("error"),
        }
        return json.dumps(fallback, ensure_ascii=False, default=str)


def _log_langfuse_trace_context_sync(
    logger: logging.Logger,
    location: str,
    **metadata: Any,
) -> Dict[str, Optional[str]]:
    """Sync backend: collect Langfuse trace context and log it."""
    ctx = get_langfuse_trace_context()
    meta_text = " ".join(
        f"{key}={value}"
        for key, value in metadata.items()
        if value is not None and value != ""
    )
    env_text = (
        f"langfuse_public_key_set={bool(os.getenv('LANGFUSE_PUBLIC_KEY'))} "
        f"langfuse_secret_key_set={bool(os.getenv('LANGFUSE_SECRET_KEY'))} "
        f"langfuse_base_url={os.getenv('LANGFUSE_BASE_URL') or os.getenv('LANGFUSE_HOST')}"
    )

    if ctx.get("trace_id"):
        logger.info(
            "[Langfuse] %s trace_id=%s observation_id=%s trace_url=%s %s %s",
            location,
            ctx.get("trace_id"),
            ctx.get("observation_id"),
            ctx.get("trace_url"),
            env_text,
            meta_text,
        )
    else:
        logger.warning(
            "[Langfuse] %s trace_id unavailable status=%s error=%s %s %s",
            location,
            ctx.get("status"),
            ctx.get("error"),
            env_text,
            meta_text,
        )
    return ctx


def log_langfuse_trace_context(
    logger: logging.Logger,
    location: str,
    **metadata: Any,
) -> Dict[str, Optional[str]]:
    """Log the active Langfuse trace id and return the collected context.

    同步调用，返回值可用作后续跟踪上下文。
    对于不需要返回值的调用点，请使用 log_langfuse_trace_context_async 避免阻塞主链路。
    """
    return _log_langfuse_trace_context_sync(logger, location, **metadata)


def log_langfuse_trace_context_async(
    logger: logging.Logger,
    location: str,
    **metadata: Any,
) -> None:
    """Non-blocking wrapper: submit Langfuse trace logging to background thread.

    适用于接口热路径中不需要获取 trace 返回值的场景（如 AnswerAgent）。
    """
    try:
        _LANGFUSE_FLUSH_EXECUTOR.submit(
            _log_langfuse_trace_context_sync, logger, location, **metadata
        )
    except Exception:
        pass


def _flush_langfuse_once(logger: logging.Logger, location: str) -> None:
    """执行一次 Langfuse flush，并吞掉所有异常。"""
    try:
        from langfuse import get_client

        langfuse = get_client()
        flush = getattr(langfuse, "flush", None)
        if callable(flush):
            flush()
            logger.debug("[Langfuse] %s flush completed", location)
    except Exception as exc:  # pragma: no cover - must never break LLM calls
        logger.warning(
            "[Langfuse] %s flush failed error=%s: %s",
            location,
            type(exc).__name__,
            exc,
        )
        log_langfuse_failure_to_answer_log(
            location=location,
            operation="flush",
            exc=exc,
        )


def flush_langfuse(
    logger: logging.Logger,
    location: str,
    *,
    blocking: bool = True,
) -> None:
    """Best-effort flush for Langfuse spans.

    `blocking=False` 适用于接口热路径，避免把追踪上报时间算进主请求耗时。
    """
    if blocking:
        _flush_langfuse_once(logger, location)
        return

    try:
        _LANGFUSE_FLUSH_EXECUTOR.submit(_flush_langfuse_once, logger, location)
    except Exception as exc:  # pragma: no cover - diagnostics must not break LLM calls
        logger.warning(
            "[Langfuse] %s background flush submit failed error=%s: %s",
            location,
            type(exc).__name__,
            exc,
        )
        log_langfuse_failure_to_answer_log(
            location=location,
            operation="flush_submit",
            exc=exc,
        )


def _call_optional(obj: Any, method_name: str) -> Optional[str]:
    method = getattr(obj, method_name, None)
    if not callable(method):
        return None
    try:
        value = method()
    except Exception:
        return None
    return str(value) if value else None


def _get_trace_url(langfuse: Any, trace_id: Optional[str]) -> Optional[str]:
    method = getattr(langfuse, "get_trace_url", None)
    if not callable(method):
        return None
    try:
        if trace_id:
            value = method(trace_id=trace_id)
        else:
            value = method()
    except Exception:
        return None
    return str(value) if value else None
