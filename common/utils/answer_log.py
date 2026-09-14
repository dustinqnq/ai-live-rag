from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from common.llm_gateway.langfuse_trace import get_langfuse_trace_context

def _is_answer_log_file_enabled() -> bool:
    """默认禁用 answer.log 文件落盘，仅在显式开启时写文件。"""
    return str(os.getenv("ANSWER_LOG_ENABLE_FILE") or "").strip().lower() in {"1", "true", "yes", "on"}


def _get_answer_log_path() -> Optional[Path]:
    raw_path = str(os.getenv("ANSWER_LOG_PATH") or "").strip()
    if not raw_path:
        return None
    log_path = Path(raw_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    return log_path


def _append_answer_log_line(message: str) -> None:
    """仅在显式开启时追加一行 answer 日志到文件。"""
    if not _is_answer_log_file_enabled():
        return
    log_path = _get_answer_log_path()
    if log_path is None:
        return

    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat(timespec='seconds')}\t{message}\n")
        f.flush()


def log_answer_event(
    level: int,
    request_id: str,
    event: str,
    *,
    include_langfuse: bool = False,
    **fields: Any,
) -> None:
    """
    Record /answer diagnostics to stdout by default.

    文件落盘默认关闭；仅当显式设置：
    - ANSWER_LOG_ENABLE_FILE=1
    - ANSWER_LOG_PATH=/path/to/answer.log
    时，才额外写入文件。
    """
    if include_langfuse and "langfuse" not in fields:
        fields["langfuse"] = get_langfuse_trace_context()

    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "level": logging.getLevelName(level),
        "request_id": request_id,
        "event": event,
        **fields,
    }
    line = json.dumps(record, ensure_ascii=False, default=str)
    print(f"[answer][{event}] {line}", flush=True)
    try:
        _append_answer_log_line(f"[answer][{event}] {line}")
    except Exception as exc:  # pragma: no cover
        print(f"[answer][log_error] failed to write answer log: {exc}", flush=True)


async def log_answer_request_params(
    request: Any,
    req: Any,
    request_id: str,
    answer_trace_id: Optional[str] = None,
) -> None:
    """Record the original and normalized /answer request parameters."""
    try:
        raw_request_params: Any = await request.json()
        raw_request_parse_status = "json"
    except Exception as exc:
        raw_request_params = {"parse_error": str(exc)}
        raw_request_parse_status = "unavailable"

    normalized_request_params = req.model_dump() if hasattr(req, "model_dump") else req

    log_answer_event(
        logging.INFO,
        request_id,
        "answer_request_params",
        raw_request_params=raw_request_params,
        normalized_request_params=normalized_request_params,
        raw_request_parse_status=raw_request_parse_status,
        langfuse={"trace_id": answer_trace_id, "source": "precreated"},
    )


__all__ = ["log_answer_event", "log_answer_request_params"]
