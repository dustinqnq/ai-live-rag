"""构建异步话术生成任务的轮询响应。"""

from __future__ import annotations

import json
import time
from typing import Any, Dict

from .pipeline import EXTERNAL_MODULE_NAMES


def _parse_script_generation_result(raw_result: Any) -> Any:
    if isinstance(raw_result, str) and raw_result.strip():
        try:
            return json.loads(raw_result)
        except json.JSONDecodeError:
            return {"raw_result": raw_result}
    if isinstance(raw_result, dict):
        return raw_result
    return None


def _format_local_datetime(timestamp: Any) -> str:
    try:
        value = float(timestamp)
    except (TypeError, ValueError):
        return ""
    if value <= 0:
        return ""
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(value))


def _to_external_module_name(module_key: Any) -> str:
    return EXTERNAL_MODULE_NAMES.get(str(module_key or ""), str(module_key or ""))


def _build_module_states(
    *,
    completed_modules: list[str],
    pending_modules: list[str],
    current_module: str,
) -> list[Dict[str, Any]]:
    module_names: list[str] = []
    for module_name in [*completed_modules, current_module, *pending_modules]:
        external_name = _to_external_module_name(module_name)
        if external_name and external_name not in module_names:
            module_names.append(external_name)

    states: list[Dict[str, Any]] = []
    for module_name in module_names:
        if module_name in completed_modules:
            status = "finished"
        elif module_name == current_module:
            status = "running"
        else:
            status = "pending"
        states.append(
            {
                "module": module_name,
                "status": status,
            }
        )
    return states


def build_script_generate_state_data(task_id: str, job: Dict[str, Any]) -> Dict[str, Any]:
    """将 Redis 任务记录转换为对外轮询响应结构。"""

    payload_data = _parse_script_generation_result(job.get("result"))
    diagnostics = (
        payload_data.get("diagnostics")
        if isinstance(payload_data, dict) and isinstance(payload_data.get("diagnostics"), dict)
        else None
    )
    completed_modules = [
        _to_external_module_name(item) for item in (job.get("completed_modules") or [])
    ]
    pending_modules = [
        _to_external_module_name(item) for item in (job.get("pending_modules") or [])
    ]
    current_module = _to_external_module_name(job.get("current_module") or "")
    status = str(job.get("status") or "")
    result_payload = payload_data if status == "finished" else None
    started_at_ts = job.get("started_at_ts")
    finished_at_ts = job.get("finished_at_ts")
    duration_seconds = job.get("duration_seconds")
    if duration_seconds in (None, "") and started_at_ts:
        try:
            duration_seconds = round(max(time.time() - float(started_at_ts), 0.0), 3)
        except (TypeError, ValueError):
            duration_seconds = None
    return {
        "task_id": task_id,
        "status": job.get("status"),
        "error": job.get("error"),
        "result": result_payload,
        "progress": job.get("progress"),
        "completed_modules": completed_modules,
        "pending_modules": pending_modules,
        "current_module": current_module,
        "module_states": _build_module_states(
            completed_modules=completed_modules,
            pending_modules=pending_modules,
            current_module=current_module,
        ),
        "total_modules": job.get("total_modules") or 0,
        "interrupt_requested": bool(job.get("interrupt_requested")),
        "callback_mode": job.get("callback_mode"),
        "callback_url": job.get("callback_url"),
        "callback_delivered": job.get("callback_delivered"),
        "callback_attempts": job.get("callback_attempts"),
        "callback_last_error": job.get("callback_last_error"),
        "started_at_ts": started_at_ts,
        "finished_at_ts": finished_at_ts,
        "duration_seconds": duration_seconds,
        "started_at": _format_local_datetime(started_at_ts),
        "finished_at": _format_local_datetime(finished_at_ts),
        "diagnostics": diagnostics,
    }


__all__ = ["build_script_generate_state_data"]
