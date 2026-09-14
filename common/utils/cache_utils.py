from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from datetime import timedelta
from typing import Any, Dict
from typing import Optional

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None


def _get_cache_root() -> str:
    """
    根据GO_ENV环境变量决定缓存根目录。

    - 如果GO_ENV == "dev"：使用本地".cache"目录
    - 否则：使用"/nas/.cache"目录
    """
    go_env = (os.getenv("GO_ENV") or "").strip().lower()
    if go_env == "dev":
        return ".cache"
    return "/nas/.cache"


def _get_construct_cache_log_path() -> Path:
    cache_root = Path(_get_cache_root())
    cache_root.mkdir(parents=True, exist_ok=True)
    return cache_root / "construct_cache_input.log"

def _parse_log_line_timestamp(line: str) -> Optional[datetime]:
    stripped = line.strip()
    if not stripped:
        return None

    # 新格式: <iso_timestamp>\t<message>
    if "\t" in stripped:
        ts, _ = stripped.split("\t", 1)
        try:
            dt = datetime.fromisoformat(ts)
            if dt.tzinfo is not None:
                dt = dt.astimezone().replace(tzinfo=None)
            return dt
        except ValueError:
            pass

    # 兼容旧格式(JSON): {"timestamp":"...","payload":...}
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
        except (json.JSONDecodeError, TypeError, ValueError):
            return None
        ts = obj.get("timestamp")
        if not isinstance(ts, str):
            return None
        try:
            dt = datetime.fromisoformat(ts)
            if dt.tzinfo is not None:
                dt = dt.astimezone().replace(tzinfo=None)
            return dt
        except ValueError:
            return None

    return None


def _append_construct_cache_log_line(message: str) -> None:
    """
    向construct_cache日志写入一行，并仅保留最近7天记录。
    """
    log_path = _get_construct_cache_log_path()
    now = datetime.now()
    cutoff = now - timedelta(days=7)
    new_line = f"{now.isoformat(timespec='seconds')}\t{message}\n"

    with log_path.open("a+", encoding="utf-8") as f:
        if fcntl is not None:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.seek(0)
            existing_lines = f.readlines()

            retained: list[str] = []
            for line in existing_lines:
                ts = _parse_log_line_timestamp(line)
                if ts is None:
                    continue
                if ts >= cutoff:
                    retained.append(line if line.endswith("\n") else line + "\n")

            f.seek(0)
            f.truncate(0)
            f.writelines(retained)
            f.write(new_line)
            f.flush()
        finally:
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def log_construct_cache_input(payload: Dict[str, Any]) -> None:
    """
    记录construct_cache接口的输入参数到标准输出和日志文件。

    日志文件路径:
    - GO_ENV=dev: .cache/construct_cache_input.log
    - 其他环境: /nas/.cache/construct_cache_input.log
    """
    scope_id = str(payload.get("scope_id") or payload.get("id") or "").strip()
    nested_payload = payload.get("payload")
    if not scope_id and isinstance(nested_payload, dict):
        scope_id = str(nested_payload.get("scope_id") or nested_payload.get("id") or "").strip()

    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "scope_id": scope_id,
        "payload": payload,
    }
    line = json.dumps(record, ensure_ascii=False, default=str)

    print(f"[construct_cache][input] {line}", flush=True)
    try:
        _append_construct_cache_log_line(f"[construct_cache][input] {line}")
    except Exception as exc:  # pragma: no cover
        print(f"[construct_cache][log_error] failed to write input log: {exc}", flush=True)


def log_construct_cache_event(scope_id: str, message: str) -> None:
    """
    记录construct_cache流程中的阶段性日志（如开始构建、变更点、完成等）。
    """
    log_line = f"[construct_cache][scope_id={scope_id}] {message}"
    print(log_line, flush=True)
    try:
        _append_construct_cache_log_line(log_line)
    except Exception as exc:  # pragma: no cover
        print(f"[construct_cache][log_error] failed to write event log: {exc}", flush=True)


__all__ = [
    "_get_cache_root",
    "log_construct_cache_input",
    "log_construct_cache_event",
]
