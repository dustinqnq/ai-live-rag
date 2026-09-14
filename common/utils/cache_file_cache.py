from __future__ import annotations

"""进程内 cache JSON 读取缓存与预热。

/answer 热路径会反复读取同一个 scope 下的多个小 JSON 文件。在线上 /nas/.cache
偶发抖动时，这些同步小文件读取会放大接口耗时；这里用 mtime/size 作为版本号，
在不改变缓存文件协议的前提下复用已经解析过的 JSON 对象。

当 /nas/.cache 的 scope 数量可控时，也可以启动后后台预热，把常用 JSON 提前读入
同一套缓存。请求仍然保留懒加载兜底，所以预热失败或尚未完成不会影响接口。
"""

import copy
import json
import logging
import os
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_bytes(name: str, default: int) -> int:
    value = str(os.getenv(name, str(default)) or "").strip().lower()
    if not value:
        return default
    multipliers = {
        "k": 1024,
        "kb": 1024,
        "m": 1024 * 1024,
        "mb": 1024 * 1024,
        "g": 1024 * 1024 * 1024,
        "gb": 1024 * 1024 * 1024,
    }
    for suffix, multiplier in sorted(multipliers.items(), key=lambda item: len(item[0]), reverse=True):
        if value.endswith(suffix):
            number_text = value[: -len(suffix)].strip()
            try:
                return int(float(number_text) * multiplier)
            except (TypeError, ValueError):
                return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


_CACHE_ENABLED = str(os.getenv("CACHE_JSON_MEMORY_CACHE", "1")).strip().lower() not in {
    "0",
    "false",
    "off",
    "no",
}
_MAX_ENTRIES = max(_env_int("CACHE_JSON_MAX_ENTRIES", 12000), 1)
# 每个 uvicorn worker 都是独立进程，这里限制的是单 worker 内的 JSON 缓存体积。
_MAX_BYTES = max(_env_bytes("CACHE_JSON_MAX_BYTES", 399 * 1024 * 1024), 1)
# 短时间内同一路径连续读取时，跳过 stat，避免高并发下频繁触碰 NAS 元数据。
# 若线上希望每次都严格校验 mtime，可设置 CACHE_JSON_STAT_TTL_SECONDS=0。
_STAT_TTL_SECONDS = max(_env_float("CACHE_JSON_STAT_TTL_SECONDS", 0.5), 0.0)
_PRELOAD_MAX_FILES = max(_env_int("CACHE_JSON_PRELOAD_MAX_FILES", 12000), 1)
_PRELOAD_FILENAMES = {
    "industry.json",
    "lead_capture_channel.json",
    "raw.json",
    "compressed.json",
    "answer_knowledge.json",
    "strict_qa.json",
    "sell_point.json",
    "capital_retention_hook.json",
    "marketing_index.json",
    "original_params.json",
    "trace.json",
}


@dataclass
class _JsonCacheEntry:
    value: Any
    mtime_ns: int
    size: int
    checked_at: float
    estimated_bytes: int


_LOCK = threading.RLock()
_CACHE: "OrderedDict[str, _JsonCacheEntry]" = OrderedDict()
_CACHE_BYTES = 0
_EVICTED_ENTRIES = 0
_EVICTED_BYTES = 0
_REJECTED_TOO_LARGE = 0
_REJECTED_TOO_LARGE_BYTES = 0
_LAST_LIMIT_WARNING_AT = 0.0
_LIMIT_WARNING_INTERVAL_SECONDS = 60.0


def _cache_key(path: str | Path) -> str:
    # 不用 Path.resolve，避免在 NAS 路径上为了生成 key 额外解析符号链接/父目录元数据。
    return os.path.abspath(os.path.expanduser(os.fspath(path)))


def _clone_json_value(value: Any) -> Any:
    # 下游归一化代码有少量就地补字段逻辑，返回深拷贝可避免污染进程级缓存。
    return copy.deepcopy(value)


def _estimate_json_memory_bytes(value: Any, seen: Optional[set[int]] = None) -> int:
    """估算缓存对象在当前 Python 进程中的体积，用于 per-worker LRU 淘汰。"""

    if seen is None:
        seen = set()
    obj_id = id(value)
    if obj_id in seen:
        return 0
    seen.add(obj_id)

    size = sys.getsizeof(value)
    if isinstance(value, dict):
        for key, item in value.items():
            size += _estimate_json_memory_bytes(key, seen)
            size += _estimate_json_memory_bytes(item, seen)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            size += _estimate_json_memory_bytes(item, seen)
    return size


def _warn_cache_limit_once(message: str, *args: Any) -> None:
    global _LAST_LIMIT_WARNING_AT
    now = time.monotonic()
    if now - _LAST_LIMIT_WARNING_AT < _LIMIT_WARNING_INTERVAL_SECONDS:
        return
    _LAST_LIMIT_WARNING_AT = now
    logger.warning(message, *args)


def _remember(key: str, entry: _JsonCacheEntry) -> None:
    global _CACHE_BYTES, _EVICTED_BYTES, _EVICTED_ENTRIES
    global _REJECTED_TOO_LARGE, _REJECTED_TOO_LARGE_BYTES
    if entry.estimated_bytes > _MAX_BYTES:
        with _LOCK:
            _REJECTED_TOO_LARGE += 1
            _REJECTED_TOO_LARGE_BYTES += entry.estimated_bytes
        _warn_cache_limit_once(
            "[cache_json_memory] 单个 JSON 缓存对象估算体积超过单 worker 上限，已跳过进程内缓存。"
            " path=%s estimated_bytes=%s max_bytes=%s。建议增加机器内存、降低 worker 数，或调大 CACHE_JSON_MAX_BYTES。",
            key,
            entry.estimated_bytes,
            _MAX_BYTES,
        )
        return
    with _LOCK:
        existing = _CACHE.pop(key, None)
        if existing is not None:
            _CACHE_BYTES = max(_CACHE_BYTES - existing.estimated_bytes, 0)
        _CACHE[key] = entry
        _CACHE_BYTES += entry.estimated_bytes
        _CACHE.move_to_end(key)
        while len(_CACHE) > _MAX_ENTRIES or _CACHE_BYTES > _MAX_BYTES:
            _, removed = _CACHE.popitem(last=False)
            _CACHE_BYTES = max(_CACHE_BYTES - removed.estimated_bytes, 0)
            _EVICTED_ENTRIES += 1
            _EVICTED_BYTES += removed.estimated_bytes
        if _EVICTED_ENTRIES and _CACHE_BYTES >= int(_MAX_BYTES * 0.9):
            _warn_cache_limit_once(
                "[cache_json_memory] 单 worker JSON 缓存接近上限且已发生 LRU 淘汰。"
                " cached_bytes=%s max_bytes=%s evicted_entries=%s evicted_bytes=%s。"
                "如果持续出现，请增加机器内存、降低 worker 数，或调大 CACHE_JSON_MAX_BYTES。",
                _CACHE_BYTES,
                _MAX_BYTES,
                _EVICTED_ENTRIES,
                _EVICTED_BYTES,
            )


def load_cache_json(path: str | Path) -> Any:
    """读取并解析 JSON 文件，命中缓存时返回深拷贝。

    语义尽量贴近直接 `json.load(open(path))`：文件缺失、权限错误、JSON 解析失败等
    仍由调用方按原有逻辑处理。
    """

    target = Path(path)
    if not _CACHE_ENABLED:
        with target.open("r", encoding="utf-8") as file:
            return json.load(file)

    key = _cache_key(target)
    now = time.monotonic()
    with _LOCK:
        entry = _CACHE.get(key)
        if entry is not None and _STAT_TTL_SECONDS > 0 and now - entry.checked_at <= _STAT_TTL_SECONDS:
            _CACHE.move_to_end(key)
            return _clone_json_value(entry.value)

    stat_result = target.stat()
    with _LOCK:
        entry = _CACHE.get(key)
        if (
            entry is not None
            and entry.mtime_ns == stat_result.st_mtime_ns
            and entry.size == stat_result.st_size
        ):
            entry.checked_at = now
            _CACHE.move_to_end(key)
            return _clone_json_value(entry.value)

    with target.open("r", encoding="utf-8") as file:
        value = json.load(file)

    cached_value = _clone_json_value(value)
    _remember(
        key,
        _JsonCacheEntry(
            value=cached_value,
            mtime_ns=stat_result.st_mtime_ns,
            size=stat_result.st_size,
            checked_at=now,
            estimated_bytes=_estimate_json_memory_bytes(cached_value),
        ),
    )
    return value


def read_cache_json(path: str | Path, default: Any = None) -> Any:
    """容错读取 JSON，失败时返回 default。"""

    try:
        return load_cache_json(path)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return default


def invalidate_cache_json(path: str | Path) -> None:
    """缓存文件被本进程写入/替换后主动失效，避免短 TTL 内读到旧对象。"""

    global _CACHE_BYTES
    key = _cache_key(path)
    with _LOCK:
        entry = _CACHE.pop(key, None)
        if entry is not None:
            _CACHE_BYTES = max(_CACHE_BYTES - entry.estimated_bytes, 0)


def invalidate_cache_tree(path: str | Path) -> None:
    """清理某个目录下的所有缓存项。"""

    global _CACHE_BYTES
    prefix = _cache_key(path).rstrip(os.sep) + os.sep
    with _LOCK:
        for key in list(_CACHE.keys()):
            if key.startswith(prefix):
                entry = _CACHE.pop(key, None)
                if entry is not None:
                    _CACHE_BYTES = max(_CACHE_BYTES - entry.estimated_bytes, 0)


def clear_cache_json_memory() -> None:
    """测试或维护场景使用：清空进程内 JSON 缓存。"""

    global _CACHE_BYTES, _EVICTED_ENTRIES, _EVICTED_BYTES
    global _REJECTED_TOO_LARGE, _REJECTED_TOO_LARGE_BYTES
    with _LOCK:
        _CACHE.clear()
        _CACHE_BYTES = 0
        _EVICTED_ENTRIES = 0
        _EVICTED_BYTES = 0
        _REJECTED_TOO_LARGE = 0
        _REJECTED_TOO_LARGE_BYTES = 0


def _read_proc_meminfo_bytes() -> dict[str, int]:
    """读取 Linux /proc/meminfo，返回机器总内存和当前可用内存。"""

    path = Path("/proc/meminfo")
    if not path.exists():
        return {}
    result: dict[str, int] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if ":" not in line:
                continue
            key, raw_value = line.split(":", 1)
            parts = raw_value.strip().split()
            if not parts:
                continue
            try:
                value = int(parts[0])
            except ValueError:
                continue
            unit = parts[1].lower() if len(parts) > 1 else ""
            result[key] = value * 1024 if unit == "kb" else value
    except OSError:
        return {}
    return result


def _get_current_rss_bytes() -> int:
    """返回当前 worker 进程 RSS；Linux 优先读 /proc/self/statm。"""

    statm_path = Path("/proc/self/statm")
    page_size = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
    try:
        parts = statm_path.read_text(encoding="utf-8").split()
        if len(parts) >= 2:
            return int(parts[1]) * int(page_size)
    except (OSError, ValueError):
        return 0
    return 0


def get_cache_json_memory_stats() -> dict[str, Any]:
    """返回当前 worker 进程内 JSON 缓存体积，便于启动预热日志观测。"""

    meminfo = _read_proc_meminfo_bytes()
    with _LOCK:
        return {
            "enabled": _CACHE_ENABLED,
            "pid": os.getpid(),
            "entries": len(_CACHE),
            "estimated_bytes": _CACHE_BYTES,
            "max_entries": _MAX_ENTRIES,
            "max_bytes": _MAX_BYTES,
            "usage_percent": int((_CACHE_BYTES / _MAX_BYTES) * 10000) / 100,
            "evicted_entries": _EVICTED_ENTRIES,
            "evicted_bytes": _EVICTED_BYTES,
            "rejected_too_large": _REJECTED_TOO_LARGE,
            "rejected_too_large_bytes": _REJECTED_TOO_LARGE_BYTES,
            "process_rss_bytes": _get_current_rss_bytes(),
            "system_mem_total_bytes": meminfo.get("MemTotal", 0),
            "system_mem_available_bytes": meminfo.get("MemAvailable", 0),
        }


def _iter_scope_json_files(cache_root: Path, filenames: Optional[Iterable[str]] = None) -> Iterable[Path]:
    # 预热只允许明确的 JSON 文件名，避免把日志、临时文件或其它杂项文件读进内存。
    wanted = sorted(
        {
            str(filename)
            for filename in (filenames or _PRELOAD_FILENAMES)
            if str(filename).endswith(".json")
        }
    )
    for scope_dir in cache_root.iterdir():
        if not scope_dir.is_dir():
            continue
        name = scope_dir.name
        # 上传临时目录、备份目录、隐藏目录都不参与预热，避免读到半成品。
        if name.startswith(".") or name.startswith(".upload_"):
            continue
        # 只预热业务 scope 目录；本地调试目录即使碰巧含有 original_params.json 也跳过。
        if not any((scope_dir / marker).is_file() for marker in ("industry.json", "compressed.json", "raw.json")):
            continue
        for filename in wanted:
            path = scope_dir / filename
            if path.is_file():
                yield path


def preload_cache_json_tree(
    cache_root: str | Path,
    *,
    max_files: Optional[int] = None,
    filenames: Optional[Iterable[str]] = None,
) -> dict[str, Any]:
    """预热 cache_root 下 scope 目录里的常用 JSON 文件。

    该函数是同步的，供启动后台线程调用；返回轻量统计，方便日志观察预热效果。
    """

    started = time.perf_counter()
    before_memory_stats = get_cache_json_memory_stats()
    root = Path(cache_root)
    stats = {
        "cache_root": str(root),
        "enabled": _CACHE_ENABLED,
        "max_bytes": _MAX_BYTES,
        "attempted": 0,
        "loaded": 0,
        "failed": 0,
        "failed_paths": [],
        "skipped": 0,
        "elapsed_ms": 0.0,
    }
    if not _CACHE_ENABLED or not root.is_dir():
        memory_stats = get_cache_json_memory_stats()
        stats["cached_entries"] = memory_stats["entries"]
        stats["cached_bytes"] = memory_stats["estimated_bytes"]
        stats["usage_percent"] = memory_stats["usage_percent"]
        stats["process_rss_bytes"] = memory_stats["process_rss_bytes"]
        stats["system_mem_total_bytes"] = memory_stats["system_mem_total_bytes"]
        stats["system_mem_available_bytes"] = memory_stats["system_mem_available_bytes"]
        stats["evicted_entries"] = 0
        stats["evicted_bytes"] = 0
        stats["rejected_too_large"] = 0
        stats["rejected_too_large_bytes"] = 0
        stats["limit_reached"] = False
        stats["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 2)
        return stats

    limit = max_files if isinstance(max_files, int) and max_files > 0 else _PRELOAD_MAX_FILES
    for path in _iter_scope_json_files(root, filenames=filenames):
        if stats["attempted"] >= limit:
            stats["skipped"] += 1
            continue
        stats["attempted"] += 1
        try:
            load_cache_json(path)
            stats["loaded"] += 1
        except Exception as exc:
            stats["failed"] += 1
            failed_paths = stats.get("failed_paths")
            if isinstance(failed_paths, list) and len(failed_paths) < 5:
                failed_paths.append({"path": str(path), "error": str(exc)})

    memory_stats = get_cache_json_memory_stats()
    stats["cached_entries"] = memory_stats["entries"]
    stats["cached_bytes"] = memory_stats["estimated_bytes"]
    stats["usage_percent"] = memory_stats["usage_percent"]
    stats["process_rss_bytes"] = memory_stats["process_rss_bytes"]
    stats["system_mem_total_bytes"] = memory_stats["system_mem_total_bytes"]
    stats["system_mem_available_bytes"] = memory_stats["system_mem_available_bytes"]
    stats["evicted_entries"] = memory_stats["evicted_entries"] - int(before_memory_stats["evicted_entries"])
    stats["evicted_bytes"] = memory_stats["evicted_bytes"] - int(before_memory_stats["evicted_bytes"])
    stats["rejected_too_large"] = memory_stats["rejected_too_large"] - int(before_memory_stats["rejected_too_large"])
    stats["rejected_too_large_bytes"] = memory_stats["rejected_too_large_bytes"] - int(
        before_memory_stats["rejected_too_large_bytes"]
    )
    stats["limit_reached"] = bool(
        stats["evicted_entries"]
        or stats["rejected_too_large"]
        or float(stats["usage_percent"]) >= 90.0
    )
    stats["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 2)
    return stats


__all__ = [
    "clear_cache_json_memory",
    "get_cache_json_memory_stats",
    "invalidate_cache_json",
    "invalidate_cache_tree",
    "load_cache_json",
    "preload_cache_json_tree",
    "read_cache_json",
]
