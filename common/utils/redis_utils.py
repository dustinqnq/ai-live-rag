from __future__ import annotations

import json
import os
import urllib.parse
from typing import Any, Dict, Optional

try:
    from redis import asyncio as aioredis
except ImportError:
    aioredis = None

from .fetch_api import getRedisSetting

JOB_TTL_SECONDS = 2 * 24 * 60 * 60
CONSTRUCT_JOB_NAMESPACE = "construct_job"
ORALIZE_JOB_NAMESPACE = "oralize_job"
SCRIPT_GENERATION_JOB_NAMESPACE = "script_generation_job"

_redis_setting = None
_redis_client: Optional[Any] = None


def _get_redis_url() -> str:
    """
    Build Redis URL from REDIS_URL first, then Apollo Redis config.
    """
    global _redis_setting

    env_url = os.getenv("REDIS_URL")
    if env_url:
        return env_url

    _redis_setting = getRedisSetting()
    if not _redis_setting or not getattr(_redis_setting, "Host", None):
        raise RuntimeError(
            "Redis configuration is missing. Set REDIS_URL or provide Apollo Redis settings."
        )

    password = getattr(_redis_setting, "Password", "") or ""
    auth_part = ""
    if password:
        auth_part = f":{urllib.parse.quote_plus(str(password))}@"
    return f"redis://{auth_part}{_redis_setting.Host}:{_redis_setting.Port}/{_redis_setting.Db}"


def _get_redis() -> aioredis.Redis:
    """
    Lazily create and return a shared async Redis client.
    """
    if aioredis is None:
        raise RuntimeError("redis[async] is not installed; install redis[async] to enable job cache.")

    global _redis_client
    if _redis_client is None:
        _redis_client = aioredis.from_url(_get_redis_url(), decode_responses=True)
    return _redis_client


def _job_redis_key(job_id: str, namespace: str = CONSTRUCT_JOB_NAMESPACE) -> str:
    return f"{namespace}:{job_id}"


def _serialize_bool(value: bool) -> str:
    return "1" if value else "0"


def _deserialize_bool(value: Optional[str]) -> Optional[bool]:
    if value is None:
        return None

    normalized = value.strip().lower()
    if normalized == "":
        return None
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    return None


def _deserialize_int(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None

    normalized = value.strip()
    if normalized == "":
        return None

    try:
        return int(normalized)
    except ValueError:
        return None


async def _set_job_status_redis(
    job_id: str,
    status: str,
    error: Optional[str] = None,
    *,
    result: Optional[str] = None,
    namespace: str = CONSTRUCT_JOB_NAMESPACE,
    callback_mode: Optional[str] = None,
    callback_url: Optional[str] = None,
    callback_delivered: Optional[bool] = None,
    callback_attempts: Optional[int] = None,
    callback_last_error: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Persist job status in Redis and refresh TTL.
    """
    mapping: Dict[str, str] = {
        "status": status,
        "error": error or "",
        "result": result or "",
    }
    if callback_mode is not None:
        mapping["callback_mode"] = callback_mode
    if callback_url is not None:
        mapping["callback_url"] = callback_url
    if callback_delivered is not None:
        mapping["callback_delivered"] = _serialize_bool(callback_delivered)
    if callback_attempts is not None:
        mapping["callback_attempts"] = str(callback_attempts)
    if callback_last_error is not None:
        mapping["callback_last_error"] = callback_last_error
    if isinstance(extra, dict):
        for key, value in extra.items():
            key_text = str(key or "").strip()
            if not key_text:
                continue
            mapping[key_text] = _stringify_redis_value(value)

    redis = _get_redis()
    key = _job_redis_key(job_id, namespace=namespace)
    await redis.hset(key, mapping=mapping)
    await redis.expire(key, JOB_TTL_SECONDS)


def _coerce_redis_value(value: str) -> Any:
    text = (value or "").strip()
    if text == "":
        return ""
    lowered = text.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in {"none", "null"}:
        return None
    try:
        if "." in text:
            return float(text)
        return int(text)
    except ValueError:
        pass
    if (text.startswith("{") and text.endswith("}")) or (text.startswith("[") and text.endswith("]")):
        try:
            return json.loads(text)
        except (TypeError, ValueError, json.JSONDecodeError):
            return text
    return text


def _stringify_redis_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


async def _set_job_status_redis_with_meta(
    job_id: str,
    status: str,
    error: Optional[str] = None,
    *,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    """
    在Redis中存储作业状态，并附加可选元数据字段（同样受TTL控制）。
    """
    redis = _get_redis()
    key = _job_redis_key(job_id)
    mapping: Dict[str, str] = {
        "status": status,
        "error": error or "",
    }
    if isinstance(meta, dict):
        for k, v in meta.items():
            key_text = str(k or "").strip()
            if not key_text:
                continue
            mapping[key_text] = _stringify_redis_value(v)
    await redis.hset(key, mapping=mapping)
    await redis.expire(key, JOB_TTL_SECONDS)


async def _set_job_callback_status_redis(
    job_id: str,
    *,
    callback_delivered: Optional[bool] = None,
    callback_attempts: Optional[int] = None,
    callback_last_error: Optional[str] = None,
    namespace: str = CONSTRUCT_JOB_NAMESPACE,
) -> None:
    """
    Update callback delivery metadata only and refresh TTL.
    """
    mapping: Dict[str, str] = {}
    if callback_delivered is not None:
        mapping["callback_delivered"] = _serialize_bool(callback_delivered)
    if callback_attempts is not None:
        mapping["callback_attempts"] = str(callback_attempts)
    if callback_last_error is not None:
        mapping["callback_last_error"] = callback_last_error
    if not mapping:
        return

    redis = _get_redis()
    key = _job_redis_key(job_id, namespace=namespace)
    await redis.hset(key, mapping=mapping)
    await redis.expire(key, JOB_TTL_SECONDS)


async def _get_job_status_redis(
    job_id: str,
    *,
    namespace: str = CONSTRUCT_JOB_NAMESPACE,
) -> Dict[str, Any] | None:
    """
    Read job status from Redis; return None when job does not exist.
    """
    redis = _get_redis()
    data = await redis.hgetall(_job_redis_key(job_id, namespace=namespace))
    if not data:
        return None

    parsed: Dict[str, Any] = {}
    for k, v in data.items():
        parsed[str(k)] = _coerce_redis_value(str(v))

    parsed["status"] = str(parsed.get("status") or "")
    parsed["error"] = parsed.get("error") or None
    parsed["result"] = parsed.get("result") or None
    parsed["callback_mode"] = parsed.get("callback_mode") or None
    parsed["callback_url"] = parsed.get("callback_url") or None
    parsed["callback_delivered"] = _deserialize_bool(data.get("callback_delivered"))
    parsed["callback_attempts"] = _deserialize_int(data.get("callback_attempts"))
    parsed["callback_last_error"] = parsed.get("callback_last_error") or None
    
    return parsed


__all__ = [
    "_get_redis",
    "_set_job_status_redis",
    "_set_job_status_redis_with_meta",
    "_set_job_callback_status_redis",
    "_get_job_status_redis",
]
