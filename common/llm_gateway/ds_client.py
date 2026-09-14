# ds_client
import os
import asyncio
import time
import hashlib
import json
import uuid
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from datetime import datetime, timedelta
from urllib.parse import urljoin
import urllib.parse


def _ensure_repo_root_on_path() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    repo_root_text = str(repo_root)
    if repo_root_text not in sys.path:
        sys.path.insert(0, repo_root_text)


try:
    from ..utils import getVisionProxySetting, getRedisSetting
except ImportError:
    _ensure_repo_root_on_path()
    from common.utils import getVisionProxySetting, getRedisSetting
try:
    from .langfuse_config import configure_langfuse_env
    from .langfuse_trace import (
        flush_langfuse,
        log_langfuse_failure_to_answer_log,
        log_langfuse_trace_context_async,
    )
except ImportError:
    _ensure_repo_root_on_path()
    from common.llm_gateway.langfuse_config import configure_langfuse_env
    from common.llm_gateway.langfuse_trace import (
        flush_langfuse,
        log_langfuse_failure_to_answer_log,
        log_langfuse_trace_context_async,
    )

import logging
import aiohttp

LLM_REQUEST_TIMEOUT_SECONDS = 180

# Optional Redis dependency (used for cross-process cache sharing)
try:
    from redis import asyncio as aioredis
except ImportError:  # pragma: no cover - optional dependency at runtime
    aioredis = None  # type: ignore[assignment]

# Lazy global Redis client for ds_client caching
_ds_redis_client: Optional[Any] = None
_ds_redis_url: Optional[str] = None

_REDIS_UNLOCK_SCRIPT = """
if redis.call("get", KEYS[1]) == ARGV[1] then
  return redis.call("del", KEYS[1])
else
  return 0
end
"""


def _get_ds_redis_url() -> Optional[str]:
    """
    Build Redis URL from REDIS_URL env var or Apollo Redis settings.

    Returns None if Redis is not configured.
    """
    if os.getenv("REDIS_URL"):
        return os.getenv("REDIS_URL")

    try:
        setting = getRedisSetting()
    except Exception:
        # Apollo config may be unavailable in some environments; treat as "no Redis"
        return None

    host = getattr(setting, "Host", None) if setting else None
    if not host:
        return None

    password = getattr(setting, "Password", "") or ""
    auth_part = ""
    if password:
        auth_part = f":{urllib.parse.quote_plus(str(password))}@"

    port = getattr(setting, "Port", None) or 6379
    db = getattr(setting, "Db", None)
    if db is None or db == "":
        db = 0
    return f"redis://{auth_part}{host}:{port}/{db}"


def _get_ds_redis() -> Optional[Any]:
    """
    Lazily create and return a global async Redis client for ds_client caching.

    Returns None if Redis is not configured or redis[async] isn't installed.
    """
    if aioredis is None:
        return None

    global _ds_redis_client, _ds_redis_url
    if _ds_redis_client is not None:
        return _ds_redis_client

    if _ds_redis_url is None:
        _ds_redis_url = _get_ds_redis_url()
    if not _ds_redis_url:
        return None

    _ds_redis_client = aioredis.from_url(_ds_redis_url, decode_responses=True)
    return _ds_redis_client

# 添加一个函数来关闭Redis客户端
async def _close_ds_redis():
    """
    关闭全局Redis客户端连接
    """
    global _ds_redis_client
    if _ds_redis_client is not None:
        try:
            await _ds_redis_client.aclose()
            _ds_redis_client = None
        except Exception as e:
            # 忽略关闭过程中的任何错误
            pass

def cleanup_resources():
    """
    清理资源，包括Redis连接
    """
    import atexit
    import signal
    
    async def _cleanup():
        await _close_ds_redis()
    
    # 使用atexit确保在程序退出时调用清理函数
    def cleanup_handler():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(_cleanup())
        except Exception:
            pass
        finally:
            loop.close()
    
    atexit.register(cleanup_handler)

# 调用清理函数注册器
cleanup_resources()

try:
    from .langfuse_config import configure_langfuse_env
except ImportError:
    _ensure_repo_root_on_path()
    from common.llm_gateway.langfuse_config import configure_langfuse_env

configure_langfuse_env()
from langfuse import get_client, observe
try:
    from .llm_utils import parse_deepseek_response, transform_tools, transform_tc
    from .memory_manager import MemoryManager
    from .llm_config import CONCURRENCY_LIMITS_DS
except ImportError:
    _ensure_repo_root_on_path()
    from common.llm_gateway.llm_utils import parse_deepseek_response, transform_tools, transform_tc
    from common.llm_gateway.memory_manager import MemoryManager
    from common.llm_gateway.llm_config import CONCURRENCY_LIMITS_DS

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class _UpstreamErrorEnvelope(RuntimeError):
    """网关以 HTTP 200 返回的业务错误信封（如智谱 ``{"code": ...}``）。"""

    def __init__(self, message: str, *, code: Any = None):
        super().__init__(message)
        self.code = code


class MyProxyClient:
    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None
    ):
        # Prefer explicit args → VisionProxy config → environment variables
        cfg = getVisionProxySetting()
        cfg_base = getattr(cfg, "ApiBase", None)
        cfg_key = getattr(cfg, "ApiKey", None)
        cfg_secret = getattr(cfg, "ApiSecret", None)

        self.base_url = base_url or cfg_base or os.getenv("MY_API_BASE_URL")
        self.api_key = api_key or cfg_key or os.getenv("MY_API_KEY")
        self.api_secret = api_secret or cfg_secret or os.getenv("MY_API_SECRET")

        if not all([self.base_url, self.api_key, self.api_secret]):
            raise ValueError(
                "Vision proxy credentials must be provided via VisionProxy config or environment "
                "(ApiBase/ApiKey/ApiSecret or MY_API_BASE_URL/MY_API_KEY/MY_API_SECRET)."
            )
        self.chat_completion_path = "/v1/proxy/common/chat/completions"
        self._message_cache: Dict[str, Dict] = {}
        # structure: {
        #   "<json-of-messages>": {
        #       "context_id": str,
        #       "messages": List[Dict],
        #       "expires_at": datetime,
        #       "ttl": int,
        #       "current_total_tokens": int
        #   }
        # }
        self._semaphores: Dict[str, asyncio.Semaphore] = {
            ds: asyncio.Semaphore(limit)
            for ds, limit in CONCURRENCY_LIMITS_DS.items()
        }
        # fallback semaphore if model is missing
        default_limit = 20
        self._default_semaphore = asyncio.Semaphore(default_limit)
        self._http_session: Optional[aiohttp.ClientSession] = None
        self._http_session_loop: Optional[asyncio.AbstractEventLoop] = None

    async def _get_http_session(self) -> aiohttp.ClientSession:
        loop = asyncio.get_running_loop()
        session = self._http_session
        if session is not None and not session.closed:
            if self._http_session_loop is loop:
                return session
            await session.close()

        connector = aiohttp.TCPConnector(
            limit=100,
            ttl_dns_cache=300,
            keepalive_timeout=30,
            enable_cleanup_closed=True,
        )
        self._http_session = aiohttp.ClientSession(
            connector=connector,
            timeout=aiohttp.ClientTimeout(total=None),
        )
        self._http_session_loop = loop
        return self._http_session

    async def aclose(self) -> None:
        session = self._http_session
        self._http_session = None
        self._http_session_loop = None
        if session is not None and not session.closed:
            await session.close()

    @staticmethod
    def _resolve_api_model_name(model_name: str, vendor: str) -> str:
        """
        Normalize outbound model names for vendor-specific gateways.

        Some vendors (e.g. mytepro) expect the provider prefix to be part of
        the `model` field value, such as `mytepro:qwen3-4b-instruct-2507`.
        """
        normalized_model = str(model_name or "").strip()
        normalized_vendor = str(vendor or "").strip().lower()
        aliyun_prefix = "aliyun:"
        if normalized_vendor == "aliyun" and normalized_model.lower().startswith(aliyun_prefix):
            return normalized_model[len(aliyun_prefix):]
        if normalized_vendor == "mytepro" and normalized_model:
            if normalized_model.lower().startswith("mytepro:"):
                return normalized_model
            return f"mytepro:{normalized_model}"
        return normalized_model

    @staticmethod
    def _is_retryable_http_status(status: int) -> bool:
        # Retry throttling and transient server-side failures.
        if status in {408, 409, 429}:
            return True
        return status >= 500

    @staticmethod
    def _is_non_retryable_error_body(error_body: str) -> bool:
        text = (error_body or "").lower()
        if not text:
            return False
        markers = (
            "invalid_parameter_error",
            "invalid_request_error",
            "unsupported input format",
            "internalerror.algo.invalidparameter",
            "<400>",
        )
        return any(marker in text for marker in markers)

    @staticmethod
    def _extract_error_envelope(response_json: Dict[str, Any]) -> Optional[str]:
        """识别响应体中的网关业务错误信封。

        部分上游（如智谱 BigModel / 网关透传）在 HTTP 200 下以
        ``{"code": ..., "msg": ...}`` 表示错误，而不是 OpenAI 风格的 ``error`` 字段。
        仅当响应缺少 choices/output 时才调用。
        """
        code = response_json.get("code")
        if code is None:
            return None
        msg = response_json.get("msg") or response_json.get("message")
        detail = f"code={code}"
        if msg:
            detail += f", msg={msg}"
        return detail

    @staticmethod
    def _is_retryable_upstream_code(code: Any) -> bool:
        """判断网关错误信封中的 code 是否属于可重试的瞬时错误。"""
        if code is None:
            return False
        try:
            numeric = int(str(code).strip())
        except (TypeError, ValueError):
            return False
        # HTTP 5xx / 429 / 408 / 409 均视为瞬时错误
        if numeric in {408, 409, 429}:
            return True
        if numeric >= 500:
            return True
        # 智谱 BigModel 常见瞬时错误码（并发超限 / 服务过载）
        if numeric in {1001, 1003, 1004, 1005}:
            return True
        return False

    def _generate_headers(
        self,
        body_str: str,
        vendor: str,
        auth_method: str
    ) -> Dict[str, str]:
        """
        auth_method: "signature" or "bearer"
        """
        if auth_method == "bearer":
            return {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type":   "application/json",
            }

        # signature mode
        ts = str(int(time.time()))
        body_md5 = hashlib.md5(body_str.encode("utf-8")).hexdigest()
        sig_raw = self.api_key + self.api_secret + ts + body_md5
        sign    = hashlib.md5(sig_raw.encode("utf-8")).hexdigest()
        return {
            "x-vision-api-key":   self.api_key,
            "x-vision-timestamp": ts,
            "x-vision-sign":      sign,
            "x-vision-vendor":    vendor,
            "Content-Type":       "application/json",
        }

    def _mytepro_chat_completion_url(self) -> str:
        base = (self.base_url or "").rstrip("/")
        if base.endswith("/api/v1"):
            return f"{base}/chat/completions"
        return f"{base}/api/v1/chat/completions"

    @staticmethod
    def _should_disable_thinking(
        model_name: str,
        vendor: str,
    ) -> bool:
        """对 DeepSeek 和 GLM 模型显式关闭 thinking/reasoning。"""
        normalized_model = (
            str(model_name or "")
            .strip()
            .lower()
            .removeprefix("aliyun:")
        )
        _ = vendor
        return normalized_model.startswith(("deepseek", "glm-"))

    async def create_cache_context(
        self,
        messages: List[Dict[str, str]],
        model: str,
        ttl: int = 3600,
        mode: str = "common_prefix",
        vendor: str = "bytedance",
    ) -> str:
        url     = urljoin(self.base_url, "/v1/redirect/bytedance/api/v3/context/create")
        payload = {"model": model, "ttl": ttl, "mode": mode, "messages": messages}
        body    = json.dumps(payload, separators=(",", ":"))
        headers = self._generate_headers(body, vendor, "bearer")

        timeout = aiohttp.ClientTimeout(total=LLM_REQUEST_TIMEOUT_SECONDS)
        session = await self._get_http_session()
        async with session.post(url, headers=headers, data=body, timeout=timeout) as resp:
            resp.raise_for_status()
            data = await resp.json()

        return data["id"]

    async def _create_doubao_context(
        self,
        input_text: str,
        model: str,
        ttl: int = 3600,
        vendor: str = "bytedance",
    ) -> Optional[str]:
        # ttl is not currently used in Doubao prefix caching request payload but kept for interface consistency
        _ = ttl
        url = urljoin(self.base_url, "/v1/redirect/bytedance/api/v3/responses")
        # Doubao example doesn't show ttl in request body, but maybe it's implicit or handled elsewhere?
        # User example:
        # "caching": {"type": "enabled", "prefix": true},
        # "thinking": {"type": "disabled"}
        
        payload = {
            "model": model,
            "input": input_text,
            "caching": {
                "type": "enabled",
                "prefix": True
            },
            "thinking": {
                "type": "disabled"
            }
        }
        body = json.dumps(payload, separators=(",", ":"))
        headers = self._generate_headers(body, vendor, "bearer")
        
        timeout = aiohttp.ClientTimeout(total=LLM_REQUEST_TIMEOUT_SECONDS)
        session = await self._get_http_session()
        async with session.post(url, headers=headers, data=body, timeout=timeout) as resp:
            if not resp.ok:
                error_text = await resp.text()
                if resp.status == 400 and "input tokens must be greater than 1024" in error_text:
                    logger.warning("Doubao caching skipped: input too short (%s)", error_text)
                    return None
                logger.error("Doubao context creation failed: %s - %s", resp.status, error_text)
                resp.raise_for_status()
            data = await resp.json()
        
        return data["id"]

    @staticmethod
    def _clone_message(msg: Dict[str, Any]) -> Dict[str, Any]:
        role = str(msg.get("role") or "user")
        content = msg.get("content", "")
        if isinstance(content, list):
            cloned_content = [dict(part) if isinstance(part, dict) else part for part in content]
        elif isinstance(content, dict):
            cloned_content = dict(content)
        else:
            cloned_content = content
        return {"role": role, "content": cloned_content}

    @staticmethod
    def _to_text(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            chunks: List[str] = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str):
                        chunks.append(text)
                    else:
                        chunks.append(str(item))
                else:
                    chunks.append(str(item))
            return "".join(chunks)
        if isinstance(content, dict):
            text = content.get("text")
            if isinstance(text, str):
                return text
            return str(content)
        return str(content)

    @classmethod
    def _apply_aliyun_cache_control(
        cls,
        messages: List[Dict[str, Any]],
        cache_control_type: str = "ephemeral",
    ) -> List[Dict[str, Any]]:
        if not messages:
            return []

        normalized = [cls._clone_message(m) for m in messages]
        target = normalized[-1]
        raw_content = target.get("content", "")

        if isinstance(raw_content, list):
            parts: List[Dict[str, Any]] = []
            for part in raw_content:
                if isinstance(part, dict):
                    item = dict(part)
                    item["type"] = "text"
                    item["text"] = cls._to_text(item.get("text"))
                    parts.append(item)
                else:
                    parts.append({"type": "text", "text": cls._to_text(part)})
            if not parts:
                parts = [{"type": "text", "text": ""}]
            parts[-1]["cache_control"] = {"type": cache_control_type}
            target["content"] = parts
            return normalized

        target["content"] = [
            {
                "type": "text",
                "text": cls._to_text(raw_content),
                "cache_control": {"type": cache_control_type},
            }
        ]
        return normalized

    @classmethod
    def _build_aliyun_explicit_cache_messages(
        cls,
        cache_messages: List[Dict[str, Any]],
        conversation_history: List[Dict[str, Any]],
        cache_control_type: str = "ephemeral",
    ) -> List[Dict[str, Any]]:
        prefix_messages = [cls._clone_message(m) for m in cache_messages if isinstance(m, dict)]
        if prefix_messages:
            prefix_messages = cls._apply_aliyun_cache_control(
                prefix_messages,
                cache_control_type=cache_control_type,
            )
        history_messages = [cls._clone_message(m) for m in conversation_history if isinstance(m, dict)]
        return prefix_messages + history_messages

    @classmethod
    def _normalize_conversation_messages(
        cls,
        conversation_messages: Optional[List[Dict[str, Any]]],
    ) -> Optional[List[Dict[str, Any]]]:
        if conversation_messages is None:
            return None
        if not isinstance(conversation_messages, list):
            return []
        normalized: List[Dict[str, Any]] = []
        for item in conversation_messages:
            if not isinstance(item, dict):
                continue
            role = cls._to_text(item.get("role")).strip().lower()
            content = item.get("content")
            content_text = cls._to_text(content).strip()
            if role not in {"system", "user", "assistant"} or not content_text:
                continue
            normalized.append({"role": role, "content": cls._clone_message({"role": role, "content": content})["content"]})
        return normalized

    @classmethod
    def _extract_last_user_prompt(
        cls,
        conversation_messages: Optional[List[Dict[str, Any]]],
    ) -> str:
        if not conversation_messages:
            return ""
        for msg in reversed(conversation_messages):
            if cls._to_text(msg.get("role")).strip().lower() != "user":
                continue
            content = cls._to_text(msg.get("content")).strip()
            if content:
                return content
        return ""

    @observe(as_type="generation", name="llm_call")
    async def  send_prompt(
        self,
        memory_manager: "MemoryManager",
        user_prompt: Optional[str] = None,
        conversation_messages: Optional[List[Dict[str, Any]]] = None,
        model_name: str = "DeepSeek-R1",
        vendor: str = "bytedance",
        temperature: float = 0.0,
        max_tokens: int = 4096,
        top_p: float = 1.0,
        response_format: Optional[Dict[str, Any]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict]] = None,
        retries: int = 3,
        delay: float = 2.0,
        cache_messages: Optional[List[Dict[str, Any]]] = None,
        cache_ttl: int = 3600,
        cache_mode: str = "common_prefix",
        auth_method: str = "signature",
        cache_control_type: str = "ephemeral",
        request_timeout_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        sem_key = model_name
        if isinstance(model_name, str) and ":" in model_name:
            sem_key = model_name.split(":", 1)[1]
        sem = self._semaphores.get(model_name) or self._semaphores.get(sem_key, self._default_semaphore)
        normalized_conversation = self._normalize_conversation_messages(conversation_messages)
        if normalized_conversation is not None:
            effective_messages: List[Dict[str, Any]] = [
                self._clone_message(m)
                for m in memory_manager.get_conversation_history()
                if isinstance(m, dict)
            ]
            if normalized_conversation:
                effective_messages.extend(
                    self._clone_message(m) for m in normalized_conversation
                )
                if not user_prompt:
                    user_prompt = self._extract_last_user_prompt(normalized_conversation)
            elif user_prompt:
                normalized_user_prompt = self._to_text(user_prompt).strip()
                if normalized_user_prompt:
                    effective_messages.append({"role": "user", "content": normalized_user_prompt})
                    user_prompt = normalized_user_prompt
        else:
            if user_prompt:
                normalized_user_prompt = self._to_text(user_prompt).strip()
                if normalized_user_prompt:
                    memory_manager.append_message({"role": "user", "content": normalized_user_prompt})
                    user_prompt = normalized_user_prompt
            effective_messages = memory_manager.get_conversation_history()

        normalized_tools = transform_tools(tools)
        normalized_tc = transform_tc(tool_choice)

        use_aliyun_explicit_cache = vendor == "aliyun" and cache_messages is not None
        use_cache = cache_messages is not None and not use_aliyun_explicit_cache
        # If caching, enforce model_name and switch to bearer + real API model
        if use_cache:
            if model_name == "DeepSeek-R1":
                method = "bearer"
                api_model = "ep-20250205173431-gdm2z"
            elif model_name == "Doubao-seed-1.8":
                method = "bearer"
                # api_model = "ep-20250630143447-wzhft"
                api_model = "ep-20260106094616-2b25l"
            else:

                raise ValueError("Cache only works when model_name='DeepSeek-R1' or 'Doubao-seed-1.8'")
        else:
            method = auth_method.lower()
            api_model = self._resolve_api_model_name(model_name=model_name, vendor=vendor)
            if api_model != model_name:
                logger.debug(
                    "llm-model-normalized requested_model=%s vendor=%s outbound_model=%s",
                    model_name,
                    vendor,
                    api_model,
                )

        use_mytepro_compat = (
            str(vendor or "").strip().lower() == "mytepro"
            and not use_cache
            and not use_aliyun_explicit_cache
        )
        if use_mytepro_compat:
            method = "bearer"
            url = self._mytepro_chat_completion_url()
            payload = {
                "model": api_model,
                "messages": effective_messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "top_p": top_p,
                "stream": False,
            }

        # 1) Decide cache vs no‑cache
        if use_mytepro_compat:
            pass
        elif use_cache:
            # a) form a canonical key (include model/vendor/mode to avoid collisions)
            cache_key_payload = {
                "vendor": vendor,
                "model_name": model_name,
                "api_model": api_model,
                "cache_mode": cache_mode,
                "cache_messages": cache_messages,
            }
            cache_key_str = json.dumps(cache_key_payload, separators=(",", ":"), sort_keys=True)
            cache_key_hash = hashlib.md5(cache_key_str.encode("utf-8")).hexdigest()

            meta: Optional[Dict[str, Any]] = None
            redis = _get_ds_redis()
            redis_key = f"ds_client:cache_ctx:{cache_key_hash}"

            # b) load meta (Redis preferred; fallback to in-process memory)
            if redis is not None:
                try:
                    raw = await redis.get(redis_key)
                    if raw:
                        obj = json.loads(raw)
                        ctx = obj.get("context_id")
                        exp_ts = obj.get("expires_at_ts")
                        if isinstance(ctx, str) and ctx and isinstance(exp_ts, (int, float)):
                            meta = {
                                "context_id": ctx,
                                "expires_at": datetime.utcfromtimestamp(float(exp_ts)),
                                "ttl": int(obj.get("ttl") or cache_ttl),
                                "current_total_tokens": 0,
                            }
                    else:
                        pass
                except Exception:
                    meta = None
            else:
                meta = self._message_cache.get(cache_key_hash)

            # c) create or refresh if expired/missing
            if not meta or datetime.utcnow() >= meta["expires_at"]:
                ctx_id: Optional[str] = None

                # Use a per-key Redis lock to prevent duplicate remote context creation across workers.
                if redis is not None:
                    lock_key = f"{redis_key}:lock"
                    lock_token = str(uuid.uuid4())
                    lock_px_ms = 60_000  # 60s should cover context creation latency

                    got_lock = False
                    try:
                        got_lock = bool(await redis.set(lock_key, lock_token, nx=True, px=lock_px_ms))
                        if not got_lock:
                            # Another worker is creating; wait briefly for the cache key to appear.
                            for _ in range(40):  # ~10 seconds total
                                await asyncio.sleep(0.25)
                                try:
                                    raw = await redis.get(redis_key)
                                    if raw:
                                        obj = json.loads(raw)
                                        ctx = obj.get("context_id")
                                        exp_ts = obj.get("expires_at_ts")
                                        if isinstance(ctx, str) and ctx and isinstance(exp_ts, (int, float)):
                                            meta = {
                                                "context_id": ctx,
                                                "expires_at": datetime.utcfromtimestamp(float(exp_ts)),
                                                "ttl": int(obj.get("ttl") or cache_ttl),
                                                "current_total_tokens": 0,
                                            }
                                            ctx_id = ctx
                                            break
                                except Exception:
                                    # keep waiting
                                    pass

                        # Double-check before creating ourselves (another worker may have populated meta).
                        if ctx_id is None and meta and datetime.utcnow() < meta["expires_at"]:
                            ctx_id = meta["context_id"]

                        if ctx_id is None and got_lock:
                            # Re-check cache under lock to avoid duplicate create.
                            try:
                                raw = await redis.get(redis_key)
                                if raw:
                                    obj = json.loads(raw)
                                    ctx = obj.get("context_id")
                                    exp_ts = obj.get("expires_at_ts")
                                    if isinstance(ctx, str) and ctx and isinstance(exp_ts, (int, float)):
                                        meta = {
                                            "context_id": ctx,
                                            "expires_at": datetime.utcfromtimestamp(float(exp_ts)),
                                            "ttl": int(obj.get("ttl") or cache_ttl),
                                            "current_total_tokens": 0,
                                        }
                                        ctx_id = ctx
                            except Exception:
                                pass

                            if ctx_id is None:
                                # We are responsible for creating the remote context.
                                if model_name == "Doubao-seed-1.8":
                                    input_text = "\n".join([m.get("content", "") for m in cache_messages])
                                    ctx_id = await self._create_doubao_context(
                                        input_text=input_text,
                                        model=api_model,
                                        ttl=cache_ttl,
                                        vendor=vendor,
                                    )
                                    if not ctx_id:
                                        # Fallback to no-cache recursion
                                        return await self.send_prompt(
                                            memory_manager=memory_manager,
                                            user_prompt=user_prompt,
                                            conversation_messages=normalized_conversation,
                                            model_name=model_name,
                                            vendor=vendor,
                                            temperature=temperature,
                                            max_tokens=max_tokens,
                                            top_p=top_p,
                                            response_format=response_format,
                                            tools=tools,
                                            tool_choice=tool_choice,
                                            retries=retries,
                                            delay=delay,
                                            cache_messages=None,  # Disable cache for recursion
                                            cache_ttl=cache_ttl,
                                            cache_mode=cache_mode,
                                            auth_method=auth_method,
                                            request_timeout_seconds=request_timeout_seconds,
                                        )
                                else:
                                    ctx_id = await self.create_cache_context(
                                        messages=cache_messages,
                                        model=api_model,
                                        ttl=cache_ttl,
                                        mode=cache_mode,
                                        vendor=vendor,
                                    )

                                expires_at_ts = float(time.time() + cache_ttl)
                                meta = {
                                    "context_id": ctx_id,
                                    "expires_at": datetime.utcfromtimestamp(expires_at_ts),
                                    "ttl": cache_ttl,
                                    "current_total_tokens": 0,
                                }
                                # Store metadata with an EX so Redis handles expiry.
                                await redis.set(
                                    redis_key,
                                    json.dumps(
                                        {
                                            "context_id": ctx_id,
                                            "expires_at_ts": expires_at_ts,
                                            "ttl": cache_ttl,
                                        },
                                        separators=(",", ":"),
                                    ),
                                    ex=cache_ttl,
                                )
                    finally:
                        # Best-effort unlock if we owned the lock.
                        if got_lock:
                            try:
                                await redis.eval(_REDIS_UNLOCK_SCRIPT, 1, lock_key, lock_token)
                            except Exception:
                                pass

                # No Redis (or Redis didn't produce ctx_id): fall back to in-process cache creation.
                if ctx_id is None:
                    if model_name == "Doubao-seed-1.8":
                        # Doubao context creation
                        # Convert messages to string
                        input_text = "\n".join([m.get("content", "") for m in cache_messages])
                        ctx_id = await self._create_doubao_context(
                            input_text=input_text,
                            model=api_model,
                            ttl=cache_ttl,
                            vendor=vendor,
                        )
                        if not ctx_id:
                            # Fallback to no-cache recursion
                            return await self.send_prompt(
                                memory_manager=memory_manager,
                                user_prompt=user_prompt,
                                conversation_messages=normalized_conversation,
                                model_name=model_name,
                                vendor=vendor,
                                temperature=temperature,
                                max_tokens=max_tokens,
                                top_p=top_p,
                                response_format=response_format,
                                tools=tools,
                                tool_choice=tool_choice,
                                retries=retries,
                                delay=delay,
                                cache_messages=None, # Disable cache for recursion
                                cache_ttl=cache_ttl,
                                cache_mode=cache_mode,
                                auth_method=auth_method,
                                request_timeout_seconds=request_timeout_seconds,
                            )
                    else:
                        # DeepSeek-R1 context creation
                        ctx_id = await self.create_cache_context(
                            messages=cache_messages,
                            model=api_model,
                            ttl=cache_ttl,
                            mode=cache_mode,
                            vendor=vendor,
                        )

                    expires = datetime.utcnow() + timedelta(seconds=cache_ttl)
                    meta = {
                        "context_id":          ctx_id,
                        "seed_messages":       cache_messages,
                        "expires_at":          expires,
                        "ttl":                 cache_ttl,
                        "current_total_tokens": 0,
                    }
                    self._message_cache[cache_key_hash] = meta

            if not meta:
                raise RuntimeError("Cache requested but context metadata could not be created.")

            # c) build cached‐chat payload: only new prompt, not full history
            if model_name == "Doubao-seed-1.8":
                url = urljoin(self.base_url, "/v1/redirect/bytedance/api/v3/responses")
                payload = {
                    "model": api_model,
                    "previous_response_id": meta["context_id"],
                    "input": user_prompt or "",
                    "caching": {"type": "enabled"},
                    "thinking": {"type": "disabled"}
                }
            else:
                url = urljoin(self.base_url,
                              "/v1/redirect/bytedance/api/v3/context/chat/completions")
                cache_turn_messages = (
                    [self._clone_message(m) for m in normalized_conversation]
                    if normalized_conversation
                    else ([{"role": "user", "content": user_prompt}] if user_prompt else [])
                )
                payload = {
                    "context_id":  meta["context_id"],
                    "model":       api_model,
                    "messages":    cache_turn_messages,
                    "temperature": temperature,
                    "max_tokens":  max_tokens,
                    "top_p":       top_p,
                    "stream":      False,
                }

        elif use_aliyun_explicit_cache:
            url = urljoin(self.base_url,
                          f"{self.chat_completion_path}?model={api_model}&vendor={vendor}")
            payload = {
                "messages": self._build_aliyun_explicit_cache_messages(
                    cache_messages=cache_messages or [],
                    conversation_history=effective_messages,
                    cache_control_type=cache_control_type,
                ),
                "temperature": temperature,
                "max_tokens": max_tokens,
                "top_p": top_p,
                "stream": False,
            }

        else:
            # no caching: call standard chat
            url = urljoin(self.base_url,
                          f"{self.chat_completion_path}?model={api_model}&vendor={vendor}")
            payload = {
                "messages":    effective_messages,
                "temperature": temperature,
                "max_tokens":  max_tokens,
                "top_p":       top_p,
                "stream":      False,
            }
        if self._should_disable_thinking(model_name=model_name, vendor=vendor):
            payload["thinking"] = {"type": "disabled"}
        if isinstance(response_format, dict):
            payload["response_format"] = response_format
        if normalized_tools:
            payload["tools"] = normalized_tools

        if normalized_tc:
            payload["tool_choice"] = normalized_tc

        body_str = json.dumps(payload, separators=(",", ":"))
        headers = self._generate_headers(body_str, vendor, method)

        # 控制任务会并发调用轻量模型；trace 探测不能阻塞首次网络 await，
        # 否则 asyncio.gather 会在每个子任务启动阶段被同步日志串行拖慢。
        log_langfuse_trace_context_async(
            logger,
            "MyProxyClient.send_prompt",
            model=model_name,
            vendor=vendor,
            api_model=api_model,
        )

        last_error_body = ""
        timeout = aiohttp.ClientTimeout(
            total=float(request_timeout_seconds or LLM_REQUEST_TIMEOUT_SECONDS)
        )
        session = await self._get_http_session()
        for attempt in range(retries + 1):
            async with sem:
                try:
                    async with session.post(
                        url,
                        headers=headers,
                        data=body_str,
                        timeout=timeout,
                    ) as response:
                        if not response.ok:
                            last_error_body = await response.text()
                            response.raise_for_status()

                        response_json = await response.json()
                        if not isinstance(response_json, dict):
                            raise RuntimeError(f"Unexpected response type: {type(response_json)}")
                        if "choices" not in response_json and "output" not in response_json:
                            err_detail = self._extract_error_envelope(response_json)
                            if err_detail is not None:
                                raise _UpstreamErrorEnvelope(
                                    f"Gateway returned an error envelope: {err_detail}",
                                    code=response_json.get("code"),
                                )
                            err_payload = response_json.get("error") or response_json
                            raise RuntimeError(f"Unexpected response schema (missing choices/output): {err_payload}")
                        token_usage, assistant_output, reasoning = parse_deepseek_response(response_json)
                        try:
                            get_client().update_current_generation(
                                usage_details={
                                    "input": token_usage["prompt_tokens"],
                                    "output": token_usage["completion_tokens"],
                                    "total": token_usage["total_tokens"],
                                },
                                model=model_name,
                                model_parameters={
                                    "temperature": temperature,
                                    "top_p": top_p,
                                    "max_tokens": max_tokens,
                                },
                                output=assistant_output,
                                metadata={
                                    "reasoning": reasoning,
                                    "vendor": vendor,
                                },
                            )
                        except Exception as langfuse_exc:
                            logger.warning(
                                "[Langfuse] MyProxyClient.send_prompt update_current_generation failed error=%s: %s",
                                type(langfuse_exc).__name__,
                                langfuse_exc,
                            )
                            log_langfuse_failure_to_answer_log(
                                location="MyProxyClient.send_prompt",
                                operation="update_current_generation",
                                exc=langfuse_exc,
                                model=model_name,
                                vendor=vendor,
                                api_model=api_model,
                            )
                        response_model = response_json.get("model")
                        logger.debug(
                            "llm-response requested_model=%s vendor=%s response_model=%s",
                            model_name,
                            vendor,
                            response_model,
                        )
                        message = response_json.get("choices", [{}])[0].get("message")

                        if message and memory_manager.stateful:
                            memory_manager.append_message(message)
                        flush_langfuse(
                            logger,
                            "MyProxyClient.send_prompt",
                            blocking=False,
                        )
                        return response_json

                except aiohttp.ClientError as e:  # Catches ClientResponseError and other connection errors
                    logger.warning(f"Attempt {attempt + 1}/{retries + 1} failed with error: {e}")

                    should_retry = True
                    if isinstance(e, aiohttp.ClientResponseError):
                        should_retry = self._is_retryable_http_status(int(e.status))
                        if should_retry and self._is_non_retryable_error_body(last_error_body):
                            should_retry = False

                    if should_retry and attempt < retries:
                        # Exponential backoff: 1s, 2s, 4s, etc.
                        sleep_time = delay * (2 ** attempt)
                        logger.info(f"Retrying in {sleep_time:.2f} seconds...")
                        await asyncio.sleep(sleep_time)
                        continue  # Go to the next attempt
                    # Last attempt failed, now handle the error as before
                    # We check if it's a ClientResponseError to safely access response details
                    if isinstance(e, aiohttp.ClientResponseError):
                        # In a real scenario, the response object is not available here,
                        # but the exception object 'e' contains the necessary info.
                        # The error_body was captured before the raise_for_status() call.
                        logger.error(f"HTTP Error {e.status} for {e.request_info.url}: {e.message}")
                        logger.error(f"Error Body: {last_error_body}")
                        raise RuntimeError(f"API call failed with status {e.status} after {attempt + 1} attempts.") from e
                    else:
                        # For other client errors (e.g., connection timeout)
                        logger.error(f"A client error occurred after all retries: {e}")
                        raise RuntimeError(f"API call failed after {retries + 1} attempts due to a client error.") from e

                except _UpstreamErrorEnvelope as e:
                    should_retry = self._is_retryable_upstream_code(e.code)
                    logger.warning(
                        "Attempt %d/%d received gateway error envelope: %s (retryable=%s)",
                        attempt + 1,
                        retries + 1,
                        e,
                        should_retry,
                    )
                    if should_retry and attempt < retries:
                        sleep_time = delay * (2 ** attempt)
                        logger.info(f"Retrying in {sleep_time:.2f} seconds...")
                        await asyncio.sleep(sleep_time)
                        continue
                    raise RuntimeError(f"API call failed with gateway error envelope: {e}") from e

                except Exception as e:
                    logger.error(f"An unexpected, non-retriable error occurred: {e}")
                    raise  # Re-raise immediately, do not retry


def _load_local_env_for_diagnostic() -> None:
    """Load local .env values for direct `python ds_client.py` diagnostics."""
    env_path = os.path.join(os.getcwd(), ".env")
    if not os.path.exists(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as env_file:
            for raw_line in env_file:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                if os.getenv(key):
                    continue
                value = value.strip().strip('"').strip("'")
                if value:
                    os.environ[key] = value
    except OSError as exc:
        logger.warning("[LangfuseDiagnostic] failed to load .env: %s", exc)


async def run_langfuse_diagnostic_example() -> None:
    """Make one minimal LLM call and verify Langfuse upload diagnostics."""
    _load_local_env_for_diagnostic()
    configure_langfuse_env()

    from common.utils.answer_log import log_answer_event

    request_id = f"langfuse_diag_{uuid.uuid4().hex[:8]}"
    model_name = os.getenv("LANGFUSE_DIAGNOSTIC_MODEL", "DeepSeek-V3.2")
    vendor = os.getenv("LANGFUSE_DIAGNOSTIC_VENDOR", "bytedance")
    user_prompt = os.getenv(
        "LANGFUSE_DIAGNOSTIC_PROMPT",
        "请只回答两个字：收到",
    )

    log_answer_event(
        logging.INFO,
        request_id,
        "langfuse_diagnostic_started",
        model=model_name,
        vendor=vendor,
        langfuse_public_key_set=bool(os.getenv("LANGFUSE_PUBLIC_KEY")),
        langfuse_secret_key_set=bool(os.getenv("LANGFUSE_SECRET_KEY")),
        langfuse_base_url=os.getenv("LANGFUSE_BASE_URL") or os.getenv("LANGFUSE_HOST"),
    )

    @observe(name="langfuse_diagnostic")
    async def _observed_llm_call(*, langfuse_trace_id: Optional[str] = None) -> Dict[str, Any]:
        client = MyProxyClient()
        response = await client.send_prompt(
            memory_manager=MemoryManager(),
            user_prompt=user_prompt,
            model_name=model_name,
            vendor=vendor,
            temperature=0.0,
            max_tokens=32,
            retries=0,
        )
        log_answer_event(
            logging.INFO,
            request_id,
            "langfuse_diagnostic_observed_context",
            model=model_name,
            vendor=vendor,
            response_model=response.get("model"),
            include_langfuse=True,
        )
        return response

    try:
        trace_id = None
        try:
            trace_id = get_client().create_trace_id()
        except Exception as trace_exc:
            log_langfuse_failure_to_answer_log(
                location="run_langfuse_diagnostic_example",
                operation="create_trace_id",
                exc=trace_exc,
                model=model_name,
                vendor=vendor,
            )
        response = await _observed_llm_call(langfuse_trace_id=trace_id)
        answer = (
            response.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        log_answer_event(
            logging.INFO,
            request_id,
            "langfuse_diagnostic_succeeded",
            model=model_name,
            vendor=vendor,
            response_model=response.get("model"),
            answer_preview=str(answer)[:200],
        )
        print(
            json.dumps(
                {
                    "ok": True,
                    "request_id": request_id,
                    "answer_preview": str(answer)[:200],
                },
                ensure_ascii=False,
            )
        )
    except Exception as exc:
        log_answer_event(
            logging.ERROR,
            request_id,
            "langfuse_diagnostic_failed",
            model=model_name,
            vendor=vendor,
            error_type=type(exc).__name__,
            error=str(exc),
            include_langfuse=True,
        )
        print(
            json.dumps(
                {
                    "ok": False,
                    "request_id": request_id,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
                ensure_ascii=False,
            )
        )
        raise


if __name__ == "__main__":
    asyncio.run(run_langfuse_diagnostic_example())
