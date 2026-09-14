from __future__ import annotations

import asyncio
import threading
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Union
import json

DEFAULT_ANSWER_MODEL = "deepseek-v4-flash"
DEFAULT_ANSWER_MODEL_PUBLIC = "deepseek-v4-flash"

MODEL_VENDOR_MAP: Dict[str, str] = {
    # —— Azure OpenAI ——
    "my-openai-model-gpt4o-mini": "azure",
    "my-openai-model-gpt4o": "azure",
    "my-openai-model-gpt-4.1": "azure",
    "my-openai-model-gpt-4.1-mini": "azure",
    "my-openai-model-o3": "azure",
    "my-openai-model-o4-mini": "azure",
    "my-openai-model-gpt-5": "azure",
    "my-openai-model-gpt-5-mini": "azure",
    "my-openai-model-gpt-5-nano": "azure",
    "my-openai-model-gpt-5.1": "azure",
    "my-openai-model-gpt-5.1-chat": "azure",
    "my-openai-model-gpt-5.1-codex": "azure",
    "my-openai-model-gpt-5.2": "azure",
    "my-openai-model-gpt-5.3-chat": "azure",
    "my-openai-model-gpt-5.4": "azure",
    "my-openai-model-gpt-5.5": "azure",
    "my-openai-model-gpt-5.4-pro": "azure",
    "my-openai-model-gpt-5.6-luna": "azure",
    "azure:my-openai-model-gpt-5.6-luna": "azure",
    "my-openai-model-gpt-5.4-mini": "azure",

    # —— DeepSeek proxy default vendor ——
    "deepseek-reasoner": "deepseek",
    "deepseek-chat": "deepseek",
    "deepseek-v4-pro": "deepseek",
    "deepseek-v4-flash": "deepseek",

    # —— DeepSeek proxy with Bytedance keys ——
    "DeepSeek-R1": "bytedance",
    "DeepSeek-V3.2": "bytedance",
    "DeepSeek-V3": "bytedance",
    "Doubao-seed-1.8": "bytedance",
    "Doubao-seed-1.6-lite": "bytedance",
    "Doubao-seed-2.0-pro": "bytedance",
    "Doubao-seed-2.1-turbo": "bytedance",
    "Doubao-seed-2.1-pro": "bytedance",
    "Doubao-seed-evolving": "bytedance",
    "qwen3-4b-instruct-2507": "mytepro",
    "mytepro:qwen3-4b-instruct-2507": "mytepro",

    # —— DeepSeek proxy hosted on Aliyun ——
    "deepseek-r1": "aliyun",
    "deepseek-v3": "aliyun",
    "deepseek-v3.2": "aliyun",
    "aliyun:deepseek-v4-pro": "aliyun",
    "aliyun:glm-5": "aliyun",
    "aliyun:glm-5.1": "aliyun",
    "aliyun:glm-5.2": "aliyun",
    "aliyun:glm-5.2-fast-preview": "aliyun",
    "aliyun:kimi-k2.5": "aliyun",
    "aliyun:kimi-k2.6": "aliyun",
    "aliyun:qwen3-max": "aliyun",
    "aliyun:qwen3.7-max": "aliyun",
    "aliyun:qwen3.7-plus": "aliyun",
    "aliyun:qwen3.5-plus": "aliyun",
    "REM-Intent-3B": "mytepro",

    # —— GLM hosted on Aliyun ——
    "glm-4.5": "aliyun",
    "glm-4.5-air": "aliyun",
    "glm-5": "aliyun",
    "glm-5.1": "aliyun",
    "glm-5.2": "aliyun",
    "glm-5.2-fast-preview": "aliyun",

}


def normalize_model_name(model_name: str) -> str:
    text = str(model_name or "").strip()
    if not text:
        raise ValueError("model must not be empty")

    if text in MODEL_VENDOR_MAP:
        return text

    raise ValueError(
        "Unsupported model: "
        f"{text}. Supported examples: {sorted(MODEL_VENDOR_MAP.keys())}"
    )


# ---------------------------------------------------------------------------
# Approved models → vendor mapping (case‑sensitive)
# ---------------------------------------------------------------------------
# Map vendor → internal provider key (so we can reuse the same client class)
VENDOR_TO_PROVIDER_KEY = {
    "azure": "openai",
    "deepseek": "deepseek",
    "bytedance": "deepseek",
    "aliyun": "deepseek",
    "mytepro": "deepseek",
}

if TYPE_CHECKING:
    try:
        from .memory_manager import MemoryManager
    except ImportError:
        from memory_manager import MemoryManager


# ---------------------------------------------------------------------------
# Provider abstraction
# ---------------------------------------------------------------------------
class _BaseProvider(ABC):
    """Every concrete provider must implement ``_send``."""

    @abstractmethod
    async def _send(self, *args, **kwargs):
        ...

    async def aclose(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Concrete providers
# ---------------------------------------------------------------------------
class _OpenAIProvider(_BaseProvider):
    """Adapter around ``OpenAIClient`` for Azure models via Vision proxy."""

    def __init__(self, **openai_kwargs):
        try:
            from .openai_client import OpenAIClient
        except ImportError:
            from openai_client import OpenAIClient
        self._client = OpenAIClient(**openai_kwargs)

    async def _send(self, memory_manager, user_prompt, **kw):
        raw = await self._client.send_prompt(
            user_prompt=user_prompt,
            conversation_messages=kw.get("conversation_messages"),
            memory_manager=memory_manager,
            functions=kw.get("tool_defs"),
            function_call=kw.get("tool_choice"),
            model_name=kw["model"],
            temperature=kw.get("temperature"),
            max_tokens=kw.get("max_tokens"),
            top_p=kw.get("top_p"),
            response_format=kw.get("response_format"),
            verify_output=kw.get("verify_output", False),
            stream=kw.get("stream", False),
            request_timeout_seconds=kw.get("request_timeout_seconds"),
        )

        # normalize
        message = raw["choices"][0]["message"]

        # grab the function_call object (or None)
        func = message.get("function_call")
        if not func or "arguments" not in func:
            # no tool call at all
            raw["tool_call"] = None
        else:
            args_str = func.get("arguments", "")
            try:
                # parse JSON string into dict
                raw["tool_call"] = json.loads(args_str)
            except json.JSONDecodeError:
                # invalid JSON → treat as no tool call
                raw["tool_call"] = None

        return raw

    async def aclose(self) -> None:
        await self._client.aclose()


class _DeepSeekProvider(_BaseProvider):
    """Adapter around ``MyProxyClient`` (Vision proxy)."""

    def __init__(self, **ds_kwargs):
        try:
            from .ds_client import MyProxyClient
        except ImportError:
            from ds_client import MyProxyClient
        self._client = MyProxyClient(**ds_kwargs)

    async def _send(self, memory_manager, user_prompt, **kw):
        raw = await self._client.send_prompt(
            memory_manager=memory_manager,
            user_prompt=user_prompt,
            conversation_messages=kw.get("conversation_messages"),
            model_name=kw["model"],
            vendor=kw.get("vendor") or "bytedance",
            temperature=kw.get("temperature", 0.0),
            max_tokens=kw.get("max_tokens", 4096),
            top_p=kw.get("top_p", 1.0),
            tools=kw.get("tool_defs"),
            tool_choice=kw.get("tool_choice"),
            response_format=kw.get("response_format"),
            cache_messages=kw.get("cache_messages"),
            cache_control_type=kw.get("cache_control_type", "ephemeral"),
            request_timeout_seconds=kw.get("request_timeout_seconds"),
        )

        # Normalize response:
        # - DeepSeek / Vision proxy: OpenAI-style "choices"
        # - Doubao / responses API: "output" list with content parts
        if "output" in raw and isinstance(raw["output"], list):
            # Doubao-style: convert to a synthetic choices[0].message.content
            out_list = raw.get("output") or []
            text = ""
            role = "assistant"
            if out_list:
                first = out_list[0] or {}
                role = first.get("role", "assistant")
                content_list = first.get("content") or []
                if isinstance(content_list, list):
                    parts: list[str] = []
                    for part in content_list:
                        if isinstance(part, dict) and part.get("type") == "output_text":
                            parts.append(part.get("text") or "")
                    text = "".join(parts).strip()
                else:
                    text = str(content_list).strip()

            raw["choices"] = [
                {
                    "message": {
                        "role": role,
                        "content": text,
                    }
                }
            ]
            # Doubao responses in this flow don't support tools → no tool_call
            raw["tool_call"] = None
        else:
            # DeepSeek / OpenAI-style normalization
            message = raw["choices"][0]["message"]
            calls = message.get("tool_calls") or []
            if not calls:
                raw["tool_call"] = None
            else:
                # parse the JSON string in "arguments" into a dict (tolerant fallback)
                try:
                    raw["tool_call"] = json.loads(calls[0]["function"]["arguments"])
                except Exception:
                    raw["tool_call"] = None
        return raw

    async def aclose(self) -> None:
        await self._client.aclose()


# ---------------------------------------------------------------------------
# Unified client
# ---------------------------------------------------------------------------
class UnifiedClient:
    """Backend‑agnostic client with strict model verification."""

    PROVIDER_CLASSES = {
        "openai": _OpenAIProvider,
        "deepseek": _DeepSeekProvider,
    }
    _shared_providers: Dict[str, _BaseProvider] = {}
    _shared_providers_lock = threading.Lock()

    def __init__(self, **provider_kwargs):
        # providers are lazily instantiated on first use to avoid unnecessary
        # credentials checks.
        self._providers: Dict[str, _BaseProvider] = {}
        self._provider_kwargs = provider_kwargs  # shared across providers

    @classmethod
    async def aclose_shared_providers(cls) -> None:
        with cls._shared_providers_lock:
            providers = list(cls._shared_providers.values())
        if providers:
            await asyncio.gather(
                *(provider.aclose() for provider in providers),
                return_exceptions=True,
            )

    @classmethod
    def _build_provider_cache_key(
            cls,
            *,
            provider_key: str,
            provider_kwargs: Dict[str, Any],
    ) -> str:
        try:
            kwargs_key = json.dumps(provider_kwargs, sort_keys=True, default=str)
        except (TypeError, ValueError):
            kwargs_key = repr(sorted(provider_kwargs.items(), key=lambda item: item[0]))
        return f"{provider_key}:{kwargs_key}"

    # ------------------------------------------------------------------
    async def send_prompt(
            self,
            memory_manager: "MemoryManager",
            user_prompt: Optional[str] = None,
            *,
            conversation_messages: Optional[List[Dict[str, Any]]] = None,
            model: str,
            temperature: Optional[float] = None,
            max_tokens: Optional[int] = None,
            top_p: Optional[float] = None,
            response_format: Optional[Dict[str, Any]] = None,
            tool_defs: Optional[List[Dict[str, Any]]] = None,
            tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
            verify_output: bool = False,
            stream: bool = False,
            cache_messages: Optional[List[Dict[str, Any]]] = None,
            cache_control_type: str = "ephemeral",  # 这个是阿里云那边模型做前缀缓存时需要传入的参数。
            request_timeout_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        # 1) Model verification
        vendor = MODEL_VENDOR_MAP.get(model)
        if vendor is None:
            raise ValueError(f"Model '{model}' is not approved…")
        provider_key = VENDOR_TO_PROVIDER_KEY[vendor]

        # 2) Lazy init
        provider = self._providers.get(provider_key)
        if provider is None:
            shared_provider_key = self._build_provider_cache_key(
                provider_key=provider_key,
                provider_kwargs=self._provider_kwargs,
            )
            with self._shared_providers_lock:
                provider = self._shared_providers.get(shared_provider_key)
                if provider is None:
                    ProviderCls = self.PROVIDER_CLASSES[provider_key]
                    provider = ProviderCls(**self._provider_kwargs)
                    self._shared_providers[shared_provider_key] = provider
            self._providers[provider_key] = provider

        # 3) Build the “core” arg dict
        core_args = {
            "memory_manager": memory_manager,
            "user_prompt": user_prompt,
            "conversation_messages": conversation_messages,
            "model": model,
            "vendor": vendor,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "response_format": response_format,
            "tool_defs": tool_defs,
            "tool_choice": tool_choice,
            "verify_output": verify_output,
            "stream": stream,
            "cache_messages": cache_messages,
            "cache_control_type": cache_control_type,
            "request_timeout_seconds": request_timeout_seconds,
        }

        # 5) Fire off to the provider
        return await provider._send(**core_args)


if __name__ == "__main__":
    async def _demo():
        try:
            from .memory_manager import MemoryManager
        except ImportError:
            from memory_manager import MemoryManager
        memory = MemoryManager(
            system_prompt="You are a linguistic analyst. Your job is to analyze the user's text and provide a structured JSON response. Do not respond in natural language."
        )
        json_formatter_tool = {"name": "format_analysis_response",
                               "description": "Formats the analysis of the user's request into a structured JSON object.",
                               "parameters": {"type": "object", "properties": {
                                   "summary": {"type": "string", "description":
                                       "A brief summary."}, "sentiment": {"type": "string",
                                                                          "enum": ["positive", "negative", "neutral"]}},
                                              "required": ["summary", "sentiment"]}}
        client = UnifiedClient()
        user_input = "I am absolutely thrilled with the new project from Mingyuan Cloud!"
        response = await client.send_prompt(
            memory_manager=memory,
            user_prompt=user_input,
            model="my-openai-model-gpt-5.1",
            tool_defs=[json_formatter_tool],
            tool_choice={"name": json_formatter_tool["name"]},
            temperature=0.0
        )


    asyncio.run(_demo())
