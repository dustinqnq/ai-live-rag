# openai_client.py

import os
import asyncio
import time
from typing import Any, Dict, List, Optional

from ..utils import getVisionProxySetting
try:
    from .langfuse_config import configure_langfuse_env
    from .langfuse_trace import flush_langfuse, log_langfuse_trace_context_async
except ImportError:
    from langfuse_config import configure_langfuse_env
    from langfuse_trace import flush_langfuse, log_langfuse_trace_context_async

try:
    from .memory_manager import MemoryManager
    from .llm_utils import _is_valid_function_call
    from .llm_config import CONCURRENCY_LIMITS_OPENAI as CONCURRENCY_LIMITS
except ImportError:
    from memory_manager import MemoryManager
    from llm_utils import _is_valid_function_call
    from llm_config import CONCURRENCY_LIMITS_OPENAI as CONCURRENCY_LIMITS

configure_langfuse_env()

from langfuse.openai import AsyncOpenAI
from openai import BadRequestError, RateLimitError
from pydantic import ValidationError
import logging
#from utils import getVisionProxySetting
import jsonschema
import json
# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OpenAIClient:
    _OPENAI_COMPATIBLE_PATH = "/api/v1"
    _AZURE_MODEL_PREFIX = "azure:"

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        functions: Optional[List[Dict[str, Any]]] = None,
        max_concurrent_requests: int = 5,
    ):
        """
        Initialize the Vision proxy OpenAI-compatible client for Azure models.

        Args:
            base_url (Optional[str]): Vision proxy base URL, with or without `/api/v1`.
            api_key (Optional[str]): Vision proxy API key.
            functions (Optional[List[Dict[str, Any]]]): List of function definitions.
        """
        # Azure models are exposed through Vision proxy's OpenAI-compatible API.
        # Prefer explicit args → VisionProxy config → environment variables.
        cfg = getVisionProxySetting()
        proxy_base = base_url or getattr(cfg, "ApiBase", None) or os.getenv("MY_API_BASE_URL")
        self.base_url = self._normalize_base_url(proxy_base)
        self.api_key = api_key or getattr(cfg, "ApiKey", None) or os.getenv("MY_API_KEY")

        if not all([self.base_url, self.api_key]):
            raise ValueError(
                "Vision proxy OpenAI-compatible credentials must be provided via VisionProxy config or "
                "environment (ApiBase/ApiKey or MY_API_BASE_URL/MY_API_KEY)."
            )

        self.client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            # Rate-limit retries are managed below, under the model semaphore.
            # Avoid multiplying retries when many requests are queued together.
            max_retries=0,
        )

        self.functions = functions
        self.max_concurrent_requests = max_concurrent_requests
        self.model_limits = CONCURRENCY_LIMITS
        # one semaphore per model + a fallback semaphore
        self._semaphores: Dict[str, asyncio.Semaphore] = {
            m: asyncio.Semaphore(limit) for m, limit in self.model_limits.items()
        }
        self._default_semaphore = asyncio.Semaphore(self.max_concurrent_requests)

    @classmethod
    def _normalize_base_url(cls, value: Optional[str]) -> Optional[str]:
        normalized = str(value or "").strip().rstrip("/")
        if not normalized:
            return None
        if normalized.endswith(cls._OPENAI_COMPATIBLE_PATH):
            return normalized
        return f"{normalized}{cls._OPENAI_COMPATIBLE_PATH}"

    @classmethod
    def _to_proxy_model_name(cls, model_name: Optional[str]) -> str:
        normalized = str(model_name or "").strip()
        if not normalized:
            raise ValueError("model_name must not be empty")
        if normalized.startswith(cls._AZURE_MODEL_PREFIX):
            return normalized
        return f"{cls._AZURE_MODEL_PREFIX}{normalized}"

    def _get_semaphore(self, model_name: str) -> asyncio.Semaphore:
        return self._semaphores.get(model_name, self._default_semaphore)

    @classmethod
    def _normalize_model_policy_name(cls, model_name: Optional[str]) -> str:
        """归一化公开模型别名，供本地参数策略和并发控制使用。"""
        return str(model_name or "").strip().removeprefix(cls._AZURE_MODEL_PREFIX)

    @staticmethod
    def _should_retry_without_stream_options(error: Exception) -> bool:
        """Only retry when the gateway explicitly rejects ``stream_options``."""
        return isinstance(error, BadRequestError) and "stream_options" in str(error).lower()

    @staticmethod
    def _extract_delta_text(delta_content: Any) -> str:
        if delta_content is None:
            return ""
        if isinstance(delta_content, str):
            return delta_content
        if isinstance(delta_content, list):
            parts: List[str] = []
            for item in delta_content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str):
                        parts.append(text)
                        continue
                    content = item.get("content")
                    if isinstance(content, str):
                        parts.append(content)
                        continue
                    if item.get("type") == "output_text" and isinstance(item.get("text"), str):
                        parts.append(item["text"])
                        continue
                    parts.append(str(item))
                elif item is not None:
                    parts.append(str(item))
            return "".join(parts)
        return str(delta_content)

    async def _consume_stream_response(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        started_at = time.perf_counter()
        stream = await self.client.chat.completions.create(**payload)

        text_parts: List[str] = []
        first_token_at: Optional[float] = None
        usage: Dict[str, Any] = {}
        response_id = ""
        response_model = str(payload.get("model") or "")
        created_at: Optional[int] = None
        finish_reason: Optional[str] = None

        try:
            async for chunk in stream:
                if hasattr(chunk, "to_dict"):
                    chunk_dict = chunk.to_dict()
                elif hasattr(chunk, "model_dump"):
                    chunk_dict = chunk.model_dump()
                elif isinstance(chunk, dict):
                    chunk_dict = chunk
                else:
                    continue

                if not isinstance(chunk_dict, dict):
                    continue

                if not response_id:
                    candidate_id = chunk_dict.get("id")
                    if isinstance(candidate_id, str):
                        response_id = candidate_id

                if created_at is None:
                    candidate_created = chunk_dict.get("created")
                    if isinstance(candidate_created, int):
                        created_at = candidate_created

                candidate_model = chunk_dict.get("model")
                if isinstance(candidate_model, str) and candidate_model:
                    response_model = candidate_model

                candidate_usage = chunk_dict.get("usage")
                if isinstance(candidate_usage, dict):
                    usage = candidate_usage

                choices = chunk_dict.get("choices")
                if not isinstance(choices, list) or not choices:
                    continue
                first_choice = choices[0] if isinstance(choices[0], dict) else {}

                candidate_finish_reason = first_choice.get("finish_reason")
                if candidate_finish_reason is not None:
                    finish_reason = str(candidate_finish_reason)

                delta = first_choice.get("delta")
                if not isinstance(delta, dict):
                    continue
                delta_text = self._extract_delta_text(delta.get("content"))
                if not delta_text:
                    continue
                text_parts.append(delta_text)
                if first_token_at is None:
                    first_token_at = time.perf_counter()
        finally:
            await stream.close()

        total_latency = max(time.perf_counter() - started_at, 0.0)
        ttft = total_latency if first_token_at is None else max(first_token_at - started_at, 0.0)
        completion_tokens = usage.get("completion_tokens", 0)
        if not isinstance(completion_tokens, int):
            try:
                completion_tokens = int(completion_tokens)
            except (TypeError, ValueError):
                completion_tokens = 0
        token_window = max(total_latency - ttft, 0.0)
        tpot = (
            float(completion_tokens) / token_window
            if completion_tokens > 0 and token_window > 0
            else 0.0
        )

        return {
            "id": response_id,
            "object": "chat.completion",
            "created": created_at,
            "model": response_model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "".join(text_parts),
                    },
                    "finish_reason": finish_reason or "stop",
                }
            ],
            "usage": usage,
            "stream_metrics": {
                "mode": "stream",
                "total_latency": float(total_latency),
                "ttft": float(ttft),
                "tpot": float(tpot),
                "completion_tokens": int(completion_tokens),
            },
        }

    async def send_prompt(
        self,
        user_prompt: Optional[str],
        memory_manager: MemoryManager,
        conversation_messages: Optional[List[Dict[str, Any]]] = None,
        functions: Optional[List[Dict[str, Any]]] = None,
        function_call: Optional[Dict[str, Any]] = None,
        model_name: Optional[str] = "my-openai-model-gpt4o",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        response_format: Optional[Dict[str, Any]] = None,
        verify_output: bool = False,
        stream: bool = False,
        request_timeout_seconds: Optional[float] = None,
        **client_kwargs
    ) -> Dict[str, Any]:
        """
        Sends a user prompt to the OpenAI model and returns the response in desired format.

        Any of temperature, max_tokens or top_p set to None will simply be omitted
        from the API call.
        """
        policy_model_name = self._normalize_model_policy_name(model_name)
        # If using reasoning-family variants, force sampling params off.
        sampling_disabled_models = {
            "my-openai-model-o3",
            "my-openai-model-o4-mini",
            "my-openai-model-gpt-5",
            "my-openai-model-gpt-5-mini",
            "my-openai-model-gpt-5-nano",
            "my-openai-model-gpt-5.1",
            "my-openai-model-gpt-5.1-chat",
            "my-openai-model-gpt-5.1-codex",
            "my-openai-model-gpt-5.2",
            "my-openai-model-gpt-5.3-chat",
            "my-openai-model-gpt-5.4",
            "my-openai-model-gpt-5.5",
            "my-openai-model-gpt-5.4-pro",
            "my-openai-model-gpt-5.4-mini",
            "my-openai-model-gpt-5.6-luna",
        }
        # Keep this mapping narrow: only models we have confirmed require
        # `max_completion_tokens`.
        uses_max_completion_tokens = policy_model_name in {
            "my-openai-model-gpt-5.4",
            "my-openai-model-gpt-5.5",
            "my-openai-model-gpt-5.4-mini",
            "my-openai-model-gpt-5.6-luna",
        }
        max_completion_tokens: Optional[int] = None

        if policy_model_name in sampling_disabled_models:
            temperature = None
            top_p = None

        if uses_max_completion_tokens:
            max_completion_tokens = max_tokens
            max_tokens = None
        elif policy_model_name in sampling_disabled_models:
            max_tokens = None

        model = self._to_proxy_model_name(model_name)

        normalized_conversation = self._normalize_conversation_messages(conversation_messages) # 验证一下传参的格式是对的
        raw_cache_messages = client_kwargs.get("cache_messages")
        cache_messages = self._normalize_conversation_messages(raw_cache_messages)

        if normalized_conversation is not None:
            messages: List[Dict[str, Any]] = list(memory_manager.get_conversation_history())
            if cache_messages:
                messages = list(cache_messages) + messages
            if normalized_conversation:
                messages.extend(normalized_conversation)
            elif isinstance(user_prompt, str) and user_prompt.strip():
                messages.append({"role": "user", "content": user_prompt.strip()})
        else:
            if isinstance(user_prompt, str) and user_prompt.strip():
                memory_manager.append_message({'role': "user", 'content': user_prompt.strip()})
            messages = memory_manager.get_conversation_history()
            if cache_messages:
                messages = list(cache_messages) + list(messages)

        # Build the base payload
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "functions": functions or self.functions,
            "function_call": function_call,
        }
        # Only include optional params if they're not None
        optional_args = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "max_completion_tokens": max_completion_tokens,
            "top_p": top_p,
            "response_format": response_format,
            "timeout": request_timeout_seconds,
        }
        payload.update({k: v for k, v in optional_args.items() if v is not None})

        max_retries = 5
        backoff_factor = 2
        sem = self._get_semaphore(policy_model_name)
        log_langfuse_trace_context_async(
            logger,
            "OpenAIClient.send_prompt",
            model=model,
            stream=stream,
        )
        async with sem:
            for attempt in range(1, max_retries + 1):
                try:
                    if stream:
                        stream_payload = dict(payload)
                        stream_payload["stream"] = True
                        stream_payload["stream_options"] = {"include_usage": True}
                        try:
                            response_json = await self._consume_stream_response(stream_payload)
                        except Exception as error:
                            if not self._should_retry_without_stream_options(error):
                                raise
                            # Some gateways may not accept stream_options; retry once without it.
                            stream_payload.pop("stream_options", None)
                            response_json = await self._consume_stream_response(stream_payload)
                    else:
                        response = await self.client.chat.completions.create(**payload)
                        response_json = response.to_dict()
                    message = response_json.get("choices", [{}])[0].get("message", {})

                    # Verify and possibly retry on invalid function output
                    if verify_output:
                        # only enforce enum‐checks on the very first try
                        ignore_enum = (attempt > 1)
                        valid = _is_valid_function_call(
                            message,
                            functions or self.functions or [],
                            ignore_enum_mismatches=ignore_enum
                        )
                        if not valid:
                            if attempt == max_retries:
                                raise RuntimeError(
                                    "Maximum retries reached with invalid JSON output."
                                )
                            await asyncio.sleep(1)
                            continue

                    if message and memory_manager.stateful:
                        # Only keep assistant messages when explicit stateful mode is enabled.
                        memory_manager.append_message(message)

                    flush_langfuse(
                        logger,
                        "OpenAIClient.send_prompt",
                        blocking=False,
                    )
                    return response_json

                except RateLimitError as e:
                    if attempt == max_retries:
                        raise RuntimeError("Rate limit exceeded. Please try again later.") from e
                    await asyncio.sleep(backoff_factor ** attempt)

                except ValidationError as e:
                    raise ValueError(f"Validation Error: {e}")

                except Exception as e:
                    raise RuntimeError(f"An error occurred: {e}")

    async def aclose(self) -> None:
        await self.client.close()

    @staticmethod
    def _normalize_conversation_messages(
        conversation_messages: Optional[List[Dict[str, Any]]],
    ) -> Optional[List[Dict[str, str]]]:
        if conversation_messages is None:
            return None
        if not isinstance(conversation_messages, list):
            return []
        normalized: List[Dict[str, str]] = []
        for item in conversation_messages:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "").strip().lower()
            content = str(item.get("content") or "").strip()
            if role not in {"system", "user", "assistant"} or not content:
                continue
            normalized.append({"role": role, "content": content})
        return normalized





if __name__ == "__main__":


    async def main():
        # 1. Initialize memory (stateful conversation)
        memory = MemoryManager(
            system_prompt="You are a friendly chatbot that translates English to French.",
            stateful=False
        )

        # 2. Initialize OpenAI client (will pick up AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY from .env)
        client = OpenAIClient()

        # 3. Prepare a user prompt
        user_input = "Please translate this sentence into French: 'Hello, how are you today?'"

        # 4. Send prompt and await response
        try:
            response = await client.send_prompt(
                user_prompt=user_input,
                memory_manager=memory,
                functions=None,
                model_name="my-openai-model-gpt-5-mini",
                temperature=0.1,
                max_tokens=4096,
                top_p=1.0
            )
        except Exception as e:
            print(f"Error during OpenAI call: {e}")
            return

        # 5. Print out the assistant’s reply
        choice = response.get("choices", [{}])[0]
        message = choice.get("message", {})
        print("\n=== Assistant Response ===")
        print(message.get("content", "[no content]"))

        try:
            response = await client.send_prompt(
                user_prompt=user_input,
                memory_manager=memory,
                functions=None,
                model_name="my-openai-model-gpt-5-mini"
            )
        except Exception as e:
            print(f"Error during OpenAI call: {e}")
            return

        # 5. Print out the assistant’s reply
        choice = response.get("choices", [{}])[0]
        message = choice.get("message", {})
        print("\n=== Assistant Response ===")
        print(message.get("content", "[no content]"))

    # Run the async main
    asyncio.run(main())
