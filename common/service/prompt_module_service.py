from __future__ import annotations

"""拉取 prompt 平台合并后的主模板。

单独放在 service 层有两个目的：
1. 主链路可以尽早并发发起这次远程请求，减少总耗时
2. 接口返回结构可能随平台实现调整，提取逻辑集中在这里维护
"""

import asyncio
import http.client
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Iterable, List, Sequence

try:
    from dotenv import load_dotenv as _load_dotenv
except ModuleNotFoundError:
    _load_dotenv = None

logger = logging.getLogger(__name__)

_PROMPT_GATEWAY_HOST = "gateway-inner.myscrm.cn"
_PROMPT_GATEWAY_PATH = "/atlas-platform/v1/ext/prompt/module/merge"
_PROMPT_SCENE_CODE = "ai_live_rag"
_PROMPT_STAKEHOLDER_CODE = "ai_live"
_PROMPT_TIMEOUT_SECONDS = 5.0
_PROMPT_TEXT_HINTS = (
    "{{strategy_knowledge_base}}",
    "{{core_selling_points}}",
    "{{sales_hooks}}",
    "{{strict_qa}}",
    "{{FOLLOWUP_CONTROL_BLOCK}}",
    "房地产直播间主播助手",
)
_PREFERRED_PROMPT_KEYS = (
    "merged_prompt",
    "mergedPrompt",
    "prompt_content",
    "promptContent",
    "prompt",
    "content",
    "text",
    "result",
    "data",
)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DOTENV_PATH = _PROJECT_ROOT / ".env"


def _get_optional_env_value(key: str) -> str:
    """优先读取进程环境；未注入时尝试从项目根目录 .env 读取。"""
    value = os.getenv(key, "").strip().strip("\"'")
    if value:
        return value

    if _DOTENV_PATH.exists():
        if _load_dotenv is not None:
            _load_dotenv(_DOTENV_PATH, override=False)
            value = os.getenv(key, "").strip().strip("\"'")
        else:
            logger.info(
                "[prompt_module_service] python-dotenv not installed, fallback to built-in .env parser"
            )
            value = _read_env_value_from_dotenv(_DOTENV_PATH, key)
        if value:
            logger.info(
                "[prompt_module_service] %s loaded from .env - path: %s",
                key,
                _DOTENV_PATH,
            )
            return value
    return ""


def _read_env_value_from_dotenv(path: Path, key: str) -> str:
    """轻量读取 .env 中指定键，避免把 python-dotenv 作为硬依赖。"""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        logger.exception(
            "[prompt_module_service] failed to read .env file - path: %s", path
        )
        return ""

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        name, value = line.split("=", 1)
        if name.strip() != key:
            continue
        normalized = value.strip().strip("\"'")
        if normalized:
            os.environ.setdefault(key, normalized)
        return normalized
    return ""


def _get_env_code() -> str:
    """优先读取进程环境；本地未注入时回退加载项目根目录 .env。"""
    env_code = _get_optional_env_value("ENV_CODE")
    if env_code:
        return env_code
    raise ValueError("ENV_CODE 未配置，且项目根目录 .env 中也未读取到该值")


def get_prompt_source_mode() -> str:
    """读取 prompt 来源策略，默认 remote_first。"""
    raw_value = _get_optional_env_value("PROMPT_SOURCE_MODE").lower()
    if not raw_value:
        return "remote_first"

    if raw_value in {"remote", "remote_first"}:
        return "remote_first"
    if raw_value in {"local", "local_first"}:
        return "local_first"

    logger.warning(
        "[prompt_module_service] invalid PROMPT_SOURCE_MODE=%s, fallback to remote_first",
        raw_value,
    )
    return "remote_first"


def _normalize_prompt_codes(prompt_codes: Sequence[str] | str) -> List[str]:
    """标准化 prompt_codes，保持输入顺序并去重。"""
    if isinstance(prompt_codes, str):
        normalized = [prompt_codes.strip()] if prompt_codes.strip() else []
    elif isinstance(prompt_codes, Iterable):
        normalized = []
        for item in prompt_codes:
            text = str(item).strip()
            if text and text not in normalized:
                normalized.append(text)
    else:
        normalized = []
    if not normalized:
        raise ValueError("prompt_codes 不能为空")
    return normalized


def _build_prompt_request_body(prompt_codes: Sequence[str] | str) -> str:
    """按平台约定组装请求体。"""
    env_code = _get_env_code()
    body = {
        "env_code": env_code,
        "codes": [
            {
                "scene_code": _PROMPT_SCENE_CODE,
                "prompt_codes": _normalize_prompt_codes(prompt_codes),
            }
        ],
    }
    return json.dumps(body, ensure_ascii=False)


def _looks_like_prompt_text(text: str) -> bool:
    """用少量稳定特征判断一段文本是不是主 prompt。"""
    content = str(text).strip()
    if not content:
        return False
    if any(hint in content for hint in _PROMPT_TEXT_HINTS):
        return True
    return len(content) >= 200 and ("{{" in content or "助手" in content)


def _extract_prompt_text_from_payload(payload: Any) -> str:
    """从嵌套响应体里提取主 prompt。

    平台返回结构不是本项目控制的，这里优先查常见字段，
    找不到再做一次递归兜底，避免字段名微调就导致整条链路失效。
    """
    if isinstance(payload, str):
        return payload.strip() if _looks_like_prompt_text(payload) else ""

    if isinstance(payload, list):
        for item in payload:
            extracted = _extract_prompt_text_from_payload(item)
            if extracted:
                return extracted
        return ""

    if not isinstance(payload, dict):
        return ""

    for key in _PREFERRED_PROMPT_KEYS:
        if key not in payload:
            continue
        extracted = _extract_prompt_text_from_payload(payload.get(key))
        if extracted:
            return extracted

    for value in payload.values():
        extracted = _extract_prompt_text_from_payload(value)
        if extracted:
            return extracted
    return ""


def fetch_merged_prompt_by_codes(prompt_codes: Sequence[str] | str) -> str:
    """按 prompt_codes 拉取远程合并后的 prompt 文本。

    这里不做本地 fallback。
    调用方需要明确看到远端是否成功，失败就直接抛错并打日志。
    """
    normalized_codes = _normalize_prompt_codes(prompt_codes)
    payload = _build_prompt_request_body(normalized_codes)
    headers = {
        "Grpc-Metadata-stakeholder_code": _PROMPT_STAKEHOLDER_CODE,
        "Content-Type": "application/json",
    }

    logger.info(
        "[prompt_module_service] prompt fetch started - host: %s, path: %s, codes: %s",
        _PROMPT_GATEWAY_HOST,
        _PROMPT_GATEWAY_PATH,
        normalized_codes,
    )
    start_time = time.perf_counter()
    conn = http.client.HTTPSConnection(
        _PROMPT_GATEWAY_HOST,
        timeout=_PROMPT_TIMEOUT_SECONDS,
    )
    try:
        conn.request("POST", _PROMPT_GATEWAY_PATH, payload, headers)
        response = conn.getresponse()
        body_bytes = response.read()
    finally:
        conn.close()

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    body_text = body_bytes.decode("utf-8", errors="replace").strip()
    if response.status >= 400:
        logger.error(
            "[prompt_module_service] prompt fetch failed - codes: %s, status: %s, latency_ms: %.2f, body_preview: %s",
            normalized_codes,
            response.status,
            elapsed_ms,
            body_text[:500],
        )
        raise RuntimeError(
            f"prompt 拉取失败: status={response.status}, body={body_text[:500]}"
        )

    parsed_body: Any
    try:
        parsed_body = json.loads(body_text)
    except json.JSONDecodeError:
        # 平台偶尔可能直接返回纯文本，而不是 JSON 包裹结构。
        if _looks_like_prompt_text(body_text):
            logger.info(
                "[prompt_module_service] prompt fetched - codes: %s, latency_ms: %.2f, source: raw_text",
                normalized_codes,
                elapsed_ms,
            )
            return body_text
        logger.error(
            "[prompt_module_service] prompt fetch failed - codes: %s, latency_ms: %.2f, invalid_json_preview: %s",
            normalized_codes,
            elapsed_ms,
            body_text[:500],
        )
        raise RuntimeError(f"prompt 响应不是合法 JSON: {body_text[:500]}")

    prompt_text = _extract_prompt_text_from_payload(parsed_body)
    if not prompt_text:
        logger.error(
            "[prompt_module_service] prompt fetch failed - codes: %s, latency_ms: %.2f, payload_preview: %s",
            normalized_codes,
            elapsed_ms,
            json.dumps(parsed_body, ensure_ascii=False)[:1000],
        )
        raise RuntimeError(
            "prompt 响应中未找到可用文本: "
            + json.dumps(parsed_body, ensure_ascii=False)[:1000]
        )

    logger.info(
        "[prompt_module_service] prompt fetched - codes: %s, latency_ms: %.2f, length: %s",
        normalized_codes,
        elapsed_ms,
        len(prompt_text),
    )
    return prompt_text


async def fetch_merged_prompt_by_codes_async(prompt_codes: Sequence[str] | str) -> str:
    """异步入口，避免阻塞主协程。"""
    return await asyncio.to_thread(fetch_merged_prompt_by_codes, prompt_codes)


__all__ = [
    "fetch_merged_prompt_by_codes",
    "fetch_merged_prompt_by_codes_async",
    "get_prompt_source_mode",
]
