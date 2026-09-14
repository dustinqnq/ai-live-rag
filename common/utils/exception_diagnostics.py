from __future__ import annotations

import re
from typing import Any, Dict


_MAX_CHAIN_DEPTH = 8
_MAX_MESSAGE_LENGTH = 500
_MAX_CHAIN_LENGTH = 2000

_SENSITIVE_PATTERNS = (
    re.compile(r"(?i)(authorization\s*[:=]\s*)([^\s,;]+)"),
    re.compile(r"(?i)((?:api[_-]?key|token|secret)\s*[:=]\s*)([^\s,;]+)"),
    re.compile(r"(?i)(bearer\s+)([^\s,;]+)"),
)


def _sanitize_message(value: Any) -> str:
    message = " ".join(str(value or "").split())
    for pattern in _SENSITIVE_PATTERNS:
        message = pattern.sub(r"\1***", message)
    if len(message) > _MAX_MESSAGE_LENGTH:
        return f"{message[:_MAX_MESSAGE_LENGTH]}..."
    return message


def _exception_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and len(chain) < _MAX_CHAIN_DEPTH:
        identity = id(current)
        if identity in seen:
            break
        seen.add(identity)
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def _classify_exception(chain: list[BaseException]) -> str:
    type_names = {type(item).__name__.lower() for item in chain}
    messages = " ".join(str(item).lower() for item in chain)

    if any("ratelimit" in name for name in type_names) or "rate limit" in messages:
        return "rate_limit"
    if any("timeout" in name for name in type_names) or "timed out" in messages:
        return "timeout"
    if any(
        marker in name
        for name in type_names
        for marker in ("connection", "connecterror", "networkerror", "protocolerror")
    ) or any(
        marker in messages
        for marker in (
            "connection error",
            "connection reset",
            "connection refused",
            "name or service not known",
            "temporary failure in name resolution",
        )
    ):
        return "connection"
    if any("statuserror" in name or "responseerror" in name for name in type_names):
        return "http_status"
    if any("validation" in name for name in type_names):
        return "validation"
    return "unknown"


def build_exception_diagnostics(exc: BaseException) -> Dict[str, str]:
    chain = _exception_chain(exc)
    root_cause = chain[-1]
    chain_text = " <- ".join(
        f"{type(item).__name__}: {_sanitize_message(item)}" for item in chain
    )
    if len(chain_text) > _MAX_CHAIN_LENGTH:
        chain_text = f"{chain_text[:_MAX_CHAIN_LENGTH]}..."

    diagnostics = {
        "error_category": _classify_exception(chain),
        "error_type": type(exc).__name__,
        "root_cause_type": type(root_cause).__name__,
        "error_chain": chain_text,
    }
    status_code = next(
        (
            getattr(item, "status_code", None)
            for item in chain
            if getattr(item, "status_code", None) is not None
        ),
        None,
    )
    if status_code is not None:
        diagnostics["upstream_status_code"] = str(status_code)
    for field in (
        "upstream_endpoint",
        "upstream_config_source",
        "upstream_model",
    ):
        value = next(
            (getattr(item, field, None) for item in chain if getattr(item, field, None)),
            None,
        )
        if value is not None:
            diagnostics[field] = _sanitize_message(value)
    return diagnostics


def format_exception_diagnostics(diagnostics: Dict[str, str]) -> str:
    return (
        f"category={diagnostics['error_category']}; "
        f"error_type={diagnostics['error_type']}; "
        f"root_cause_type={diagnostics['root_cause_type']}; "
        f"details={diagnostics['error_chain']}"
    )
