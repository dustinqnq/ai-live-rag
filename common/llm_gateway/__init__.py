from __future__ import annotations

"""LLM gateway 懒加载入口。

避免导入轻量子模块时立即加载所有供应商 SDK 和观测依赖。
"""

from importlib import import_module
from typing import Any


_EXPORTS = {
    "MemoryManager": ("common.llm_gateway.memory_manager", "MemoryManager"),
    "OpenAIClient": ("common.llm_gateway.openai_client", "OpenAIClient"),
    "MyProxyClient": ("common.llm_gateway.ds_client", "MyProxyClient"),
    "UnifiedClient": ("common.llm_gateway.unified_client", "UnifiedClient"),
}


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(name)
    module_name, attr_name = _EXPORTS[name]
    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))

__all__ = [
    "MemoryManager",
    "OpenAIClient",
    "MyProxyClient",
    "UnifiedClient",
]
