from __future__ import annotations

"""common.service 对外统一导出。

采用懒加载，避免导入包时拉起整条服务依赖链，同时保留原有导出名，
兼容协作代码中既有的 `from common.service import ...` 用法。
"""

from importlib import import_module
from typing import Any


_EXPORTS = {
    "start_construct_cache_job": ("common.service.job_service", "start_construct_cache_job"),
    "start_oralize_job": ("common.service.job_service", "start_oralize_job"),
    "start_script_generate_job": ("scriptDesign.job_service", "start_script_generate_job"),
    "fetch_merged_prompt_by_codes": ("common.service.prompt_module_service", "fetch_merged_prompt_by_codes"),
    "fetch_merged_prompt_by_codes_async": (
        "common.service.prompt_module_service",
        "fetch_merged_prompt_by_codes_async",
    ),
    "start_update_cache_job": ("common.service.update_cache_service", "start_update_cache_job"),
    "update_cache_from_original_params": (
        "common.service.update_cache_service",
        "update_cache_from_original_params",
    ),
    "update_cache_from_raw": ("common.service.update_cache_service", "update_cache_from_raw"),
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


__all__ = list(_EXPORTS.keys())
