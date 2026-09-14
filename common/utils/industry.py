from __future__ import annotations

"""行业标识归一化与路由工具。

缓存元数据保留调用方传入的真实行业值；执行层只把已单独实现的行业路由到
专用 agent，其余行业复用通用行业 agent。
"""

from typing import Any


DEFAULT_INDUSTRY = "general"
GENERAL_INDUSTRY = "general"
REAL_ESTATE_INDUSTRY = "real_estate"
AUTOMOTIVE_INDUSTRY = "automotive"

_INDUSTRY_ALIASES = {
    "general": GENERAL_INDUSTRY,
    "generic": GENERAL_INDUSTRY,
    "common": GENERAL_INDUSTRY,
    "universal": GENERAL_INDUSTRY,
    "default": GENERAL_INDUSTRY,
    "通用": GENERAL_INDUSTRY,
    "通用行业": GENERAL_INDUSTRY,
    "realestate": REAL_ESTATE_INDUSTRY,
    "real_estate": REAL_ESTATE_INDUSTRY,
    "real_estate_industry": REAL_ESTATE_INDUSTRY,
    "estate": REAL_ESTATE_INDUSTRY,
    "房地产": REAL_ESTATE_INDUSTRY,
    "地产": REAL_ESTATE_INDUSTRY,
    "房产": REAL_ESTATE_INDUSTRY,
    "automobile": AUTOMOTIVE_INDUSTRY,
    "automotive": AUTOMOTIVE_INDUSTRY,
    "auto": AUTOMOTIVE_INDUSTRY,
    "car": AUTOMOTIVE_INDUSTRY,
    "cars": AUTOMOTIVE_INDUSTRY,
    "汽车": AUTOMOTIVE_INDUSTRY,
}


def normalize_industry_for_storage(value: Any) -> str:
    """归一化写入缓存的行业值，非地产/汽车行业保留调用方传入的具体值。"""
    if not isinstance(value, str):
        raise ValueError("industry must be a string")

    key = value.strip()
    if not key:
        return DEFAULT_INDUSTRY

    normalized_key = key.replace("-", "_").replace(" ", "_").strip().lower()
    compact_key = normalized_key.replace("_", "")
    return (
        _INDUSTRY_ALIASES.get(key)
        or _INDUSTRY_ALIASES.get(normalized_key)
        or _INDUSTRY_ALIASES.get(compact_key)
        or key
    )


def normalize_construct_cache_industry(value: Any) -> str:
    """兼容旧调用方的缓存行业归一化入口。"""
    return normalize_industry_for_storage(value)


def resolve_agent_industry(industry: Any) -> str:
    """将缓存行业值解析为实际执行的 agent 行业。

    只有地产、汽车走专用 agent；其他所有行业统一走通用 agent。
    """
    storage_industry = normalize_industry_for_storage(industry)
    if storage_industry in {REAL_ESTATE_INDUSTRY, AUTOMOTIVE_INDUSTRY}:
        return storage_industry
    return GENERAL_INDUSTRY


def resolve_construct_cache_requested_industry(req: Any) -> Any:
    """解析 /construct_cache 调用方显式传入的行业值。

    兼容旧调用方的 {"payload": {...}} 入参形态：当顶层没有显式传 industry 时，
    优先读取 payload.industry，避免被模型默认值 realEstate 覆盖。
    """
    if isinstance(req, dict):
        if "industry" in req:
            return req.get("industry")
        nested_payload = req.get("payload")
    else:
        fields_set = getattr(req, "model_fields_set", set()) or set()
        if "industry" in fields_set:
            return getattr(req, "industry", "")
        nested_payload = getattr(req, "payload", None)

    if isinstance(nested_payload, dict):
        nested_industry = str(nested_payload.get("industry") or "").strip()
        if nested_industry:
            return nested_industry

    if isinstance(req, dict):
        return req.get("industry", "")
    return getattr(req, "industry", "")


__all__ = [
    "DEFAULT_INDUSTRY",
    "GENERAL_INDUSTRY",
    "REAL_ESTATE_INDUSTRY",
    "AUTOMOTIVE_INDUSTRY",
    "normalize_industry_for_storage",
    "normalize_construct_cache_industry",
    "resolve_agent_industry",
    "resolve_construct_cache_requested_industry",
]
