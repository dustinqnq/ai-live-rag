from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from common.utils.cache_metadata import load_original_params_doc
from common.utils.lead_capture_channels import (
    build_lead_capture_channel_item,
    normalize_lead_capture_channel_id,
)


_EMPTY_CONVERSION_VALUES = {"", "undefined", "暂无", "无", "none", "null"}
_XFC_VALUES = {"xfc", "小风车", "xiaofengche", "xiaofengche_form", "小风车表单"}
_XFZ_VALUES = {"xfz", "小房子", "xiaofangzi"}
_XHC_VALUES = {"小黄车", "xiaohuangche", "click_link", "点击下方链接", "点小黄车"}
def _norm_text(value: Any) -> str:
    return str(value or "").strip()


def _norm_key(value: Any) -> str:
    return _norm_text(value).lower()


def _channel_from_conversion(conversion_type: str, *, label: str = "", source: str = "") -> Dict[str, Any]:
    if conversion_type == "xiaofengche":
        return build_lead_capture_channel_item("xiaofengche", label=label or "小风车", source_key=source)
    if conversion_type == "xiaofangzi":
        return build_lead_capture_channel_item("xiaofangzi", label=label or "小房子", source_key=source)
    if conversion_type == "xiaohuangche":
        return build_lead_capture_channel_item("click_link", label=label or "小黄车", source_key=source)
    if conversion_type == "follow_host":
        return build_lead_capture_channel_item("follow_host", label=label or "关注主播", source_key=source)
    return {}


def _channel_conversion_type(channel_id: Any, label: Any = "") -> str:
    normalized_id = normalize_lead_capture_channel_id(channel_id) or normalize_lead_capture_channel_id(
        label
    )
    if normalized_id == "xiaofengche":
        return "xiaofengche"
    if normalized_id == "xiaofangzi":
        return "xiaofangzi"
    if normalized_id == "click_link":
        return "xiaohuangche"
    if normalized_id == "follow_host":
        return "follow_host"
    return normalized_id


def _conversion_action_for_channel(channel: Dict[str, Any], conversion_type: str) -> str:
    channel_id = normalize_lead_capture_channel_id(channel.get("id"))
    label = _norm_text(channel.get("label")) or conversion_label_for_type(conversion_type)
    click_link_action = (
        "点击右下角小黄车查看或下单商品"
        if "小黄车" in label
        else "点击下方链接查看详情"
    )
    actions = {
        "xiaofengche": "点击右下角小风车留下11位阿拉伯数字",
        "xiaofangzi": "点击右下角小房子下单商品",
        "click_link": click_link_action,
        "xiaobaitiao": "点击小白条查看活动明细",
        "xiaoxuehua": "点击小雪花查看活动明细",
        "fuldai": "点击福袋领取福利",
        "card": "点击卡片查看详情",
        "scan_qr": "截图扫码查看详情",
        "private_message": "私信主播获取详情",
        "wechat": "添加微信获取详情",
        "leave_phone": "留下联系电话获取详情",
        "leave_contact": "留下联系方式获取详情",
        "follow_host": "点击左上角关注主播",
    }
    return actions.get(channel_id, f"按{label}入口操作" if label else "点击左上角关注主播")


def normalize_conversion_type(value: Any) -> str:
    """把缓存、脚本抽取、业务入参里的转化入口统一成内部枚举。"""
    text = _norm_text(value)
    key = text.lower()
    if key in _EMPTY_CONVERSION_VALUES or text in _EMPTY_CONVERSION_VALUES:
        return ""
    if key in _XFC_VALUES or text in _XFC_VALUES:
        return "xiaofengche"
    if key in _XFZ_VALUES or text in _XFZ_VALUES:
        return "xiaofangzi"
    if key in _XHC_VALUES or text in _XHC_VALUES:
        return "xiaohuangche"
    return ""


def is_product_conversion(value: Any) -> bool:
    """商品链路入口：小房子和小黄车共用商品 Prompt。"""
    return normalize_conversion_type(value) in {"xiaofangzi", "xiaohuangche"}


def conversion_label_for_type(conversion_type: Any) -> str:
    normalized = normalize_conversion_type(conversion_type) or _norm_key(conversion_type)
    return {
        "xiaofengche": "小风车",
        "xiaofangzi": "小房子",
        "xiaohuangche": "小黄车",
        "follow_host": "关注主播",
    }.get(normalized, "")


def _iter_policy_channels(
    lead_capture_policy: Optional[Dict[str, Any]],
) -> Iterable[Dict[str, Any]]:
    policy = lead_capture_policy if isinstance(lead_capture_policy, dict) else {}
    channels = policy.get("available_channels")
    if isinstance(channels, list):
        for item in channels:
            if isinstance(item, dict):
                yield item
    selected = policy.get("selected_channel")
    if isinstance(selected, dict):
        yield selected


def _channel_from_lead_capture_policy(
    lead_capture_policy: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    for channel in _iter_policy_channels(lead_capture_policy):
        channel_id = normalize_lead_capture_channel_id(channel.get("id")) or normalize_lead_capture_channel_id(
            channel.get("label")
        )
        label = _norm_text(channel.get("label"))
        if not channel_id:
            continue
        normalized = build_lead_capture_channel_item(
            channel_id,
            label=label,
            evidence=channel.get("evidence"),
            source_key="lead_capture_channel",
        )
        if normalized:
            return normalized
    return {}


def _goods_info_has_stable_product_id(goods_info: Any) -> bool:
    """只有出现稳定商品标识时，才认为脚本真实带商品。"""
    if not isinstance(goods_info, list):
        return False
    for item in goods_info:
        if not isinstance(item, dict):
            continue
        if _norm_text(item.get("goods_id")):
            return True
        data = item.get("data") if isinstance(item.get("data"), dict) else item
        products = data.get("products") if isinstance(data, dict) else None
        if not isinstance(products, list):
            continue
        for product_item in products:
            if not isinstance(product_item, dict):
                continue
            product = product_item.get("product") if isinstance(product_item.get("product"), dict) else {}
            sku = product_item.get("sku") if isinstance(product_item.get("sku"), dict) else {}
            if any(
                _norm_text(value)
                for value in (
                    product.get("product_id"),
                    product_item.get("product_id"),
                    sku.get("sku_id"),
                )
            ):
                return True
    return False


def _load_original_params(cache_dir: Optional[str | Path]) -> Dict[str, Any]:
    if not cache_dir:
        return {}
    try:
        original_params = load_original_params_doc(Path(cache_dir)) or {}
    except Exception:
        return {}
    return original_params if isinstance(original_params, dict) else {}


def has_real_goods(goods_info: Any, *, cache_dir: Optional[str | Path] = None) -> bool:
    if _goods_info_has_stable_product_id(goods_info):
        return True
    original_params = _load_original_params(cache_dir)
    if not original_params:
        return False
    return _goods_info_has_stable_product_id(original_params.get("goods_info"))


def build_conversion_policy(
    *,
    live_conversion: Any = "",
    lead_capture_policy: Optional[Dict[str, Any]] = None,
    goods_info: Any = None,
    cache_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """构建统一转化策略。

    有效的 original_params/live_conversion 是转化方式的权威来源。
    未配置转化方式时，按 lead_capture_channel 文件中首个有效渠道兜底；
    两边都不可用时再兜底为“关注主播”。
    """
    original_params = _load_original_params(cache_dir)
    original_live_conversion = original_params.get("live_conversion")
    effective_live_conversion = (
        original_live_conversion
        if normalize_conversion_type(original_live_conversion)
        else live_conversion
    )
    live_conversion_type = normalize_conversion_type(effective_live_conversion)
    live_channel = _channel_from_conversion(
        live_conversion_type,
        label=conversion_label_for_type(live_conversion_type),
        source="live_conversion",
    )
    script_channel = _channel_from_lead_capture_policy(lead_capture_policy)
    script_policy = lead_capture_policy if isinstance(lead_capture_policy, dict) else {}
    script_channel_is_fallback = (
        _norm_text(script_policy.get("extractor")) == "follow_host_fallback_v1"
        or _norm_text(script_policy.get("selection_strategy")) == "fallback_follow_host"
    )
    real_goods = _goods_info_has_stable_product_id(goods_info) or _goods_info_has_stable_product_id(
        original_params.get("goods_info")
    )

    if live_channel:
        source = "live_conversion"
        channel = live_channel
    elif script_channel and not script_channel_is_fallback:
        source = "lead_capture_channel_first"
        channel = script_channel
    else:
        source = "fallback_follow_host"
        channel = _channel_from_conversion("follow_host", label="关注主播", source=source)

    conversion_type = _channel_conversion_type(channel.get("id"), channel.get("label")) or "follow_host"
    label = _norm_text(channel.get("label")) or conversion_label_for_type(conversion_type)
    action = _conversion_action_for_channel(channel, conversion_type)

    return {
        "enabled": True,
        "conversion_type": conversion_type,
        "conversion_label": label,
        "conversion_action": action,
        "is_product_conversion": conversion_type in {"xiaofangzi", "xiaohuangche"},
        "is_lead_capture_conversion": conversion_type == "xiaofengche",
        "has_real_goods": real_goods,
        "source": source,
        "selected_channel": {
            "id": _norm_text(channel.get("id")) or "follow_host",
            "label": label,
            "channel_type": _norm_text(channel.get("channel_type")),
        },
    }


def merge_conversion_policy_into_lead_capture_policy(
    lead_capture_policy: Optional[Dict[str, Any]],
    conversion_policy: Dict[str, Any],
) -> Dict[str, Any]:
    """保留历史字段名 lead_capture_policy，同时在内容里承载新的“转化动作”语义。"""
    merged = dict(lead_capture_policy) if isinstance(lead_capture_policy, dict) else {}
    selected_channel = conversion_policy.get("selected_channel")
    if isinstance(selected_channel, dict):
        merged["selected_channel"] = dict(selected_channel)
    merged["enabled"] = True
    merged["conversion_policy"] = dict(conversion_policy)
    merged["conversion_type"] = conversion_policy.get("conversion_type", "")
    merged["conversion_label"] = conversion_policy.get("conversion_label", "")
    merged["conversion_action"] = conversion_policy.get("conversion_action", "")
    merged["is_product_conversion"] = bool(conversion_policy.get("is_product_conversion"))
    merged["is_lead_capture_conversion"] = bool(conversion_policy.get("is_lead_capture_conversion"))
    merged["policy_name"] = "conversion_policy"
    return merged


__all__ = [
    "build_conversion_policy",
    "conversion_label_for_type",
    "has_real_goods",
    "is_product_conversion",
    "merge_conversion_policy_into_lead_capture_policy",
    "normalize_conversion_type",
]
