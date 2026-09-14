from __future__ import annotations

"""多行业共用的转化完成态判定工具。"""

import re
from typing import Any, Dict, List

from common.utils.conversion_policy import normalize_conversion_type


_PRODUCT_CONVERSION_TYPES = {"xiaofangzi", "xiaohuangche"}
_PRODUCT_CONVERSION_TEXT_PATTERN = re.compile(r"(小房子|小黄车|xiaofangzi|xiaohuangche)")
_ORDER_COMPLETION_KEYWORDS = (
    "已下单",
    "已经下单",
    "下单了",
    "下好单",
    "下完单",
    "订单提交了",
    "订单成功",
    "已经购买",
    "已购买",
    "购买了",
    "我买了",
    "买了",
    "拍下了",
    "我拍了",
    "拍了",
    "付款了",
    "已付款",
    "已经付款",
    "支付了",
    "已支付",
    "支付成功",
    "付款成功",
)


def _norm_text(value: Any) -> str:
    return str(value or "").strip()


def _user_messages(messages: List[Dict[str, str]]) -> List[str]:
    result: List[str] = []
    for item in messages or []:
        if not isinstance(item, dict):
            continue
        if _norm_text(item.get("role")).lower() != "user":
            continue
        content = _norm_text(item.get("content"))
        if content:
            result.append(content)
    return result


def is_product_conversion_policy(lead_capture_policy: Any) -> bool:
    """判断当前转化入口是否属于商品下单链路。"""
    policy = lead_capture_policy if isinstance(lead_capture_policy, dict) else {}
    if bool(policy.get("is_product_conversion")):
        return True

    conversion_type = normalize_conversion_type(policy.get("conversion_type"))
    if conversion_type in _PRODUCT_CONVERSION_TYPES:
        return True

    selected_channel = policy.get("selected_channel") if isinstance(policy.get("selected_channel"), dict) else {}
    searchable_text = " ".join(
        _norm_text(value)
        for value in (
            policy.get("conversion_label"),
            policy.get("conversion_action"),
            selected_channel.get("label"),
            selected_channel.get("id"),
        )
        if _norm_text(value)
    )
    return bool(_PRODUCT_CONVERSION_TEXT_PATTERN.search(searchable_text))


def has_user_order_completion_evidence(messages: List[Dict[str, str]]) -> bool:
    """识别用户是否明确表示已下单/已购买/已付款。"""
    for content in _user_messages(messages):
        if any(keyword in content for keyword in _ORDER_COMPLETION_KEYWORDS):
            return True
    return False


def build_conversion_completion_state(
    *,
    messages: List[Dict[str, str]],
    lead_capture_policy: Any,
    has_user_contact: bool,
) -> Dict[str, Any]:
    """按渠道生成完成态，供三行业动作策略统一消费。"""
    is_product_flow = is_product_conversion_policy(lead_capture_policy)
    order_completed = is_product_flow and has_user_order_completion_evidence(messages)
    contact_completed = bool(has_user_contact)
    conversion_completed = bool(contact_completed or order_completed)

    completion_type = ""
    if order_completed:
        completion_type = "product_order"
    elif contact_completed:
        completion_type = "lead_contact"

    completion_reply_style = ""
    if conversion_completed:
        completion_reply_style = "product_repurchase" if is_product_flow else "service_contact"

    return {
        "conversion_completed": conversion_completed,
        "conversion_completion_type": completion_type,
        "completion_reply_style": completion_reply_style,
        "is_product_conversion_flow": is_product_flow,
        "user_order_completed": order_completed,
        "user_contact_completed": contact_completed,
    }
