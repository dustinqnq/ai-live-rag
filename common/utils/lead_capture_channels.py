from __future__ import annotations

from typing import Any, Dict, List


LEAD_CAPTURE_CHANNEL_SPECS: tuple[Dict[str, Any], ...] = (
    {
        "id": "follow_host",
        "label": "关注主播",
        "channel_type": "follow_action",
        "aliases": ("关注主播", "点关注", "点点关注", "点个关注", "关注一下主播"),
        "extractable": False,
    },
    {
        "id": "xiaofengche",
        "label": "小风车",
        "channel_type": "onscreen_cta",
        "aliases": ("小风车",),
    },
    {
        "id": "xiaofangzi",
        "label": "小房子",
        "channel_type": "onscreen_cta",
        "aliases": ("小房子",),
    },
    {
        "id": "xiaobaitiao",
        "label": "小白条",
        "channel_type": "onscreen_cta",
        "aliases": ("小白条",),
    },
    {
        "id": "xiaoxuehua",
        "label": "小雪花",
        "channel_type": "onscreen_cta",
        "aliases": ("小雪花",),
    },
    {
        "id": "fuldai",
        "label": "福袋",
        "channel_type": "onscreen_cta",
        "aliases": ("福袋",),
    },
    {
        "id": "card",
        "label": "卡片",
        "channel_type": "onscreen_card",
        "aliases": ("卡片", "商品卡", "商品卡片"),
    },
    {
        "id": "scan_qr",
        "label": "截图扫码",
        "channel_type": "qr_code",
        "aliases": ("截图扫码", "扫码", "扫二维码"),
    },
    {
        "id": "private_message",
        "label": "私信",
        "channel_type": "direct_message",
        "aliases": ("私信", "私聊"),
    },
    {
        "id": "wechat",
        "label": "加微信",
        "channel_type": "contact_exchange",
        "aliases": ("加微信", "加个微信", "企微", "企业微信", "加企微"),
    },
    {
        "id": "leave_phone",
        "label": "留电话",
        "channel_type": "contact_exchange",
        "aliases": ("留电话", "留个电话", "留手机号", "留个手机号"),
    },
    {
        "id": "leave_contact",
        "label": "留联系方式",
        "channel_type": "contact_exchange",
        "aliases": ("留联系方式", "留个联系方式", "留方式", "留个方式"),
    },
    {
        "id": "click_link",
        "label": "点击下方链接",
        "channel_type": "onscreen_link",
        "aliases": ("点击下方链接", "点下方链接", "点下边链接", "下方链接", "小黄车", "点小黄车"),
    },
)

LEAD_CAPTURE_CHANNEL_FORBIDDEN_KEYWORDS: tuple[str, ...] = (
    "关注主播",
    "点关注",
    "点点关注",
    "点个关注",
    "关注一下主播",
    "小风车",
    "小房子",
    "小白条",
    "小雪花",
    "福袋",
    "卡片",
    "扫码",
    "截图扫码",
    "私信",
    "加微信",
    "留电话",
    "留联系方式",
    "点击下方链接",
    "小黄车",
)

LEAD_CAPTURE_CHANNEL_BY_ID: Dict[str, Dict[str, Any]] = {
    str(spec["id"]): dict(spec) for spec in LEAD_CAPTURE_CHANNEL_SPECS
}

_ALIAS_TO_ID: Dict[str, str] = {}
for _spec in LEAD_CAPTURE_CHANNEL_SPECS:
    _channel_id = str(_spec["id"])
    _ALIAS_TO_ID[_channel_id.lower()] = _channel_id
    _ALIAS_TO_ID[str(_spec["label"]).strip().lower()] = _channel_id
    for _alias in _spec.get("aliases", ()):
        alias_text = str(_alias or "").strip().lower()
        if alias_text:
            _ALIAS_TO_ID[alias_text] = _channel_id


def normalize_lead_capture_channel_id(value: Any) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return ""
    return _ALIAS_TO_ID.get(text, "")


def get_lead_capture_channel_label(channel_id: Any) -> str:
    normalized = normalize_lead_capture_channel_id(channel_id)
    if not normalized:
        return ""
    return str(LEAD_CAPTURE_CHANNEL_BY_ID[normalized]["label"])


def get_lead_capture_channel_type(channel_id: Any) -> str:
    normalized = normalize_lead_capture_channel_id(channel_id)
    if not normalized:
        return ""
    return str(LEAD_CAPTURE_CHANNEL_BY_ID[normalized]["channel_type"])


def build_lead_capture_channel_item(
    channel_id: Any,
    *,
    label: Any = "",
    evidence: Any = "",
    source_key: Any = "",
    source_keys: Any = None,
) -> Dict[str, Any]:
    normalized = normalize_lead_capture_channel_id(channel_id)
    if not normalized:
        return {}
    label_text = str(label or "").strip()
    if normalize_lead_capture_channel_id(label_text) != normalized:
        label_text = ""
    item: Dict[str, Any] = {
        "id": normalized,
        "label": label_text or get_lead_capture_channel_label(normalized),
        "channel_type": get_lead_capture_channel_type(normalized),
        "evidence": str(evidence or "").strip(),
    }
    source_key_text = str(source_key or "").strip()
    if source_key_text:
        item["source_key"] = source_key_text
    if isinstance(source_keys, list):
        clean_source_keys: List[str] = []
        for key in source_keys:
            key_text = str(key or "").strip()
            if key_text and key_text not in clean_source_keys:
                clean_source_keys.append(key_text)
        if clean_source_keys:
            item["source_keys"] = clean_source_keys
    return item


__all__ = [
    "LEAD_CAPTURE_CHANNEL_BY_ID",
    "LEAD_CAPTURE_CHANNEL_FORBIDDEN_KEYWORDS",
    "LEAD_CAPTURE_CHANNEL_SPECS",
    "build_lead_capture_channel_item",
    "get_lead_capture_channel_label",
    "get_lead_capture_channel_type",
    "normalize_lead_capture_channel_id",
]
