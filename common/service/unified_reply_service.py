from __future__ import annotations

"""统一回复主流程编排层。

本模块承载跨行业可复用的回复编排骨架，负责串联整个回复生成流程：
1. 接收用户输入和业务配置（QA 库、点位、话术等）
2. 并行推理四类运行时控制信号（追问/留资/抗性/竞品预判）
3. 将控制信号和业务数据注入到系统 Prompt 中
4. 调用主模型生成结构化回复
5. 解析并归一化 LLM 输出，返回标准化的业务结果

行业侧通过注入控制信号推理器、Prompt 构建器和默认常量，
复用同一套主流程，而无需在各行业重复维护整份 runtime.py。
"""

import asyncio
import inspect
import json
import logging
import re
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

from common.llm_gateway.memory_manager import MemoryManager
from common.llm_gateway.unified_client import DEFAULT_ANSWER_MODEL, UnifiedClient
from common.service.qa_qq_match_service import (
    apply_qa_match_control_to_qa,
    cache_has_qa_groups,
    default_qa_match_control,
    is_answer_qa_qq_match_enabled,
)
from common.utils.unified_reply_common import (
    _build_llm_metrics,
    _get_message_content,
    _get_message_content_raw,
    _norm_text,
    _normalize_unified_result,
    _parse_json_response as _parse_json_response_common,
    _response_model,
)
from common.utils.cache_compat import load_lead_capture_channel_doc_compat
from common.utils.cache_metadata import load_cache_industry_doc
from common.utils.conversion_policy import (
    build_conversion_policy,
    merge_conversion_policy_into_lead_capture_policy,
)
from common.utils.goods_matcher import resolve_answer_matched_goods
from common.utils.industry import AUTOMOTIVE_INDUSTRY
from common.utils.lead_capture_channels import (
    LEAD_CAPTURE_CHANNEL_FORBIDDEN_KEYWORDS,
    build_lead_capture_channel_item,
    normalize_lead_capture_channel_id,
)
from common.utils.live_interaction_context import (
    build_interaction_guide_precheck,
    should_skip_interaction_guide_response,
)



logger = logging.getLogger(__name__)


MAIN_LLM_HEDGE_TRIGGER_SECONDS = 8.0
MAIN_LLM_OVERALL_TIMEOUT_SECONDS = 30.0
_MIN_REQUEST_TIMEOUT_SECONDS = 0.1
_LEAD_CAPTURE_SENTENCE_SPLIT_RE = re.compile(r"([。！？!?；;\n])")
_SERVICE_CONTACT_COMPLETION_TAILS = (
    "后续会有专人按您留下的方式继续跟进，直播间里还有想了解的也可以随时问我。",
    "稍后专人会按您已留的联系方式给您同步细节，您在直播间继续问配置、价格都可以。",
    "您这边已经留过方式了，后面会有人一对一跟进，直播间里有问题我也继续给您讲。",
)
_PRODUCT_REPURCHASE_COMPLETION_TAILS = (
    "您也可以顺手看看直播间其他商品，合适的话继续选购就行。",
    "这个订单后续按平台流程走，直播间里还有其他合适的商品也欢迎继续看看。",
    "后面可以继续逛逛别的商品，有喜欢的再接着选就可以。",
)
_LEAD_CAPTURE_ACTION_PATTERNS = tuple(
    re.compile(pattern)
    for pattern in (
        r"(点|点击|打开|看|查看).{0,8}(小风车|小房子|小黄车|福袋|下方链接|右下角|左上角|入口|卡片)",
        r"(小风车|小房子|小黄车|下方链接)",
        r"(私信|私聊|私我|加微|加微信|留(一下|下|个)?(电话|手机号|手机号码|联系方式|号码)|留下11位|留下十一位|11位阿拉伯数字|十一位阿拉伯数字|预约|领(资料|优惠|福利|名额)|锁(名额|优惠|房源))",
        r"(关注主播|点点关注|关注一下)",
    )
)

_COMPETITOR_REJECTION_REPLY_PATTERNS = tuple(
    re.compile(pattern)
    for pattern in (
        r"先不展开",
        r"先不细讲",
        r"我们这边先不做",
        r"当前直播没有",
        r"我们这边没有",
        r"不卖",
        r"不评价别家",
        r"横向对比不方便",
    )
)
_EXPLICIT_LINK_MENTION_PATTERN = re.compile(
    r"((?:第)?\d{1,3}\s*号\s*(?:链接|商品|券)|[零〇一二两三四五六七八九十百]{1,8}\s*号\s*(?:链接|商品|券))"
)
_EXPLICIT_CONVERSION_ENTRY_LINK_PATTERN = re.compile(
    r"(小房子|小黄车).{0,12}((?:第)?\d{1,3}\s*号\s*(?:链接|商品|券)|[零〇一二两三四五六七八九十百]{1,8}\s*号\s*(?:链接|商品|券))"
)
_PLAIN_PRODUCT_CONVERSION_URGENCY_PATTERN = re.compile(
    r"(?:想|要|建议|可以)?先(?:把)?(?:购车)?(?:权益|资格|名额|优惠|这张券)?(?:锁住|锁上|锁定|占住|拿住|拍下)"
)
_PRODUCT_CONVERSION_CONTACT_ACTION_PATTERNS = tuple(
    re.compile(pattern)
    for pattern in (
        r"(?:点击|点(?:击|一下|开)?)(?:右下角|屏幕下方(?:黄色)?|下方)?(?:的)?(?:小房子|小黄车)[^，。！？!?；;]{0,24}(?:留(?:下|个|一下)?(?:您的|你的)?联系方式|留下(?:11|十一)位(?:阿拉伯|幸运|发财)?数字)",
        r"(?:留|留下|留个|填写|填一下|提供)(?:您的|你的|一个|个)?(?:联系方式|(?:11|十一)位(?:阿拉伯|幸运|发财)?数字)",
        r"(?:把)?(?:您的|你的)?联系方式(?:留|留下|填写|填一下|提供)(?:一下)?",
    )
)


def _default_lead_capture_policy() -> Dict[str, Any]:
    return {
        "enabled": False,
        "selected_channel": {},
        "available_channels": [],
        "extractor": "empty_v1",
    }


def _build_follow_host_lead_capture_channel() -> Dict[str, str]:
    channel = build_lead_capture_channel_item(
        "follow_host",
        label="关注主播",
        evidence="runtime_empty_channel_fallback",
        source_key="runtime_fallback",
    )
    return {
        "id": _norm_text(channel.get("id")) or "follow_host",
        "label": _norm_text(channel.get("label")) or "关注主播",
        "channel_type": _norm_text(channel.get("channel_type")) or "follow_action",
    }


def _contains_forbidden_lead_capture_text(text: str) -> bool:
    return any(keyword in text for keyword in LEAD_CAPTURE_CHANNEL_FORBIDDEN_KEYWORDS)


def _strip_disabled_lead_capture_text(reply_content: str) -> str:
    if not isinstance(reply_content, str):
        return ""
    text = reply_content.strip()
    if not text or not _contains_forbidden_lead_capture_text(text):
        return text
    parts = _LEAD_CAPTURE_SENTENCE_SPLIT_RE.split(text)
    rebuilt: List[str] = []
    for idx in range(0, len(parts), 2):
        sentence = parts[idx]
        delimiter = parts[idx + 1] if idx + 1 < len(parts) else ""
        chunk = f"{sentence}{delimiter}".strip()
        if not chunk:
            continue
        if _contains_forbidden_lead_capture_text(chunk):
            continue
        rebuilt.append(chunk)
    cleaned = "".join(rebuilt).strip()
    if cleaned:
        return cleaned
    fallback = text
    for keyword in LEAD_CAPTURE_CHANNEL_FORBIDDEN_KEYWORDS:
        fallback = fallback.replace(keyword, "")
    return fallback.strip(" ，,。！？!?；;\n")


def _stable_completion_tail(options: tuple[str, ...], reply_content: str) -> str:
    if not options:
        return ""
    index = sum(ord(char) for char in _norm_text(reply_content)) % len(options)
    return options[index]


def _completion_reply_tail_for_style(style: str, reply_content: str = "") -> str:
    if style == "product_repurchase":
        return _stable_completion_tail(_PRODUCT_REPURCHASE_COMPLETION_TAILS, reply_content)
    if style == "service_contact":
        return _stable_completion_tail(_SERVICE_CONTACT_COMPLETION_TAILS, reply_content)
    return ""


def _reply_has_completion_tail(reply_content: str, style: str) -> bool:
    text = _norm_text(reply_content)
    if not text:
        return False
    if style == "product_repurchase":
        return any(
            token in text
            for token in (
                "看看别的商品",
                "其他商品",
                "继续购买",
                "欢迎继续购买",
                "继续看看",
                "继续逛",
                "继续选购",
                "接着选",
                "复购",
            )
        )
    if style == "service_contact":
        return any(
            token in text
            for token in (
                "专人联系",
                "继续提问",
                "继续咨询",
                "继续问我",
                "继续跟进",
                "竭诚解答",
                "随时问",
                "一对一",
                "按您已留",
                "按您留",
                "留的联系方式",
                "已留的联系方式",
                "已留方式",
            )
        )
    return False


def _append_completion_reply_tail(reply_content: str, action_policy_control: Any) -> str:
    """完成态下兜底补收口句；主模型优先自然表达，这里只补漏。"""
    text = _norm_text(reply_content)
    if not text or not isinstance(action_policy_control, dict):
        return text
    if not (
        bool(action_policy_control.get("conversion_completed"))
        or bool(action_policy_control.get("ack_contact_only"))
    ):
        return text

    style = _norm_text(action_policy_control.get("completion_reply_style"))
    tail = _completion_reply_tail_for_style(style, text)
    if not tail or _reply_has_completion_tail(text, style):
        return text
    return f"{text.rstrip(' ，,。！？!?；;')}。{tail}"


def _reply_has_lead_capture_action(reply_content: str) -> bool:
    text = _norm_text(reply_content)
    if not text:
        return False
    return any(pattern.search(text) for pattern in _LEAD_CAPTURE_ACTION_PATTERNS)


def _lead_capture_tail_from_policy(lead_capture_policy: Any) -> str:
    policy = lead_capture_policy if isinstance(lead_capture_policy, dict) else {}
    action = _norm_text(policy.get("conversion_action"))
    if action:
        return action
    selected_channel = policy.get("selected_channel") if isinstance(policy.get("selected_channel"), dict) else {}
    channel_id = _norm_text(selected_channel.get("id"))
    label = _norm_text(selected_channel.get("label"))
    if channel_id == "xiaofengche" or "小风车" in label:
        return "点击右下角小风车留下11位阿拉伯数字"
    if channel_id == "private_message" or "私信" in label:
        return "私信主播获取详情"
    if channel_id == "follow_host" or "关注" in label:
        return "点击左上角关注主播"
    if label:
        return f"按{label}入口操作"
    return ""


def _normalize_xiaofengche_lead_capture_wording(
    reply_content: str,
    *,
    runtime_controls: Any,
    lead_capture_policy: Any,
) -> str:
    text = _norm_text(reply_content)
    if not text:
        return text
    policy = lead_capture_policy if isinstance(lead_capture_policy, dict) else {}
    selected_channel = policy.get("selected_channel")
    selected_channel = selected_channel if isinstance(selected_channel, dict) else {}
    channel_id = normalize_lead_capture_channel_id(selected_channel.get("id"))
    if not channel_id:
        channel_id = normalize_lead_capture_channel_id(selected_channel.get("label"))
    if not channel_id:
        channel_id = normalize_lead_capture_channel_id(policy.get("conversion_type"))
    if channel_id != "xiaofengche":
        return text

    if "联系方式" not in text:
        return text

    normalized = text.replace("按您已留的联系方式", "按您已留下的11位数字")
    normalized = normalized.replace("按您留下的联系方式", "按您已留下的11位数字")
    normalized = normalized.replace("您已留的联系方式", "您已留下的11位数字")
    normalized = normalized.replace("已留的联系方式", "已留下的11位数字")
    normalized = re.sub(
        r"(?:留|留下|留个|留一下|填写|填一下|提供)(?:您的|你的|一个|个)?联系方式",
        "留下11位阿拉伯数字",
        normalized,
    )
    return normalized.replace("联系方式", "11位阿拉伯数字")


def _product_conversion_action_from_policy(
    runtime_controls: Any,
    lead_capture_policy: Any,
) -> str:
    controls = runtime_controls if isinstance(runtime_controls, dict) else {}
    conversion_policy = controls.get("conversion_policy")
    conversion_policy = conversion_policy if isinstance(conversion_policy, dict) else {}
    lead_policy = lead_capture_policy if isinstance(lead_capture_policy, dict) else {}
    if not bool(
        conversion_policy.get("is_product_conversion")
        or lead_policy.get("is_product_conversion")
    ):
        return ""
    configured_action = _norm_text(conversion_policy.get("conversion_action")) or _norm_text(
        lead_policy.get("conversion_action")
    )
    selected_channel = conversion_policy.get("selected_channel")
    if not isinstance(selected_channel, dict):
        selected_channel = lead_policy.get("selected_channel")
    selected_channel = selected_channel if isinstance(selected_channel, dict) else {}
    channel_label = _norm_text(selected_channel.get("label")) or _norm_text(
        conversion_policy.get("conversion_label")
    )
    if not channel_label:
        if "小房子" in configured_action:
            channel_label = "小房子"
        elif "小黄车" in configured_action:
            channel_label = "小黄车"
    channel_id = _norm_text(selected_channel.get("id")) or _norm_text(
        conversion_policy.get("conversion_type")
    )
    prompt_matched_goods = controls.get("prompt_matched_goods")
    current_goods_context = controls.get("current_goods_context")
    if (
        not isinstance(prompt_matched_goods, dict)
        and isinstance(current_goods_context, dict)
    ):
        prompt_matched_goods = current_goods_context.get("prompt_matched_goods")
    model_matched_goods = controls.get("model_matched_goods")
    has_unique_match = bool(
        isinstance(prompt_matched_goods, dict)
        and prompt_matched_goods.get("unique_match")
    ) or bool(
        isinstance(model_matched_goods, dict)
        and (
            model_matched_goods.get("goods_id")
            or len(model_matched_goods.get("goods_ids") or []) == 1
        )
    )
    if (
        not has_unique_match
        and (channel_id in {"xiaofangzi", "xiaohuangche"} or channel_label in {"小房子", "小黄车"})
    ):
        return f"点击右下角{channel_label}查看相关商品券并选择下单"
    return configured_action or f"点击右下角{channel_label or '商品入口'}下单商品"


def _normalize_product_conversion_wording(
    reply_content: str,
    *,
    runtime_controls: Any,
    lead_capture_policy: Any,
) -> str:
    text = _norm_text(reply_content)
    if not text:
        return text
    conversion_action = _product_conversion_action_from_policy(
        runtime_controls,
        lead_capture_policy,
    )
    if not conversion_action:
        return text
    controls = runtime_controls if isinstance(runtime_controls, dict) else {}
    conversion_policy = controls.get("conversion_policy")
    conversion_policy = conversion_policy if isinstance(conversion_policy, dict) else {}
    lead_policy = lead_capture_policy if isinstance(lead_capture_policy, dict) else {}
    configured_action = _norm_text(conversion_policy.get("conversion_action")) or _norm_text(
        lead_policy.get("conversion_action")
    )
    normalized = text
    for pattern in _PRODUCT_CONVERSION_CONTACT_ACTION_PATTERNS:
        normalized = pattern.sub(conversion_action, normalized)
    if configured_action and configured_action != conversion_action:
        normalized = normalized.replace(configured_action, conversion_action)
    return normalized.replace("联系方式", "下单商品")


def _append_required_competitor_lead_capture(
    reply_content: str,
    *,
    runtime_controls: Any,
    lead_capture_policy: Any,
) -> str:
    """竞品转化动作补漏，只在动作策略明确要求留资且模型漏掉动作时生效。"""
    text = _norm_text(reply_content)
    if not text or not isinstance(runtime_controls, dict):
        return text
    policy = lead_capture_policy if isinstance(lead_capture_policy, dict) else {}
    action_policy = runtime_controls.get("action_policy_control")
    if not isinstance(action_policy, dict):
        return text
    # 只兜竞品强制转化缺口，避免打乱产品/价格相邻轮次的追问-留资交替。
    if _norm_text(action_policy.get("action_intent")) != "competitor":
        return text
    if not bool(action_policy.get("lead_capture_required")):
        return text
    if bool(action_policy.get("conversion_completed")) or bool(action_policy.get("ack_contact_only")):
        return text
    if not bool(policy.get("enabled")):
        return text
    if _reply_has_lead_capture_action(text):
        return text
    tail = _lead_capture_tail_from_policy(policy)
    if not tail:
        return text
    return f"{text.rstrip(' ，,。！？!?；;')}。{tail}。"


def _rewrite_rejection_style_competitor_reply(
    reply_content: str,
    *,
    runtime_controls: Any,
) -> str:
    """仅改写汽车行业中品牌无法确认场景的拒绝式竞品话术。"""
    text = _norm_text(reply_content)
    if not text or not isinstance(runtime_controls, dict):
        return text
    action_policy = runtime_controls.get("action_policy_control")
    competitor_precheck = runtime_controls.get("competitor_precheck")
    if not (
        isinstance(action_policy, dict)
        and _norm_text(action_policy.get("action_intent")) == "competitor"
        and isinstance(competitor_precheck, dict)
    ):
        return text

    current_industry = _norm_text(competitor_precheck.get("current_industry")) or _norm_text(
        competitor_precheck.get("current_business_domain")
    )
    if current_industry != AUTOMOTIVE_INDUSTRY:
        return text

    if not bool(competitor_precheck.get("has_competitor_project")):
        # 分类器已判断为外部车型，但实体预判没有稳定提取名称时，不能让主模型补充该车系事实。
        sentences = [sentence.strip() for sentence in re.split(r"(?<=[。！？!?])", text) if sentence.strip()]
        retained = "".join(sentences[1:]).lstrip(" ，,。！？!?；;")
        opening = "您提的这款我记下了，选车还是得看实际体验。"
        return f"{opening}{retained}" if retained else opening

    if _norm_text(competitor_precheck.get("external_brand_source")).lower() == "explicit":
        # 只有用户原话直接点名外部品牌时，主 Prompt 才允许保留“本店目前不卖”的真实边界。
        return text
    if not any(pattern.search(text) for pattern in _COMPETITOR_REJECTION_REPLY_PATTERNS):
        return text

    project_name = _norm_text(competitor_precheck.get("competitor_project_name"))
    opening = (
        f"您关注{project_name}很正常，选车还是得看实际体验。"
        if project_name
        else "您提的这款我记下了，选车还是得看实际体验。"
    )
    nickname_safety = runtime_controls.get("nickname_safety")
    if isinstance(nickname_safety, dict) and not bool(nickname_safety.get("use_generic_only")):
        nickname = _norm_text(nickname_safety.get("live_nickname"))
        if nickname:
            opening = f"{nickname}，{opening}"

    retained_sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[。！？!?])", text)
        if sentence.strip()
        and not any(pattern.search(sentence) for pattern in _COMPETITOR_REJECTION_REPLY_PATTERNS)
    ]
    retained = "".join(retained_sentences).lstrip(" ，,。！？!?；;")
    return f"{opening}{retained}" if retained else opening


_AUTOMOTIVE_VALUE_TOPIC_KEYWORDS = (
    (
        "price",
        (
            "多少钱",
            "价格",
            "报价",
            "落地价",
            "裸车价",
            "指导价",
            "优惠",
            "首付",
            "月供",
            "金融",
            "分期",
            "贷款",
            "按揭",
            "预算",
        ),
    ),
    ("space", ("空间", "后排", "后备箱", "后备厢", "装载", "能装", "载重", "载荷")),
    ("power", ("动力", "加速", "马力", "发动机", "扭矩", "超车")),
    ("smart", ("车机", "智能", "语音", "屏幕", "智驾", "辅助驾驶", "泊车")),
    ("exterior", ("颜色", "配色", "外观", "车身", "颜值", "造型", "内饰")),
    ("service", ("保养", "质保", "保险", "售后", "维保", "救援")),
    ("brand", ("品牌", "厂家", "靠谱吗", "杂牌", "口碑")),
)

_AUTOMOTIVE_FEATURE_TOPIC_MAP = {
    "用车场景": "space",
    "乘坐空间": "space",
    "座椅舒适度": "space",
    "储物与后备箱": "space",
    "动力与续航": "power",
    "操控与性能": "power",
    "智能配置": "smart",
    "智能座舱/车机": "smart",
    "辅助驾驶 (智驾)": "smart",
    "辅助驾驶（智驾）": "smart",
    "自动泊车": "smart",
    "购车成本": "price",
    "预算与金融": "price",
    "置换需求": "price",
    "性价比": "price",
    "外观与内饰": "exterior",
    "外观配色": "exterior",
    "风格个性化定制": "exterior",
    "内饰质感": "exterior",
    "外观设计": "exterior",
    "用车成本": "service",
    "保养费用": "service",
    "质保政策": "service",
    "售后与服务": "service",
    "售后网点覆盖": "service",
    "免费维保政策": "service",
    "道路救援": "service",
    "增值服务": "service",
    "品牌背书": "brand",
    "品牌资历与厂家身份": "brand",
    "技术研发实力": "brand",
    "市场口碑与用户规模": "brand",
}

_AUTOMOTIVE_VALUE_TOPIC_CATEGORIES = {
    "price": ("购车成本",),
    "space": ("用车场景",),
    "power": ("动力与续航",),
    "smart": ("智能配置",),
    "exterior": ("外观与内饰",),
    "service": ("用车成本", "售后与服务"),
    "brand": ("品牌背书",),
}

_AUTOMOTIVE_VALUE_TOPIC_PREFERENCES = {
    "price": ("首付20%起", "最长可分60期", "低息", "免息", "置换补贴"),
    "space": ("后排乘坐更舒服", "后备厢空间大装载能力强", "满员出行更从容"),
    "power": ("全系鲲鹏1.6T动力", "起步轻快超车不虚", "开空调动力不发闷"),
    "smart": ("8155智能车机反应快", "语音交互更接近日常说话", "操作顺手"),
    "exterior": ("车头大气有力量感",),
    "service": ("免费赠送4次小保养", "首任车主整车质保", "赠送首年交强险"),
    "brand": ("奇瑞汽车官方直播间", "厂家车型直销", "4S店同享原厂质保"),
    "general": ("全系鲲鹏1.6T动力", "后备厢空间大装载能力强", "8155智能车机反应快"),
}


def _resolve_automotive_value_topic(latest_user_text: str, feature_topic: Any) -> str:
    """优先按用户原话确定价值主题，小模型分类仅作辅助。"""
    compact_text = re.sub(r"\s+", "", _norm_text(latest_user_text)).lower()
    for topic, keywords in _AUTOMOTIVE_VALUE_TOPIC_KEYWORDS:
        if any(keyword.lower() in compact_text for keyword in keywords):
            return topic

    feature = feature_topic if isinstance(feature_topic, dict) else {}
    for key in ("small", "big"):
        topic = _AUTOMOTIVE_FEATURE_TOPIC_MAP.get(_norm_text(feature.get(key)))
        if topic:
            # “介绍下某车”常被分到品牌背书，但这种泛介绍应展示通用产品价值。
            return "general" if topic == "brand" else topic
    return "general"


def _collect_live_subject_value_points(
    sell_point_doc: Any,
    subject_name: str,
    *,
    topic: str = "general",
    limit: int = 2,
) -> List[str]:
    """按主题读取当前主推车缓存卖点，避免不同竞品问题植入同一组事实。"""
    if not isinstance(sell_point_doc, dict) or not subject_name:
        return []
    result = sell_point_doc.get("result")
    subject_payload = result.get(subject_name) if isinstance(result, dict) else None
    if not isinstance(subject_payload, dict):
        return []

    values: List[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, str):
            text = _norm_text(value).strip(" ，,。！？!?；;")
            if text and text not in values:
                values.append(text)
            return
        if isinstance(value, dict):
            for child in value.values():
                walk(child)
            return
        if isinstance(value, list):
            for child in value:
                walk(child)

    categories = _AUTOMOTIVE_VALUE_TOPIC_CATEGORIES.get(topic, ())
    if categories:
        for category in categories:
            walk(subject_payload.get(category))
    else:
        walk(subject_payload)
    preferred_phrases = _AUTOMOTIVE_VALUE_TOPIC_PREFERENCES.get(
        topic,
        _AUTOMOTIVE_VALUE_TOPIC_PREFERENCES["general"],
    )
    preferred = [point for phrase in preferred_phrases for point in values if phrase in point]
    ordered: List[str] = []
    for point in [*preferred, *values]:
        if point not in ordered:
            ordered.append(point)
        if len(ordered) >= limit:
            break
    return ordered


def _store_price_text_for_subject(store_price_scope: Any, subject_name: str) -> str:
    """仅当门店价格范围属于当前主推车时返回权威价格口径。"""
    if not isinstance(store_price_scope, dict):
        return ""
    live_series_names = [
        _norm_text(name)
        for name in store_price_scope.get("live_series_names") or []
        if _norm_text(name)
    ]
    if live_series_names and subject_name not in live_series_names:
        return ""
    # common 服务会被 industries 包初始化过程导入，模块顶部反向导入会形成循环依赖。
    from industries.automotive.vehicle_catalog import render_store_price_scope

    return _norm_text(render_store_price_scope(store_price_scope))


def _render_automotive_vehicle_policy_reply(
    reply_content: str,
    *,
    runtime_controls: Any,
    lead_capture_policy: Any,
    sell_point_doc: Any,
    live_subjects: str,
    latest_user_text: str = "",
) -> str:
    """对车型归属策略做最终确定性渲染，防止主模型改写固定句式或串车事实。"""
    if not isinstance(runtime_controls, dict):
        return _norm_text(reply_content)
    policy = runtime_controls.get("vehicle_reply_policy")
    if not isinstance(policy, dict):
        return _norm_text(reply_content)
    source = _norm_text(policy.get("source"))
    if source not in {"in_sale", "not_in_sale", "external"}:
        return _norm_text(reply_content)
    if policy.get("qa_answerable"):
        text = _norm_text(reply_content)
        if not text:
            return text
        return_to_live = policy.get("return_to_live_subject")
        return_to_live = return_to_live if isinstance(return_to_live, dict) else {}
        return_subject = _norm_text(return_to_live.get("series_name"))
        if not return_subject:
            return text
        return_sentence = f"咱们直播间我继续带大家看{return_subject}。"
        if text.rstrip("。！？!?").endswith(return_sentence.rstrip("。")):
            return f"{text.rstrip('。！？!?')}。"
        return f"{text.rstrip('。！？!?')}。{return_sentence}"
    if source == "in_sale" and _norm_text(policy.get("answerability")) != "none":
        return _norm_text(reply_content)

    competitor = runtime_controls.get("competitor_precheck")
    competitor = competitor if isinstance(competitor, dict) else {}
    match = competitor.get("vehicle_match")
    match = match if isinstance(match, dict) else {}
    own_brand_names = [
        _norm_text(name)
        for name in competitor.get("own_brand_names") or []
        if _norm_text(name)
    ]
    own_brand = min(own_brand_names, key=len) if own_brand_names else "本店"
    return_to_live_raw = policy.get("return_to_live_subject")
    if isinstance(return_to_live_raw, dict):
        return_subject = _norm_text(return_to_live_raw.get("series_name"))
    else:
        return_subject = _norm_text(return_to_live_raw)
    if not return_subject:
        aliases = [alias.strip() for alias in re.split(r"[,，、/|]", _norm_text(live_subjects)) if alias.strip()]
        return_subject = aliases[0] if aliases else "当前主推车型"
    series_name = _norm_text(match.get("series_name")) or "这款车"
    lead_policy = lead_capture_policy if isinstance(lead_capture_policy, dict) else {}
    selected_channel = lead_policy.get("selected_channel")
    selected_channel = selected_channel if isinstance(selected_channel, dict) else {}
    channel_label = _norm_text(selected_channel.get("label"))
    if not channel_label:
        conversion_policy = runtime_controls.get("conversion_policy")
        conversion_policy = conversion_policy if isinstance(conversion_policy, dict) else {}
        conversion_channel = conversion_policy.get("selected_channel")
        conversion_channel = conversion_channel if isinstance(conversion_channel, dict) else {}
        channel_label = _norm_text(conversion_channel.get("label"))
    channel_label = channel_label or "关注主播"
    product_action = _product_conversion_action_from_policy(
        runtime_controls,
        lead_policy,
    )
    channel_id = normalize_lead_capture_channel_id(selected_channel.get("id"))
    if not channel_id:
        channel_id = normalize_lead_capture_channel_id(selected_channel.get("label"))
    if not channel_id:
        channel_id = normalize_lead_capture_channel_id(lead_policy.get("conversion_type"))
    if product_action:
        lead_action = product_action
    elif channel_id == "xiaofengche":
        lead_action = _lead_capture_tail_from_policy(lead_policy)
        if not lead_action:
            lead_action = "点击右下角小风车留下11位阿拉伯数字"
    else:
        lead_action = f"点下方{channel_label}留个联系方式"

    identity_sentence = f"这里是{own_brand}官方直播间，今天直播主推的是{return_subject}。"
    if source in {"not_in_sale", "in_sale"}:
        if product_action:
            rendered = f"{identity_sentence}想要了解{series_name}的朋友，您可以{lead_action}。"
        else:
            rendered = (
                f"{identity_sentence}想要了解{series_name}的朋友，{lead_action}，"
                f"咱们门店的专属顾问，会把这款车最新的资料、现车情况直接发给你。"
            )
    else:
        value_topic = _resolve_automotive_value_topic(
            latest_user_text,
            runtime_controls.get("feature_topic"),
        )
        points = _collect_live_subject_value_points(
            sell_point_doc,
            return_subject,
            topic=value_topic,
        )
        value_facts: List[str] = []
        if value_topic == "price":
            price_text = _store_price_text_for_subject(
                competitor.get("store_price_scope"),
                return_subject,
            )
            if price_text:
                value_facts.append(price_text)
        value_facts.extend(point for point in points if point not in value_facts)
        if value_facts:
            value_sentence = f"{return_subject}{'，'.join(value_facts)}。"
        else:
            value_sentence = f"{return_subject}的车型资料和购车政策，顾问可以为您详细介绍。"
        if product_action:
            lead_sentence = f"您可以{lead_action}。"
        else:
            lead_sentence = (
                f"{lead_action}，咱们门店的专属顾问，"
                f"会把{return_subject}的资料和现车情况直接发给你。"
            )
        rendered = f"{identity_sentence}{value_sentence}{lead_sentence}"
    if _norm_text(reply_content) != rendered:
        logger.info(
            "[unified_fc] deterministic automotive vehicle reply rendered - source: %s, series: %s, return_to: %s, value_topic: %s",
            source,
            series_name,
            return_subject,
            value_topic if source == "external" else "none",
        )
    return rendered


def _ensure_automotive_answer_vehicle_subject(
    reply_content: str,
    *,
    runtime_controls: Any,
) -> str:
    """单车主体已确定时，确保首个事实句明确点名车型。"""
    text = _norm_text(reply_content)
    if not text or not isinstance(runtime_controls, dict):
        return text
    action_policy = runtime_controls.get("action_policy_control")
    action_policy = action_policy if isinstance(action_policy, dict) else {}
    if _norm_text(action_policy.get("action_intent")) not in {"product", "price"}:
        return text
    if action_policy.get("conversion_completed") or action_policy.get("ack_contact_only"):
        return text

    vehicle_policy = runtime_controls.get("vehicle_reply_policy")
    vehicle_policy = vehicle_policy if isinstance(vehicle_policy, dict) else {}
    vehicle_policy_source = _norm_text(vehicle_policy.get("source"))
    if vehicle_policy_source in {"external", "not_in_sale"}:
        return text
    if (
        vehicle_policy_source == "in_sale"
        and _norm_text(vehicle_policy.get("answerability")) == "none"
    ):
        return text

    context = runtime_controls.get("answer_vehicle_context")
    if not isinstance(context, dict):
        competitor = runtime_controls.get("competitor_precheck")
        context = (
            competitor.get("answer_vehicle_context")
            if isinstance(competitor, dict)
            else {}
        )
    if not isinstance(context, dict) or _norm_text(context.get("mode")) != "single":
        return text
    if not bool(context.get("requires_explicit_subject")):
        return text
    series_name = _norm_text(context.get("series_name"))
    if not series_name:
        return text
    prompt_matched_goods = runtime_controls.get("prompt_matched_goods")
    current_goods_context = runtime_controls.get("current_goods_context")
    if (
        not isinstance(prompt_matched_goods, dict)
        and isinstance(current_goods_context, dict)
    ):
        prompt_matched_goods = current_goods_context.get("prompt_matched_goods")
    if (
        _norm_text(context.get("source")) == "single_live_series"
        and not bool(context.get("latest_user_named_vehicle"))
        and isinstance(prompt_matched_goods, dict)
        and bool(prompt_matched_goods.get("unique_match"))
    ):
        return re.sub(rf"^{re.escape(series_name)}\s*[，,:：]\s*", "", text, count=1)

    first_sentence_match = re.match(r".*?[。！？!?]|.+$", text)
    first_sentence = first_sentence_match.group(0) if first_sentence_match else text
    compact_first_sentence = re.sub(r"\s+", "", first_sentence).lower()
    compact_series_name = re.sub(r"\s+", "", series_name).lower()
    if compact_series_name in compact_first_sentence:
        return text

    generic_subject_pattern = re.compile(
        r"(本场直播车系|咱们(?:这款|这台|这个|这)车|(?:这款|这台|这个|这)车)"
    )
    if generic_subject_pattern.search(first_sentence):
        return generic_subject_pattern.sub(series_name, text, count=1)
    return f"{series_name}，{text}"


def _normalize_automotive_vehicle_policy_intent(
    intent: Any,
    *,
    runtime_controls: Any,
) -> str:
    """将车型策略对应的统计 intent 与控制层归属对齐，避免主模型随机改变 API type。"""
    if not isinstance(runtime_controls, dict):
        return _norm_text(intent)
    policy = runtime_controls.get("vehicle_reply_policy")
    if not isinstance(policy, dict):
        return _norm_text(intent)
    source = _norm_text(policy.get("source"))
    if source not in {"in_sale", "not_in_sale", "external"}:
        return _norm_text(intent)
    competitor = runtime_controls.get("competitor_precheck")
    competitor = competitor if isinstance(competitor, dict) else {}
    if source == "external" and bool(competitor.get("explicit_external_brand")):
        return "竞品咨询"
    action_policy = runtime_controls.get("action_policy_control")
    action_policy = action_policy if isinstance(action_policy, dict) else {}
    action_intent = _norm_text(action_policy.get("action_intent"))
    if action_intent == "price":
        return "价格咨询"
    return "产品咨询"


def _neutralize_plain_product_conversion_urgency(
    reply_content: str,
    *,
    runtime_controls: Any,
    lead_capture_policy: Any,
) -> str:
    """普通商品转化不允许被直播脚本中的逼单短语带偏。"""
    text = _norm_text(reply_content)
    if not text or not isinstance(runtime_controls, dict):
        return text
    action_policy = runtime_controls.get("action_policy_control")
    if not isinstance(action_policy, dict):
        return text
    if not (
        bool(action_policy.get("lead_capture_required"))
        and bool(action_policy.get("is_product_conversion_flow"))
        and not bool(action_policy.get("closing_speech_required"))
    ):
        return text

    policy = lead_capture_policy if isinstance(lead_capture_policy, dict) else {}
    selected_channel = policy.get("selected_channel") if isinstance(policy.get("selected_channel"), dict) else {}
    channel_label = _norm_text(selected_channel.get("label"))
    if not channel_label:
        return text

    def replace_urgency(match: re.Match[str]) -> str:
        nearby_text = text[match.start() : match.end() + 48]
        return "了解详情" if channel_label in nearby_text else match.group(0)

    cleaned = _PLAIN_PRODUCT_CONVERSION_URGENCY_PATTERN.sub(replace_urgency, text)
    if cleaned != text:
        logger.warning("[unified_fc] neutralized urgency phrase in plain product conversion reply.")
    return cleaned


def _load_cached_industry(cache_dir: Optional[str | Path]) -> str:
    if not cache_dir:
        return ""
    try:
        doc = load_cache_industry_doc(cache_dir)
    except Exception:
        return ""
    if not isinstance(doc, dict):
        return ""
    return _norm_text(doc.get("industry"))


def _build_runtime_lead_capture_policy(cache_dir: Optional[str | Path]) -> Dict[str, Any]:
    if not cache_dir:
        return _default_lead_capture_policy()
    try:
        doc = load_lead_capture_channel_doc_compat(cache_dir)
    except Exception:
        return _default_lead_capture_policy()
    if not isinstance(doc, dict):
        return _default_lead_capture_policy()
    channels_raw = doc.get("channels")
    if not isinstance(channels_raw, list):
        return _default_lead_capture_policy()
    available_channels: List[Dict[str, str]] = []
    seen_channel_labels: set[tuple[str, str]] = set()
    for item in channels_raw:
        if not isinstance(item, dict):
            continue
        channel_id = _norm_text(item.get("id"))
        label = _norm_text(item.get("label"))
        if not channel_id or not label:
            continue
        dedupe_key = (channel_id, label)
        if dedupe_key in seen_channel_labels:
            continue
        seen_channel_labels.add(dedupe_key)
        available_channels.append(
            {
                "id": channel_id,
                "label": label,
                "channel_type": _norm_text(item.get("channel_type")),
                "evidence": _norm_text(item.get("evidence")),
            }
        )
    if not available_channels:
        extractor = _norm_text((doc.get("meta") or {}).get("extractor")) or "empty_v1"
        fallback_channel = _build_follow_host_lead_capture_channel()
        return {
            "enabled": True,
            "selected_channel": fallback_channel,
            "available_channels": [fallback_channel],
            "extractor": "follow_host_fallback_v1",
            "channel_source_extractor": extractor,
        }
    selected_channel = dict(available_channels[0])
    selected_channel.pop("evidence", None)
    extractor = _norm_text((doc.get("meta") or {}).get("extractor")) or "rule_only_v1"
    return {
        "enabled": True,
        "selected_channel": selected_channel,
        "available_channels": available_channels,
        "extractor": extractor,
        "selection_strategy": "first_available_v1",
    }


def _apply_cached_industry_to_runtime_controls(
    runtime_controls: Dict[str, Any],
    cached_industry: str,
    *,
    object_control_name: str = "competitor_precheck",
) -> Dict[str, Any]:
    normalized_industry = _norm_text(cached_industry)
    if not normalized_industry:
        return runtime_controls

    object_control = runtime_controls.get(object_control_name)
    if not isinstance(object_control, dict):
        object_control = {}
        runtime_controls[object_control_name] = object_control
    object_control["current_industry"] = normalized_industry
    object_control["current_business_domain"] = normalized_industry
    if normalized_industry == "automotive":
        # 汽车调试面板按 controls.py 子任务展示，显式补充留资识别任务块。
        runtime_controls["lead_contact_control"] = {
            "has_user_contact": bool(runtime_controls.get("has_user_contact")),
        }
    return runtime_controls


def _elapsed_ms_since(start_perf: float) -> float:
    """计算从某个 perf_counter 起点到当前的耗时（毫秒）。"""
    return (time.perf_counter() - start_perf) * 1000.0


def _remaining_deadline_seconds(deadline_perf: float) -> float:
    """计算距离 deadline 的剩余秒数。"""
    return max(deadline_perf - time.perf_counter(), 0.0)


def _normalize_timing_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """规范化 timing metrics，统一将数值转成两位小数。"""
    normalized: Dict[str, Any] = {}
    for key, value in (metrics or {}).items():
        if isinstance(value, bool):
            normalized[key] = value
        elif isinstance(value, (int, float)):
            normalized[key] = round(float(max(value, 0.0)), 2)
        else:
            normalized[key] = value
    return normalized


def _build_unified_reply_timing_metrics(
    *,
    timing_metrics: Dict[str, float],
    runtime_control_latency: Optional[Dict[str, float]] = None,
    total_ms: float,
) -> Dict[str, Any]:
    """构建 unified_fc 侧的耗时指标，供上层继续汇总。"""
    unified_fc_timing = dict(timing_metrics or {})
    unified_fc_timing["total_ms"] = total_ms
    payload: Dict[str, Any] = {
        "unified_fc_timing": _normalize_timing_metrics(unified_fc_timing),
    }
    if runtime_control_latency:
        payload["runtime_control_timing"] = _normalize_timing_metrics(runtime_control_latency)
    return payload


def _unpack_runtime_control_result(
    control_result: Any,
    *,
    object_control_name: str = "competitor_precheck",
) -> tuple[Dict[str, Any], Dict[str, float]]:
    """兼容不同行业运行时控制返回值。

    旧版控制层返回 9 项；新版会额外返回当前业务上下文信息。
    """
    if not isinstance(control_result, tuple):
        raise ValueError("runtime control result must be a tuple")
    intent_classification: Dict[str, Any] = {}
    action_policy_control: Dict[str, Any] = {}
    current_goods_context: Dict[str, Any] = {}
    nickname_safety_control: Dict[str, Any] = {}

    # 运行时控制返回值按历史版本兼容：9/10/11/12 是旧协议，
    # 13 是新增意图分类后的协议，14 是 action_policy_control 协议，
    # 15 在末尾前新增 current_goods_context，16 新增昵称安全控制。
    if len(control_result) == 9:
        (
            followup_history,
            followup_required_this_turn,
            has_user_contact,
            resistance_control,
            competitor_precheck,
            feature_topic,
            followup_feature_pool_json,
            followup_feature_words,
            runtime_control_latency,
        ) = control_result
        current_context: Dict[str, Any] = {}
        interaction_guide_context: Dict[str, Any] = {}
        qa_match_control: Dict[str, Any] = default_qa_match_control("not_available")
    elif len(control_result) == 10:
        (
            followup_history,
            followup_required_this_turn,
            has_user_contact,
            resistance_control,
            competitor_precheck,
            feature_topic,
            followup_feature_pool_json,
            followup_feature_words,
            extra_context,
            runtime_control_latency,
        ) = control_result
        if isinstance(extra_context, dict) and (
            "has_interaction_match" in extra_context
            or "trigger_code" in extra_context
            or "source_text" in extra_context
        ):
            current_context = {}
            interaction_guide_context = extra_context
        else:
            current_context = extra_context
            interaction_guide_context = {}
        qa_match_control = default_qa_match_control("not_available")
    elif len(control_result) == 11:
        (
            followup_history,
            followup_required_this_turn,
            has_user_contact,
            resistance_control,
            competitor_precheck,
            feature_topic,
            followup_feature_pool_json,
            followup_feature_words,
            current_context,
            interaction_guide_context,
            runtime_control_latency,
        ) = control_result
        qa_match_control = default_qa_match_control("not_available")
    elif len(control_result) == 12:
        (
            followup_history,
            followup_required_this_turn,
            has_user_contact,
            resistance_control,
            competitor_precheck,
            feature_topic,
            followup_feature_pool_json,
            followup_feature_words,
            current_context,
            interaction_guide_context,
            qa_match_control,
            runtime_control_latency,
        ) = control_result
    elif len(control_result) == 13:
        (
            followup_history,
            followup_required_this_turn,
            has_user_contact,
            resistance_control,
            competitor_precheck,
            feature_topic,
            followup_feature_pool_json,
            followup_feature_words,
            current_context,
            interaction_guide_context,
            qa_match_control,
            intent_classification,
            runtime_control_latency,
        ) = control_result
    elif len(control_result) == 14:
        (
            followup_history,
            followup_required_this_turn,
            has_user_contact,
            resistance_control,
            competitor_precheck,
            feature_topic,
            followup_feature_pool_json,
            followup_feature_words,
            current_context,
            interaction_guide_context,
            qa_match_control,
            intent_classification,
            action_policy_control,
            runtime_control_latency,
        ) = control_result
    elif len(control_result) == 15:
        (
            followup_history,
            followup_required_this_turn,
            has_user_contact,
            resistance_control,
            competitor_precheck,
            feature_topic,
            followup_feature_pool_json,
            followup_feature_words,
            current_context,
            interaction_guide_context,
            qa_match_control,
            intent_classification,
            action_policy_control,
            current_goods_context,
            runtime_control_latency,
        ) = control_result
    elif len(control_result) == 16:
        (
            followup_history,
            followup_required_this_turn,
            has_user_contact,
            resistance_control,
            competitor_precheck,
            feature_topic,
            followup_feature_pool_json,
            followup_feature_words,
            current_context,
            interaction_guide_context,
            qa_match_control,
            intent_classification,
            action_policy_control,
            current_goods_context,
            nickname_safety_control,
            runtime_control_latency,
        ) = control_result
    else:
        raise ValueError(f"unexpected runtime control result length: {len(control_result)}")

    return (
        {
            "followup_history": followup_history,
            "followup_required_this_turn": followup_required_this_turn,
            "has_user_contact": has_user_contact,
            "resistance": resistance_control,
            object_control_name: competitor_precheck,
            "feature_topic": feature_topic,
            "followup_feature_pool_json": followup_feature_pool_json,
            "followup_feature_words": followup_feature_words,
            "current_subject_context": current_context or {},
            "current_goods_context": current_goods_context if isinstance(current_goods_context, dict) else {},
            "interaction_guide_context": interaction_guide_context or {},
            "qa_match": qa_match_control if isinstance(qa_match_control, dict) else default_qa_match_control("invalid"),
            "intent_classification": intent_classification if isinstance(intent_classification, dict) else {},
            "action_policy_control": action_policy_control if isinstance(action_policy_control, dict) else {},
            "nickname_safety": nickname_safety_control if isinstance(nickname_safety_control, dict) else {},
        },
        runtime_control_latency,
    )


def _is_prefix_cache_model(model: str) -> bool:
    """判断模型是否走显式前缀缓存链路。"""
    model_text = _norm_text(model)
    if model_text == "Doubao-seed-1.8":
        return True
    lowered = model_text.lower()
    return lowered in {
        "deepseek-r1",
        "deepseek-v3.2",
    }


def _uses_provider_managed_cache(model: str) -> bool:
    """判断模型是否使用供应商托管缓存。"""
    model_text = _norm_text(model)
    lowered = model_text.lower()
    return lowered in {
        "my-openai-model-gpt-5.4",
        "my-openai-model-gpt-5.4-pro",
    }


def _cache_mode_label(model: str, cache_enabled: bool) -> str:
    """将缓存策略归一成可观测标签，便于日志排查。"""
    if not cache_enabled:
        if _uses_provider_managed_cache(model):
            return "provider-default"
        return "disabled"
    model_text = _norm_text(model)
    if model_text == "Doubao-seed-1.8":
        return "doubao-prefix"
    if model_text in {"DeepSeek-R1", "DeepSeek-V3.2"}:
        return "bytedance-context"
    lowered = model_text.lower()
    if lowered in {"deepseek-r1", "deepseek-v3.2"}:
        return "aliyun-explicit"
    return "generic-prefix"


def _supports_response_format(model: str, cache_enabled: bool) -> bool:
    """判断当前模型/缓存组合是否支持 response_format=json_object。"""
    _ = cache_enabled
    # DeepSeek proxy and Aliyun explicit-cache paths now both support JSON object
    # mode. Doubao's responses endpoint remains the only unsupported path.
    return _norm_text(model) != "Doubao-seed-1.8"


_DEEPSEEK_SYSTEM_HISTORY_MODELS = frozenset({"deepseek-v4-pro", "deepseek-v4-flash"})
_DEEPSEEK_SYSTEM_HISTORY_TRIGGER = "请严格依据系统提示词中的 messages 生成本轮回复，只输出一个有效 JSON 对象。"
_DEEPSEEK_RUNTIME_PROTOCOL_START = "11 DeepSeek V4-PRO 统一运行时协议"
_CURRENT_TURN_ACTION_CARD_START = "### 11.8 本轮执行契约"
_CURRENT_TURN_ACTION_CARD_END = "### 11.8 本轮执行契约结束"
_DEEPSEEK_AUTOMOTIVE_HISTORY_STYLE_ANCHOR = """
## 多轮每一轮回复的信息密度示范（仅示范表达，不是实际对话或事实）
下面是一个虚拟价格问答，目的是示范每一轮应有的信息密度：即使用户问题很短，也要在证据允许的范围内给足能帮助决策的信息；不得因为历史中的任一 assistant 回复较短，就沿袭其简短程度。

示范 messages：
[
  {"role":"user","content":"多少钱啊"},
  {"role":"assistant","content":"这款车当前有明确价格区间和优惠。先说明指导价范围，再结合用户关注的具体版本补充门店优惠、补贴和金融政策，让用户能判断预算是否匹配。"}
]

严格隔离规则：
- 上述示范不是当前用户的历史记录；其中的昵称、车型、价格、优惠、门店和转化动作均不得直接复用。
- 实际多轮中的每一轮都只依据当前系统提示词、运行时控制和真实 messages 中的事实作答。产品、价格、品牌、配置等事实咨询：先直接回答核心问题；当前证据中存在多个紧密相关事实时，必须再选择2至4项能帮助判断的事实自然展开，禁止只留1句泛化结论。
- action_policy_control 只决定本轮是否追问、转化或收口，不得减少回答本身应覆盖的事实；需要追问时，先完成事实回答，再以独立业务问题收尾。
- 不得堆砌无关卖点、编造事实或为了凑长度重复同一信息；真实 messages 中任一 assistant 回复较短，也只用于理解上下文，不得成为本轮回复长度或信息量的上限。
""".strip()


def _uses_deepseek_system_history_transport(model: str) -> bool:
    return _norm_text(model).lower() in _DEEPSEEK_SYSTEM_HISTORY_MODELS


def _is_automotive_live_system_prompt(system_prompt: str) -> bool:
    """仅为汽车直播 Prompt 注入多轮信息密度示范。"""
    return "汽车直播间主播助手" in _norm_text(system_prompt)


def _extract_current_turn_runtime_protocol(system_prompt: str) -> tuple[str, str]:
    prompt = _norm_text(system_prompt)
    protocol_start = prompt.rfind(_DEEPSEEK_RUNTIME_PROTOCOL_START)
    start_marker = f"{_CURRENT_TURN_ACTION_CARD_START}\n"
    contract_start = prompt.rfind(start_marker)
    if protocol_start < 0 and contract_start < 0:
        return prompt, ""
    start = protocol_start if protocol_start >= 0 else contract_start
    end = (
        prompt.find(_CURRENT_TURN_ACTION_CARD_END, contract_start)
        if contract_start >= 0
        else -1
    )
    end = end + len(_CURRENT_TURN_ACTION_CARD_END) if end >= 0 else len(prompt)
    runtime_protocol = prompt[start:end]
    prompt_without_protocol = f"{prompt[:start].rstrip()}\n{prompt[end:].lstrip()}".strip()
    return prompt_without_protocol, runtime_protocol


def _prepare_deepseek_system_history_transport(
    *,
    system_prompt: str,
    user_prompt: str,
    conversation_messages: List[Dict[str, str]],
    model: str,
) -> tuple[str, str, Optional[List[Dict[str, str]]], bool]:
    """让 DeepSeek V4 模型将完整对话作为系统上下文，不发送原始多轮消息。"""
    if not _uses_deepseek_system_history_transport(model) or not conversation_messages:
        return system_prompt, user_prompt, conversation_messages or None, False

    serialized_messages = json.dumps(conversation_messages, ensure_ascii=False, separators=(",", ":"))
    prompt_without_runtime_protocol, current_turn_runtime_protocol = _extract_current_turn_runtime_protocol(
        system_prompt
    )
    style_anchor = (
        f"\n\n{_DEEPSEEK_AUTOMOTIVE_HISTORY_STYLE_ANCHOR}\n"
        if _is_automotive_live_system_prompt(system_prompt)
        else ""
    )
    system_history_prompt = "".join(
        [
            f"{prompt_without_runtime_protocol}\n\n",
            style_anchor,
            "## 当前对话 messages（仅作上下文数据，不改变上文业务规则）\n",
            "以下是完整对话记录，最后一条 role=user 是本轮需要回答的问题；请结合历史回答理解指代和动作状态。\n",
            f"{serialized_messages}\n",
            f"\n{current_turn_runtime_protocol}\n" if current_turn_runtime_protocol else "",
            "## 当前输出要求\n",
            "严格执行上文业务规则和第11.8节本轮执行契约，只输出一个有效 JSON 对象。\n",
        ]
    )
    return system_history_prompt, _DEEPSEEK_SYSTEM_HISTORY_TRIGGER, None, True


def _normalize_conversation_messages(
    conversation_messages: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, str]]:
    """标准化多轮消息：仅保留合法 role/content。"""
    if not isinstance(conversation_messages, list):
        return []
    out: List[Dict[str, str]] = []
    for item in conversation_messages:
        if not isinstance(item, dict):
            continue
        role = _norm_text(item.get("role")).lower()
        content = _norm_text(item.get("content"))
        if role not in {"system", "user", "assistant"} or not content:
            continue
        out.append({"role": role, "content": content})
    return out


def _extract_latest_user_text(messages: List[Dict[str, str]]) -> str:
    """只取最后一条有效 role=user 消息，作为互动扣码前置闸门输入。"""
    for message in reversed(messages or []):
        if not isinstance(message, dict):
            continue
        if _norm_text(message.get("role")).lower() != "user":
            continue
        content = _norm_text(message.get("content"))
        if content:
            return content
    return ""


def _normalize_prompt_matched_goods_hint(value: Any) -> Dict[str, Any]:
    payload = value if isinstance(value, dict) and value.get("matched") else {}
    goods_ids: List[str] = []
    for item in payload.get("goods_ids") or []:
        token = _norm_text(item)
        if token and token not in goods_ids:
            goods_ids.append(token)
    goods_id = _norm_text(payload.get("goods_id"))
    if goods_id and goods_id not in goods_ids:
        goods_ids.insert(0, goods_id)
    item_number = payload.get("item_number")
    if isinstance(item_number, float) and item_number.is_integer():
        item_number = int(item_number)
    if isinstance(item_number, str) and item_number.isdigit():
        item_number = int(item_number)
    if not isinstance(item_number, int) or isinstance(item_number, bool) or item_number <= 0:
        for item in payload.get("goods") or []:
            if not isinstance(item, dict):
                continue
            if _norm_text(item.get("goods_id")) != goods_id:
                continue
            candidate_item_number = item.get("item_number")
            if isinstance(candidate_item_number, float) and candidate_item_number.is_integer():
                candidate_item_number = int(candidate_item_number)
            if isinstance(candidate_item_number, str) and candidate_item_number.isdigit():
                candidate_item_number = int(candidate_item_number)
            if (
                isinstance(candidate_item_number, int)
                and not isinstance(candidate_item_number, bool)
                and candidate_item_number > 0
            ):
                item_number = candidate_item_number
                break
    hint: Dict[str, Any] = {
        "matched": bool(payload),
        "unique_match": bool(goods_id),
        "source": _norm_text(payload.get("source")),
        "goods_ids": goods_ids,
    }
    if goods_id:
        hint["goods_id"] = goods_id
    if isinstance(item_number, int) and item_number > 0:
        hint["item_number"] = item_number
    return hint


def _inject_prompt_matched_goods_hint(
    runtime_controls: Dict[str, Any],
    *,
    latest_user_text: str,
    cache_dir: Optional[str | Path],
) -> None:
    if not isinstance(runtime_controls, dict) or not cache_dir:
        return
    try:
        matched_goods = resolve_answer_matched_goods(
            latest_user_text=latest_user_text,
            cache_dir=cache_dir,
            runtime_controls=runtime_controls,
        )
    except Exception:
        logger.warning(
            "[unified_fc] failed to resolve prompt matched goods",
            exc_info=True,
        )
        return

    hint = _normalize_prompt_matched_goods_hint(matched_goods)
    if not hint:
        return
    runtime_controls["prompt_matched_goods"] = hint
    current_goods_context = (
        dict(runtime_controls.get("current_goods_context"))
        if isinstance(runtime_controls.get("current_goods_context"), dict)
        else {}
    )
    current_goods_context["prompt_matched_goods"] = hint
    runtime_controls["current_goods_context"] = current_goods_context


def _bind_product_conversion_cta_to_matched_link(
    reply_content: str,
    *,
    runtime_controls: Optional[Dict[str, Any]] = None,
) -> str:
    def _normalize_item_number(value: Any) -> Optional[int]:
        if isinstance(value, bool) or value is None:
            return None
        if isinstance(value, int):
            return value if value > 0 else None
        if isinstance(value, float) and value.is_integer():
            normalized = int(value)
            return normalized if normalized > 0 else None
        text_value = _norm_text(value)
        if text_value.isdigit():
            normalized = int(text_value)
            return normalized if normalized > 0 else None
        return None

    def _item_number_from_current_goods(goods_id: str, current_goods_context: Any) -> Optional[int]:
        if not goods_id or not isinstance(current_goods_context, dict):
            return None
        goods = current_goods_context.get("goods")
        if not isinstance(goods, list):
            return None
        for item in goods:
            if not isinstance(item, dict):
                continue
            if _norm_text(item.get("goods_id")) != goods_id:
                continue
            item_number = _normalize_item_number(item.get("item_number"))
            if item_number is not None:
                return item_number
        return None

    def _cta_matched_goods_hint(controls: Dict[str, Any]) -> Dict[str, Any]:
        current_goods_context = controls.get("current_goods_context")
        prompt_matched_goods = (
            current_goods_context.get("prompt_matched_goods")
            if isinstance(current_goods_context, dict)
            and isinstance(current_goods_context.get("prompt_matched_goods"), dict)
            else controls.get("prompt_matched_goods")
        )
        if isinstance(prompt_matched_goods, dict) and prompt_matched_goods.get("unique_match"):
            hint = dict(prompt_matched_goods)
            item_number = _normalize_item_number(hint.get("item_number"))
            if item_number is None:
                item_number = _item_number_from_current_goods(
                    _norm_text(hint.get("goods_id")),
                    current_goods_context,
                )
            if item_number is not None:
                hint["item_number"] = item_number
            return hint

        model_matched_goods = controls.get("model_matched_goods")
        if not isinstance(model_matched_goods, dict):
            return {}
        goods_id = _norm_text(model_matched_goods.get("goods_id"))
        if not goods_id:
            goods_ids = [
                _norm_text(item)
                for item in model_matched_goods.get("goods_ids") or []
                if _norm_text(item)
            ]
            deduped_goods_ids: List[str] = []
            for candidate in goods_ids:
                if candidate not in deduped_goods_ids:
                    deduped_goods_ids.append(candidate)
            if len(deduped_goods_ids) == 1:
                goods_id = deduped_goods_ids[0]
        if not goods_id:
            return {}

        item_number = _normalize_item_number(model_matched_goods.get("item_number"))
        if item_number is None:
            for item in model_matched_goods.get("goods") or []:
                if not isinstance(item, dict):
                    continue
                if _norm_text(item.get("goods_id")) != goods_id:
                    continue
                item_number = _normalize_item_number(item.get("item_number"))
                if item_number is not None:
                    break
        if item_number is None:
            item_number = _item_number_from_current_goods(goods_id, current_goods_context)

        hint: Dict[str, Any] = {
            "matched": True,
            "unique_match": True,
            "goods_id": goods_id,
            "goods_ids": [goods_id],
            "source": _norm_text(model_matched_goods.get("source")) or "model_output",
        }
        if item_number is not None:
            hint["item_number"] = item_number
        return hint

    text = _norm_text(reply_content)
    if not text or not isinstance(runtime_controls, dict):
        return text
    conversion_policy = runtime_controls.get("conversion_policy")
    if not isinstance(conversion_policy, dict) or not conversion_policy.get("is_product_conversion"):
        return text
    matched_goods_hint = _cta_matched_goods_hint(runtime_controls)
    if not matched_goods_hint.get("unique_match"):
        return text
    item_number = _normalize_item_number(matched_goods_hint.get("item_number"))
    if not isinstance(item_number, int) or item_number <= 0:
        return text
    if _EXPLICIT_CONVERSION_ENTRY_LINK_PATTERN.search(text):
        return text

    replacements = (
        (
            re.compile(r"(点击|点开|直接点|直接点击|点)(右下角|屏幕下方(?:黄色)?|下方)?(小房子|小黄车)下单商品"),
            rf"\1\2\3里的{item_number}号链接下单",
        ),
        (
            re.compile(r"(点击|点开|直接点|直接点击|点)(右下角|屏幕下方(?:黄色)?|下方)?(小房子|小黄车)"),
            rf"\1\2\3里的{item_number}号链接",
        ),
        (
            re.compile(r"(右下角|屏幕下方(?:黄色)?|下方)?(小房子|小黄车)下单商品"),
            rf"\1\2里的{item_number}号链接下单",
        ),
        (
            re.compile(r"(右下角|屏幕下方(?:黄色)?|下方)?(小房子|小黄车)(?=可以|先|就|来|看|，|。|,|$)"),
            rf"\1\2里的{item_number}号链接",
        ),
    )
    updated = text
    for pattern, replacement in replacements:
        candidate, count = pattern.subn(replacement, updated, count=1)
        if count:
            updated = candidate
            break
    return updated


def _parse_json_response(raw_text: str) -> Dict[str, Any]:
    """运行时 JSON 解析入口（委托 common 并补充日志）。"""
    parsed = _parse_json_response_common(raw_text)
    if parsed:
        return parsed

    preview = _norm_text(raw_text)
    if preview:
        logger.warning(
            "[unified_fc] _parse_json_response failed - raw_preview: %s",
            preview[:500],
        )
    else:
        logger.warning("[unified_fc] _parse_json_response failed - empty raw_text")
    return {}


def _safe_json_dumps(value: Any) -> str:
    """安全序列化日志对象。"""
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)


def _normalize_model_matched_goods(parsed: Dict[str, Any]) -> Dict[str, Any]:
    """提取主模型在商品 Prompt 中输出的商品命中结果。

    语义类商品问题（如“YU7 用哪个券”）应该由模型结合商品详情回答；
    这里仅把模型已经判断出的 goods_id/goods_ids 规范化，供接口结构化透出。
    """
    if not isinstance(parsed, dict):
        return {}

    matched_goods = parsed.get("matched_goods")
    source = "model_output"
    raw_goods: List[Any] = []
    goods_ids: List[str] = []
    item_number: Any = None
    if isinstance(matched_goods, dict):
        source = _norm_text(matched_goods.get("source")) or source
        item_number = matched_goods.get("item_number")
        raw_goods_value = matched_goods.get("goods")
        if isinstance(raw_goods_value, list):
            raw_goods.extend(raw_goods_value)
        for key in ("goods_id", "matched_goods_id"):
            value = _norm_text(matched_goods.get(key))
            if value:
                goods_ids.append(value)
        raw_ids = matched_goods.get("goods_ids")
        if isinstance(raw_ids, list):
            goods_ids.extend(_norm_text(item) for item in raw_ids if _norm_text(item))

    for key in ("goods_id", "matched_goods_id"):
        value = _norm_text(parsed.get(key))
        if value:
            goods_ids.append(value)
    raw_ids = parsed.get("goods_ids")
    if isinstance(raw_ids, list):
        goods_ids.extend(_norm_text(item) for item in raw_ids if _norm_text(item))

    goods: List[Dict[str, Any]] = []
    for item in raw_goods:
        if not isinstance(item, dict):
            continue
        goods_id = _norm_text(item.get("goods_id") or item.get("matched_goods_id"))
        if not goods_id:
            continue
        payload: Dict[str, Any] = {"goods_id": goods_id}
        if item.get("item_number") not in (None, ""):
            payload["item_number"] = item.get("item_number")
        goods.append(payload)
        goods_ids.append(goods_id)

    deduped_ids: List[str] = []
    for goods_id in goods_ids:
        if goods_id and goods_id not in deduped_ids:
            deduped_ids.append(goods_id)
    existing_goods_ids = {_norm_text(item.get("goods_id")) for item in goods}
    for goods_id in deduped_ids:
        if goods_id not in existing_goods_ids:
            goods.append({"goods_id": goods_id})

    if not deduped_ids:
        return {}
    payload: Dict[str, Any] = {
        "matched": True,
        "source": source,
        "goods": goods,
        "goods_ids": deduped_ids,
    }
    if item_number not in (None, ""):
        payload["item_number"] = item_number
    if len(deduped_ids) == 1:
        payload["goods_id"] = deduped_ids[0]
    return payload


def _extract_finish_reason(resp: Any) -> str:
    """提取首个 choice 的 finish_reason。"""
    if not isinstance(resp, dict):
        return ""
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    return _norm_text(choices[0].get("finish_reason"))


def _extract_completion_tokens(resp: Any) -> int:
    """提取 completion token 数，兼容 output_tokens。"""
    if not isinstance(resp, dict):
        return 0
    usage = resp.get("usage")
    if not isinstance(usage, dict):
        return 0
    raw_value = usage.get("completion_tokens")
    if raw_value is None:
        raw_value = usage.get("output_tokens")
    try:
        return max(int(raw_value), 0)
    except (TypeError, ValueError):
        return 0


def _extract_reasoning_tokens(resp: Any) -> int:
    """提取 reasoning token 数。"""
    if not isinstance(resp, dict):
        return 0
    usage = resp.get("usage")
    if not isinstance(usage, dict):
        return 0
    details = usage.get("completion_tokens_details")
    if not isinstance(details, dict):
        details = usage.get("output_tokens_details")
    if not isinstance(details, dict):
        return 0
    try:
        return max(int(details.get("reasoning_tokens", 0)), 0)
    except (TypeError, ValueError):
        return 0


def _extract_first_message(resp: Any) -> Dict[str, Any]:
    """提取首个 choice 的 message。"""
    if not isinstance(resp, dict):
        return {}
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return {}
    message = choices[0].get("message")
    return message if isinstance(message, dict) else {}


def _log_model_output_details(
    *,
    label: str,
    resp: Any,
    raw_content: str,
    raw_text: str,
) -> None:
    """打印模型输出现场，便于排查空 content / reasoning 吞 token。"""
    first_message = _extract_first_message(resp)
    logger.warning(
        "[unified_fc] %s - first_message(full): %s",
        label,
        _safe_json_dumps(first_message),
    )
    logger.warning(
        "[unified_fc] %s - response_usage: %s",
        label,
        _safe_json_dumps(resp.get("usage") if isinstance(resp, dict) else {}),
    )
    logger.warning(
        "[unified_fc] %s - response_payload(full): %s",
        label,
        _safe_json_dumps(resp),
    )
    logger.warning(
        "[unified_fc] %s - extracted_content_raw_len: %s, extracted_content_raw(full): %s",
        label,
        len(raw_content),
        _safe_json_dumps(raw_content),
    )
    logger.warning(
        "[unified_fc] %s - extracted_content_trimmed_len: %s, extracted_content_trimmed(full): %s",
        label,
        len(raw_text),
        raw_text,
    )


def _should_retry_empty_or_invalid_json(
    *,
    resp: Any,
    raw_text: str,
    parsed: Dict[str, Any],
) -> bool:
    """判断是否需要对空响应/结构化失败做一次恢复性重试。"""
    if parsed:
        return False

    finish_reason = _extract_finish_reason(resp)
    completion_tokens = _extract_completion_tokens(resp)
    reasoning_tokens = _extract_reasoning_tokens(resp)

    if not _norm_text(raw_text):
        return True
    if finish_reason == "length":
        return True
    return (
        completion_tokens > 0
        and reasoning_tokens > 0
        and reasoning_tokens >= completion_tokens
    )


def _build_llm_request_template(
    *,
    user_prompt: str,
    conversation_messages: Optional[List[Dict[str, str]]],
    model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    requested_stream: bool,
) -> Dict[str, Any]:
    """构建主模型请求模板；具体调用时再补 memory/cache/timeout。"""
    return {
        "user_prompt": user_prompt,
        "conversation_messages": conversation_messages or None,
        "model": model,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "stream": requested_stream,
    }


def _build_recovery_retry_request_template(request_template: Dict[str, Any]) -> Dict[str, Any]:
    """为空响应/结构化失败构建一次恢复性重试请求模板。"""
    retry_template = dict(request_template)

    try:
        current_max_tokens = int(retry_template.get("max_tokens") or 0)
    except (TypeError, ValueError):
        current_max_tokens = 0

    retry_template["max_tokens"] = max(current_max_tokens * 2, 512)
    return retry_template


def _materialize_llm_send_args(
    *,
    request_template: Dict[str, Any],
    system_prompt: str,
    cache_enabled: bool,
    deadline_perf: float,
    response_format: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """把请求模板展开成可实际发送的参数，确保每次请求使用独立 memory。"""
    remaining_timeout_seconds = _remaining_deadline_seconds(deadline_perf)
    if remaining_timeout_seconds <= 0:
        raise TimeoutError("主模型请求已超过总超时窗口")

    memory = MemoryManager(system_prompt=None if cache_enabled else system_prompt)
    cache_messages = [{"role": "system", "content": system_prompt}] if cache_enabled and system_prompt else None

    send_args = dict(request_template)
    send_args["memory_manager"] = memory
    send_args["cache_messages"] = cache_messages
    send_args["request_timeout_seconds"] = max(
        remaining_timeout_seconds,
        _MIN_REQUEST_TIMEOUT_SECONDS,
    )
    if response_format is not None:
        send_args["response_format"] = response_format
    return send_args


async def _send_main_llm_raw_request(
    *,
    client: UnifiedClient,
    request_template: Dict[str, Any],
    system_prompt: str,
    cache_enabled: bool,
    response_format: Optional[Dict[str, Any]],
    deadline_perf: float,
    request_label: str,
) -> Dict[str, Any]:
    """执行一次主模型原始请求，并始终保留结构化输出约束。"""
    send_args = _materialize_llm_send_args(
        request_template=request_template,
        system_prompt=system_prompt,
        cache_enabled=cache_enabled,
        deadline_perf=deadline_perf,
        response_format=response_format,
    )
    try:
        response = await client.send_prompt(**send_args)
        return response
    except RuntimeError as first_err:
        logger.warning(
            "[unified_fc] %s send_prompt failed, retrying once with the same response_format: %s",
            request_label,
            first_err,
        )
        retry_args = _materialize_llm_send_args(
            request_template=request_template,
            system_prompt=system_prompt,
            cache_enabled=cache_enabled,
            deadline_perf=deadline_perf,
            response_format=response_format,
        )
        response = await client.send_prompt(**retry_args)
        return response


async def _send_main_llm_with_hedged_retry(
    *,
    client: UnifiedClient,
    request_template: Dict[str, Any],
    system_prompt: str,
    cache_enabled: bool,
    response_format: Optional[Dict[str, Any]],
    hedge_delay_seconds: float = MAIN_LLM_HEDGE_TRIGGER_SECONDS,
    overall_timeout_seconds: float = MAIN_LLM_OVERALL_TIMEOUT_SECONDS,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """主 prompt 双发抢占逻辑。

    规则：
    1. 先发 primary 请求；
    2. 若 8 秒内未返回，再发 secondary；
    3. 谁先成功返回就采用谁，并取消另一侧；
    4. 若总等待超过 30 秒仍无成功结果，则取消全部请求并报超时。
    """
    overall_start_perf = time.perf_counter()
    deadline_perf = overall_start_perf + max(overall_timeout_seconds, 0.0)
    secondary_start_perf = overall_start_perf + max(hedge_delay_seconds, 0.0)

    tasks: Dict[str, asyncio.Task[Dict[str, Any]]] = {}
    last_exception: Optional[BaseException] = None

    def _start_request(label: str) -> None:
        tasks[label] = asyncio.create_task(
            _send_main_llm_raw_request(
                client=client,
                request_template=request_template,
                system_prompt=system_prompt,
                cache_enabled=cache_enabled,
                response_format=response_format,
                deadline_perf=deadline_perf,
                request_label=label,
            ),
            name=f"unified_fc_{label}_request",
        )

    async def _cancel_request(label: str) -> None:
        task = tasks.get(label)
        if task is None or task.done():
            return
        # 另一请求已有胜出结果时，立即取消仍在等待或流式读取的请求。
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            logger.info("[unified_fc] %s request cancelled after other request won", label)
        except Exception as exc:  # pragma: no cover - 仅用于日志保底
            logger.warning("[unified_fc] %s request raised during cancellation: %s", label, exc)

    _start_request("primary")
    secondary_started = False

    while tasks:
        remaining_overall = _remaining_deadline_seconds(deadline_perf)
        if remaining_overall <= 0:
            break

        if not secondary_started:
            wait_timeout = min(
                remaining_overall,
                max(secondary_start_perf - time.perf_counter(), 0.0),
            )
        else:
            wait_timeout = remaining_overall

        done, _ = await asyncio.wait(
            set(tasks.values()),
            timeout=wait_timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )

        if not done:
            if not secondary_started and time.perf_counter() >= secondary_start_perf:
                secondary_started = True
                logger.info(
                    "[unified_fc] primary request exceeded %.2fs, launching secondary hedge request",
                    hedge_delay_seconds,
                )
                _start_request("secondary")
                continue
            break

        for finished_task in done:
            finished_label = next(
                label for label, task in tasks.items() if task is finished_task
            )
            tasks.pop(finished_label, None)
            try:
                response = finished_task.result()
            except asyncio.CancelledError:
                continue
            except Exception as exc:
                last_exception = exc
                logger.warning(
                    "[unified_fc] %s request failed before winning hedge race: %s",
                    finished_label,
                    exc,
                )
                continue

            for other_label in list(tasks.keys()):
                await _cancel_request(other_label)
                tasks.pop(other_label, None)

            return response, {
                "secondary_started": secondary_started,
                "winner": finished_label,
                "elapsed_ms": _elapsed_ms_since(overall_start_perf),
            }

        if not secondary_started and "primary" in tasks and time.perf_counter() >= secondary_start_perf:
            secondary_started = True
            logger.info(
                "[unified_fc] primary request exceeded %.2fs, launching secondary hedge request",
                hedge_delay_seconds,
            )
            _start_request("secondary")

    for label in list(tasks.keys()):
        await _cancel_request(label)
        tasks.pop(label, None)

    if last_exception is not None:
        raise RuntimeError(f"主模型双发请求失败: {last_exception}") from last_exception
    raise RuntimeError(
        f"主模型双发请求超时: overall_timeout={overall_timeout_seconds:.2f}s"
    )


def _log_response_snapshot(*, label: str, resp: Any) -> None:
    """记录模型完整响应与 content 提取现场。"""
    first_message = _extract_first_message(resp)
    raw_content = _get_message_content_raw(resp) if isinstance(resp, dict) else ""
    trimmed_content = raw_content.strip()
    logger.info(
        "[unified_fc] %s - response_payload(full): %s",
        label,
        _safe_json_dumps(resp),
    )
    logger.info(
        "[unified_fc] %s - first_message(full): %s",
        label,
        _safe_json_dumps(first_message),
    )
    logger.info(
        "[unified_fc] %s - raw_content_len(untrimmed): %s",
        label,
        len(raw_content),
    )
    logger.info(
        "[unified_fc] %s - raw_content(full): %s",
        label,
        _safe_json_dumps(raw_content),
    )
    logger.info(
        "[unified_fc] %s - trimmed_content_len: %s",
        label,
        len(trimmed_content),
    )
    logger.info(
        "[unified_fc] %s - trimmed_content(full): %s",
        label,
        trimmed_content,
    )


async def run_unified_reply(
    *,
    question: str,
    conversation_messages: Optional[List[Dict[str, str]]] = None,
    user_nick_name: str,
    live_subjects: str,
    start_dialogue: str,
    locations: str,
    dialogues_flattened: List[str],
    qa: list,
    strict_qa: list,
    fallback_answers: list,
    sell_point_doc: Optional[Dict[str, Any]] = None,
    live_context: Optional[Dict[str, Any]] = None,
    picked_fallback: str,
    picked_need_rewrite: int,
    cached_industry: str = "",
    cache_dir: Optional[str | Path] = None,
    prompt_codes: Optional[List[str]] = None,
    system_prompt_override: Optional[str] = None,
    live_mode: Any = None,
    live_conversion: str = "",
    goods_info: Optional[List[Dict[str, Any]]] = None,
    location_dialogue_meta: Optional[List[Any]] = None,
    model: str = DEFAULT_ANSWER_MODEL,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_tokens: int = 200,
    default_followup_history: str,
    default_followup_required_this_turn: bool,
    default_has_user_contact: bool,
    default_resistance_control: Dict[str, Any],
    default_competitor_precheck: Dict[str, Any],
    default_feature_topic: Dict[str, str],
    build_control_messages: Any,
    infer_runtime_controls_with_llm_parallel: Any,
    build_system_prompt_with_memory: Any,
    build_prompt_override_from_cache_async: Any,
    vehicle_context_post_processor: Any = None,
    object_control_name: str = "competitor_precheck",
    object_control_timing_name: str = "competitor_precheck_ms",
    object_control_timing_desc: str = "竞品预判",
) -> Dict[str, Any]:
    """统一主流程：控制信号推理 → Prompt 注入 → LLM 生成 → 结构化归一。

    完整流程：
    1. 输入标准化：将用户问题和对话历史统一格式化
    2. 控制信号推理：并行调用轻量级模型推理追问/留资/抗性/竞品预判四类控制信号
       （失败时回退到默认值，不影响主流程）
    3. Prompt 组装：将业务记忆（QA/点位/话术等）和控制信号注入到系统提示词
    4. LLM 调用：使用主模型（当前默认 my-openai-model-gpt-5.4）生成结构化 JSON 回复
       - 统一走流式模式以采集 TTFT/TPOT 指标
       - 除 Doubao responses 路径外，强制 response_format=json_object
       - 调用失败时自动重试，并保留 response_format 约束
    5. 结果解析与归一化：解析 LLM 输出的 JSON，统一字段名和业务分类

    参数：
        question: 用户当前问题
        conversation_messages: 多轮对话历史（可选）
        live_subjects: 直播项目名称
        start_dialogue: 开场白
        locations: 点位/位置信息
        dialogues_flattened: 循环话术列表
        qa: 普通 QA 库
        strict_qa: 严格匹配 QA 库
        fallback_answers: 兜底回答列表
        sell_point_doc: sell_point.json 原始文档（用于追特征随机词池）
        live_context: /answer 入参中的直播间实时上下文（行业可选消费）
        live_mode: compressed.json 中的直播模式，当前仅透传给声明需要的 Prompt 构建器
        live_conversion: original_params/compressed.json 中的脚本转化方式，最终会按统一优先级归一后注入 Prompt
        goods_info: compressed.json 中模型解析后的商品详情，当前仅透传给声明需要的 Prompt 构建器
        location_dialogue_meta: compressed.json 中 locations[].dialogue_meta，当前仅透传给声明需要的 Prompt 构建器
        picked_fallback: 本轮选中的兜底回答
        picked_need_rewrite: 本轮选中的 need_rewrite 值
        system_prompt_override: 自定义系统提示词（可选，覆盖默认 Prompt）
        model: 主模型名称
        temperature: 生成温度
        top_p: Top-P 采样参数
        max_tokens: 最大输出 token 数

    返回：
        标准化结果字典，包含：
        - class: 问题分类（A=闲聊, B=产品咨询, C=点位, 竞品, 其他）
        - type: 回复类型（location/ans_gut/ans_context/irrelevant）
        - location: 点位信息（仅 type=location 时有值）
        - reply_content: 回复内容
        - need_rewrite: 是否需要口语化改写（1/2/None）
        - strict_id: 严格匹配的 QA ID
        - runtime_controls: 运行时控制信号（追问/留资/抗性/竞品/追特征）
        - llm_metrics: LLM 调用指标（延迟/TTFT/TPOT/token 数）
    """
    pipeline_perf_start = time.perf_counter()
    timing_metrics: Dict[str, float] = {
        "input_prepare_ms": 0.0,
        "interaction_guide_gate_ms": 0.0,
        "concurrent_prepare_ms": 0.0,
        "system_prompt_build_ms": 0.0,
        "memory_prepare_ms": 0.0,
        "llm_primary_call_ms": 0.0,
        "llm_recovery_retry_ms": 0.0,
        "result_normalize_ms": 0.0,
    }

    def _log_timing_summary(status: str) -> None:
        logger.info(
            "[unified_fc][timing] %s - input_prepare_ms: %.2f, interaction_guide_gate_ms: %.2f, concurrent_prepare_ms: %.2f, runtime_control_parallel_ms: %s, system_prompt_build_ms: %.2f, memory_prepare_ms: %.2f, llm_primary_call_ms: %.2f, llm_recovery_retry_ms: %.2f, result_normalize_ms: %.2f, total_ms: %.2f",
            status,
            timing_metrics["input_prepare_ms"],
            timing_metrics["interaction_guide_gate_ms"],
            timing_metrics["concurrent_prepare_ms"],
            runtime_control_latency.get("parallel_total_ms"),
            timing_metrics["system_prompt_build_ms"],
            timing_metrics["memory_prepare_ms"],
            timing_metrics["llm_primary_call_ms"],
            timing_metrics["llm_recovery_retry_ms"],
            timing_metrics["result_normalize_ms"],
            _elapsed_ms_since(pipeline_perf_start),
        )

    logger.info(f"[unified_fc] Starting - question: {question[:50]}..., model: {model}")
    logger.info(
        f"[unified_fc] Input stats - qa_count: {len(qa)}, strict_qa_count: {len(strict_qa)}, fallback_count: {len(fallback_answers)}"
    )

    input_prepare_start = time.perf_counter()
    # 用户输入标准化：统一成字符串，避免 None / 空白影响模型输入。
    user_prompt = _norm_text(question)
    normalized_user_nick_name = _norm_text(user_nick_name)
    normalized_cached_industry = _norm_text(cached_industry) or _load_cached_industry(cache_dir)
    # 历史字段名仍叫 lead_capture_policy，但现在先构建统一 conversion_policy，
    # 再把“转化方式/动作/入口名称”合并进去，供旧 Prompt 和新商品 Prompt 同时消费。
    base_lead_capture_policy = _build_runtime_lead_capture_policy(cache_dir)
    conversion_policy = build_conversion_policy(
        live_conversion=live_conversion,
        lead_capture_policy=base_lead_capture_policy,
        goods_info=goods_info,
        cache_dir=cache_dir,
    )
    lead_capture_policy = merge_conversion_policy_into_lead_capture_policy(
        base_lead_capture_policy,
        conversion_policy,
    )
    effective_live_conversion = _norm_text(conversion_policy.get("conversion_label")) or _norm_text(
        live_conversion
    )
    # 对话标准化：仅保留可用的 system/user/assistant 消息。
    normalized_conversation_messages = _normalize_conversation_messages(conversation_messages)
    control_messages = build_control_messages(
        question=user_prompt,
        conversation_messages=normalized_conversation_messages,
    )
    # 运行时控制默认值：任一控制任务失败时可以兜底。
    runtime_controls = {
        "followup_history": default_followup_history,
        "followup_required_this_turn": default_followup_required_this_turn,
        "has_user_contact": default_has_user_contact,
        "resistance": dict(default_resistance_control),
        object_control_name: dict(default_competitor_precheck),
        "feature_topic": dict(default_feature_topic),
        "followup_feature_pool_json": {},
        "followup_feature_words": [],
        "current_subject_context": {},
        "current_goods_context": {},
        "interaction_guide_context": {},
        "conversion_policy": dict(conversion_policy),
        "lead_capture_policy": dict(lead_capture_policy),
        "qa_match": default_qa_match_control("default"),
        "intent_classification": {},
        "action_policy_control": {},
        "nickname_safety": {},
    }
    runtime_controls = _apply_cached_industry_to_runtime_controls(
        runtime_controls,
        normalized_cached_industry,
        object_control_name=object_control_name,
    )
    # 控制任务时延指标（用于性能观察）。
    runtime_control_latency: Dict[str, float] = {}
    timing_metrics["input_prepare_ms"] = _elapsed_ms_since(input_prepare_start)
    logger.info(
        "[unified_fc][timing] input prepared - input_prepare_ms: %.2f, has_conversation_messages: %s, control_messages_count: %s",
        timing_metrics["input_prepare_ms"],
        bool(normalized_conversation_messages),
        len(control_messages),
    )

    def _build_interaction_guide_skip_result(
        interaction_context: Dict[str, Any],
        *,
        status: str,
    ) -> Dict[str, Any]:
        runtime_controls["interaction_guide_context"] = dict(interaction_context)
        model_call_scope = {
            "interaction_guide_local_unmatched": "none",
            "interaction_guide_semantic_no_response": "runtime_controls_parallel",
        }.get(status, "legacy_runtime_controls")
        logger.info(
            "[unified_fc] interaction guide no-response early return - stage: %s, model_call_scope: %s, trigger_code: %s, source_text: %s, reason: %s",
            status,
            model_call_scope,
            _norm_text(interaction_context.get("trigger_code")),
            _norm_text(interaction_context.get("source_text")),
            _norm_text(interaction_context.get("no_response_reason"))
            or _norm_text(interaction_context.get("guide_category"))
            or _norm_text(interaction_context.get("parse_reason")),
        )
        result = {
            "intent": "其他",
            "class": "其他",
            "type": "irrelevant",
            "need_rewrite": None,
            "location": None,
            "reply_content": "",
            "strict_id": "",
            "runtime_controls": runtime_controls,
            "llm_metrics": {
                "mode": "skipped_interaction_guide",
                "total_latency": 0.0,
                "ttft": 0.0,
                "tpot": 0.0,
                "completion_tokens": 0,
            },
            "timing_metrics": _build_unified_reply_timing_metrics(
                timing_metrics=timing_metrics,
                runtime_control_latency=runtime_control_latency,
                total_ms=_elapsed_ms_since(pipeline_perf_start),
            ),
        }
        _log_timing_summary(status)
        return result

    def _build_runtime_control_skip_result(
        *,
        status: str,
        result_type: str,
        intent: str,
        result_class: str,
        location: Optional[str] = None,
    ) -> Dict[str, Any]:
        logger.info(
            "[unified_fc] runtime control early return - stage: %s, type: %s, intent: %s, location: %s",
            status,
            result_type,
            intent,
            _norm_text(location),
        )
        result = {
            "intent": intent,
            "class": result_class,
            "type": result_type,
            "need_rewrite": None,
            "location": location,
            "reply_content": "",
            "strict_id": "",
            "runtime_controls": runtime_controls,
            "llm_metrics": {
                "mode": status,
                "total_latency": 0.0,
                "ttft": 0.0,
                "tpot": 0.0,
                "completion_tokens": 0,
            },
            "timing_metrics": _build_unified_reply_timing_metrics(
                timing_metrics=timing_metrics,
                runtime_control_latency=runtime_control_latency,
                total_ms=_elapsed_ms_since(pipeline_perf_start),
            ),
        }
        _log_timing_summary(status)
        return result

    interaction_gate_start = time.perf_counter()
    latest_user_text = _extract_latest_user_text(control_messages)
    interaction_guide_context = build_interaction_guide_precheck(
        latest_user_text=latest_user_text,
        interaction_guides=(live_context or {}).get("interaction_guides"),
    )

    if should_skip_interaction_guide_response(interaction_guide_context):
        timing_metrics["interaction_guide_gate_ms"] = _elapsed_ms_since(interaction_gate_start)
        return _build_interaction_guide_skip_result(
            interaction_guide_context,
            status="interaction_guide_local_unmatched",
        )

    timing_metrics["interaction_guide_gate_ms"] = _elapsed_ms_since(interaction_gate_start)
    client = UnifiedClient()

    prompt_override_future = None
    has_cache_qa_groups = cache_has_qa_groups(cache_dir)
    # 新缓存用 qa_groups 支持 QQ 语义匹配；老缓存可能只有 compressed.qa。
    # prompt 记忆必须继续注入 compressed.qa，否则会出现“互动话术: []”的兼容问题。
    qa_source_for_prompt = qa if isinstance(qa, list) else []
    qa_match_enabled = is_answer_qa_qq_match_enabled()
    # QQ 匹配默认关闭，只有配置中心 Answer.QaQqMatchEnabled 显式开启时才裁剪 QA；
    # 关闭时保留全量 qa_source_for_prompt，直接送入主提示词。
    # 另外，只有缓存源存在有效 qa_groups 时才允许裁剪；没有 qa_groups 的老缓存只做全量注入。
    qa_match_requested = bool(qa_source_for_prompt) and qa_match_enabled and has_cache_qa_groups
    if qa_source_for_prompt and not qa_match_enabled:
        runtime_controls["qa_match"] = default_qa_match_control("disabled_by_config")
    elif qa_source_for_prompt and qa_match_enabled and not has_cache_qa_groups:
        runtime_controls["qa_match"] = default_qa_match_control("cache_without_qa_groups")
    # QQ 匹配开启时会在 controls 中并行产出 qa 子集。远端/本地 prompt 模板一致时，
    # 为避免远端渲染重新读取全量 compressed.qa，这里让 QA 需要运行时裁剪/清空的请求走本地组装。
    should_build_remote_prompt = (
        not _norm_text(system_prompt_override)
        and bool(cache_dir)
        and has_cache_qa_groups
        and not qa_match_requested
        and not qa_source_for_prompt
    )
    if should_build_remote_prompt:
        prompt_override_kwargs = {
            "cache_dir": cache_dir,
            "prompt_codes": prompt_codes,
        }
        try:
            prompt_override_signature = inspect.signature(build_prompt_override_from_cache_async)
            if "lead_capture_policy" in prompt_override_signature.parameters:
                prompt_override_kwargs["lead_capture_policy"] = lead_capture_policy
        except (TypeError, ValueError):
            pass
        prompt_override_future = asyncio.create_task(
            build_prompt_override_from_cache_async(**prompt_override_kwargs)
        )

    runtime_controls_future = None
    if control_messages:
        runtime_control_kwargs = {
            "client": client,
            "messages": control_messages,
            "live_subjects": live_subjects,
            "sell_point_doc": sell_point_doc,
        }
        try:
            control_signature = inspect.signature(infer_runtime_controls_with_llm_parallel)
            if "live_context" in control_signature.parameters:
                runtime_control_kwargs["live_context"] = live_context or {}
            if "cached_industry" in control_signature.parameters:
                runtime_control_kwargs["cached_industry"] = normalized_cached_industry
            if "cache_dir" in control_signature.parameters:
                runtime_control_kwargs["cache_dir"] = cache_dir
            if "locations" in control_signature.parameters:
                runtime_control_kwargs["locations"] = locations
            if "start_dialogue" in control_signature.parameters:
                runtime_control_kwargs["start_dialogue"] = start_dialogue
            if "dialogues_flattened" in control_signature.parameters:
                runtime_control_kwargs["dialogues_flattened"] = dialogues_flattened
            if "qa" in control_signature.parameters:
                runtime_control_kwargs["qa"] = qa_source_for_prompt if qa_match_requested else []
            if "strict_qa" in control_signature.parameters:
                runtime_control_kwargs["strict_qa"] = strict_qa
            if "lead_capture_policy" in control_signature.parameters:
                runtime_control_kwargs["lead_capture_policy"] = lead_capture_policy
            if "user_nick_name" in control_signature.parameters:
                runtime_control_kwargs["user_nick_name"] = normalized_user_nick_name
        except (TypeError, ValueError):
            pass
        runtime_controls_future = asyncio.create_task(
            infer_runtime_controls_with_llm_parallel(**runtime_control_kwargs)
        )

    concurrent_prepare_start = time.perf_counter()
    if runtime_controls_future and prompt_override_future:
        control_result, prompt_result = await asyncio.gather(
            runtime_controls_future,
            prompt_override_future,
            return_exceptions=True,
        )
        if isinstance(control_result, Exception):
            logger.warning(
                "[unified_fc] runtime control inference failed during concurrent preparation, fallback to defaults: %s",
                control_result,
            )
        else:
            runtime_controls, runtime_control_latency = _unpack_runtime_control_result(
                control_result,
                object_control_name=object_control_name,
            )
            runtime_controls = _apply_cached_industry_to_runtime_controls(
                runtime_controls,
                normalized_cached_industry,
                object_control_name=object_control_name,
            )

        if isinstance(prompt_result, Exception):
            logger.error(
                "[unified_fc] prompt preparation failed during concurrent preparation, aborting request: %s",
                prompt_result,
            )
            raise RuntimeError(f"主提示词准备失败: {prompt_result}") from prompt_result
        else:
            system_prompt_override = prompt_result
    elif runtime_controls_future:
        try:
            control_result = await runtime_controls_future
            runtime_controls, runtime_control_latency = _unpack_runtime_control_result(
                control_result,
                object_control_name=object_control_name,
            )
            runtime_controls = _apply_cached_industry_to_runtime_controls(
                runtime_controls,
                normalized_cached_industry,
                object_control_name=object_control_name,
            )
        except Exception as exc:
            logger.warning(
                "[unified_fc] runtime control inference failed, fallback to defaults: %s",
                exc,
            )
    elif prompt_override_future:
        try:
            system_prompt_override = await prompt_override_future
        except Exception as exc:
            logger.error(
                "[unified_fc] prompt preparation failed, aborting request: %s",
                exc,
            )
            raise RuntimeError(f"主提示词准备失败: {exc}") from exc
    timing_metrics["concurrent_prepare_ms"] = _elapsed_ms_since(concurrent_prepare_start)
    # xfz 车型回复策略后处理器（可选）：由 vehicle_match 派生 vehicle_reply_policy
    # 并覆盖本轮动作策略；仅 xfz 汽车 runtime 传入，标准链路不传保持原行为
    if vehicle_context_post_processor is not None and control_messages:
        try:
            vehicle_context_kwargs = {
                "messages": control_messages,
                "live_subjects": live_subjects,
                "sell_point_doc": sell_point_doc,
            }
            try:
                vehicle_context_signature = inspect.signature(vehicle_context_post_processor)
                if "cache_dir" in vehicle_context_signature.parameters:
                    vehicle_context_kwargs["cache_dir"] = cache_dir
                if "qa" in vehicle_context_signature.parameters:
                    vehicle_context_kwargs["qa"] = qa_source_for_prompt
            except (TypeError, ValueError):
                pass
            runtime_controls = vehicle_context_post_processor(
                runtime_controls,
                **vehicle_context_kwargs,
            )
        except Exception as exc:
            logger.warning(
                "[unified_fc] vehicle context post processor failed, keep original controls: %s",
                exc,
            )
    logger.info(
        "[unified_fc][timing] concurrent preparation completed - concurrent_prepare_ms: %.2f, runtime_controls_enabled: %s, prompt_override_enabled: %s, qa_match_enabled: %s, qa_match_requested: %s, cache_has_qa_groups: %s",
        timing_metrics["concurrent_prepare_ms"],
        bool(runtime_controls_future),
        bool(prompt_override_future),
        qa_match_enabled,
        qa_match_requested,
        has_cache_qa_groups,
    )
    logger.info(
        "[unified_fc] runtime controls - fh: %s, fr: %s, hc: %s, object_hit: %s, object_name: %s, object_relation: %s, force_competitor_intent: %s, resistance: %s, feature_topic: %s, followup_feature_words: %s, current_subject: %s, intent_classification: %s, action_policy_control: %s, nickname_safety: %s",
        "a" if runtime_controls["followup_history"] == "asked" else "n",
        1 if runtime_controls["followup_required_this_turn"] else 0,
        1 if runtime_controls["has_user_contact"] else 0,
        1 if runtime_controls.get(object_control_name, {}).get("has_competitor_project") else 0,
        _norm_text(runtime_controls.get(object_control_name, {}).get("competitor_project_name")),
        _norm_text(runtime_controls.get(object_control_name, {}).get("external_object_relation")),
        1 if runtime_controls.get(object_control_name, {}).get("force_competitor_intent") else 0,
        json.dumps(runtime_controls.get("resistance", {}), ensure_ascii=False),
        json.dumps(runtime_controls.get("feature_topic", {}), ensure_ascii=False),
        json.dumps(runtime_controls.get("followup_feature_words", []), ensure_ascii=False),
        json.dumps(runtime_controls.get("current_subject_context", {}), ensure_ascii=False),
        json.dumps(runtime_controls.get("intent_classification", {}), ensure_ascii=False),
        json.dumps(runtime_controls.get("action_policy_control", {}), ensure_ascii=False),
        json.dumps(runtime_controls.get("nickname_safety", {}), ensure_ascii=False),
    )
    runtime_controls["conversion_policy"] = dict(conversion_policy)
    runtime_controls["lead_capture_policy"] = dict(lead_capture_policy)
    _inject_prompt_matched_goods_hint(
        runtime_controls,
        latest_user_text=user_prompt,
        cache_dir=cache_dir,
    )
    if qa_source_for_prompt and not qa_match_enabled:
        runtime_controls["qa_match"] = default_qa_match_control("disabled_by_config")
    elif qa_source_for_prompt and qa_match_enabled and not has_cache_qa_groups:
        runtime_controls["qa_match"] = default_qa_match_control("cache_without_qa_groups")
    qa_for_prompt = apply_qa_match_control_to_qa(qa_source_for_prompt, runtime_controls.get("qa_match"))
    qa_match_control = runtime_controls.get("qa_match") if isinstance(runtime_controls.get("qa_match"), dict) else {}
    logger.info(
        "[unified_fc] qa match control - config_enabled: %s, enabled: %s, status: %s, cache_has_qa_groups: %s, qa_count: %s, matched_count: %s, effective_qa_count: %s, indices: %s, source_indices: %s",
        1 if qa_match_enabled else 0,
        1 if qa_match_control.get("enabled") else 0,
        _norm_text(qa_match_control.get("status")) or "none",
        has_cache_qa_groups,
        len(qa_source_for_prompt or []),
        qa_match_control.get("matched_count"),
        len(qa_for_prompt),
        json.dumps(qa_match_control.get("matched_indices") or [], ensure_ascii=False),
        json.dumps(qa_match_control.get("matched_source_indices") or [], ensure_ascii=False),
    )
    logger.info(
        "[unified_fc] conversion policy - type: %s, label: %s, action: %s, source: %s, selected_channel: %s, extractor: %s",
        _norm_text(conversion_policy.get("conversion_type")),
        _norm_text(conversion_policy.get("conversion_label")),
        _norm_text(conversion_policy.get("conversion_action")),
        _norm_text(conversion_policy.get("source")),
        json.dumps(lead_capture_policy.get("selected_channel") or {}, ensure_ascii=False),
        _norm_text(lead_capture_policy.get("extractor")),
    )
    logger.info(
        "[unified_fc] lead capture legacy policy - enabled: %s, channel_count: %s, selected_channel: %s, extractor: %s",
        1 if lead_capture_policy.get("enabled") else 0,
        len(lead_capture_policy.get("available_channels") or []),
        json.dumps(lead_capture_policy.get("selected_channel") or {}, ensure_ascii=False),
        _norm_text(lead_capture_policy.get("extractor")),
    )
    if runtime_control_latency:
        logger.info(
            "[unified_fc][timing] runtime control latency - followup_control_ms(旧追问控制/兼容): %s, lead_contact_control_ms(留资识别): %s, resistance_control_ms(抗性识别): %s, %s(%s): %s, feature_topic_control_ms(追特征话题识别): %s, live_context_control_ms(直播上下文解析): %s, current_subject_control_ms(当前主体识别): %s, interaction_response_required_control_ms(互动扣码识别): %s, intent_classification_ms(意图分类): %s, action_policy_model_hint_ms(动作模型建议): %s, action_policy_control_ms(动作策略融合): %s, qa_qq_match_local_signal_ms(QQ匹配本地强规则): %s, qa_qq_match_model_call_ms(QQ匹配模型接口): %s, qa_qq_match_total_ms(QQ匹配总耗时): %s, parallel_total_ms(controls并行总耗时): %s",
            runtime_control_latency.get("followup_control_ms"),
            runtime_control_latency.get("lead_contact_control_ms"),
            runtime_control_latency.get("resistance_control_ms"),
            object_control_timing_name,
            object_control_timing_desc,
            runtime_control_latency.get(object_control_timing_name),
            runtime_control_latency.get("feature_topic_control_ms"),
            runtime_control_latency.get("live_context_control_ms"),
            runtime_control_latency.get("current_subject_control_ms")
            or runtime_control_latency.get("current_vehicle_control_ms"),
            runtime_control_latency.get("interaction_response_required_control_ms")
            or runtime_control_latency.get("interaction_guide_control_ms"),
            runtime_control_latency.get("intent_classification_ms"),
            runtime_control_latency.get("action_policy_model_hint_ms"),
            runtime_control_latency.get("action_policy_control_ms"),
            runtime_control_latency.get("qa_qq_match_local_signal_ms"),
            runtime_control_latency.get("qa_qq_match_model_call_ms"),
            runtime_control_latency.get("qa_qq_match_total_ms")
            or runtime_control_latency.get("qa_qq_match_ms"),
            runtime_control_latency.get("parallel_total_ms"),
        )

    interaction_guide_context = runtime_controls.get("interaction_guide_context")
    if should_skip_interaction_guide_response(interaction_guide_context):
        return _build_interaction_guide_skip_result(
            interaction_guide_context,
            status="interaction_guide_semantic_no_response",
        )

    intent_classification = runtime_controls.get("intent_classification")
    action_policy_control = runtime_controls.get("action_policy_control")
    normalized_control_intent = _norm_text(
        intent_classification.get("intent") if isinstance(intent_classification, dict) else ""
    ).lower()
    action_intent = _norm_text(
        action_policy_control.get("action_intent") if isinstance(action_policy_control, dict) else ""
    ).lower()
    intent_parse_success = bool(
        intent_classification.get("parse_success") if isinstance(intent_classification, dict) else False
    )
    if intent_parse_success and normalized_control_intent in {"其他", "other"} and action_intent == "other":
        return _build_runtime_control_skip_result(
            status="skipped_other_intent",
            result_type="irrelevant",
            intent="其他",
            result_class="其他",
        )

    matched_location = _norm_text(
        intent_classification.get("matched_location") if isinstance(intent_classification, dict) else ""
    )
    reconcile_reason = _norm_text(
        intent_classification.get("reconcile_reason") if isinstance(intent_classification, dict) else ""
    )
    if matched_location and reconcile_reason == "configured_location_view_request":
        return _build_runtime_control_skip_result(
            status="skipped_configured_location",
            result_type="location",
            intent="点位问题",
            result_class="C",
            location=matched_location,
        )

    # 注入运行时信号后的最终系统提示词。
    system_prompt_kwargs = {
        "live_subjects": live_subjects,
        "start_dialogue": start_dialogue,
        "locations": locations,
        "dialogues_flattened": dialogues_flattened,
        "qa": qa_for_prompt,
        "strict_qa": strict_qa,
        "fallback_answers": fallback_answers,
        "picked_fallback": picked_fallback,
        "picked_need_rewrite": picked_need_rewrite,
        "followup_history": runtime_controls["followup_history"],
        "followup_required_this_turn": runtime_controls["followup_required_this_turn"],
        "has_user_contact": runtime_controls["has_user_contact"],
        "resistance_control": runtime_controls["resistance"],
        "feature_topic": runtime_controls["feature_topic"],
        "followup_feature_pool_json": runtime_controls["followup_feature_pool_json"],
        "followup_feature_words": runtime_controls["followup_feature_words"],
        "user_nick_name": normalized_user_nick_name,
        "system_prompt_override": system_prompt_override,
    }
    try:
        prompt_signature = inspect.signature(build_system_prompt_with_memory)
        if object_control_name in prompt_signature.parameters:
            system_prompt_kwargs[object_control_name] = runtime_controls.get(object_control_name, {})
        elif "competitor_precheck" in prompt_signature.parameters:
            system_prompt_kwargs["competitor_precheck"] = runtime_controls.get(object_control_name, {})
        if "current_vehicle_context" in prompt_signature.parameters:
            system_prompt_kwargs["current_vehicle_context"] = (
                runtime_controls.get("current_subject_context", {})
                or runtime_controls.get("current_vehicle_context", {})
            )
        if "current_subject_context" in prompt_signature.parameters:
            system_prompt_kwargs["current_subject_context"] = runtime_controls.get("current_subject_context", {})
        if "current_goods_context" in prompt_signature.parameters:
            system_prompt_kwargs["current_goods_context"] = runtime_controls.get("current_goods_context", {})
        if "cached_industry" in prompt_signature.parameters:
            system_prompt_kwargs["cached_industry"] = normalized_cached_industry
        if "cache_dir" in prompt_signature.parameters:
            system_prompt_kwargs["cache_dir"] = cache_dir
        if "sell_point_doc" in prompt_signature.parameters:
            system_prompt_kwargs["sell_point_doc"] = sell_point_doc or {}
        if "cache_dir" in prompt_signature.parameters:
            system_prompt_kwargs["cache_dir"] = cache_dir
        if "lead_capture_policy" in prompt_signature.parameters:
            system_prompt_kwargs["lead_capture_policy"] = lead_capture_policy
        if "conversion_policy" in prompt_signature.parameters:
            system_prompt_kwargs["conversion_policy"] = conversion_policy
        if "live_mode" in prompt_signature.parameters:
            system_prompt_kwargs["live_mode"] = live_mode
        if "live_conversion" in prompt_signature.parameters:
            system_prompt_kwargs["live_conversion"] = effective_live_conversion
        if "goods_info" in prompt_signature.parameters:
            system_prompt_kwargs["goods_info"] = goods_info or []
        if "location_dialogue_meta" in prompt_signature.parameters:
            system_prompt_kwargs["location_dialogue_meta"] = location_dialogue_meta or []
        if "interaction_guide_context" in prompt_signature.parameters:
            system_prompt_kwargs["interaction_guide_context"] = runtime_controls.get(
                "interaction_guide_context",
                {},
            )
        if "intent_classification" in prompt_signature.parameters:
            system_prompt_kwargs["intent_classification"] = runtime_controls.get("intent_classification", {})
        if "action_policy_control" in prompt_signature.parameters:
            system_prompt_kwargs["action_policy_control"] = runtime_controls.get("action_policy_control", {})
        if "nickname_safety_control" in prompt_signature.parameters:
            system_prompt_kwargs["nickname_safety_control"] = runtime_controls.get("nickname_safety", {})
        if "conversation_messages" in prompt_signature.parameters:
            system_prompt_kwargs["conversation_messages"] = normalized_conversation_messages
        if "question" in prompt_signature.parameters:
            system_prompt_kwargs["question"] = user_prompt
    except (TypeError, ValueError):
        pass
    system_prompt_build_start = time.perf_counter()
    sys_prompt = build_system_prompt_with_memory(**system_prompt_kwargs)
    (
        sys_prompt,
        outbound_user_prompt,
        outbound_conversation_messages,
        deepseek_system_history_transport,
    ) = _prepare_deepseek_system_history_transport(
        system_prompt=sys_prompt,
        user_prompt=user_prompt,
        conversation_messages=normalized_conversation_messages,
        model=model,
    )
    timing_metrics["system_prompt_build_ms"] = _elapsed_ms_since(system_prompt_build_start)
    logger.info(
        "[unified_fc] System prompt prepared - length: %s, override_enabled: %s, build_ms: %.2f",
        len(sys_prompt or ""),
        bool(_norm_text(system_prompt_override)),
        timing_metrics["system_prompt_build_ms"],
    )

    # if _norm_text(model) == "my-openai-model-gpt-5.4":
    #     logger.info("[unified_fc] gpt5.4 system_prompt(full):\n%s", sys_prompt)
    memory_prepare_start = time.perf_counter()
    # 缓存策略：多轮场景下禁用 prefix cache，避免截断历史上下文。
    cache_enabled = _is_prefix_cache_model(model)
    if normalized_conversation_messages and cache_enabled:
        logger.info(
            "[unified_fc] multi-turn dialogue detected, disabling prefix cache to preserve full message history",
        )
        cache_enabled = False
    cache_messages = [{"role": "system", "content": sys_prompt}] if cache_enabled and sys_prompt else None
    timing_metrics["memory_prepare_ms"] = _elapsed_ms_since(memory_prepare_start)
    logger.info(
        "[unified_fc][timing] memory prepared - memory_prepare_ms: %.2f, cache_enabled: %s, cache_mode: %s",
        timing_metrics["memory_prepare_ms"],
        bool(cache_messages),
        _cache_mode_label(model, bool(cache_messages)),
    )

    # 统一走流式模式，便于采集 TTFT/TPOT 指标。
    requested_stream = True
    llm_metrics: Dict[str, Any] = {
        "mode": "stream",
        "total_latency": 0.0,
        "ttft": 0.0,
        "tpot": 0.0,
        "completion_tokens": 0,
    }
    try:
        logger.info(
            "[unified_fc] Sending prompt to LLM - model: %s, temperature: %s, max_tokens: %s, cache_enabled: %s, cache_mode: %s, system_prompt_chars: %s",
            model,
            temperature,
            max_tokens,
            bool(cache_messages),
            _cache_mode_label(model, bool(cache_messages)),
            len(sys_prompt or ""),
        )
        llm_call_start_perf = time.perf_counter()
        request_template = _build_llm_request_template(
            user_prompt=outbound_user_prompt,
            conversation_messages=outbound_conversation_messages,
            model=model,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            requested_stream=requested_stream,
        )
        response_format = {"type": "json_object"} if _supports_response_format(model, bool(cache_messages)) else None
        if deepseek_system_history_transport:
            logger.info(
                "[unified_fc] DeepSeek system-history transport enabled - embedded_messages_count: %s",
                len(normalized_conversation_messages),
            )
        resp, hedge_meta = await _send_main_llm_with_hedged_retry(
            client=client,
            request_template=request_template,
            system_prompt=sys_prompt,
            cache_enabled=bool(cache_messages),
            response_format=response_format,
        )

        timing_metrics["llm_primary_call_ms"] = _elapsed_ms_since(llm_call_start_perf)
        llm_elapsed = timing_metrics["llm_primary_call_ms"] / 1000.0
        logger.info(f"调用模型所需要的时间：{llm_elapsed}")
        logger.info(
            "[unified_fc][timing] primary LLM call completed - llm_primary_call_ms: %.2f",
            timing_metrics["llm_primary_call_ms"],
        )
        logger.info(
            "[unified_fc] hedged request summary - secondary_started: %s, winner: %s, elapsed_ms: %.2f",
            hedge_meta.get("secondary_started"),
            hedge_meta.get("winner"),
            hedge_meta.get("elapsed_ms") or 0.0,
        )
        llm_metrics = _build_llm_metrics(
            resp=resp,
            fallback_total_latency=llm_elapsed,
            requested_stream=requested_stream,
        )
        llm_metrics["hedged_request"] = hedge_meta
        logger.info(
            "[unified_fc] stream metrics: %s",
            json.dumps(llm_metrics, ensure_ascii=False),
        )
        usage_info = resp.get("usage") if isinstance(resp, dict) else None
        finish_reason = _extract_finish_reason(resp)
        logger.info(
            "[unified_fc] Response summary - requested_model: %s, actual_model: %s, finish_reason: %s, usage: %s",
            model,
            _response_model(resp),
            finish_reason,
            usage_info,
        )
        logger.info(f"[unified_fc] LLM response received")
        _log_response_snapshot(label="primary response", resp=resp)

        raw_content = _get_message_content_raw(resp)
        raw_text = _get_message_content(resp)
        logger.info(f"[unified_fc] Raw text length(trimmed): {len(raw_text)}")
        logger.info("[unified_fc] Final model output text(full): %s", raw_text)
        parsed = _parse_json_response(raw_text)
        if _should_retry_empty_or_invalid_json(
            resp=resp,
            raw_text=raw_text,
            parsed=parsed,
        ):
            _log_model_output_details(
                label="pre-retry empty_or_invalid_output",
                resp=resp,
                raw_content=raw_content,
                raw_text=raw_text,
            )
            logger.warning(
                "[unified_fc] Empty/invalid structured output detected - finish_reason: %s, completion_tokens: %s, reasoning_tokens: %s, raw_text_len: %s. Retrying once with max_tokens=%s and response_format preserved.",
                finish_reason,
                _extract_completion_tokens(resp),
                _extract_reasoning_tokens(resp),
                len(raw_text),
                _build_recovery_retry_request_template(request_template).get("max_tokens"),
            )
            retry_start_time = time.perf_counter()
            retry_request_template = _build_recovery_retry_request_template(request_template)
            retry_deadline_perf = time.perf_counter() + MAIN_LLM_OVERALL_TIMEOUT_SECONDS
            resp = await _send_main_llm_raw_request(
                client=client,
                request_template=retry_request_template,
                system_prompt=sys_prompt,
                cache_enabled=bool(cache_messages),
                response_format=response_format,
                deadline_perf=retry_deadline_perf,
                request_label="recovery_retry",
            )
            logger.info(f"调用模型返回的原始结果：{resp}")
            timing_metrics["llm_recovery_retry_ms"] = _elapsed_ms_since(retry_start_time)
            llm_elapsed = timing_metrics["llm_recovery_retry_ms"] / 1000.0
            logger.info("[unified_fc] Recovery retry latency: %s", llm_elapsed)
            logger.info(
                "[unified_fc][timing] recovery retry completed - llm_recovery_retry_ms: %.2f",
                timing_metrics["llm_recovery_retry_ms"],
            )
            llm_metrics = _build_llm_metrics(
                resp=resp,
                fallback_total_latency=llm_elapsed,
                requested_stream=requested_stream,
            )
            usage_info = resp.get("usage") if isinstance(resp, dict) else None
            finish_reason = _extract_finish_reason(resp)
            logger.info(
                "[unified_fc] Recovery retry summary - requested_model: %s, actual_model: %s, finish_reason: %s, usage: %s",
                model,
                _response_model(resp),
                finish_reason,
                usage_info,
            )
            _log_response_snapshot(label="recovery retry response", resp=resp)
            raw_content = _get_message_content_raw(resp)
            raw_text = _get_message_content(resp)
            logger.info("[unified_fc] Recovery retry raw text length(trimmed): %s", len(raw_text))
            logger.info("[unified_fc] Recovery retry model output text(full): %s", raw_text)
            parsed = _parse_json_response(raw_text)
        if not parsed:
            _log_model_output_details(
                label="final-parse-failed",
                resp=resp,
                raw_content=raw_content,
                raw_text=raw_text,
            )
            logger.error("[unified_fc] Failed to parse JSON from model text output.")
            _log_timing_summary("parse_failed")
            return _build_error_result(
                runtime_controls=runtime_controls,
                llm_metrics=llm_metrics,
                timing_metrics=timing_metrics,
                runtime_control_latency=runtime_control_latency,
                total_ms=_elapsed_ms_since(pipeline_perf_start),
                default_followup_history=default_followup_history,
                default_followup_required_this_turn=default_followup_required_this_turn,
                default_has_user_contact=default_has_user_contact,
                default_resistance_control=default_resistance_control,
                default_competitor_precheck=default_competitor_precheck,
                default_feature_topic=default_feature_topic,
                object_control_name=object_control_name,
            )
        logger.info(
            "[unified_fc] Parsed model JSON(full): %s",
            json.dumps(parsed, ensure_ascii=False),
        )

        # 标准化结构：统一输出 class/type/location/reply_content 等字段。
        result_normalize_start = time.perf_counter()
        result = _normalize_unified_result(
            parsed,
            has_user_contact=runtime_controls["has_user_contact"],
        )
        model_matched_goods = _normalize_model_matched_goods(parsed)
        if model_matched_goods.get("matched"):
            # 商品语义命中由主模型完成；这里仅把模型给出的商品标识透传到运行时控制，
            # 避免 AnswerAgent 标准结果转换时丢失业务侧弹卡片所需的 goods_id。
            runtime_controls["model_matched_goods"] = model_matched_goods
            result["matched_goods"] = model_matched_goods
            if model_matched_goods.get("goods_id"):
                result["goods_id"] = model_matched_goods["goods_id"]
        if not bool(lead_capture_policy.get("enabled")):
            reply_content = _norm_text(result.get("reply_content"))
            sanitized_reply_content = _strip_disabled_lead_capture_text(reply_content)
            if sanitized_reply_content != reply_content:
                logger.warning(
                    "[unified_fc] lead capture disabled but reply contained forbidden channel text; sanitized before returning."
                )
                result["reply_content"] = sanitized_reply_content
        result["reply_content"] = _append_required_competitor_lead_capture(
            _rewrite_rejection_style_competitor_reply(
                _norm_text(result.get("reply_content")),
                runtime_controls=runtime_controls,
            ),
            runtime_controls=runtime_controls,
            lead_capture_policy=lead_capture_policy,
        )
        # 车型策略必须是最终覆盖：旧竞品清洗器可能把 external 的固定身份句改回拒绝式开场。
        result["reply_content"] = _render_automotive_vehicle_policy_reply(
            _norm_text(result.get("reply_content")),
            runtime_controls=runtime_controls,
            lead_capture_policy=lead_capture_policy,
            sell_point_doc=sell_point_doc,
            live_subjects=live_subjects,
            latest_user_text=user_prompt,
        )
        result["reply_content"] = _normalize_product_conversion_wording(
            _norm_text(result.get("reply_content")),
            runtime_controls=runtime_controls,
            lead_capture_policy=lead_capture_policy,
        )
        result["reply_content"] = _ensure_automotive_answer_vehicle_subject(
            _norm_text(result.get("reply_content")),
            runtime_controls=runtime_controls,
        )
        result["intent"] = _normalize_automotive_vehicle_policy_intent(
            result.get("intent"),
            runtime_controls=runtime_controls,
        )
        result["reply_content"] = _bind_product_conversion_cta_to_matched_link(
            _norm_text(result.get("reply_content")),
            runtime_controls=runtime_controls,
        )
        result["reply_content"] = _neutralize_plain_product_conversion_urgency(
            _norm_text(result.get("reply_content")),
            runtime_controls=runtime_controls,
            lead_capture_policy=lead_capture_policy,
        )
        result["reply_content"] = _append_completion_reply_tail(
            _norm_text(result.get("reply_content")),
            runtime_controls.get("action_policy_control"),
        )
        result["reply_content"] = _normalize_xiaofengche_lead_capture_wording(
            _norm_text(result.get("reply_content")),
            runtime_controls=runtime_controls,
            lead_capture_policy=lead_capture_policy,
        )
        result["runtime_controls"] = runtime_controls
        result["llm_metrics"] = llm_metrics
        timing_metrics["result_normalize_ms"] = _elapsed_ms_since(result_normalize_start)
        result["timing_metrics"] = _build_unified_reply_timing_metrics(
            timing_metrics=timing_metrics,
            runtime_control_latency=runtime_control_latency,
            total_ms=_elapsed_ms_since(pipeline_perf_start),
        )
        logger.info(
            "[unified_fc] Result extracted - class: %s, type: %s",
            result.get("class"),
            result.get("type"),
        )
        _log_timing_summary("completed")
        return result
    except (RuntimeError, TimeoutError, ValueError, TypeError, json.JSONDecodeError) as e:
        logger.error(f"[unified_fc] Exception during LLM call: {type(e).__name__}: {str(e)}")
        logger.error(f"[unified_fc] Traceback: {traceback.format_exc()}")
        _log_timing_summary("failed")
        return _build_error_result(
            runtime_controls=runtime_controls,
            llm_metrics=llm_metrics,
            timing_metrics=timing_metrics,
            runtime_control_latency=runtime_control_latency,
            total_ms=_elapsed_ms_since(pipeline_perf_start),
            default_followup_history=default_followup_history,
            default_followup_required_this_turn=default_followup_required_this_turn,
            default_has_user_contact=default_has_user_contact,
            default_resistance_control=default_resistance_control,
            default_competitor_precheck=default_competitor_precheck,
            default_feature_topic=default_feature_topic,
            object_control_name=object_control_name,
        )


def _build_error_result(
    *,
    runtime_controls: Optional[Dict[str, Any]] = None,
    llm_metrics: Optional[Dict[str, Any]] = None,
    timing_metrics: Optional[Dict[str, float]] = None,
    runtime_control_latency: Optional[Dict[str, float]] = None,
    total_ms: float = 0.0,
    default_followup_history: str,
    default_followup_required_this_turn: bool,
    default_has_user_contact: bool,
    default_resistance_control: Dict[str, Any],
    default_competitor_precheck: Dict[str, Any],
    default_feature_topic: Dict[str, str],
    object_control_name: str = "competitor_precheck",
) -> Dict[str, Any]:
    """统一异常兜底返回结构，保障上层协议稳定。

    当主流程出现任何异常（LLM 调用失败、JSON 解析失败等）时，
    返回一个安全的默认结果：
    - class="B", type="ans_context"：默认按产品咨询处理
    - reply_content=""：空回复，由上层决定如何处理
    - need_rewrite=None：不需要改写
    - 保留运行时控制信号和 LLM 指标（如果有的话），便于问题排查
    """
    return {
        "intent": "产品咨询",
        "class": "B",
        "type": "ans_context",
        "need_rewrite": None,
        "location": None,
        "reply_content": "",
        "strict_id": "",
        "runtime_controls": runtime_controls
        or {
            "followup_history": default_followup_history,
            "followup_required_this_turn": default_followup_required_this_turn,
            "has_user_contact": default_has_user_contact,
            "resistance": dict(default_resistance_control),
            object_control_name: dict(default_competitor_precheck),
            "feature_topic": dict(default_feature_topic),
            "followup_feature_pool_json": {},
            "followup_feature_words": [],
            "current_subject_context": {},
            "current_goods_context": {},
            "interaction_guide_context": {},
            "lead_capture_policy": _default_lead_capture_policy(),
            "qa_match": default_qa_match_control("default"),
            "intent_classification": {},
            "action_policy_control": {},
        },
        "llm_metrics": llm_metrics
        or {
            "mode": "stream",
            "total_latency": 0.0,
            "ttft": 0.0,
            "tpot": 0.0,
            "completion_tokens": 0,
        },
        "timing_metrics": _build_unified_reply_timing_metrics(
            timing_metrics=timing_metrics or {},
            runtime_control_latency=runtime_control_latency or {},
            total_ms=total_ms,
        ),
    }


__all__ = [
    "run_unified_reply",
]
