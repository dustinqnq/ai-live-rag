from __future__ import annotations

"""汽车行业小房子（xfz）商品链路专用 Prompt 组装模块。

基于标准汽车 Prompt 组装逻辑，适配小房子商品转化场景：
- 引入商品详情、点位话术元数据等商品链路专属字段
- 使用小房子专用的 unified_prompt_agent_v2_xfz 远端 Prompt
- 支持按 live_conversion 路由到不同的转化话术策略
"""

import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

from ...prompts.unified_prompt_agent_v2_xfz import (
    _build_reply_strategy_kg_from_compressed,
    _extract_core_sell_points,
    _group_sales_hooks,
    _load_compressed_doc,
    _load_list_field_doc,
    _load_optional_doc,
    prepare_prompt_memory_payloads,
    unified_prompt_agent as LOCAL_UNIFIED_PROMPT_AGENT,
)
from .common import (
    _norm_text,
    build_answer_vehicle_context_control_message,
    build_current_turn_action_card,
    build_intent_classification_control_message,
    build_store_price_scope_control_message,
    build_vehicle_match_control_message,
)
from common.utils.cache_file_cache import load_cache_json
from common.utils.nickname_safety_control import (
    build_live_nickname_prompt_message,
    compact_live_nickname_prompt_section,
)
from industries.automotive.prompts.script_knowledge_runtime import (
    build_priority_fact_instruction,
)
from common.utils.live_interaction_context import (
    build_interaction_guide_prompt_message,
    render_interaction_guide_prompt_section,
)
from common.utils.goods_followup_policy import build_goods_followup_strategy

logger = logging.getLogger(__name__)

FOLLOWUP_CONTROL_BLOCK_PLACEHOLDER = "{{FOLLOWUP_CONTROL_BLOCK}}"
LEAD_CONTACT_BLOCK_PLACEHOLDER = "{{LEAD_CONTACT_BLOCK}}"
LEAD_CAPTURE_POLICY_BLOCK_PLACEHOLDER = "{{LEAD_CAPTURE_POLICY_BLOCK}}"
RESISTANCE_CONTROL_BLOCK_PLACEHOLDER = "{{RESISTANCE_CONTROL_BLOCK}}"
COMPETITOR_CONTROL_BLOCK_PLACEHOLDER = "{{COMPETITOR_CONTROL_BLOCK}}"
USER_NICK_NAME_BLOCK_PLACEHOLDER = "{{USER_NICK_NAME_BLOCK}}"
FOLLOWUP_FEATURE_CONTROL_BLOCK_PLACEHOLDER = "{{FOLLOWUP_FEATURE_CONTROL_BLOCK}}"
INTERACTION_GUIDE_CONTEXT_BLOCK_PLACEHOLDER = "{{INTERACTION_GUIDE_CONTEXT_BLOCK}}"
# 门店车型归属与回复策略块（远端模板同步占位符；旧模板无占位符时非空块追加到末尾）
VEHICLE_MATCH_CONTEXT_BLOCK_PLACEHOLDER = "{{VEHICLE_MATCH_CONTEXT_BLOCK}}"
# 小模型意图先验块（弱先验：主模型参考可改判）
INTENT_CLASSIFICATION_BLOCK_PLACEHOLDER = "{{INTENT_CLASSIFICATION_BLOCK}}"

_MAX_FEATURE_HINT_CHARS = 40
# goods_pool 可做“商品差异”追问，但禁止做“1号/2号选链接/下单”追问。
_GOODS_FOLLOWUP_MODES = {"goods_pool", "single_goods_feature"}


def _normalize_prompt_value(value: Any) -> str:
    text = _norm_text(value)
    if not text:
        return ""
    return " ".join(text.replace("\n", " ").split())


def _clip_prompt_value(value: Any, max_chars: int) -> str:
    text = _normalize_prompt_value(value)
    if not text or len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    return text[: max_chars - 3].rstrip() + "..."


def _compact_followup_feature_strategy_for_prompt(
    strategy: Dict[str, Any],
) -> Dict[str, str]:
    """仅保留普通汽车追问在当前轮会消费的字段。"""
    mode = _norm_text((strategy or {}).get("mode")) or "disabled"
    payload: Dict[str, str] = {"mode": mode}
    if mode != "single_feature":
        return payload

    selected_feature = _normalize_prompt_value((strategy or {}).get("selected_feature"))
    if selected_feature:
        payload["selected_feature"] = selected_feature
    selected_feature_hint = _clip_prompt_value(
        (strategy or {}).get("selected_feature_hint"),
        _MAX_FEATURE_HINT_CHARS,
    )
    if selected_feature_hint:
        payload["selected_feature_hint"] = selected_feature_hint
    return payload


def _compact_goods_item_for_followup_prompt(
    item: Any,
    *,
    include_label: bool = True,
) -> Dict[str, Any]:
    """商品全文已在记忆系统注入，这里只保留绑定和收口所需映射。"""
    if not isinstance(item, dict):
        return {}

    payload: Dict[str, Any] = {}
    goods_id = _normalize_prompt_value(item.get("goods_id"))
    if goods_id:
        payload["goods_id"] = goods_id
    if item.get("item_number") is not None:
        payload["item_number"] = item.get("item_number")
    if include_label:
        label = _normalize_prompt_value(item.get("label"))
        if label:
            payload["label"] = label
    return payload


def _compact_selected_goods_followup(
    goods_followup_strategy: Dict[str, Any],
) -> Dict[str, str]:
    priority = (goods_followup_strategy or {}).get("coupon_followup_priority")
    if not isinstance(priority, list):
        return {}
    for item in priority:
        if not isinstance(item, dict):
            continue
        payload: Dict[str, str] = {}
        for key in ("type", "question_direction"):
            value = _normalize_prompt_value(item.get(key))
            if value:
                payload[key] = value
        if payload.get("type") and payload.get("question_direction"):
            return payload
    return {}


def _compact_goods_followup_strategy_for_prompt(
    goods_followup_strategy: Dict[str, Any],
    *,
    selected_logic: str,
) -> Dict[str, Any]:
    """按已选追问路由投放最小商品控制集，避免重复商品详情与诊断字段。"""
    strategy = goods_followup_strategy if isinstance(goods_followup_strategy, dict) else {}
    mode = _norm_text(strategy.get("mode")) or "disabled"
    payload: Dict[str, Any] = {"mode": mode}

    if mode == "goods_pool":
        for key in ("total_goods_count", "shown_goods_count", "has_more_goods"):
            if key in strategy:
                payload[key] = strategy[key]
        items = [
            _compact_goods_item_for_followup_prompt(item, include_label=False)
            for item in (strategy.get("goods_followup_items") or [])
        ]
        items = [item for item in items if item]
        if items:
            payload["goods_followup_items"] = items
        return payload

    if mode == "single_goods_feature" and selected_logic == "goods":
        selected_goods = _compact_goods_item_for_followup_prompt(strategy.get("selected_goods"))
        if selected_goods:
            payload["selected_goods"] = selected_goods
        selected_followup = _compact_selected_goods_followup(strategy)
        if selected_followup:
            payload["selected_followup"] = selected_followup
        suppressed_types = [
            _norm_text(item)
            for item in (strategy.get("suppressed_followup_types") or [])
            if _norm_text(item)
        ]
        if suppressed_types:
            payload["suppressed_followup_types"] = suppressed_types
    return payload


def _build_goods_pool_overview_closing_sentence(
    goods_followup_strategy: Dict[str, Any],
    lead_capture_policy: Optional[Dict[str, Any]],
) -> str:
    """生成多券总览唯一可直接输出的收口句。"""
    strategy = goods_followup_strategy if isinstance(goods_followup_strategy, dict) else {}
    if _norm_text(strategy.get("mode")) != "goods_pool":
        return ""

    shown_count = _norm_text(strategy.get("shown_goods_count")) or "已展示"
    conversion_label = _normalize_prompt_value((lead_capture_policy or {}).get("conversion_label")) or "当前入口"
    has_more_goods = strategy.get("has_more_goods")
    if has_more_goods is False:
        return f"点右下角{conversion_label}下单。"
    if has_more_goods is True:
        return f"您可以点一下右下角的{conversion_label}查看相关的券，并选择感兴趣的券下单。"
    return ""


def _build_followup_logic_selection(goods_followup_strategy: Dict[str, Any]) -> Dict[str, Any]:
    goods_mode = _norm_text((goods_followup_strategy or {}).get("mode"))
    goods_available = goods_mode in _GOODS_FOLLOWUP_MODES
    goods_topic_active = bool(_norm_text((goods_followup_strategy or {}).get("current_user_topic_type"))) or bool(
        (goods_followup_strategy or {}).get("scope_answered_by_current_question")
    )
    if goods_mode == "goods_pool" or (goods_available and goods_topic_active):
        return {"selected_logic": "goods"}
    if goods_available:
        return {"selected_logic": random.choice(["goods", "automotive"])}
    return {"selected_logic": "automotive"}


def _normalize_live_mode_label(value: Any) -> str:
    """把缓存协议里的直播模式值转成 prompt 更容易理解的中文值。"""
    text = _norm_text(value)
    return {
        "1": "坐播",
        "2": "机器人走播",
        "3": "主播提词",
    }.get(text, text)


def _normalize_goods_info_items(goods_info: Any) -> List[Dict[str, Any]]:
    """xfz 分支只消费压缩后的商品详情，不把原始商品响应塞回回答 Prompt。"""
    if not isinstance(goods_info, list):
        return []
    result: List[Dict[str, Any]] = []
    for item in goods_info:
        if not isinstance(item, dict):
            continue
        goods_id = _norm_text(item.get("goods_id"))
        detail = _norm_text(item.get("detail"))
        if not (goods_id or detail):
            continue
        payload: Dict[str, Any] = {"goods_id": goods_id, "detail": detail}
        if item.get("item_number") is not None:
            payload["item_number"] = item.get("item_number")
        result.append(payload)
    return result


def _prompt_current_vehicle_context(current_vehicle_context: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """精简注入主 Prompt 的直播车型信号，避免暴露控制层诊断字段。"""
    vehicle = _norm_text((current_vehicle_context or {}).get("current_vehicle_name"))
    return {
        "has_current_vehicle": bool((current_vehicle_context or {}).get("has_current_vehicle") and vehicle),
        "current_vehicle_name": vehicle,
    }


def _prompt_current_goods_context(current_goods_context: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """只注入当前话术绑定的商品轻量字段，避免把控制层诊断信息带入 Prompt。"""
    context = current_goods_context if isinstance(current_goods_context, dict) else {}
    goods = context.get("goods") if isinstance(context.get("goods"), list) else []
    payload = {
        "has_current_goods": bool(context.get("has_current_goods") and goods),
        "source": _norm_text(context.get("source")) or "none",
        "dialogue_id": _norm_text(context.get("dialogue_id")),
        "goods": [dict(item) for item in goods if isinstance(item, dict)],
    }
    prompt_matched_goods = (
        context.get("prompt_matched_goods")
        if isinstance(context.get("prompt_matched_goods"), dict)
        else {}
    )
    if prompt_matched_goods:
        payload["prompt_matched_goods"] = {
            "matched": bool(prompt_matched_goods.get("matched")),
            "unique_match": bool(prompt_matched_goods.get("unique_match")),
            "source": _norm_text(prompt_matched_goods.get("source")),
            "goods_id": _norm_text(prompt_matched_goods.get("goods_id")),
            "goods_ids": [
                _norm_text(item)
                for item in (prompt_matched_goods.get("goods_ids") or [])
                if _norm_text(item)
            ],
            "item_number": prompt_matched_goods.get("item_number"),
        }
    return payload


def build_current_goods_context_message(current_goods_context: Optional[Dict[str, Any]]) -> str:
    payload = _prompt_current_goods_context(current_goods_context)
    return (
        "当前商品上下文参数是：\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n字段说明：\n"
        + "●has_current_goods=true 时，用户问“现在讲的商品/这个券/怎么买”优先使用 goods 中的商品。\n"
        + "●若当前商品问题唯一命中 goods 中 1 个商品，最终 JSON 必须把该商品 goods_id 填入 `goods_id`，`goods_ids` 填仅包含该 goods_id 的数组。\n"
        + "●用户明确问 x号链接 时，以商品详情库中 item_number 命中的商品优先，本参数仅作当前话术兜底。\n"
        + "●prompt_matched_goods.unique_match=true 且 item_number 有值时，本轮商品答疑或转化收口优先绑定同一个 x号链接；若 unique_match=false，禁止擅自编造编号。\n"
        + "●用户用中文金额表达券额时（如两万二=22000、三万=30000、两万一=21000、一万三=13000），必须将其转换为阿拉伯数字后，去第12节商品详情里按券名精确匹配对应商品和 item_number，不得凭语义近似猜错链接编号。\n"
    )


def build_lead_contact_control_message(has_user_contact: bool) -> str:
    """构建转化完成态控制块；历史变量名保留 has_user_contact。"""
    payload = {"has_user_contact": bool(has_user_contact)}
    return (
        "转化完成态参数是：\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n字段说明：\n"
        + "●has_user_contact=true 表示本轮转化目标已完成；是否只承接按7.2.1已完成态执行。\n"
        + "●has_user_contact=false 时，是否追加转化动作继续服从 action_policy_control 与 lead_capture_policy。\n"
    )


def build_lead_capture_policy_message(lead_capture_policy: Optional[Dict[str, Any]]) -> str:
    policy = lead_capture_policy if isinstance(lead_capture_policy, dict) else {}
    selected_channel = policy.get("selected_channel") if isinstance(policy.get("selected_channel"), dict) else {}
    payload = {
        "enabled": bool(policy.get("enabled", False)),
        "conversion_type": _norm_text(policy.get("conversion_type")),
        "conversion_label": _norm_text(policy.get("conversion_label")),
        "conversion_action": _norm_text(policy.get("conversion_action")),
        "is_product_conversion": bool(policy.get("is_product_conversion", False)),
        "selected_channel": {
            "id": _norm_text(selected_channel.get("id")),
            "label": _norm_text(selected_channel.get("label")),
        } if selected_channel else {},
    }
    return (
        "转化模块策略参数是：\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n字段说明：\n"
        + "●本节只给本轮可用入口及动作原文；是否执行由第11.8节决定，具体入口和商品编号写法按第7.3.3节。\n"
        + "●selected_channel.id=xiaofengche 时，必须表达右下角小风车并引导留下11位阿拉伯数字；允许说11位幸运数字/11位发财数字，但 reply 严禁出现‘联系方式’四字，严禁改写成‘留个联系方式/留下联系方式’。\n"
        + "●selected_channel.id∈{xiaofangzi,xiaohuangche} 或 is_product_conversion=true 时，只能引导查看/下单商品：唯一命中商品就下单对应x号链接，未唯一命中就查看相关商品券并选择下单；reply 严禁出现‘联系方式’、‘留下11位阿拉伯数字/幸运数字/发财数字’或任何留资动作。\n"
    )


def build_followup_control_message(
    followup_history: str,
    followup_required_this_turn: bool,
    action_policy_control: Optional[Dict[str, Any]] = None,
) -> str:
    """构建动作策略控制块，兼容旧 followup 字段注入位置。"""
    policy = action_policy_control if isinstance(action_policy_control, dict) else {}
    compact_policy = {
        "required_action": _norm_text(policy.get("required_action")),
        "action_intent": _norm_text(policy.get("action_intent")),
        "lead_capture_required": bool(policy.get("lead_capture_required", False)),
        "closing_speech_required": bool(policy.get("closing_speech_required", False)),
        "closing_speech_style": _norm_text(policy.get("closing_speech_style")),
        "followup_required": bool(policy.get("followup_required", False)),
        "value_required": bool(policy.get("value_required", False)),
        "conversion_completed": bool(policy.get("conversion_completed", False)),
        "conversion_completion_type": _norm_text(policy.get("conversion_completion_type")),
        "completion_reply_style": _norm_text(policy.get("completion_reply_style")),
        "is_product_conversion_flow": bool(policy.get("is_product_conversion_flow", False)),
        "ack_contact_only": bool(policy.get("ack_contact_only", False)),
        "point_detail_exempt": bool(policy.get("point_detail_exempt", False)),
        "bypass_alternation": bool(policy.get("bypass_alternation", False)),
        "previous_action": _norm_text(policy.get("previous_action")),
        "lead_capture_available": bool(policy.get("lead_capture_available", False)),
        "first_turn": bool(policy.get("first_turn", False)),
    }
    payload = {
        "action_policy_control": compact_policy,
        "compat_followup_signal": {
            "followup_history": followup_history,
            "followup_required_this_turn": bool(followup_required_this_turn),
        },
    }
    return (
        "运行时动作策略参数是：\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n字段说明：\n"
        + "●action_policy_control 是本轮动作状态源；第11.8节将其归一为最终执行契约，本节不重复动作矩阵、价值规则或输出规则。\n"
        + "●compat_followup_signal 仅兼容历史字段，不参与本轮决策。\n"
    )


def build_resistance_control_message(resistance_control: Dict[str, Any]) -> str:
    """构建抗性状态分组。"""
    payload = {
        "is_resistance": bool((resistance_control or {}).get("is_resistance", False)),
        "resistance_category": _norm_text((resistance_control or {}).get("category")) or "none",
    }
    return (
        "抗性当前的参数是：\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n字段说明：\n"
        + "●本节只给是否存在抗性及化解角度，不改变第11.8节动作契约；具体写法按第7.3.4节。\n"
    )


def build_followup_feature_control_message(
    *,
    feature_topic: Dict[str, Any],
    followup_feature_pool_json: Dict[str, Any],
    followup_feature_words: List[Any],
    current_vehicle_context: Optional[Dict[str, Any]] = None,
    goods_info: Optional[List[Dict[str, Any]]] = None,
    current_goods_context: Optional[Dict[str, Any]] = None,
    lead_capture_policy: Optional[Dict[str, Any]] = None,
    latest_user_text: str = "",
    conversation_messages: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """构建追特征/商品追问外部控制块（注入主 Prompt 的 C1/G1 参数）。"""
    del followup_feature_pool_json

    normalized_words: List[str] = []
    for item in followup_feature_words or []:
        token = _norm_text(item)
        if token and token not in normalized_words:
            normalized_words.append(token)
        if len(normalized_words) >= 3:
            break

    followup_feature_mode = _norm_text((feature_topic or {}).get("followup_feature_mode")) or "disabled"
    if followup_feature_mode == "generic_pool" and len(normalized_words) < 3:
        followup_feature_mode = "disabled"
    followup_feature_strategy = {
        "mode": followup_feature_mode,
        "selected_feature": _norm_text((feature_topic or {}).get("selected_feature")),
        "selected_feature_hint": _clip_prompt_value(
            (feature_topic or {}).get("selected_feature_hint"),
            _MAX_FEATURE_HINT_CHARS,
        ),
    }
    goods_followup_strategy = build_goods_followup_strategy(
        goods_info=goods_info or [],
        current_goods_context=current_goods_context or {},
        latest_user_text=latest_user_text,
        conversation_messages=conversation_messages,
    )
    followup_logic_selection = _build_followup_logic_selection(goods_followup_strategy)
    selected_logic = _norm_text(followup_logic_selection.get("selected_logic")) or "automotive"
    compact_goods_strategy = _compact_goods_followup_strategy_for_prompt(
        goods_followup_strategy,
        selected_logic=selected_logic,
    )
    overview_closing_sentence = _build_goods_pool_overview_closing_sentence(
        goods_followup_strategy,
        lead_capture_policy,
    )
    if overview_closing_sentence:
        compact_goods_strategy["overview_closing_sentence"] = overview_closing_sentence
    payload: Dict[str, Any] = {
        "current_vehicle_context": _prompt_current_vehicle_context(current_vehicle_context),
        "followup_logic_selection": {"selected_logic": selected_logic},
        "goods_followup_strategy": compact_goods_strategy,
    }
    # 商品追问与普通汽车追问本轮互斥；但单券方向缺失时会回退普通汽车追问，
    # 仍须给回退分支最小特征控制字段。
    single_goods_followup_ready = bool(
        compact_goods_strategy.get("selected_goods")
        and compact_goods_strategy.get("selected_followup")
    )
    if (
        selected_logic == "automotive"
        or compact_goods_strategy.get("mode") == "disabled"
        or (
            compact_goods_strategy.get("mode") == "single_goods_feature"
            and not single_goods_followup_ready
        )
    ):
        payload["followup_feature_strategy"] = _compact_followup_feature_strategy_for_prompt(
            followup_feature_strategy
        )
        if followup_feature_mode == "generic_pool" and normalized_words:
            payload["followup_feature_words"] = normalized_words
    return (
        "追特征/商品追问外部控制参数是：\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n字段说明：\n"
        + "●本节只给当前主体信号和追问候选；是否追问由第11.8节决定，追问内容按第7.3.1节。\n"
    )


def build_user_nick_name_message(
    user_nick_name: str,
    conversation_messages: Optional[List[Dict[str, Any]]] = None,
    nickname_safety_control: Optional[Dict[str, Any]] = None,
) -> str:
    return build_live_nickname_prompt_message(
        user_nick_name,
        conversation_messages=conversation_messages,
        nickname_safety_control=nickname_safety_control,
    )


def _replace_numbered_runtime_section(
    system_prompt_text: str,
    *,
    section_title: str,
    runtime_block: str,
    next_markers: tuple[str, ...],
) -> Optional[str]:
    start = system_prompt_text.find(section_title)
    if start < 0:
        return None
    end_candidates = [
        idx
        for marker in next_markers
        if (idx := system_prompt_text.find(marker, start + len(section_title))) >= 0
    ]
    end = min(end_candidates) if end_candidates else len(system_prompt_text)
    replacement = f"{section_title}\n{runtime_block.strip()}\n\n"
    return system_prompt_text[:start] + replacement + system_prompt_text[end:].lstrip("\n")


def _render_system_prompt_with_block(
    system_prompt_text: str,
    *,
    placeholder: str,
    runtime_block: str,
) -> str:
    """将运行时控制块注入到系统提示词中。"""
    system_prompt_text = compact_live_nickname_prompt_section(system_prompt_text)
    if placeholder in system_prompt_text:
        return system_prompt_text.replace(placeholder, runtime_block)
    block = runtime_block.strip()
    if placeholder == USER_NICK_NAME_BLOCK_PLACEHOLDER:
        for section_title in ("11.5 本轮用户称呼", "11.5 外部用户昵称参数"):
            replaced = _replace_numbered_runtime_section(
                system_prompt_text,
                section_title=section_title,
                runtime_block=block,
                next_markers=("11.6 ", "统一解释规则：", "执行铁律：", "执行铁律:"),
            )
            if replaced is not None:
                return replaced
    if placeholder == LEAD_CAPTURE_POLICY_BLOCK_PLACEHOLDER:
        section_title = (
            "11.2.1 本轮转化入口"
            if "11.3 本轮抗性状态" in system_prompt_text
            else "11.2.1 外部留资模块策略参数"
        )
        section = f"{section_title}\n{block}\n\n"
        for marker in (
            "11.3 本轮抗性状态",
            "11.3 外部抗性控制",
            "统一解释规则：",
            "执行铁律：",
            "执行铁律:",
        ):
            if marker in system_prompt_text:
                return system_prompt_text.replace(marker, f"{section}{marker}", 1)
    return f"{system_prompt_text.rstrip()}\n\n{block}\n"


def _replace_prompt_placeholders(
    prompt_template: str,
    *,
    strategy_knowledge_base: Any,
    core_selling_points: Any,
    sales_hooks: Any,
    strict_qa: Any,
    car_specs_description: str = "",
) -> str:
    rendered, core_selling_points, sales_hooks, strict_qa = prepare_prompt_memory_payloads(
        prompt_template,
        core_selling_points=core_selling_points,
        sales_hooks=sales_hooks,
        strict_qa=strict_qa,
    )
    rendered = rendered.replace(
        "{{strategy_knowledge_base}}",
        json.dumps(strategy_knowledge_base, ensure_ascii=False, indent=2),
    )
    rendered = rendered.replace(
        "{{core_selling_points}}",
        json.dumps(core_selling_points, ensure_ascii=False, indent=2),
    )
    rendered = rendered.replace(
        "{{sales_hooks}}",
        json.dumps(sales_hooks, ensure_ascii=False, indent=2),
    )
    rendered = rendered.replace(
        "{{strict_qa}}",
        json.dumps(strict_qa, ensure_ascii=False, indent=2),
    )
    # 本地兜底模板也复用 compressed.json 已生成的车型描述，避免把占位符或“无”留给模型。
    rendered = rendered.replace("{{car_specs_description}}", _norm_text(car_specs_description) or "无")
    rendered = rendered.replace("{{INDUSTRY_KNOWLEDGE_BLOCK}}", "")
    return rendered


def _inject_runtime_control_blocks(
    prompt_template: str,
    *,
    followup_history: str,
    followup_required_this_turn: bool,
    action_policy_control: Optional[Dict[str, Any]],
    has_user_contact: bool,
    lead_capture_policy: Optional[Dict[str, Any]],
    resistance_control: Dict[str, Any],
    competitor_precheck: Dict[str, Any],
    feature_topic: Dict[str, Any],
    followup_feature_pool_json: Dict[str, Any],
    followup_feature_words: List[Any],
    current_vehicle_context: Optional[Dict[str, Any]],
    current_goods_context: Optional[Dict[str, Any]],
    goods_info: Optional[List[Dict[str, Any]]],
    interaction_guide_context: Optional[Dict[str, Any]],
    user_nick_name: str,
    latest_user_text: str = "",
    conversation_messages: Optional[List[Dict[str, Any]]] = None,
    nickname_safety_control: Optional[Dict[str, Any]] = None,
    intent_classification: Optional[Dict[str, Any]] = None,
) -> str:
    rendered_prompt = prompt_template
    rendered_prompt = _render_system_prompt_with_block(
        rendered_prompt,
        placeholder=FOLLOWUP_CONTROL_BLOCK_PLACEHOLDER,
        runtime_block=build_followup_control_message(
            followup_history=followup_history,
            followup_required_this_turn=followup_required_this_turn,
            action_policy_control=action_policy_control,
        ),
    )
    rendered_prompt = _render_system_prompt_with_block(
        rendered_prompt,
        placeholder=LEAD_CONTACT_BLOCK_PLACEHOLDER,
        runtime_block=build_lead_contact_control_message(
            has_user_contact=has_user_contact,
        ),
    )
    rendered_prompt = _render_system_prompt_with_block(
        rendered_prompt,
        placeholder=LEAD_CAPTURE_POLICY_BLOCK_PLACEHOLDER,
        runtime_block=build_lead_capture_policy_message(
            lead_capture_policy=lead_capture_policy,
        ),
    )
    rendered_prompt = _render_system_prompt_with_block(
        rendered_prompt,
        placeholder=RESISTANCE_CONTROL_BLOCK_PLACEHOLDER,
        runtime_block=build_resistance_control_message(
            resistance_control=resistance_control,
        ),
    )
    # 小模型意图先验块：弱先验，主模型参考可改判；仅非空时注入。
    intent_classification_block = build_intent_classification_control_message(intent_classification)
    if intent_classification_block:
        rendered_prompt = _render_system_prompt_with_block(
            rendered_prompt,
            placeholder=INTENT_CLASSIFICATION_BLOCK_PLACEHOLDER,
            runtime_block=intent_classification_block,
        )
    # 竞品控制块已并入门店车型归属控制块的 external 分支（品牌口径二选一注入）；
    # 远端模板占位符保留但内容置空，避免模板中出现未替换的占位符字面量
    rendered_prompt = _render_system_prompt_with_block(
        rendered_prompt,
        placeholder=COMPETITOR_CONTROL_BLOCK_PLACEHOLDER,
        runtime_block="",
    )
    # 门店车型归属与回复策略块：仅四分类命中（in_sale/not_in_sale/external）时非空；
    # 远端模板含占位符时替换，旧模板无占位符时追加到末尾（与动作卡兜底一致）
    vehicle_match_block = build_vehicle_match_control_message(competitor_precheck)
    if vehicle_match_block:
        if VEHICLE_MATCH_CONTEXT_BLOCK_PLACEHOLDER in rendered_prompt:
            rendered_prompt = rendered_prompt.replace(
                VEHICLE_MATCH_CONTEXT_BLOCK_PLACEHOLDER,
                vehicle_match_block,
            )
        else:
            rendered_prompt = f"{rendered_prompt.rstrip()}\n\n{vehicle_match_block}\n"
    answer_vehicle_context_block = build_answer_vehicle_context_control_message(competitor_precheck)
    if answer_vehicle_context_block:
        rendered_prompt = f"{rendered_prompt.rstrip()}\n\n{answer_vehicle_context_block}\n"
    # 直播车价格口径块：仅在价格泛问且 live_context 未解析当前展示车时注入。
    # 新缓存中的 store_price_scope 已按本场直播车系聚合，避免混入门店其它在售车。
    vehicle_match_source = _norm_text(
        (competitor_precheck or {}).get("vehicle_match", {}).get("source")
    )
    action_intent = _norm_text((action_policy_control or {}).get("action_intent"))
    current_vehicle = current_vehicle_context if isinstance(current_vehicle_context, dict) else {}
    answer_vehicle_mode = _norm_text(
        (competitor_precheck or {}).get("answer_vehicle_context", {}).get("mode")
    )
    has_current_vehicle = bool(
        current_vehicle.get("has_current_vehicle")
        and _norm_text(current_vehicle.get("current_vehicle_name"))
    )
    if (
        action_intent == "price"
        and vehicle_match_source in {"none", "unknown"}
        and not has_current_vehicle
        and answer_vehicle_mode != "single"
    ):
        store_price_scope_block = build_store_price_scope_control_message(competitor_precheck)
        if store_price_scope_block:
            rendered_prompt = f"{rendered_prompt.rstrip()}\n\n{store_price_scope_block}\n"
    should_inject_followup_feature_block = (
        FOLLOWUP_FEATURE_CONTROL_BLOCK_PLACEHOLDER in rendered_prompt
        or bool(feature_topic)
        or bool(followup_feature_pool_json)
        or bool(followup_feature_words)
        or bool(goods_info)
        or bool((current_goods_context or {}).get("goods"))
    )
    if should_inject_followup_feature_block:
        rendered_prompt = _render_system_prompt_with_block(
            rendered_prompt,
            placeholder=FOLLOWUP_FEATURE_CONTROL_BLOCK_PLACEHOLDER,
            runtime_block=build_followup_feature_control_message(
                feature_topic=feature_topic or {},
                followup_feature_pool_json=followup_feature_pool_json or {},
                followup_feature_words=followup_feature_words or [],
                current_vehicle_context=current_vehicle_context or {},
                goods_info=goods_info or [],
                current_goods_context=current_goods_context or {},
                lead_capture_policy=lead_capture_policy or {},
                latest_user_text=latest_user_text,
                conversation_messages=conversation_messages,
            ),
        )
    rendered_prompt = _render_system_prompt_with_block(
        rendered_prompt,
        placeholder="{{CURRENT_GOODS_CONTEXT_BLOCK}}",
        runtime_block=build_current_goods_context_message(current_goods_context),
    )
    # 扣码上下文按整章渲染：未触发时连 11.7 章节标题一起删除。
    interaction_guide_block = build_interaction_guide_prompt_message(interaction_guide_context)
    interaction_guide_section_title = (
        "11.7 本轮直播互动扣码上下文"
        if "11.7 本轮直播互动扣码上下文" in rendered_prompt
        else "11.7 外部直播互动扣码上下文参数"
    )
    rendered_prompt = render_interaction_guide_prompt_section(
        rendered_prompt,
        placeholder=INTERACTION_GUIDE_CONTEXT_BLOCK_PLACEHOLDER,
        runtime_block=interaction_guide_block,
        section_title=interaction_guide_section_title,
        next_markers=("{{CURRENT_TURN_ACTION_CONTRACT_BLOCK}}", "统一解释规则：", "执行铁律：", "执行铁律:"),
    )
    rendered_prompt = _render_system_prompt_with_block(
        rendered_prompt,
        placeholder=USER_NICK_NAME_BLOCK_PLACEHOLDER,
        runtime_block=build_user_nick_name_message(
            user_nick_name=user_nick_name,
            conversation_messages=conversation_messages,
            nickname_safety_control=nickname_safety_control,
        ),
    )
    current_turn_action_contract = build_current_turn_action_card(
        action_policy_control,
        lead_capture_policy,
    ).strip()
    if "{{CURRENT_TURN_ACTION_CONTRACT_BLOCK}}" in rendered_prompt:
        rendered_prompt = rendered_prompt.replace(
            "{{CURRENT_TURN_ACTION_CONTRACT_BLOCK}}",
            current_turn_action_contract,
        )
    elif current_turn_action_contract:
        rendered_prompt = f"{rendered_prompt.rstrip()}\n\n{current_turn_action_contract}\n"
    return rendered_prompt


def _build_system_prompt_with_memory(
    *, 
    live_subjects: str,
    start_dialogue: str,
    locations: str,
    dialogues_flattened: List[str],
    qa: list,
    strict_qa: list,
    fallback_answers: list,
    picked_fallback: str,
    picked_need_rewrite: int,
    followup_history: str,
    followup_required_this_turn: bool,
    action_policy_control: Optional[Dict[str, Any]] = None,
    has_user_contact: bool,
    lead_capture_policy: Optional[Dict[str, Any]] = None,
    resistance_control: Dict[str, Any],
    competitor_precheck: Dict[str, Any],
    feature_topic: Dict[str, str],
    followup_feature_pool_json: Dict[str, Any],
    followup_feature_words: List[str],
    current_vehicle_context: Optional[Dict[str, Any]] = None,
    current_goods_context: Optional[Dict[str, Any]] = None,
    interaction_guide_context: Optional[Dict[str, Any]] = None,
    cache_dir: Optional[str | Path] = None,
    live_mode: Any = None,
    live_conversion: str = "",
    goods_info: Optional[List[Dict[str, Any]]] = None,
    location_dialogue_meta: Optional[List[Any]] = None,
    sell_point_doc: Optional[Dict[str, Any]] = None,
    user_nick_name: str,
    question: str = "",
    conversation_messages: Optional[List[Dict[str, Any]]] = None,
    system_prompt_override: Optional[str] = None,
    intent_classification: Optional[Dict[str, Any]] = None,
    **_: Any,
) -> str:
    """构建注入了业务记忆和控制信号的系统提示词。

    将各类业务数据和控制信号注入到系统提示词中，生成最终的系统提示词。
    如果提供了 system_prompt_override，则以该值作为基础 Prompt，继续注入运行时控制信号。

    参数：
        live_subjects: 直播项目名称
        start_dialogue: 开场白
        locations: 点位/位置信息
        dialogues_flattened: 循环话术列表
        qa: 普通 QA 库
        strict_qa: 严格匹配 QA 库
        fallback_answers: 兜底回答列表
        picked_fallback: 本轮选中的兜底回答
        picked_need_rewrite: 本轮选中的 need_rewrite 值
        followup_history: 历史是否已追问（"asked"/"not_asked"）
        followup_required_this_turn: 本轮是否需要追问（True/False）
        has_user_contact: 用户是否已留资（True/False）
        resistance_control: 抗性控制结果
        competitor_precheck: 竞品预判结果
        feature_topic: 追特征话题分类结果
        followup_feature_pool_json: 追特征候选词池（JSON）
        followup_feature_words: 追特征候选词列表
        user_nick_name: 用户昵称
        system_prompt_override: 自定义系统提示词（可选，覆盖默认 Prompt）

    返回：
        注入了业务记忆和控制信号的系统提示词
    """
    override = _norm_text(system_prompt_override)
    if override:
        logger.info("[prompts] Using system prompt override (length: %s)", len(override))
        return _inject_runtime_control_blocks(
            override,
            followup_history=followup_history,
            followup_required_this_turn=followup_required_this_turn,
            action_policy_control=action_policy_control or {},
            has_user_contact=has_user_contact,
            lead_capture_policy=lead_capture_policy or {},
            resistance_control=resistance_control,
            competitor_precheck=competitor_precheck,
            feature_topic=feature_topic or {},
            followup_feature_pool_json=followup_feature_pool_json or {},
            followup_feature_words=followup_feature_words or [],
            current_vehicle_context=current_vehicle_context or {},
            current_goods_context=current_goods_context or {},
            goods_info=goods_info or [],
            interaction_guide_context=interaction_guide_context or {},
            user_nick_name=user_nick_name,
            latest_user_text=question,
            conversation_messages=conversation_messages,
            intent_classification=intent_classification,
        )

    local_prompt = _build_local_unified_prompt_with_memory(
        live_subjects=live_subjects,
        start_dialogue=start_dialogue,
        locations=locations,
        dialogues_flattened=dialogues_flattened,
        qa=qa,
        strict_qa=strict_qa,
        fallback_answers=fallback_answers,
        picked_fallback=picked_fallback,
        picked_need_rewrite=picked_need_rewrite,
        cache_dir=cache_dir,
        lead_capture_policy=lead_capture_policy or {},
        sell_point_doc=sell_point_doc or {},
        live_mode=live_mode,
        live_conversion=live_conversion,
        goods_info=goods_info or [],
        location_dialogue_meta=location_dialogue_meta or [],
        current_goods_context=current_goods_context or {},
    )
    logger.warning("[prompts] system_prompt_override missing; using unified_prompt_agent_v2.unified_prompt_agent")
    return _inject_runtime_control_blocks(
        local_prompt,
        followup_history=followup_history,
        followup_required_this_turn=followup_required_this_turn,
        action_policy_control=action_policy_control or {},
        has_user_contact=has_user_contact,
        lead_capture_policy=lead_capture_policy or {},
        resistance_control=resistance_control,
        competitor_precheck=competitor_precheck,
        feature_topic=feature_topic or {},
        followup_feature_pool_json=followup_feature_pool_json or {},
        followup_feature_words=followup_feature_words or [],
        current_vehicle_context=current_vehicle_context or {},
        current_goods_context=current_goods_context or {},
        goods_info=goods_info or [],
        interaction_guide_context=interaction_guide_context or {},
        user_nick_name=user_nick_name,
        latest_user_text=question,
        conversation_messages=conversation_messages,
        intent_classification=intent_classification,
    )


def _build_local_unified_prompt_with_memory(
    *,
    live_subjects: str,
    start_dialogue: str,
    locations: str,
    dialogues_flattened: List[str],
    qa: list,
    strict_qa: list,
    fallback_answers: list,
    picked_fallback: str,
    picked_need_rewrite: int,
    cache_dir: Optional[str | Path] = None,
    lead_capture_policy: Optional[Dict[str, Any]] = None,
    sell_point_doc: Optional[Dict[str, Any]] = None,
    live_mode: Any = None,
    live_conversion: str = "",
    goods_info: Optional[List[Dict[str, Any]]] = None,
    location_dialogue_meta: Optional[List[Any]] = None,
    current_goods_context: Optional[Dict[str, Any]] = None,
) -> str:
    core_selling_points, sales_hooks, car_specs_description, cached_strategy_kb = _load_local_memory_assets(
        cache_dir=cache_dir,
        lead_capture_policy=lead_capture_policy or {},
        sell_point_doc=sell_point_doc or {},
    )
    strategy_knowledge_base = cached_strategy_kb or _build_strategy_knowledge_base(
        live_subjects=live_subjects,
        start_dialogue=start_dialogue,
        locations=locations,
        dialogues_flattened=dialogues_flattened,
        picked_fallback=picked_fallback,
        qa=qa,
        live_mode=live_mode,
        live_conversion=live_conversion,
        goods_info=goods_info or [],
        location_dialogue_meta=location_dialogue_meta or [],
        current_goods_context=current_goods_context or {},
    )
    if "互动话术" not in strategy_knowledge_base:
        strategy_knowledge_base["互动话术"] = _normalize_qa_items_for_strategy(qa)
    _merge_xfz_strategy_fields(
        strategy_knowledge_base,
        live_mode=live_mode,
        live_conversion=live_conversion,
        goods_info=goods_info or [],
        location_dialogue_meta=location_dialogue_meta or [],
        current_goods_context=current_goods_context or {},
    )
    strict_qa_items = strict_qa if isinstance(strict_qa, list) else []
    rendered = _replace_prompt_placeholders(
        LOCAL_UNIFIED_PROMPT_AGENT,
        strategy_knowledge_base=strategy_knowledge_base,
        core_selling_points=core_selling_points,
        sales_hooks=sales_hooks,
        strict_qa=strict_qa_items,
        car_specs_description=car_specs_description,
    )
    priority_fact_instruction = build_priority_fact_instruction(strategy_knowledge_base)
    return f"{rendered}\n\n{priority_fact_instruction}" if priority_fact_instruction else rendered


def _load_local_memory_assets(
    *,
    cache_dir: Optional[str | Path],
    lead_capture_policy: Dict[str, Any],
    sell_point_doc: Dict[str, Any],
) -> tuple[Any, Any, str, Dict[str, Any]]:
    core_selling_points = _extract_core_sell_points(sell_point_doc or {})
    sales_hooks: Any = []
    car_specs_description = ""
    cached_strategy_kb: Dict[str, Any] = {}

    if cache_dir:
        base = Path(cache_dir)
        if not core_selling_points:
            core_selling_points = _extract_core_sell_points(
                _load_list_field_doc(base / "sell_point.json", "result")
            )
        sales_hooks = _group_sales_hooks(
            _load_list_field_doc(base / "capital_retention_hook.json", "hooks")
        )
        compressed = _load_compressed_doc(base / "compressed.json")
        answer_knowledge = _load_optional_doc(base / "answer_knowledge.json")
        car_specs_description = _norm_text(compressed.get("car_specs_description"))
        cached_strategy_kb = _build_reply_strategy_kg_from_compressed(
            compressed,
            answer_knowledge,
        )

    if lead_capture_policy is not None and not bool((lead_capture_policy or {}).get("enabled")):
        sales_hooks = []

    return core_selling_points, sales_hooks, car_specs_description, cached_strategy_kb


def _normalize_qa_items_for_strategy(qa: list) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    if not isinstance(qa, list):
        return result
    for item in qa:
        if not isinstance(item, dict):
            continue
        question = _norm_text(item.get("question"))
        answer = _norm_text(item.get("answer"))
        if not (question or answer):
            continue
        result.append(
            {
                "问题": question,
                "回答": answer,
            }
        )
    return result


def _merge_xfz_strategy_fields(
    strategy: Dict[str, Any],
    *,
    live_mode: Any = None,
    live_conversion: str = "",
    goods_info: Optional[List[Dict[str, Any]]] = None,
    location_dialogue_meta: Optional[List[Any]] = None,
    current_goods_context: Optional[Dict[str, Any]] = None,
) -> None:
    live_mode_label = _normalize_live_mode_label(live_mode)
    live_conversion_text = _norm_text(live_conversion)
    goods_items = _normalize_goods_info_items(goods_info)
    if live_mode_label:
        strategy["直播模式"] = live_mode_label
    if live_conversion_text:
        strategy["转化方式"] = live_conversion_text
    if goods_items:
        strategy["商品详情"] = goods_items
    current_goods = _prompt_current_goods_context(current_goods_context)
    if current_goods.get("has_current_goods"):
        strategy["当前商品"] = current_goods



def _build_strategy_knowledge_base(
    *,
    live_subjects: str,
    start_dialogue: str,
    locations: str,
    dialogues_flattened: List[str],
    picked_fallback: str,
    qa: list,
    live_mode: Any = None,
    live_conversion: str = "",
    goods_info: Optional[List[Dict[str, Any]]] = None,
    location_dialogue_meta: Optional[List[Any]] = None,
    current_goods_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    # 小房子分支新增商品记忆，但不能因此丢掉原有循环话术证据。
    loop_dialogues = [_norm_text(item) for item in dialogues_flattened or [] if _norm_text(item)]
    strategy: Dict[str, Any] = {
        "直播主体": _norm_text(live_subjects),
        "开关播话术": _norm_text(start_dialogue),
        "循环话术": loop_dialogues,
        "点位列表": _norm_text(locations),
        "兜底话术": _norm_text(picked_fallback),
        "互动话术": _normalize_qa_items_for_strategy(qa),
    }
    _merge_xfz_strategy_fields(
        strategy,
        live_mode=live_mode,
        live_conversion=live_conversion,
        goods_info=goods_info,
        location_dialogue_meta=location_dialogue_meta,
        current_goods_context=current_goods_context,
    )
    return strategy


def _load_car_specs_description(cache_dir: Optional[str | Path]) -> str:
    """本地兜底 prompt 也尽量复用 compressed.json 中已经生成好的车型描述。"""
    if not cache_dir:
        return ""
    try:
        compressed_path = Path(cache_dir) / "compressed.json"
        data = load_cache_json(compressed_path)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return ""
    if not isinstance(data, dict):
        return ""
    return _norm_text(data.get("car_specs_description"))


def _build_empty_core_selling_points() -> Dict[str, List[str]]:
    return {
        "用车场景": [],
        "动力与续航": [],
        "智能配置": [],
        "购车成本": [],
        "安全与防护": [],
        "用车成本": [],
        "外观与内饰": [],
        "售后与服务": [],
        "品牌背书": [],
    }


def _build_empty_sales_hooks() -> List[Dict[str, List[str]]]:
    return [
        {
            "资料权益": [],
            "到店权益": [],
            "购车权益": [],
            "专属服务": [],
        }
    ]
