from __future__ import annotations

"""通用行业小房子（xfz）商品链路专用 Prompt 组装层。

基于标准 Prompt 组装逻辑，适配小房子商品转化场景：
- 引入商品详情、点位话术元数据等商品链路专属字段
- 使用小房子专用的 unified_prompt_agent_v2_xfz 远端 Prompt
- 支持按 live_conversion 路由到不同的转化话术策略
"""

import json
import random
from typing import Any, Dict, List, Optional

from common.utils.nickname_safety_control import (
    build_live_nickname_prompt_message,
    compact_live_nickname_prompt_section,
)
from common.utils.live_interaction_context import (
    build_interaction_guide_prompt_message,
    render_interaction_guide_prompt_section,
)
from common.utils.goods_followup_policy import build_goods_followup_strategy

from ...prompts.unified_prompt_agent_v2_xfz import unified_prompt_agent as unified_prompt
from .common import (
    _norm_text,
    build_current_turn_action_card,
    build_intent_classification_control_message,
)
from .runtime_memory import render_runtime_memory_placeholders

FOLLOWUP_CONTROL_BLOCK_PLACEHOLDER = "{{FOLLOWUP_CONTROL_BLOCK}}"
LEAD_CONTACT_BLOCK_PLACEHOLDER = "{{LEAD_CONTACT_BLOCK}}"
LEAD_CAPTURE_POLICY_BLOCK_PLACEHOLDER = "{{LEAD_CAPTURE_POLICY_BLOCK}}"
RESISTANCE_CONTROL_BLOCK_PLACEHOLDER = "{{RESISTANCE_CONTROL_BLOCK}}"
EXTERNAL_OBJECT_CONTROL_BLOCK_PLACEHOLDER = "{{COMPETITOR_CONTROL_BLOCK}}"
FOLLOWUP_FEATURE_CONTROL_BLOCK_PLACEHOLDER = "{{FOLLOWUP_FEATURE_CONTROL_BLOCK}}"
USER_NICK_NAME_BLOCK_PLACEHOLDER = "{{USER_NICK_NAME_BLOCK}}"
INTERACTION_GUIDE_CONTEXT_BLOCK_PLACEHOLDER = "{{INTERACTION_GUIDE_CONTEXT_BLOCK}}"
# 小模型意图先验块（弱先验：主模型参考可改判）
INTENT_CLASSIFICATION_BLOCK_PLACEHOLDER = "{{INTENT_CLASSIFICATION_BLOCK}}"

_COMPETITOR_BRANCH_LABELS = {
    "none": "非竞品或未细分",
    "availability": "问竞品有没有",
    "comparison": "问竞品之间比较",
    "detail": "问竞品细节",
}
_MAX_EXTERNAL_NAME_ITEMS = 8
_MAX_EXTERNAL_NAME_CHARS = 24
_MAX_EXTERNAL_HINT_ITEMS = 6
_MAX_EXTERNAL_HINT_CHARS = 40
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


def _compact_text_list(
    values: Any,
    *,
    max_items: int,
    max_chars: int,
    prefer_short_items: bool = False,
) -> List[str]:
    if not isinstance(values, list) or max_items <= 0:
        return []
    primary: List[str] = []
    secondary: List[str] = []
    seen: set[str] = set()
    for item in values:
        raw = _normalize_prompt_value(item)
        if not raw:
            continue
        clipped = _clip_prompt_value(raw, max_chars)
        if not clipped or clipped in seen:
            continue
        seen.add(clipped)
        if prefer_short_items and len(raw) > max_chars:
            secondary.append(clipped)
        else:
            primary.append(clipped)
    result = primary + secondary if prefer_short_items else primary
    return result[:max_items]


def _compact_current_subject_context(current_subject_context: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    context = current_subject_context if isinstance(current_subject_context, dict) else {}
    current_subject_name = _normalize_prompt_value(context.get("current_subject_name"))
    has_current_subject = bool(context.get("has_current_subject")) and bool(current_subject_name)
    try:
        confidence = round(float(context.get("confidence") or 0.0), 2)
    except (TypeError, ValueError):
        confidence = 0.0
    return {
        "has_current_subject": has_current_subject,
        "current_subject_name": current_subject_name if has_current_subject else "",
        "source": _normalize_prompt_value(context.get("source")) or "none",
        "confidence": confidence,
    }


def _compact_feature_topic_result(feature_topic: Dict[str, Any]) -> Dict[str, str]:
    if not isinstance(feature_topic, dict):
        return {}
    payload: Dict[str, str] = {}
    big = _normalize_prompt_value(feature_topic.get("big"))
    small = _normalize_prompt_value(feature_topic.get("small"))
    if big:
        payload["big"] = big
    if small:
        payload["small"] = small
    return payload


def _build_followup_logic_selection(goods_followup_strategy: Dict[str, Any]) -> Dict[str, Any]:
    goods_mode = _norm_text((goods_followup_strategy or {}).get("mode"))
    goods_available = goods_mode in _GOODS_FOLLOWUP_MODES
    goods_topic_active = bool(_norm_text((goods_followup_strategy or {}).get("current_user_topic_type"))) or bool(
        (goods_followup_strategy or {}).get("scope_answered_by_current_question")
    )
    if goods_mode == "goods_pool":
        selected_logic = "goods"
        available_logic = ["goods", "general"]
        reason = "goods_pool_differentiator_followup"
        selection_rule = "goods_pool_uses_goods_differentiator_followup_without_link_choice"
    elif goods_available and goods_topic_active:
        selected_logic = "goods"
        available_logic = ["goods", "general"]
        reason = "single_goods_current_goods_topic"
        selection_rule = "single_goods_current_topic_uses_goods_followup"
    elif goods_available:
        selected_logic = random.choice(["goods", "general"])
        available_logic = ["goods", "general"]
        reason = "goods_and_general_available_randomized"
        selection_rule = "when_single_goods_available_random_between_goods_and_general"
    else:
        selected_logic = "general"
        available_logic = ["general"]
        reason = "goods_unavailable_use_general"
        selection_rule = "when_goods_unavailable_use_general"

    if selected_logic == "goods":
        priority = (goods_followup_strategy or {}).get("coupon_followup_priority")
        primary_direction = priority[0] if isinstance(priority, list) and priority else {}
        if goods_mode == "goods_pool":
            primary_question_type = "goods_pool_differentiator"
            primary_question_direction = (
                "对比多条商品详情，只追真实不同点；共同适用对象/刚回答过的维度不可追。"
                "差异只有金额或权益档位时，问价格预算或权益额度关注点；不得带链接编号或下单指令。"
            )
            required_template = "G1D"
            forbidden_option_scopes = [
                "current_answer_topic",
                "shared_applicable_scope",
                "link_number",
                "order_instruction",
                "business_feature_unrelated_to_goods",
            ]
        else:
            primary_question_type = _norm_text(
                primary_direction.get("type") if isinstance(primary_direction, dict) else ""
            )
            primary_question_direction = _norm_text(
                primary_direction.get("question_direction") if isinstance(primary_direction, dict) else ""
            )
            required_template = "G2"
            forbidden_option_scopes = ["current_answer_topic", "business_budget", "business_feature"]
        suppressed_followup_types = [
            _norm_text(item)
            for item in ((goods_followup_strategy or {}).get("suppressed_followup_types") or [])
            if _norm_text(item)
        ]
        execution_contract = {
            "followup_scope": "goods_only",
            "required_template": required_template,
            "primary_question_type": primary_question_type,
            "primary_question_direction": primary_question_direction,
            "current_user_topic_type": _norm_text(
                (goods_followup_strategy or {}).get("current_user_topic_type")
            ),
            "suppressed_followup_types": suppressed_followup_types,
            "scope_answered_by_current_question": bool(
                (goods_followup_strategy or {}).get("scope_answered_by_current_question")
            ),
            "all_options_must_match_selected_logic": True,
            "forbidden_option_scopes": forbidden_option_scopes,
        }
    else:
        execution_contract = {
            "followup_scope": "general_only",
            "required_template_by_intent": {"price": "C0", "product": "C1"},
            "all_options_must_match_selected_logic": True,
            "forbidden_option_scopes": ["goods", "coupon", "link", "order_decision"],
        }

    return {
        "selected_logic": selected_logic,
        "available_logic": available_logic,
        "goods_logic_available": goods_available,
        "general_logic_available": True,
        "selection_rule": selection_rule,
        "reason": reason,
        "execution_contract": execution_contract,
    }


def _format_qa_items(qa: List[Dict[str, Any]]) -> str:
    if not qa:
        return "无"
    lines: List[str] = []
    for idx, item in enumerate(qa, 1):
        if not isinstance(item, dict):
            continue
        question = _norm_text(item.get("question"))
        answer = _norm_text(item.get("answer"))
        lines.append(f"{idx}. 问: {question}\n答: {answer}")
    return "\n\n".join(lines) if lines else "无"


def _format_strict_qa_items(strict_qa: List[Dict[str, Any]]) -> str:
    if not strict_qa:
        return "无"
    lines: List[str] = []
    for idx, item in enumerate(strict_qa, 1):
        if not isinstance(item, dict):
            continue
        lines.append(
            f"{idx}. id: {_norm_text(item.get('id'))}\n"
            f"问题: {_norm_text(item.get('question'))}\n"
            f"答案: {_norm_text(item.get('answer'))}"
        )
    return "\n\n".join(lines) if lines else "无"


def _format_fallback_items(fallback_answers: List[Any]) -> str:
    if not fallback_answers:
        return "无"
    lines: List[str] = []
    for idx, item in enumerate(fallback_answers, 1):
        if isinstance(item, dict):
            content = _norm_text(item.get("content"))
        else:
            content = _norm_text(item)
        lines.append(f"{idx}. content: {content}")
    return "\n\n".join(lines) if lines else "无"


def _format_loop_dialogues(dialogues_flattened: List[Any]) -> str:
    if not dialogues_flattened:
        return "无"
    lines = [
        f"[{idx}] {_norm_text(item)}"
        for idx, item in enumerate(dialogues_flattened, 1)
        if _norm_text(item)
    ]
    return "\n".join(lines) if lines else "无"


def build_lead_contact_control_message(has_user_contact: bool) -> str:
    payload = {"has_user_contact": bool(has_user_contact)}
    return (
        "转化完成态参数：\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n规则：has_user_contact=true 时禁止再次索资/下单引导，只做服务承接；false 时按转化策略自然引导。\n"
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
        "转化模块策略参数：\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n执行规则：\n"
        + "●只有命中转化分支时，才允许追加转化动作。\n"
        + "●conversion_action 是本轮唯一转化动作口径，但它只约束入口名称；不要自行把小房子改成小风车/私信等其他入口，也不要因为有 conversion_action 就省略已命中商品对应的 x号链接。\n"
        + "●selected_channel.id=xiaofengche 时，必须表达右下角小风车并引导留下11位阿拉伯数字；允许说11位幸运数字/11位发财数字，但 reply 严禁出现‘联系方式’四字，严禁改写成‘留个联系方式/留下联系方式’；follow_host 只表达左上角关注主播/点点关注。\n"
        + "●小房子/小黄车属于商品下单入口；若本轮已唯一命中商品，收口必须写成对应 x号链接 的下单引导，不能只停在“点击右下角小房子下单商品”“当前链接”“对应商品”或“看看x号链接”这类泛化/弱化说法；只有未命中商品时才允许做通用入口引导。\n"
    )


def build_current_goods_context_message(current_goods_context: Optional[Dict[str, Any]]) -> str:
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
    return (
        "当前商品上下文参数：\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n规则：has_current_goods=true 时，用户问当前商品/这个券/怎么买优先使用 goods；若唯一命中 goods 中 1 个商品，最终 JSON 必须把该商品 goods_id 填入 `goods_id`，`goods_ids` 填仅包含该 goods_id 的数组；用户明确问x号链接时，以商品详情库 item_number 命中结果为准；prompt_matched_goods.unique_match=true 时，本轮商品答疑或转化收口必须绑定同一商品：若当前参数里 item_number 已给出就直接用；若 item_number 暂时为空但 goods_id 已唯一给出，必须去第12节商品详情里按同一个 goods_id 找回对应 item_number，再落成明确的 x号链接；只有核对后仍找不到 item_number，才允许退回“当前链接/对应链接”；unique_match=false 时禁止擅自编造编号。\n"
    )


def build_followup_control_message(
    followup_history: str,
    followup_required_this_turn: bool,
    action_policy_control: Optional[Dict[str, Any]] = None,
) -> str:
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
        "运行时动作策略参数：\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n字段说明：\n"
        + "●这是第11.1节动作控制结果；主分支执行顺序只看7.2.1，这里不重复改分支。\n"
        + "●action_policy_control.required_action 是本轮主动作；followup_required / lead_capture_required / value_required / lead_capture_available 是对应校验位，不得自行改写。\n"
        + "●conversion_completed / ack_contact_only / completion_reply_style 表示完成态承接信号；point_detail_exempt 表示特殊澄清信号；first_turn 表示首轮收口信号。\n"
        + "●first_turn=true 时首轮转化只能普通收口；首轮后 closing_speech_required=true 时必须按 closing_speech_style 对应切面逼单，false 时必须普通收口，style=none 时不得自行补逼单。逼单收口句必须含该切面的关键词：quota=名额/库存/限量/售罄，early_enjoyment=早买早享受/早点用/先享受，deadline=到期/截止/窗口/本月，exclusive=本场/直播间/专属/下场，benefit=抵/省/权益；不得用“先锁/先占”替代指定切面。previous_action / bypass_alternation 仅作运行时辅助信号，不覆盖 required_action。\n"
        + "●compat_followup_signal 仅为历史字段兼容，不再重建旧追问窗口。\n"
    )


def build_resistance_control_message(resistance_control: Dict[str, Any]) -> str:
    payload = {
        "is_resistance": bool((resistance_control or {}).get("is_resistance", False)),
        "resistance_category": _norm_text((resistance_control or {}).get("category")) or "none",
    }
    return (
        "抗性当前参数：\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n规则：is_resistance=true 时只作为转化或服务承接的化解角度，不单独改变 action_policy_control.required_action；false 时按主流程回复。\n"
    )


def build_external_object_control_message(
    external_object_context: Dict[str, Any],
    *,
    live_subjects: str = "",
    current_subject_context: Optional[Dict[str, Any]] = None,
) -> str:
    current_subject_name = _norm_text((current_subject_context or {}).get("current_subject_name"))
    current_main_subject = _norm_text((external_object_context or {}).get("current_main_subject"))
    live_subject_text = _norm_text(live_subjects)
    subject_anchor = current_main_subject or current_subject_name or live_subject_text
    return_anchor = f"咱们今天只聊{subject_anchor}" if subject_anchor else "咱们今天只聊当前直播主体"
    competitor_branch = _norm_text((external_object_context or {}).get("competitor_branch")) or "none"
    payload = {
        "inference_mode": _norm_text((external_object_context or {}).get("inference_mode")) or "prompt_owned_local_guard",
        "has_competitor_project": bool((external_object_context or {}).get("has_competitor_project", False)),
        "competitor_project_name": _norm_text((external_object_context or {}).get("competitor_project_name")),
        "force_competitor_intent": bool((external_object_context or {}).get("force_competitor_intent", False)),
        "competitor_branch": competitor_branch,
        "external_object_name": _norm_text((external_object_context or {}).get("external_object_name")),
        "external_object_relation": _norm_text((external_object_context or {}).get("external_object_relation")) or "none",
        "current_industry": _norm_text((external_object_context or {}).get("current_industry")),
        "current_main_subject": _norm_text((external_object_context or {}).get("current_main_subject")),
        "current_subject_aliases": _compact_text_list(
            (external_object_context or {}).get("current_subject_aliases"),
            max_items=_MAX_EXTERNAL_NAME_ITEMS,
            max_chars=_MAX_EXTERNAL_NAME_CHARS,
        ),
        "known_current_subject_names": _compact_text_list(
            (external_object_context or {}).get("known_current_subject_names"),
            max_items=_MAX_EXTERNAL_NAME_ITEMS,
            max_chars=_MAX_EXTERNAL_NAME_CHARS,
        ),
        "current_business_hints": _compact_text_list(
            (external_object_context or {}).get("current_business_hints"),
            max_items=_MAX_EXTERNAL_HINT_ITEMS,
            max_chars=_MAX_EXTERNAL_HINT_CHARS,
            prefer_short_items=True,
        ),
        "location_request_guard_hit": bool((external_object_context or {}).get("location_request_guard_hit", False)),
        "matched_location_object": _norm_text((external_object_context or {}).get("matched_location_object")),
    }
    return (
        "竞品/外部对象上下文参数：\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n规则：current_industry / current_main_subject / current_subject_aliases / known_current_subject_names / current_business_hints 仅作为主模型自行判断“当前主体 / 同行业竞品 / 跨行业对象 / 站外泛聊”的上下文线索，不代表外部已经完成最终竞品判定；其中 current_business_hints 只是压缩后的短线索，不是脚本全文。\n"
        + "●当前通用行业采用 `inference_mode=prompt_owned_local_guard`：主模型必须基于这些上下文参数自主完成竞品、跨品类与当前主体判断，不得机械依赖 has_competitor_project / force_competitor_intent 的默认值。\n"
        + "●location_request_guard_hit=true 或 matched_location_object 非空时，说明本地 guard 已识别为脚本内点位查看请求，主模型必须优先按点位候选处理，不得改判为竞品或跨品类。\n"
        + "●external_object_relation、competitor_project_name、has_competitor_project 在该模式下仅可作为主模型已完成判断后的结果字段参考；若这些字段为空或默认值，不表示外部对象不存在，主模型仍需结合用户评论自行判断。\n"
        + "●current_industry 来自缓存中保存的真实行业值或运行时轻量归纳，不需要再依据脚本重新判断行业；cross_industry_external 表示用户在问其他行业对象，不按竞品处理，应走跨品类边界承接；cross_category_chat 表示站外泛聊，也走跨品类闲聊兜底。\n"
        + "●当 route=competitor_fallback 时：竞品承接话术只能由 competitor_branch 决定，禁止再随机选择承接风格\n"
        + "●competitor_branch=availability：表示用户在问竞品有没有/卖不卖/做不做，首句用“这块我们直播间先不展开/您说的这个我们这边先不做”这类柔和边界承接收住，再回到当前直播主体\n"
        + "●competitor_branch=comparison：表示用户在问竞品之间比较，首句固定用“萝卜青菜各有所爱/各有各的好”这一类比较承接，再回到当前直播主体\n"
        + "●competitor_branch=detail：表示用户在问竞品细节，首句用“这块我们直播间先不展开/竞品细节这边先不细讲”这类柔和边界承接收住，再回到当前直播主体\n"
        + f"●回拉直播主题时必须表达出“{return_anchor}”这一层意思，并落1个当前直播主体能直接讲清楚的维度\n"
    )


def build_competitor_control_message(
    competitor_precheck: Dict[str, Any],
    *,
    live_subjects: str = "",
    current_subject_context: Optional[Dict[str, Any]] = None,
) -> str:
    return build_external_object_control_message(
        competitor_precheck,
        live_subjects=live_subjects,
        current_subject_context=current_subject_context,
    )


def build_followup_feature_control_message(
    *,
    feature_topic: Dict[str, Any],
    followup_feature_pool_json: Dict[str, Any],
    followup_feature_words: List[Any],
    current_subject_context: Optional[Dict[str, Any]] = None,
    goods_info: Optional[List[Dict[str, Any]]] = None,
    current_goods_context: Optional[Dict[str, Any]] = None,
    latest_user_text: str = "",
    conversation_messages: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """构建追特征/商品追问外部控制参数块，注入到主 Prompt 第 11.6 节。"""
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
    strategy_reason = _norm_text((feature_topic or {}).get("selected_feature_reason"))
    if followup_feature_mode == "single_feature":
        strategy_reason = strategy_reason or "mapped_and_answerable"
    elif followup_feature_mode == "generic_pool":
        strategy_reason = "generic_pool_ready"
    else:
        strategy_reason = strategy_reason or "insufficient_candidates"
    followup_feature_strategy = {
        "mode": followup_feature_mode,
        "selected_feature": _norm_text((feature_topic or {}).get("selected_feature")),
        "selected_feature_big": _norm_text((feature_topic or {}).get("selected_feature_big")),
        "selected_feature_hint": _clip_prompt_value(
            (feature_topic or {}).get("selected_feature_hint"),
            _MAX_EXTERNAL_HINT_CHARS,
        ),
        "reason": strategy_reason,
    }
    goods_followup_strategy = build_goods_followup_strategy(
        goods_info=goods_info or [],
        current_goods_context=current_goods_context or {},
        latest_user_text=latest_user_text,
        conversation_messages=conversation_messages,
    )
    payload = {
        "feature_topic_result": _compact_feature_topic_result(feature_topic or {}),
        "followup_feature_strategy": followup_feature_strategy,
        "followup_feature_words": normalized_words,
        "current_subject_context": _compact_current_subject_context(current_subject_context),
        "goods_followup_strategy": goods_followup_strategy,
        "followup_logic_selection": _build_followup_logic_selection(goods_followup_strategy),
    }
    return (
        "追特征/商品追问外部控制参数：\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n字段说明：\n"
        + "●这是第11.6节追问控制结果；主流程执行顺序只看7.2.1和7.3.1，这里不重复改路由。\n"
        + "●followup_logic_selection.selected_logic 是本轮唯一追问路由；只按 selected_logic 与 execution_contract 执行，禁止混用商品追问和通用追问。\n"
        + "●goods_followup_strategy 是商品链路候选与追问信号：mode=goods_pool 可做多商品真实差异追问，但禁止围绕 1号/2号生成选链接追问或下单指令；mode=single_goods_feature 时才可围绕 selected_goods、coupon_followup_priority、goods_feature_words 判断这张券是否适合；mode=disabled 表示商品追问不可用。\n"
        + "●followup_feature_strategy 仅供通用追问使用：mode=single_feature 时只围绕 selected_feature；mode=generic_pool 时只用 followup_feature_words 前3项；mode=disabled 表示特征词池关闭。\n"
        + "●feature_topic_result 表示用户当轮已提及的话题；selected_feature_hint 只作需求方向参考，禁止原文照抄。\n"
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


def _render_system_prompt_with_block(system_prompt_text: str, *, placeholder: str, runtime_block: str) -> str:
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
                next_markers=("11.6 ", "执行铁律：", "执行铁律:"),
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
        for marker in ("11.3 本轮抗性状态", "11.3 外部抗性控制", "执行铁律：", "执行铁律:"):
            if marker in system_prompt_text:
                return system_prompt_text.replace(marker, f"{section}{marker}", 1)
    return f"{system_prompt_text.rstrip()}\n\n{block}\n"


def inject_control_blocks_into_sub_prompt(
    sub_prompt: str,
    *,
    followup_history: str,
    followup_required_this_turn: bool,
    has_user_contact: bool,
    lead_capture_policy: Any = None,
    resistance_control: Any,
    external_object_context: Any,
    action_policy_control: Any = None,
    feature_topic: Any = None,
    followup_feature_pool_json: Any = None,
    followup_feature_words: Any = None,
    current_subject_context: Any = None,
    current_goods_context: Any = None,
    goods_info: Any = None,
    interaction_guide_context: Any = None,
    user_nick_name: str = "",
    latest_user_text: str = "",
    conversation_messages: Optional[List[Dict[str, Any]]] = None,
    nickname_safety_control: Optional[Dict[str, Any]] = None,
) -> str:
    result = _render_system_prompt_with_block(
        sub_prompt,
        placeholder=FOLLOWUP_CONTROL_BLOCK_PLACEHOLDER,
        runtime_block=build_followup_control_message(
            followup_history,
            followup_required_this_turn,
            action_policy_control=action_policy_control or {},
        ),
    )
    result = _render_system_prompt_with_block(
        result,
        placeholder=LEAD_CONTACT_BLOCK_PLACEHOLDER,
        runtime_block=build_lead_contact_control_message(has_user_contact),
    )
    result = _render_system_prompt_with_block(
        result,
        placeholder=LEAD_CAPTURE_POLICY_BLOCK_PLACEHOLDER,
        runtime_block=build_lead_capture_policy_message(lead_capture_policy),
    )
    result = _render_system_prompt_with_block(
        result,
        placeholder=RESISTANCE_CONTROL_BLOCK_PLACEHOLDER,
        runtime_block=build_resistance_control_message(resistance_control),
    )
    result = _render_system_prompt_with_block(
        result,
        placeholder=EXTERNAL_OBJECT_CONTROL_BLOCK_PLACEHOLDER,
        runtime_block=build_external_object_control_message(
            external_object_context,
            current_subject_context=current_subject_context or {},
        ),
    )
    result = _render_system_prompt_with_block(
        result,
        placeholder=FOLLOWUP_FEATURE_CONTROL_BLOCK_PLACEHOLDER,
            runtime_block=build_followup_feature_control_message(
                feature_topic=feature_topic or {},
                followup_feature_pool_json=followup_feature_pool_json or {},
                followup_feature_words=followup_feature_words or [],
                current_subject_context=current_subject_context or {},
                goods_info=goods_info or [],
                current_goods_context=current_goods_context or {},
                latest_user_text=latest_user_text,
                conversation_messages=conversation_messages,
            ),
        )
    result = _render_system_prompt_with_block(
        result,
        placeholder="{{CURRENT_GOODS_CONTEXT_BLOCK}}",
        runtime_block=build_current_goods_context_message(current_goods_context),
    )
    # 扣码上下文按整章渲染：未触发时连 11.7 章节标题一起删除。
    interaction_guide_block = build_interaction_guide_prompt_message(interaction_guide_context)
    interaction_guide_section_title = (
        "11.7 本轮直播互动扣码上下文"
        if "11.7 本轮直播互动扣码上下文" in result
        else "11.7 外部直播互动扣码上下文参数"
    )
    result = render_interaction_guide_prompt_section(
        result,
        placeholder=INTERACTION_GUIDE_CONTEXT_BLOCK_PLACEHOLDER,
        runtime_block=interaction_guide_block,
        section_title=interaction_guide_section_title,
        next_markers=("{{CURRENT_TURN_ACTION_CONTRACT_BLOCK}}", "执行铁律：", "执行铁律:"),
    )
    result = _render_system_prompt_with_block(
        result,
        placeholder=USER_NICK_NAME_BLOCK_PLACEHOLDER,
        runtime_block=build_user_nick_name_message(
            user_nick_name,
            conversation_messages=conversation_messages,
            nickname_safety_control=nickname_safety_control,
        ),
    )
    current_turn_action_contract = build_current_turn_action_card(
        action_policy_control,
        lead_capture_policy,
    ).strip()
    if "{{CURRENT_TURN_ACTION_CONTRACT_BLOCK}}" in result:
        result = result.replace(
            "{{CURRENT_TURN_ACTION_CONTRACT_BLOCK}}",
            current_turn_action_contract,
        )
    elif current_turn_action_contract:
        result = f"{result.rstrip()}\n\n{current_turn_action_contract}\n"
    return result


def _build_system_prompt_with_memory(
    *,
    live_subjects: str,
    start_dialogue: str,
    locations: str,
    dialogues_flattened: List[str],
    qa: List[Dict[str, Any]],
    strict_qa: List[Dict[str, Any]],
    fallback_answers: List[Any],
    picked_fallback: str,
    picked_need_rewrite: int,
    followup_history: str,
    followup_required_this_turn: bool,
    has_user_contact: bool,
    lead_capture_policy: Optional[Dict[str, Any]] = None,
    resistance_control: Dict[str, Any],
    external_object_context: Dict[str, Any],
    action_policy_control: Optional[Dict[str, Any]] = None,
    feature_topic: Optional[Dict[str, Any]] = None,
    followup_feature_pool_json: Optional[Dict[str, Any]] = None,
    followup_feature_words: Optional[List[Any]] = None,
    current_subject_context: Optional[Dict[str, Any]] = None,
    current_goods_context: Optional[Dict[str, Any]] = None,
    interaction_guide_context: Optional[Dict[str, Any]] = None,
    sell_point_doc: Optional[Dict[str, Any]] = None,
    live_mode: Any = None,
    live_conversion: str = "",
    goods_info: Optional[List[Dict[str, Any]]] = None,
    location_dialogue_meta: Optional[List[Any]] = None,
    user_nick_name: str = "",
    question: str = "",
    conversation_messages: Optional[List[Dict[str, Any]]] = None,
    nickname_safety_control: Optional[Dict[str, Any]] = None,
    cached_industry: str = "",
    system_prompt_override: Optional[str] = None,
    intent_classification: Optional[Dict[str, Any]] = None,
    **_: Any,
) -> str:
    override = _norm_text(system_prompt_override)
    base_prompt = override or unified_prompt
    rendered_prompt = render_runtime_memory_placeholders(
        base_prompt,
        live_subjects=live_subjects,
        start_dialogue=start_dialogue,
        locations=locations,
        dialogues_flattened=dialogues_flattened,
        qa=qa,
        strict_qa=strict_qa,
        picked_fallback=picked_fallback,
        sell_point_doc=sell_point_doc,
        disable_locations=False,
        live_mode=live_mode,
        live_conversion=live_conversion,
        goods_info=goods_info or [],
        location_dialogue_meta=location_dialogue_meta or [],
        current_goods_context=current_goods_context or {},
    )

    # 小模型意图先验块：弱先验，主模型参考可改判；仅非空时注入。
    intent_classification_block = build_intent_classification_control_message(intent_classification)
    if intent_classification_block:
        rendered_prompt = _render_system_prompt_with_block(
            rendered_prompt,
            placeholder=INTENT_CLASSIFICATION_BLOCK_PLACEHOLDER,
            runtime_block=intent_classification_block,
        )
    rendered_prompt = _render_system_prompt_with_block(
        rendered_prompt,
        placeholder=FOLLOWUP_CONTROL_BLOCK_PLACEHOLDER,
        runtime_block=build_followup_control_message(
            followup_history,
            followup_required_this_turn,
            action_policy_control=action_policy_control or {},
        ),
    )
    rendered_prompt = _render_system_prompt_with_block(
        rendered_prompt,
        placeholder=LEAD_CONTACT_BLOCK_PLACEHOLDER,
        runtime_block=build_lead_contact_control_message(has_user_contact),
    )
    rendered_prompt = _render_system_prompt_with_block(
        rendered_prompt,
        placeholder=LEAD_CAPTURE_POLICY_BLOCK_PLACEHOLDER,
        runtime_block=build_lead_capture_policy_message(lead_capture_policy),
    )
    rendered_prompt = _render_system_prompt_with_block(
        rendered_prompt,
        placeholder=RESISTANCE_CONTROL_BLOCK_PLACEHOLDER,
        runtime_block=build_resistance_control_message(resistance_control),
    )
    rendered_prompt = _render_system_prompt_with_block(
        rendered_prompt,
        placeholder=EXTERNAL_OBJECT_CONTROL_BLOCK_PLACEHOLDER,
        runtime_block=build_external_object_control_message(
            external_object_context,
            live_subjects=live_subjects,
            current_subject_context=current_subject_context or {},
        ),
    )
    rendered_prompt = _render_system_prompt_with_block(
        rendered_prompt,
        placeholder=FOLLOWUP_FEATURE_CONTROL_BLOCK_PLACEHOLDER,
        runtime_block=build_followup_feature_control_message(
            feature_topic=feature_topic or {},
            followup_feature_pool_json=followup_feature_pool_json or {},
            followup_feature_words=followup_feature_words or [],
            current_subject_context=current_subject_context or {},
            goods_info=goods_info or [],
            current_goods_context=current_goods_context or {},
            latest_user_text=question,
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
        next_markers=("{{CURRENT_TURN_ACTION_CONTRACT_BLOCK}}", "执行铁律：", "执行铁律:"),
    )
    rendered_prompt = _render_system_prompt_with_block(
        rendered_prompt,
        placeholder=USER_NICK_NAME_BLOCK_PLACEHOLDER,
        runtime_block=build_user_nick_name_message(
            user_nick_name,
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
