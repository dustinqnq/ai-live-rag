import json
from typing import Any, Dict, Optional

from common.utils.unified_reply_common import (
    _build_llm_metrics,
    _get_message_content,
    _norm_text,
    _normalize_unified_result,
    _parse_json_response,
    _response_model,
)


CURRENT_TURN_ACTION_CARD_START = "### 11.8 本轮执行契约"
CURRENT_TURN_ACTION_CARD_END = "### 11.8 本轮执行契约结束"

_LEAD_CAPTURE_ACTIONS = {
    "lead_capture",
    "lead_capture_and_followup",
    "value_and_lead_capture",
}
_FOLLOWUP_ACTIONS = {
    "followup",
    "lead_capture_and_followup",
    "value_and_followup",
}


def build_current_turn_action_card(
    action_policy_control: Optional[Dict[str, Any]],
    lead_capture_policy: Optional[Dict[str, Any]],
) -> str:
    action_policy = action_policy_control if isinstance(action_policy_control, dict) else {}
    required_action = _norm_text(action_policy.get("required_action"))
    if not required_action:
        return ""

    completion_state = bool(
        action_policy.get("conversion_completed")
        or action_policy.get("ack_contact_only")
        or required_action == "ack_contact_only"
    )
    lead_capture_required = bool(
        not completion_state and required_action in _LEAD_CAPTURE_ACTIONS
    )
    followup_required = bool(
        not completion_state and required_action in _FOLLOWUP_ACTIONS
    )
    value_required = bool(action_policy.get("value_required"))
    is_product_conversion_flow = bool(action_policy.get("is_product_conversion_flow"))
    service_outcome_required = bool(
        lead_capture_required and not is_product_conversion_flow
    )

    contract: Dict[str, Any] = {
        "required_action": required_action,
        "lead_capture_required": lead_capture_required,
        "followup_required": followup_required,
        "value_required": value_required,
        "completion_state": completion_state,
        "service_outcome_required": service_outcome_required,
    }
    lead_policy = lead_capture_policy if isinstance(lead_capture_policy, dict) else {}
    selected_channel = (
        lead_policy.get("selected_channel")
        if isinstance(lead_policy.get("selected_channel"), dict)
        else {}
    )
    conversion_action = _norm_text(lead_policy.get("conversion_action"))
    conversion_label = _norm_text(lead_policy.get("conversion_label")) or _norm_text(
        selected_channel.get("label")
    )
    if lead_capture_required:
        contract["conversion_action"] = conversion_action or (
            f"按{conversion_label}入口操作" if conversion_label else "按当前转化入口操作"
        )
        contract["closing_speech_required"] = bool(
            action_policy.get("closing_speech_required")
        )
        contract["closing_speech_style"] = (
            _norm_text(action_policy.get("closing_speech_style")) or "none"
        )

    service_outcome_rule = ""
    if service_outcome_required:
        service_outcome_rule = (
            "conversion_action 后必须紧接1个服务结果句，复用或同义承接最新用户消息的具体关注点，"
            "并说明顾问将提供1至2项匹配内容；预算关注可承接价格、付款或优惠，户型、面积、区位或配套关注可承接对应项目明细。"
            "这些只是选材方向，不得固定照抄；禁止用‘详细介绍’‘给您方案’‘安排顾问’等泛化承诺代替。"
        )

    if completion_state:
        action_rule = "禁止再次转化和业务追问，只做已完成确认与后续服务承接。"
    elif lead_capture_required and followup_required:
        action_rule = (
            "输出且只输出1句相关业务追问，并执行 conversion_action；两种动作都必须出现，不能互相替代。"
            + service_outcome_rule
        )
    elif lead_capture_required:
        action_rule = (
            "必须执行 conversion_action；禁止追加业务问句，reply 中不得出现问号。"
            + service_outcome_rule
        )
    elif followup_required:
        action_rule = (
            "输出且只输出1句相关业务追问；reply 必须以该问句收尾，最后一个字符必须是‘？’。"
            "禁止任何转化或索资动作。"
        )
    else:
        action_rule = "禁止自行增加转化动作或业务追问。"

    value_rule = ""
    if value_required:
        value_rule = (
            "若正文命中正常可答分支，必须在执行动作前完成与最新问题相关且不重复历史的价值表达；"
            "项目名称、身份、介绍或怎么样等泛问，回答名称或身份后必须从当前项目证据补1个具体价值点。"
            "面积、户型、价格、配套有无、规则或有效期等精确事实问，准确完整的新事实本身可以满足价值条件，"
            "不得从参数自行推导居住体验、投资结论或购买建议。只承诺发送资料、价格或项目信息不算价值表达。"
        )

    execution_rule = (
        "先按前文可答性、事实边界和路由规则回答最新问题；命中 fallback 时只执行对应兜底正文，"
        "不得因为 value_required 强行补充无证据事实或价值结论。"
        + value_rule
        + "正文完成后只执行以下本轮动作："
        + action_rule
    )

    return (
        f"\n{CURRENT_TURN_ACTION_CARD_START}\n"
        + json.dumps(contract, ensure_ascii=False, separators=(",", ":"))
        + "\n执行规则："
        + execution_rule
        + "\n本契约是第11.1、11.2和11.2.1节运行时数据的本轮归一结果；历史 assistant 中的问句或转化动作不能覆盖它。直接生成满足本契约的唯一 JSON，不执行二次生成。\n"
        + f"{CURRENT_TURN_ACTION_CARD_END}\n"
    )


def build_intent_classification_control_message(
    intent_classification: Optional[Dict[str, Any]] = None,
) -> str:
    """构建小模型意图先验控制块（弱先验）。

    小模型意图分类结果只作为"高置信参考"注入主模型：
    - 主模型可以参考小模型判出的类别，但绝不能照抄，最终 intent 以第4节独立判定为准；
    - 小模型能力有限，若最新评论原文出现更强信号（价格词/点位动作/竞品名等），
      主模型必须改判；
    - 本块不含"其他"硬锁与竞品强锁——那两类由第11.1节 action_intent 与
      第11.4节 force_competitor_intent 单独承担，本块只表达弱先验。
    """
    intent = _norm_text(
        (intent_classification or {}).get("intent")
        if isinstance(intent_classification, dict)
        else ""
    )
    if not intent:
        return ""
    payload = {
        "small_model_intent": intent,
        "parse_success": bool(
            (intent_classification or {}).get("parse_success")
            if isinstance(intent_classification, dict)
            else False
        ),
    }
    return (
        "小模型意图先验参数是：\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n决策规则：\n"
        + "●small_model_intent 是小模型初步判定的意图类别，仅作高置信参考，不是最终裁决；主模型必须基于最新用户评论原文独立判断最终 intent，可以参考但绝对不能照抄。\n"
        + "●改判触发（强制）：当最新评论原文出现比小模型类别更强的信号时，主模型必须改判——例如小模型判「产品咨询」但原文含价格词（多少钱/落地价/首付）应改判「价格咨询」，含外部项目/品牌名应改判「竞品咨询」，含辱骂/违规词应改判「其他」。\n"
        + "●默认采信：当原文没有出现上述更强信号时，可默认采信 small_model_intent 作为意图起点，但仍需完成第4节的可答性与意图判定流程。\n"
        + "●竞品咨询与其他的权威判定不走本块：竞品以第11.4节 force_competitor_intent 为准，其他以第11.1节 action_intent=other 与第4.3合规红线为准。\n"
    )


__all__ = [
    "_build_llm_metrics",
    "_get_message_content",
    "_norm_text",
    "_normalize_unified_result",
    "_parse_json_response",
    "_response_model",
    "CURRENT_TURN_ACTION_CARD_START",
    "CURRENT_TURN_ACTION_CARD_END",
    "build_current_turn_action_card",
    "build_intent_classification_control_message",
]
