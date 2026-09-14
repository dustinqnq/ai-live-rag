from __future__ import annotations

"""汽车 no_location Prompt 组装模块：运行时记忆块与控制信号块注入。

本模块负责将业务记忆（QA/点位/话术等）和运行时控制信号注入到系统提示词中，
生成最终的系统提示词，供主模型使用。

这里故意单独拆文件，而不是在原汽车 prompts.py 中打很多条件分支，
是为了保证有点位话术的老链路保持原样。
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from ...prompts.unified_prompt_agent_v2_no_location import (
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


def _prompt_current_vehicle_context(current_vehicle_context: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """精简注入主 Prompt 的直播车型信号，避免暴露控制层诊断字段。"""
    vehicle = _norm_text((current_vehicle_context or {}).get("current_vehicle_name"))
    return {
        "has_current_vehicle": bool((current_vehicle_context or {}).get("has_current_vehicle") and vehicle),
        "current_vehicle_name": vehicle,
    }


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
        + "●conversion_action 是本轮唯一转化动作口径；不要自行替换入口名称。\n"
        + "●selected_channel.id=xiaofengche 时，必须表达右下角小风车并引导留下11位阿拉伯数字；允许说11位幸运数字/11位发财数字，但 reply 严禁出现‘联系方式’四字，严禁改写成‘留个联系方式/留下联系方式’；follow_host 只表达左上角关注主播/点点关注。\n"
        + "●小房子/小黄车属于商品下单入口，命中商品时引导下单对应x号链接；不能命中时只做通用入口引导。\n"
        + "●is_product_conversion=false 时表示当前不是商品入口；小风车是留资入口，最终 JSON 禁止输出 goods_id、goods_ids、matched_goods 等商品标识字段。\n"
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
        + "●action_policy_control 是本轮追问、留资、价值输出的动作事实源；完整执行矩阵只看7.2.1。\n"
        + "●未进入完成态且 action_intent=chat/cross_category_chat/competitor 时，本轮只能转化，必须执行 value_and_lead_capture，禁止追问；允许与上一轮连续转化。\n"
        + "●action_intent=product/price 时，只按 previous_action 交替：上一轮含转化则本轮追问，上一轮含追问则本轮转化；不得自行改写 required_action。\n"
        + "●action_intent=other 时（小模型已判定为辱骂/恶意攻击/违法违规等），必须直接输出 intent=其他、reply=空字符串，不得自行改判为闲聊、产品咨询或其他意图；这是最高优先级的意图锁定，高于大模型自身的意图判断。\n"
        + "●required_action 表示本轮主动作；followup_required/lead_capture_required/value_required 是对应校验位。\n"
        + "●first_turn=true 时首轮转化只能普通收口；首轮后 closing_speech_required=true 时必须逼单，false 时必须普通收口，不得自行切换；仍只使用当前 selected_channel 动作。\n"
        + "●followup_required=true 或 required_action 含 followup 时，reply 必须包含1句独立业务追问；value_and_followup 不能只输出价值陈述。\n"
        + "●留资型转化不得停在 selected_channel 动作：动作后必须紧接1个服务结果句，复用或同义承接最新用户消息的具体关注点，并说明顾问将提供的1至2项匹配内容；不同问题必须改变关注点与交付内容，禁止只写“详细介绍/给您方案/安排顾问”等泛化承诺。商品下单型转化不套用顾问服务结果。\n"
        + "●【本轮最终输出锁（生成 JSON 前最后执行）】required_action∈{followup,value_and_followup} 时，reply 最后一句必须是与本轮主题相关的独立业务问句；这两个纯追问动作且 lead_capture_required=false，禁止输出当前 selected_channel 的转化动作或任何小风车/小房子/小黄车/链接/下单/私信/关注收口。只有 required_action=lead_capture_and_followup 时，才允许在独立业务问句外另加1句当前 selected_channel 转化动作；不得因上一轮有 CTA 而把本轮纯追问改回转化。\n"
        + "●第11.6节 mode=disabled 只禁止特征词池追问，不得取消 action_policy_control 要求的普通业务追问。\n"
        + "●conversion_completed 或 ack_contact_only 为 true 时，按7.2.1已完成态执行：不再转化、不再追问，只做价值植入与服务/复购承接。\n"
        + "●completion_reply_style=service_contact 时，按“已留资确认 + 后续服务 + 可继续咨询”自然收口；product_repurchase 时，按“已下单确认 + 停止催单 + 可继续逛/复购”自然收口，禁止机械复述固定模板。\n"
        + "●point_detail_exempt=true 表示多车型单点细节缺车型，按7.2.1车型选择反问执行。\n"
        + "●compat_followup_signal 仅为历史字段兼容，不再表达旧追问窗口逻辑。\n"
    )


def build_resistance_control_message(resistance_control: Dict[str, Any]) -> str:
    """构建抗性控制块。"""
    payload = {
        "is_resistance": bool((resistance_control or {}).get("is_resistance", False)),
        "resistance_category": _norm_text((resistance_control or {}).get("category")) or "none",
    }
    return (
        "抗性当前的参数是：\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n决策规则：\n"
        + "●is_resistance=true：本轮存在抗性，禁止再次做抗性类别判断；只把 resistance_category 作为转化或服务承接的化解角度，不单独改变 action_policy_control.required_action\n"
        + "●is_resistance=false：本轮不启用抗性化解素材，按 action_policy_control 主分支执行\n"
        + "●外部抗性信号只覆盖化解角度，不覆盖追问或转化动作事实源\n"
    )


def build_followup_feature_control_message(
    *,
    feature_topic: Dict[str, Any],
    followup_feature_pool_json: Dict[str, Any],
    followup_feature_words: List[Any],
    current_vehicle_context: Optional[Dict[str, Any]] = None,
) -> str:
    """构建追特征外部词池控制块（注入主 Prompt 的 C1 参数）。"""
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
            _MAX_FEATURE_HINT_CHARS,
        ),
        "reason": strategy_reason,
    }
    payload = {
        "current_vehicle_context": _prompt_current_vehicle_context(current_vehicle_context),
        "feature_topic_result": _compact_feature_topic_result(feature_topic or {}),
        "followup_feature_strategy": followup_feature_strategy,
        "followup_feature_words": normalized_words,
    }
    return (
        "追特征外部控制参数是：\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n字段说明：\n"
        + "●followup_feature_strategy 只在7.3.1追问生成模块中生效；mode=disabled 时不做追特征追问。\n"
        + "●single_feature 只围绕 selected_feature 生成1句可答追问；generic_pool 只使用 followup_feature_words 前3个词。\n"
        + "●selected_feature_hint 只用于学习需求挖掘方向，禁止原文照抄。\n"
        + "●current_vehicle_context 是当前直播车型上下文信号，目标车型判定按4.5和11.7执行。\n"
        + "●feature_topic_result 表示用户当轮已提及的话题，追问时不要回问同类。\n"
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
    interaction_guide_context: Optional[Dict[str, Any]],
    user_nick_name: str,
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
    # 门店车型归属与回复策略块：source 命中（in_sale/not_in_sale/external）时非空；
    # 模板含占位符（第11章）时按占位符注入，空块也正确清空占位符；旧模板无占位符时追加到末尾。
    vehicle_match_block = build_vehicle_match_control_message(competitor_precheck)
    rendered_prompt = _render_system_prompt_with_block(
        rendered_prompt,
        placeholder=VEHICLE_MATCH_CONTEXT_BLOCK_PLACEHOLDER,
        runtime_block=vehicle_match_block,
    )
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
            ),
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
            user_nick_name=user_nick_name,
            conversation_messages=conversation_messages,
            nickname_safety_control=nickname_safety_control,
        ),
    )
    vehicle_reply_policy = (
        competitor_precheck.get("vehicle_reply_policy")
        if isinstance(competitor_precheck, dict)
        else None
    )
    current_turn_action_contract = build_current_turn_action_card(
        action_policy_control,
        lead_capture_policy,
        vehicle_reply_policy=vehicle_reply_policy,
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
    interaction_guide_context: Optional[Dict[str, Any]] = None,
    cache_dir: Optional[str | Path] = None,
    # 转化方式（如 xfz/小房子），注入到策略知识库供 Prompt 使用
    live_conversion: str = "",
    user_nick_name: str,
    conversation_messages: Optional[List[Dict[str, Any]]] = None,
    system_prompt_override: Optional[str] = None,
    sell_point_doc: Optional[Dict[str, Any]] = None,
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
            interaction_guide_context=interaction_guide_context or {},
            user_nick_name=user_nick_name,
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
        live_conversion=live_conversion,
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
        interaction_guide_context=interaction_guide_context or {},
        user_nick_name=user_nick_name,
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
    live_conversion: str = "",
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
        live_conversion=live_conversion,
    )
    if "互动话术" not in strategy_knowledge_base:
        strategy_knowledge_base["互动话术"] = _normalize_qa_items_for_strategy(qa)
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



def _build_strategy_knowledge_base(
    *,
    live_subjects: str,
    start_dialogue: str,
    locations: str,
    dialogues_flattened: List[str],
    picked_fallback: str,
    qa: list,
    live_conversion: str = "",
) -> Dict[str, Any]:
    # no_location 只移除点位能力，循环话术和互动话术仍然是可答性证据，不能丢。
    loop_dialogues = [_norm_text(item) for item in dialogues_flattened or [] if _norm_text(item)]
    strategy: Dict[str, Any] = {
        "直播主体": _norm_text(live_subjects),
        "开关播话术": _norm_text(start_dialogue),
        "循环话术": loop_dialogues,
        "点位列表": "",
        "兜底话术": _norm_text(picked_fallback),
        "互动话术": _normalize_qa_items_for_strategy(qa),
    }
    # 转化方式是可选扩展字段，仅在有值时注入策略知识库
    live_conversion_text = _norm_text(live_conversion)
    if live_conversion_text:
        strategy["转化方式"] = live_conversion_text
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
