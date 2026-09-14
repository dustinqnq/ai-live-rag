from __future__ import annotations

"""地产 no_location Prompt 组装层：负责运行时记忆块与控制信号块注入。

本模块的核心职责是将运行时动态数据组装到系统提示词中：
1. 运行时记忆模块：项目信息、点位列表、QA 库、fallback 答案、循环话术
2. 追问控制块：告诉 LLM 本轮是否需要追问
3. 留资控制块：告诉 LLM 用户是否已留资
4. 抗性控制块：告诉 LLM 用户评论是否命中抗性及抗性类别
5. 竞品预判控制块：告诉 LLM 本轮是否强制走竞品意图
6. 追特征外部词池控制块：给出 C1 可用的 b/c/d 三个特征词

组装方式：通过占位符替换（如 {{FOLLOWUP_CONTROL_BLOCK}}）注入到主 Prompt 模板中。

与原 prompts.py 的关键区别是：这里会把点位能力固定描述为“关闭”，
从而让 no_location 项目使用独立提示词，不影响原地产点位分支。
"""

import json
from typing import Any, Dict, List, Optional

from ...prompts.unified_prompt_agent_v2_no_location import unified_prompt_agent as unified_prompt
from .common import (
    _norm_text,
    build_current_turn_action_card,
    build_intent_classification_control_message,
)
from common.utils.nickname_safety_control import (
    build_live_nickname_prompt_message,
    compact_live_nickname_prompt_section,
)
from common.utils.live_interaction_context import (
    build_interaction_guide_prompt_message,
    render_interaction_guide_prompt_section,
)

# 以下常量是主 Prompt 模板中的占位符，用于注入运行时控制信号
# 追问控制块占位符：在主 Prompt 中标记追问控制信号的注入位置
FOLLOWUP_CONTROL_BLOCK_PLACEHOLDER = "{{FOLLOWUP_CONTROL_BLOCK}}"
# 留资控制块占位符：在主 Prompt 中标记留资控制信号的注入位置
LEAD_CONTACT_BLOCK_PLACEHOLDER = "{{LEAD_CONTACT_BLOCK}}"
# 留资模块开关占位符：在主 Prompt 中标记留资渠道可用性与选中渠道
LEAD_CAPTURE_POLICY_BLOCK_PLACEHOLDER = "{{LEAD_CAPTURE_POLICY_BLOCK}}"
# 抗性控制块占位符：在主 Prompt 中标记抗性控制信号的注入位置
RESISTANCE_CONTROL_BLOCK_PLACEHOLDER = "{{RESISTANCE_CONTROL_BLOCK}}"
# 竞品预判控制块占位符：在主 Prompt 中标记竞品意图预判信号
COMPETITOR_CONTROL_BLOCK_PLACEHOLDER = "{{COMPETITOR_CONTROL_BLOCK}}"
# 追特征外部词池占位符：在主 Prompt 中标记 C1 的 b/c/d 外部参数
FOLLOWUP_FEATURE_CONTROL_BLOCK_PLACEHOLDER = "{{FOLLOWUP_FEATURE_CONTROL_BLOCK}}"
# 用户昵称参数块占位符：在主 Prompt 中标记 user_nick_name 注入位置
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
_MAX_FEATURE_HINT_CHARS = 40
_SELL_POINT_DIMENSIONS = ("配套价值", "户型价值", "社区价值", "区位价值")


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


def _format_qa_items(qa: List[Dict[str, Any]]) -> str:
    """将 QA 列表格式化为可读文本块。

    将每条 QA 格式化为：「序号. 问: xxx\n答: xxx」。
    """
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
    """将 strict_qa 列表格式化为可读文本块。

    strict_qa 是严格匹配的 QA 库，每条包含 id/问题/答案，
    格式化为：「序号. id: xxx\n问题: xxx\n答案: xxx」
    """
    if not strict_qa:
        return "无"
    lines: List[str] = []
    for idx, item in enumerate(strict_qa, 1):
        if not isinstance(item, dict):
            continue
        sid = _norm_text(item.get("id"))
        question = _norm_text(item.get("question"))
        answer = _norm_text(item.get("answer"))
        lines.append(f"{idx}. id: {sid}\n问题: {question}\n答案: {answer}")
    return "\n\n".join(lines) if lines else "无"


def _format_fallback_items(fallback_answers: List[Any]) -> str:
    """将 fallback 列表格式化为可读文本块。

    fallback_answers 是兜底回答列表，当 QA 库无匹配时使用。
    每条格式化为：「序号. content: xxx」。
    """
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
    """将循环话术按索引格式化，便于模型引用。

    dialogues_flattened 是展平后的循环话术列表，
    格式化为带索引的列表：「[1] xxx\n[2] xxx」，
    模型可以通过索引号引用特定话术。
    """
    if not dialogues_flattened:
        return "无"
    lines: List[str] = []
    for idx, item in enumerate(dialogues_flattened, 1):
        content = _norm_text(item)
        if not content:
            continue
        lines.append(f"[{idx}] {content}")
    return "\n".join(lines) if lines else "无"


def _replace_prompt_placeholders(
    prompt_template: str,
    *,
    strategy_knowledge_base: Any,
    core_selling_points: Any,
    sales_hooks: Any,
    strict_qa: Any,
) -> str:
    rendered = prompt_template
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
    rendered = rendered.replace("{{INDUSTRY_KNOWLEDGE_BLOCK}}", "")
    return rendered


def _build_strategy_knowledge_base(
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
) -> Dict[str, Any]:
    del locations, strict_qa, fallback_answers, picked_need_rewrite
    qa_items = []
    for item in qa or []:
        if not isinstance(item, dict):
            continue
        question = _norm_text(item.get("question") or item.get("问题"))
        answer = _norm_text(item.get("answer") or item.get("回答"))
        if question or answer:
            qa_items.append({"问题": question, "回答": answer})
    return {
        "直播主体": _norm_text(live_subjects),
        "开关播话术": _norm_text(start_dialogue),
        "循环话术": [
            _norm_text(item)
            for item in (dialogues_flattened or [])
            if _norm_text(item)
        ],
        "点位列表": [],
        "兜底话术": _norm_text(picked_fallback),
        "互动话术": qa_items,
    }


def _build_empty_core_selling_points() -> Dict[str, List[str]]:
    return {dimension: [] for dimension in _SELL_POINT_DIMENSIONS}


def _build_empty_sales_hooks() -> List[Dict[str, List[str]]]:
    return [
        {
            "资料权益": [],
            "到访权益": [],
            "成交权益": [],
            "价格优惠": [],
            "其他": [],
        }
    ]


def build_lead_contact_control_message(has_user_contact: bool) -> str:
    """构建留资控制块（注入主 Prompt 的留资控制信号）。

    告诉 LLM：
    - has_user_contact=true：用户已留资，禁止再次索资，只能做服务承接
    - has_user_contact=false：可按其他规则判断是否需要引导留资
    - 外部控制信号优先级高于 Prompt 中的文字规则
    """
    if not isinstance(has_user_contact, bool):
        raise ValueError("has_user_contact 必须是 bool")
    payload = {"has_user_contact": has_user_contact}
    return (
        "留资当前的参数是：\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n决策规则：\n"
        + "●has_user_contact=true：代表用户历史已留资/已私信，禁止再次索资，只能做服务承接\n"
        + "●has_user_contact=false：可按其他规则判断是否需要引导留资\n"
        + "●外部控制信号与其他文字规则冲突时，以外部控制信号为准\n"
    )


def build_lead_capture_policy_message(lead_capture_policy: Optional[Dict[str, Any]]) -> str:
    policy = lead_capture_policy if isinstance(lead_capture_policy, dict) else {}
    selected_channel = policy.get("selected_channel") if isinstance(policy.get("selected_channel"), dict) else {}
    payload = {
        "enabled": bool(policy.get("enabled", False)),
        "conversion_action": _norm_text(policy.get("conversion_action")),
        "selected_channel": {
            "id": _norm_text(selected_channel.get("id")),
            "label": _norm_text(selected_channel.get("label")),
        } if selected_channel else {},
    }
    return (
        "留资模块策略参数是：\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n执行规则：\n"
        + "●只有命中留资分支时，才允许引导留资。\n"
        + "●引导留资时，只能使用 selected_channel.label 对应的渠道说法，不得自行改用其他渠道。\n"
        + "●若 selected_channel.id=follow_host，只能使用“关注主播/点点关注”类说法。\n"
        + "●selected_channel.id=xiaofengche 时，必须表达右下角小风车并引导留下11位阿拉伯数字；允许说11位幸运数字/11位发财数字，但 reply 严禁出现‘联系方式’四字，严禁改写成‘留个联系方式/留下联系方式’。\n"
        + "●小风车是留资入口，不是商品入口；最终 JSON 禁止输出 goods_id、goods_ids、matched_goods 等商品标识字段。\n"
        + "●enabled=false 时，本轮禁止引导留资，只能正常答疑、追问或服务承接。\n"
    )


def build_followup_control_message(
    followup_history: str,
    followup_required_this_turn: bool,
    action_policy_control: Optional[Dict[str, Any]] = None,
) -> str:
    """构建动作策略控制块，兼容旧 followup 字段注入位置。"""
    if followup_history not in {"asked", "not_asked"}:
        raise ValueError("followup_history 必须是 'asked' 或 'not_asked'")
    if not isinstance(followup_required_this_turn, bool):
        raise ValueError("followup_required_this_turn 必须是 bool")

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
            "followup_required_this_turn": followup_required_this_turn,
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
        + "●closing_speech_required=true 时，本轮转化必须使用逼单句，不得退化为普通引导转化；仍只使用当前 selected_channel 动作。\n"
        + "●action_intent=competitor 且 lead_capture_required=true 时，竞品结论/边界说明后必须补当前 selected_channel 转化动作；服务承接不能替代留资动作。\n"
        + "●followup_required=true 或 required_action 含 followup 时，reply 必须包含1句独立业务追问；value_and_followup 不能只输出价值陈述。\n"
        + "●第11.6节 mode=disabled 只禁止特征词池追问，不得取消 action_policy_control 要求的普通业务追问。\n"
        + "●conversion_completed 或 ack_contact_only 为 true 时，按7.2.1已完成态执行：不再转化、不再追问，只做价值植入与服务/复购承接。\n"
        + "●completion_reply_style=service_contact 时，按“已留资确认 + 后续服务 + 可继续咨询”自然收口；product_repurchase 时，按“已下单确认 + 停止催单 + 可继续逛/复购”自然收口，禁止机械复述固定模板。\n"
        + "●compat_followup_signal 仅为历史字段兼容，不再表达旧追问窗口逻辑。\n"
    )


def build_resistance_control_message(resistance_control: Dict[str, Any]) -> str:
    """构建抗性控制块（注入主 Prompt 的抗性控制信号）。

    告诉 LLM：
    - is_resistance=true：本轮存在抗性，只把 resistance_category 作为转化或服务承接的化解角度
    - is_resistance=false：本轮不启用抗性化解素材，按 action_policy_control 主分支执行
    - 外部抗性信号只覆盖化解角度，不覆盖追问或转化动作事实源
    """
    if not isinstance(resistance_control, dict):
        raise ValueError("resistance_control 必须是 dict")

    payload = {
        "is_resistance": bool(resistance_control.get("is_resistance", False)),
        "resistance_category": _norm_text(resistance_control.get("category")) or "none",
    }
    return (
        "抗性当前的参数是：\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n决策规则：\n"
        + "●is_resistance=true：本轮存在抗性，禁止再次做抗性类别判断；只把 resistance_category 作为转化或服务承接的化解角度，不单独改变 action_policy_control.required_action\n"
        + "●is_resistance=false：本轮不启用抗性化解素材，按 action_policy_control 主分支执行\n"
        + "●外部抗性信号只覆盖化解角度，不覆盖追问或转化动作事实源\n"
    )


def build_competitor_control_message(
    competitor_precheck: Dict[str, Any],
    *,
    live_subjects: str = "",
) -> str:
    """构建竞品预判控制块（注入主 Prompt 的竞品意图强制信号）。"""
    if not isinstance(competitor_precheck, dict):
        raise ValueError("competitor_precheck 必须是 dict")

    current_subject = _norm_text(live_subjects)
    return_anchor = f"咱们今天只聊{current_subject}" if current_subject else "咱们今天只聊当前这个项目"
    competitor_branch = _norm_text(competitor_precheck.get("competitor_branch")) or "none"
    payload = {
        "has_competitor_project": bool(competitor_precheck.get("has_competitor_project", False)),
        "competitor_project_name": _norm_text(competitor_precheck.get("competitor_project_name")),
        "force_competitor_intent": bool(competitor_precheck.get("force_competitor_intent", False)),
        "competitor_branch": competitor_branch,
    }
    return (
        "竞品预判当前参数是：\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n决策规则：\n"
        + "●force_competitor_intent=true：本轮意图必须按“竞品咨询”处理，仅允许在 competitor_normal / competitor_fallback 中路由\n"
        + "●force_competitor_intent=false：按主 Prompt 原有意图规则判断\n"
        + "●外部竞品信号与其他文字规则冲突时，以外部竞品信号为准\n"
        + "●当 route=competitor_fallback 时：竞品承接话术只能由 competitor_branch 决定，禁止再随机选择承接风格\n"
        + "●competitor_branch=availability：表示用户在问竞品有没有/卖不卖/做不做，首句用“这块我们直播间先不展开/您说的这个我们这边先不做”这类柔和边界承接收住，再回到当前直播项目\n"
        + "●competitor_branch=comparison：表示用户在问竞品之间比较，首句固定用“萝卜青菜各有所爱/各有各的好”这一类比较承接，再回到当前直播项目\n"
        + "●competitor_branch=detail：表示用户在问竞品细节，首句用“这块我们直播间先不展开/竞品细节这边先不细讲”这类柔和边界承接收住，再回到当前直播项目\n"
        + f"●回拉直播主题时必须表达出“{return_anchor}”这一层意思，并落1个当前项目能直接讲清楚的维度\n"
    )


def build_followup_feature_control_message(
    *,
    feature_topic: Dict[str, Any],
    followup_feature_pool_json: Dict[str, Any],
    followup_feature_words: List[Any],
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
        "feature_topic_result": _compact_feature_topic_result(feature_topic or {}),
        "followup_feature_strategy": followup_feature_strategy,
        "followup_feature_words": normalized_words,
    }
    return (
        "追特征外部控制参数是：\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n决策规则：\n"
        + "●当 followup_feature_strategy.mode=\"single_feature\" 时：本轮追特征优先走“单独追某个价值点”分支，且只能围绕 selected_feature 生成1句可答追问，禁止改回 C1 三选一\n"
        + "●当 followup_feature_strategy 给出 selected_feature_hint 时：它只用于学习需求挖掘方向和句式风格，禁止原文照抄\n"
        + "●当 followup_feature_strategy.mode=\"generic_pool\" 时：本轮追特征只能走 C1 三选一模板\n"
        + "●当 followup_feature_strategy.mode=\"disabled\" 时：本轮禁止执行追特征追问\n"
        + "●当 followup_feature_words 满3个时：追特征必须只使用前3个词作为候选，不允许自行从 core_selling_points 重新抽词\n"
        + "●当 followup_feature_words 不足3个时：本轮禁止使用 C1 追特征模板，不得臆造 {b}/{c}/{d}\n"
        + "●若 feature_topic_result 给出 small/big，说明该类已被用户当轮提及；外部词池已做排除，禁止再回问同类\n"
        + "●外部控制信号与其他规则冲突时，以外部控制信号为准\n"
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
    """将运行时控制块注入到系统提示词中。

    注入策略：
    1. 如果系统提示词中存在对应的占位符（如 {{FOLLOWUP_CONTROL_BLOCK}}），
       则用运行时控制块替换该占位符
    2. 留资模块策略如果缺少占位符，优先补进第11节，避免追加到 Prompt 末尾
    3. 其他控制块如果不存在占位符，则将控制块追加到系统提示词末尾
    """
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
    competitor_precheck: Dict[str, Any],
    action_policy_control: Optional[Dict[str, Any]] = None,
    feature_topic: Optional[Dict[str, Any]] = None,
    followup_feature_pool_json: Optional[Dict[str, Any]] = None,
    followup_feature_words: Optional[List[Any]] = None,
    interaction_guide_context: Optional[Dict[str, Any]] = None,
    user_nick_name: str = "",
    conversation_messages: Optional[List[Dict[str, Any]]] = None,
    nickname_safety_control: Optional[Dict[str, Any]] = None,
    system_prompt_override: Optional[str] = None,
    intent_classification: Optional[Dict[str, Any]] = None,
    **_: Any,
) -> str:
    """组合最终系统 Prompt：业务记忆 + 追问/留资/抗性/竞品/追特征外部词池控制。

    组装流程：
    1. 确定基础 Prompt：优先使用 system_prompt_override（如果提供），否则使用 unified_prompt
    2. 注入运行时记忆模块：替换 {{strategy_knowledge_base}} / {{core_selling_points}} / {{sales_hooks}} / {{strict_qa}}
    3. 注入追问控制块：通过 {{FOLLOWUP_CONTROL_BLOCK}} 占位符替换或追加
    4. 注入留资控制块：通过 {{LEAD_CONTACT_BLOCK}} 占位符替换或追加
    5. 注入抗性控制块：通过 {{RESISTANCE_CONTROL_BLOCK}} 占位符替换或追加
    6. 注入竞品预判控制块：通过 {{COMPETITOR_CONTROL_BLOCK}} 占位符替换或追加
    7. 注入追特征外部词池控制块：通过 {{FOLLOWUP_FEATURE_CONTROL_BLOCK}} 占位符替换或追加
    8. 注入用户昵称参数块：通过 {{USER_NICK_NAME_BLOCK}} 占位符替换或追加

    注意：如果使用了 system_prompt_override，则跳过运行时记忆模块注入
    （因为自定义 Prompt 可能不需要标准记忆格式）。
    """
    override = _norm_text(system_prompt_override)
    base_prompt = override or unified_prompt

    rendered_prompt = base_prompt
    if not override:
        strategy_knowledge_base = _build_strategy_knowledge_base(
            live_subjects=live_subjects,
            start_dialogue=start_dialogue,
            locations=locations,
            dialogues_flattened=dialogues_flattened,
            qa=qa,
            strict_qa=strict_qa,
            fallback_answers=fallback_answers,
            picked_fallback=picked_fallback,
            picked_need_rewrite=picked_need_rewrite,
        )
        rendered_prompt = _replace_prompt_placeholders(
            rendered_prompt,
            strategy_knowledge_base=strategy_knowledge_base,
            core_selling_points=_build_empty_core_selling_points(),
            sales_hooks=_build_empty_sales_hooks(),
            strict_qa=strict_qa if isinstance(strict_qa, list) else [],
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
            followup_history=followup_history,
            followup_required_this_turn=followup_required_this_turn,
            action_policy_control=action_policy_control or {},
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
    rendered_prompt = _render_system_prompt_with_block(
        rendered_prompt,
        placeholder=COMPETITOR_CONTROL_BLOCK_PLACEHOLDER,
        runtime_block=build_competitor_control_message(
            competitor_precheck=competitor_precheck,
            live_subjects=live_subjects,
        ),
    )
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
