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
from ...vehicle_catalog import render_store_price_scope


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
    vehicle_reply_policy: Optional[Dict[str, Any]] = None,
) -> str:
    action_policy = action_policy_control if isinstance(action_policy_control, dict) else {}
    vehicle_policy = vehicle_reply_policy if isinstance(vehicle_reply_policy, dict) else {}
    source = _norm_text(vehicle_policy.get("source"))
    required_action = _norm_text(action_policy.get("required_action"))
    if not required_action:
        return ""

    completion_state = bool(
        action_policy.get("conversion_completed")
        or action_policy.get("ack_contact_only")
        or required_action == "ack_contact_only"
    )
    lead_capture_required = bool(
        not completion_state
        and required_action in _LEAD_CAPTURE_ACTIONS
    )
    followup_required = bool(
        not completion_state
        and required_action in _FOLLOWUP_ACTIONS
    )
    value_required = bool(action_policy.get("value_required"))
    is_product_conversion_flow = bool(action_policy.get("is_product_conversion_flow"))
    qa_answerable = bool(
        source in {"in_sale", "not_in_sale"}
        and vehicle_policy.get("qa_answerable")
    )
    return_to_live = vehicle_policy.get("return_to_live_subject")
    return_to_live = return_to_live if isinstance(return_to_live, dict) else {}
    return_to_live_subject = _norm_text(return_to_live.get("series_name"))
    service_outcome_required = bool(
        lead_capture_required
        and not is_product_conversion_flow
    )

    contract: Dict[str, Any] = {
        "required_action": required_action,
        "lead_capture_required": lead_capture_required,
        "followup_required": followup_required,
        "value_required": value_required,
        "completion_state": completion_state,
        "service_outcome_required": service_outcome_required,
        "qa_answerable": qa_answerable,
    }
    if qa_answerable and return_to_live_subject:
        contract["return_to_live_required"] = True
        contract["return_to_live_subject"] = return_to_live_subject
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
    resolved_conversion_action = conversion_action or (
        f"按{conversion_label}入口操作" if conversion_label else "按当前转化入口操作"
    )
    if lead_capture_required:
        contract["conversion_action"] = resolved_conversion_action
        contract["closing_speech_required"] = bool(action_policy.get("closing_speech_required"))
        contract["closing_speech_style"] = _norm_text(action_policy.get("closing_speech_style")) or "none"

    service_outcome_rule = ""
    if service_outcome_required:
        service_outcome_rule = (
            "conversion_action 之后必须紧接1个服务结果句，说明顾问将围绕最新一条用户消息中的具体关注点提供什么；"
            "服务结果必须复用或同义承接该关注点，并给出1至2项匹配的交付内容。"
            "例如价格关注可承接版本、优惠或落地价，续航/里程/用途关注可承接适配版本、续航配置或用车方案；"
            "这些仅是选材方向，不得固定照抄。禁止只输出 conversion_action，禁止用“详细介绍”“给您方案”“安排顾问”这类未绑定本轮需求的泛化承诺代替。"
        )

    route_rule = (
        "正文路由必须先二选一。A正常正文：只有最新问题命中同粒度证据时才能进入。B兜底正文：未命中同粒度证据时必须进入对应 fallback。"
        "对于‘后排坐三个成年人挤不挤’，只有证据原文明确同时表达‘三个成年人/三人’及对应的不挤或拥挤结论才属于A；"
        "‘超大空间’、‘后排坐人不压抑’、‘一家人出行’、轴距、整车车宽和座位数都没有回答三个成年人的具体乘坐结论，全部只能判 answerability=none 并进入B。"
        "对于‘能放几个某尺寸物品’，只有证据原文明确给出该尺寸物品的数量才属于A；行李舱容积和泛化装载描述只能进入B。"
        "route 只决定正文走A或B，不能改写本契约的 required_action。"
    )

    value_rule = ""
    if value_required:
        value_rule = (
            "先按第7.3.2节在 reply 正文中完成与最新问题相关且不重复历史的价值表达；"
            "品牌、车型身份、介绍或怎么样等泛问，回答名称或身份后必须从当前主体证据补1个具体卖点；"
            "只回答名称、身份或官方直播间，或者只承诺顾问发送品牌背景、在售版本、配置、报价、权益和门店信息，均不算完成价值表达。"
            "参数、金额、配置有无、规则、有效期等精确事实问，准确完整的新事实本身可满足价值条件，不再强加无证据的体验或购买结论。"
        )

    if completion_state:
        action_rule = "只做已完成确认和后续服务承接；禁止再次转化，禁止业务追问。"
    elif lead_capture_required and followup_required:
        action_rule = (
            "输出且只输出1句业务追问，并执行 conversion_action；"
            "两种动作都必须出现，不得用其中一种替代另一种。"
            + service_outcome_rule
        )
    elif lead_capture_required:
        action_rule = (
            "必须执行 conversion_action；禁止追加业务问句，reply 中不得出现问号。"
            + service_outcome_rule
        )
    elif followup_required:
        action_rule = (
            "输出且只输出1句相关业务追问；reply 必须以该问句收尾，最后一个字符必须是“？”。"
            "禁止任何转化、留资或下单动作。"
        )
    else:
        action_rule = "只做允许的服务承接；禁止自行增加转化动作或业务追问。"

    execution_rule = (
        "只能选择以下一个完整分支生成 reply，禁止混用或从B返回A补内容。"
        "分支A（正常正文）：先按前文证据边界回答当前问题。"
        + value_rule
        + "然后执行本轮动作："
        + action_rule
        + "分支B（兜底正文）：只自然说明这个具体体验或数量需要结合实际情况核实准确，"
        "禁止回答任何邻近参数，禁止输出‘空间宽敞/空间大/不压抑/一家人更轻松/装大件更从容’等泛化卖点，禁止做价值植入；"
        "禁止暴露‘当前资料没有/未给出/不能确认’、‘证据不足/未明确’、‘字段’、‘系统’等内部状态。"
        "兜底正文之后直接执行本轮动作："
        + action_rule
        + "执行完立即结束 reply，不得再追加分支A的事实、参数、卖点或结论。"
    )

    source_override = ""
    if qa_answerable:
        source_override = (
            "【车型 QA 回答（最高优先级）】本轮车型已确定性命中门店目录，且本轮问答库命中答案非空；"
            "reply 必须先使用本轮实际注入的命中 QA 答案回答，可自然改写但不得改变事实，"
            "再执行本轮动作（见契约 JSON 的 required_action），最后回拉当前直播车。"
            + (
                f"reply 的最后一个句子必须是“咱们直播间我继续带大家看{return_to_live_subject}”。"
                if return_to_live_subject
                else ""
            )
            + "禁止改走车型固定兜底，禁止补充命中 QA 之外的该车型配置、价格、库存或参数事实；"
            "禁止让下方分支A/B正文路由覆盖本条。\n"
        )
    elif source in {"in_sale", "not_in_sale", "external"}:
        if source == "external":
            source_body_rule = "身份句 + 主推车简要价值植入 + 留资"
        elif source == "not_in_sale":
            source_body_rule = "短兜底（身份句 + 想要了解{车}的朋友…发给你）"
        else:  # in_sale
            source_body_rule = "可答→三段（事实+转化+回拉直播车）；不可答→短兜底"
        source_override = (
            f"【车型归属固定回复（最高优先级）】本轮 source={source}，禁止走下方执行规则的分支A/B产品咨询正文路由，"
            f"reply 必须按第9.3节固定句式输出：{source_body_rule}；"
            f"然后执行本轮动作（见契约 JSON 的 required_action）。"
            f"禁止用“核实准确/结合实际情况/不跟您含糊”等产品兜底过渡，禁止反问预算/用途/配置偏好。\n"
        )
    return (
        f"\n{CURRENT_TURN_ACTION_CARD_START}\n"
        + json.dumps(contract, ensure_ascii=False, separators=(",", ":"))
        + "\n"
        + source_override
        + "执行规则："
        + route_rule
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
        + "●改判触发（强制）：当最新评论原文出现比小模型类别更强的信号时，主模型必须改判——例如小模型判「产品咨询」但原文含价格词（多少钱/落地价/首付）应改判「价格咨询」，含点位动作应改判「点位问题」，含外部车型/品牌名应改判「竞品咨询」，含辱骂/违规词应改判「其他」。\n"
        + "●默认采信：当原文没有出现上述更强信号时，可默认采信 small_model_intent 作为意图起点，但仍需完成第4节的可答性与意图判定流程。\n"
        + "●竞品咨询与其他的权威判定不走本块：竞品以第11.4节 force_competitor_intent 为准，其他以第11.1节 action_intent=other 与第4.3合规红线为准。\n"
    )


def build_store_price_scope_control_message(competitor_precheck: Dict[str, Any]) -> str:
    """构建直播车价格口径控制块（价格泛问兜底用）。

    当用户问价格但未点名具体车系/车型（vehicle_match.source=none）时，
    把本场直播车系的自定义价区间（或官方指导价区间）注入主模型，
    供其用「综合优惠后 xx 万起」/「官方指导价 xx-xx 万」口径回答，
    避免把门店其它在售车的最低/最高价误报成直播车价格。
    """
    scope = (competitor_precheck or {}).get("store_price_scope")
    price_text = render_store_price_scope(scope)
    if not price_text:
        return ""
    return (
        "直播车价格口径参数是：\n"
        + json.dumps(scope, ensure_ascii=False)
        + "\n决策规则：\n"
        + "●本轮用户未点名具体车系/车型，且 live_context 未解析出当前展示车，属直播车价格泛问；上述参数是本场直播车系的价格区间口径（每个直播车系自定义价优先，否则取该车系官方指导价）。\n"
        + f"●回答价格时，reply 中的价格区间必须且只能使用该口径：{price_text}；回复中应明确带上直播车系名称或“本场直播车系”，禁止使用门店其它在售车的价格。\n"
        + "●本口径只用于回答“价格金额/多少钱/落地价/指导价/优惠多少钱”这类要价格数字的问题；若用户问的是“有什么优惠/优惠政策/有哪些补贴/送什么权益/质保政策”这类权益政策内容，不得用本价格区间作答，必须优先检索记忆系统中的优惠政策/补贴/置换补贴/金融政策/质保政策等事实回答。\n"
        + (
            "●本场直播车系名称以参数中的 live_series_names 为准，多个车系可说“本场直播车系”；"
            "不得把门店在售目录中的其它车系名称带入本轮泛问答案。\n"
            if isinstance(scope, dict) and scope.get("live_series_names")
            else ""
        )
        + "●若 live_context 已解析出当前展示车，或用户后续点名了具体车型，则应以当前车/具体车型事实为准，不再使用本泛问口径。\n"
    )


def build_answer_vehicle_context_control_message(competitor_precheck: Dict[str, Any]) -> str:
    """构建本轮回答车型控制块，统一消费最新评论/live_context/历史/直播车兜底。"""
    context = (competitor_precheck or {}).get("answer_vehicle_context")
    if not isinstance(context, dict):
        return ""
    mode = _norm_text(context.get("mode"))
    series_name = _norm_text(context.get("series_name"))
    series_names = [
        _norm_text(name)
        for name in context.get("series_names") or []
        if _norm_text(name)
    ]
    if mode == "single" and series_name:
        vehicle_match = context.get("vehicle_match")
        vehicle_match = vehicle_match if isinstance(vehicle_match, dict) else {}
        payload: Dict[str, Any] = {
            "mode": "single",
            "series_name": series_name,
            "source": _norm_text(context.get("source")) or "unknown",
            "catalog_source": _norm_text(context.get("catalog_source")) or "unknown",
            "requires_explicit_subject": bool(context.get("requires_explicit_subject")),
        }
        fact_text = _norm_text(vehicle_match.get("fact_text"))
        if fact_text:
            payload["fact_text"] = fact_text
        return (
            "本轮回答车型参数是：\n"
            + json.dumps(payload, ensure_ascii=False)
            + "\n决策规则：\n"
            + f"●本轮产品/价格事实的唯一回答主体已经由控制层确定为“{series_name}”；"
            "不得再从历史、门店其它车型或模型常识改选主体。\n"
            + f"●reply 的第一个车型事实句必须明确说出“{series_name}”，不得只写“这款车/这台车/本场车型”。\n"
            + "●仅使用记忆系统中该车系对应的配置、价格、优惠和卖点；参数中的 fact_text 非空时可作为该车系补充事实，禁止串用其它车型事实。\n"
            + "●用户最新评论明确点名其它车型、多车型或外部品牌时，以最新评论和门店车型归属控制块为准，不得用本块覆盖。\n"
        )
    if mode == "multiple" and series_names:
        payload = {
            "mode": "multiple",
            "series_names": series_names,
            "source": _norm_text(context.get("source")) or "unknown",
        }
        return (
            "本轮回答车型参数是：\n"
            + json.dumps(payload, ensure_ascii=False)
            + "\n决策规则：\n"
            + "●当前只能确定多个候选车型，禁止按缓存顺序、卖点顺序或模型偏好擅自选择其中一辆。\n"
            + "●价格类可按候选车型分别给出口径或使用本场直播车系范围；配置/空间/续航等事实若车型间不同，先给简短车型概览，再让用户确认具体车型。\n"
            + "●不得把某一候选车型的专属配置、价格或优惠套到其它候选车型。\n"
        )
    return ""


def build_vehicle_match_control_message(competitor_precheck: Dict[str, Any]) -> str:
    """构建门店车型归属与回复策略控制块（四分类分支，标准/xfz 全链路共用）。

    竞品控制块已并入本块 external 分支（external_brand_source 决定品牌口径）：
    - in_sale：注入命中车系 fact_text（几百字符级）+ 可答/不可答分支规则；
    - not_in_sale：注入留资承接规则（不泄漏配置）；
    - external：注入固定承接句式（与 not_in_sale 一致）+ 外部品牌口径（explicit/unknown 二选一）；
    - live/none/unknown：返回空串，走现有链路不注入本块。
    """
    match = (competitor_precheck or {}).get("vehicle_match")
    match = match if isinstance(match, dict) else {}
    source = _norm_text(match.get("source"))
    if source not in {"in_sale", "not_in_sale", "external"}:
        return ""
    policy = (competitor_precheck or {}).get("vehicle_reply_policy")
    policy = policy if isinstance(policy, dict) else {}
    return_to_live = policy.get("return_to_live_subject") if isinstance(policy.get("return_to_live_subject"), dict) else {}
    own_brand_names = [
        _norm_text(name)
        for name in (competitor_precheck or {}).get("own_brand_names") or []
        if _norm_text(name)
    ]
    own_brand_name = min(own_brand_names, key=len) if own_brand_names else ""
    payload = {
        "source": source,
        "brand_name": _norm_text(match.get("brand_name")),
        "series_name": _norm_text(match.get("series_name")),
        "spec_name": _norm_text(match.get("spec_name")),
        "matched_level": _norm_text(match.get("matched_level")) or "series",
        # 门店经营品牌名：三分支统一注入；固定结构首句"这里是{own_brand_name}官方直播间"依赖此参数，
        # 缺失时主模型会幻觉编造门店品牌（如把奇瑞门店说成丰田店）
        "own_brand_name": own_brand_name,
        "return_to_live_subject": return_to_live.get("series_name"),
        "qa_answerable": bool(policy.get("qa_answerable")),
        "qa_matched_indices": policy.get("qa_matched_indices") or [],
        "qa_match_source": _norm_text(policy.get("qa_match_source")),
    }
    # external 分支并入原竞品控制块的品牌口径参数
    external_brand_name = _norm_text((competitor_precheck or {}).get("external_brand_name"))
    external_brand_source = _norm_text((competitor_precheck or {}).get("external_brand_source")) or "unknown"
    if source == "external":
        payload.update(
            {
                "external_brand_name": external_brand_name,
                "external_brand_source": external_brand_source,
            }
        )
    lines = [
        "门店车型归属与回复策略参数是：",
        json.dumps(payload, ensure_ascii=False),
        "字段说明与执行规则：",
        "●source=in_sale（门店在售、非本场直播）：这是用户问的门店在售车，不是竞品。可答范围的唯一边界是下方【在售车型事实】（数据来自界面详情页+列表页）。",
        "  - 若问答库（QA/严格问答）配置了该车系/车型话术，优先使用 QA 内容回答。",
        "  - 答前自检（强制，先做再答）：在【在售车型事实】中逐字查找用户所问主题的答案；查不到该主题的具体内容时，禁止用任何常识、印象或“看配置版本”式解释回答，必须走下方“主题不可答”兜底结构。",
        "  - 错误示例（禁止）：事实块只有版本和价格，用户问悬挂→输出“用的是独立悬架，具体结构得看配置版本”；用户问空间→输出“车长4米8多、轴距2米8多”；用户问油耗→输出“大概8个油左右”。这些都是编造。正确做法：回复中完全不提该主题的技术内容，直接走兜底结构。",
        "  - 主题可答时（如价格在事实块中）：固定三段结构（强制，句序不可调换）：①先答事实（只允许【在售车型事实】中出现的内容；价格必须遵守事实块中的口径表述，禁止改写为其他口径）②执行 lead_capture_policy.conversion_action，并说明顾问会把配置/落地/现车等完整资料发您③回拉句——reply 的最后一个句子必须是回拉句，参考“咱们直播间我继续带大家看{return_to_live_subject}”。正例（XFC 结构参考）：“瑞虎9综合优惠后13.99万起，不同版本有差异。您点击右下角小风车留下11位阿拉伯数字，顾问把各版本优惠明细发您。咱们直播间我继续带大家看瑞虎8。”反例（禁止）：“……顾问把各版本优惠明细发您。”（以服务结果句收尾、缺回拉句，必须在其后补上回拉句）。return_to_live_subject 有值时禁止省略回拉句。",
        "  - 主题不可答时（如悬挂、空间、动力等未出现在事实块中）：改按 not_in_sale 的承接结构处理：首句“这里是{own_brand_name}官方直播间，今天直播主推的是{return_to_live_subject}”，随后“想要了解{series_name}的朋友，{conversion_action}，咱们门店的专属顾问，会把这款车最新的资料、现车情况直接发给你”（{conversion_action}必须替换为 lead_capture_policy.conversion_action 原文）；禁止对该主题套用“平台限制/容易被屏蔽/发不出来”等搪塞话术。",
        "  - 输出硬约束（强制）：该车属于门店经营车辆，最终输出 JSON 的 intent 禁止出现“竞品咨询”，必须按问题主题输出“产品咨询”或“价格咨询”。本条优先级高于主提示词中“提及外部车型优先判竞品咨询”等通用规则——门店目录命中的车辆不属于外部车型。",
    ]
    # 主题级硬判定提示（置于整个控制块最末，提示词尾部 recency 最强位置）：
    # 控制层已确认用户所问技术主题不在事实块中，主模型不得自行改判为可答
    fact_text = _norm_text(match.get("fact_text"))
    if source == "in_sale" and fact_text:
        lines.append("【在售车型事实】")
        lines.append(fact_text)
    lines.extend(
        [
            "●source=not_in_sale（门店目录内但不在售）：该车不答任何配置、价格、库存、参数细节，禁止编造，禁止复述任何未核验信息。固定结构（强制，句序不可调换）：reply 的第一个句子必须以“这里是{own_brand_name}官方直播间”开头并带上“今天直播主推的是{return_to_live_subject}”（own_brand_name/return_to_live_subject 有值时必须按参数原样说出，禁止编造门店品牌或说“不售/没有这款车”）；禁止以用户昵称、“想要了解{series_name}的朋友”等承接句或留资引导作为第一句——这些内容只能出现在身份句之后。第二句承接，参考“想要了解{series_name}的朋友，{conversion_action}，咱们门店的专属顾问，会把这款车最新的资料、现车情况直接发给你”；{conversion_action}必须替换为 lead_capture_policy.conversion_action 原文，禁止字面输出变量名。禁止反问预算、用途、配置偏好等业务追问。",
            "  - 输出硬约束（强制）：该车属于门店经营车辆，最终输出 JSON 的 intent 禁止出现“竞品咨询”，必须按问题主题输出“产品咨询”或“价格咨询”。本条优先级高于主提示词中“提及外部车型优先判竞品咨询”等通用规则——门店目录命中的车辆不属于外部车型。",
            "●source=external（门店目录外车辆/竞品，含未引进车型与非本品牌竞品）：不编造该车事实，不借用其他车型配置或比较结论，不与自家车型做贬低式对比。固定结构（强制，与用户是否点名品牌无关，句序不可调换，且与 not_in_sale 不同——本分支必须做主推车价值植入）：reply 第一个句子必须以“这里是{own_brand_name}官方直播间”开头并带上“今天直播主推的是{return_to_live_subject}”（own_brand_name/return_to_live_subject 有值时必须按参数原样说出，禁止编造门店品牌）；禁止以用户昵称、“您关注{被问车型}”等承接句或拒绝式说明作为第一句——这些内容只能出现在身份句之后。第二句做【主题相关的简要价值植入】：只从主推车{return_to_live_subject}的可核验事实中挑选与用户问题主题对应的 1-2 个要点，问价格/优惠/金融就优先使用主推车的门店价格口径与金融事实，问空间/动力/智能/外观/服务就使用对应分类卖点，泛介绍才使用通用卖点；禁止固定对所有问题重复同一组卖点，禁止编造，禁止展开被问车型的任何事实。第三句引导留资，参考“{conversion_action}，咱们门店的专属顾问，会把{return_to_live_subject}的资料和现车情况直接发给你”；{conversion_action}必须替换为 lead_capture_policy.conversion_action 原文，禁止字面输出变量名。禁止用“想要了解{被问车型}的朋友”式中性承接替代价值植入句，禁止反问预算、用途、配置偏好等业务追问。",
        ]
    )
    # external 品牌口径二选一注入（原竞品控制块口径并入本分支）：
    # 点名/未点名品牌只改变约束项，不改变固定结构——首句统一是直播间身份+主推车，
    # 承接句统一是 not_in_sale 的“想要了解{series_name}的朋友…发给你”
    if external_brand_source == "explicit" and external_brand_name:
        lines.append(
            "  - external_brand_source=explicit（用户原话点名了外部品牌）：首句仍按上方固定结构执行（直播间身份+主推车开场 + 简要价值植入 + 留资），禁止以“您提到的品牌我们不卖”作为首句；身份句之后如需回应被问品牌，最多用1句“您问的这个品牌我们目前没有在做”，不得贬低该品牌、不得点名品牌、不得以该句收尾；随后仍按上方结构做主推车简要价值植入 + 留资。"
        )
    else:
        lines.append(
            "  - external_brand_source=unknown（用户原话未点名外部品牌）：首句仍按上方固定结构执行（直播间身份+主推车开场 + 简要价值植入 + 留资）；不得猜测品牌，也不得据此对外说“不卖/没有/不做/不是本场/不是本品牌”，包括“这款车我们目前没有在做/没在做”类表述；随后仍按上方结构做主推车简要价值植入 + 留资。"
        )
    lines.append(
        "  - 回拉直播主题时必须表达出“今天直播主推的是{return_to_live_subject}”这一层意思（return_to_live_subject 有值时），并做主推车简要价值植入 + 留资（价值植入只讲主推车，不讲被问车型）。"
    )
    # 目录外车辆的意图判定判据（业务口径"竞品=明确点名了不同品牌"）：
    # 唯一标准是用户最新评论原话是否点名了门店经营品牌之外的品牌名，
    # 该判据由主模型直接对用户原话做文本级检查，不依赖竞品预判的 bs 字段
    # （小模型对"品牌+车型"组合名的品牌拆解不稳定，bs 会漏检或幻觉）
    lines.append(
        "  - 输出硬约束（强制）：本场景 intent 的唯一判定标准是用户最新评论原话是否明确点名了门店经营品牌之外的品牌名。原话点名了品牌名（如“小米SU7多少钱”点名了“小米”、“哈弗H6怎么样”点名了“哈弗”）→ 输出“竞品咨询”；原话未点名任何品牌、只写了车型/车系名（如“SU7多少钱”）→ 禁止输出“竞品咨询”，按问题主题输出“产品咨询”或“价格咨询”。本条优先级高于主提示词中“提及外部车型优先判竞品咨询”及第11.4节 force_competitor_intent 相关通用规则；回复结构仍按本分支执行。"
    )
    # 兜底铁律（置于整个控制块最末，提示词尾部 recency 最强位置）。
    # in_sale 的"主题可答/不可答"由控制层小模型判定（answerability_judgment），
    # 主模型只按判定结果走三段或短兜底，不再自行猜可答性。
    if policy.get("qa_answerable") and source in {"in_sale", "not_in_sale"}:
        return_subject = return_to_live.get("series_name") or "当前主推车型"
        lines.append("")
        lines.append(
            f"【本轮 QA 例外铁律（最高优先级，覆盖前文车型固定兜底）】控制层已确认本轮命中问答库且答案非空。reply 必须按三段顺序输出：①使用本轮实际注入的命中 QA 答案回答用户问题，可自然改写但不得改变事实；②按 action_policy_control.required_action 执行当前转化动作；③最后一句必须回拉当前直播车：“咱们直播间我继续带大家看{return_subject}”。禁止因为 source=not_in_sale 或在售车型事实未覆盖该主题而改走固定承接，禁止补充命中 QA 答案之外的该车型配置、价格、库存或参数事实。"
        )
    elif source == "in_sale" and policy.get("topic_unanswerable"):
        # 主题不可答（控制层小模型判定）→ 短兜底，禁止输出主题技术描述
        keyword = _norm_text(policy.get("topic_keyword")) or "该主题"
        return_subject = return_to_live.get("series_name") or "当前主推车型"
        series_name = _norm_text(match.get("series_name")) or "这款车"
        lines.append("")
        lines.append(
            f"【本轮执行铁律（最高优先级，覆盖前文一切回复组织规则）】控制层小模型已判定：用户所问主题“{keyword}”未被【在售车型事实】覆盖，本主题不可答。reply 必须逐句按此模板输出：第一句“这里是{own_brand_name or '本店'}官方直播间，今天直播主推的是{return_subject}”；第二句“想要了解{series_name}的朋友，{{conversion_action}}，咱们门店的专属顾问，会把这款车最新的资料、现车情况直接发给你”（{{conversion_action}}必须替换为 lead_capture_policy.conversion_action 原文）。禁止输出“{keyword}”相关的任何技术描述、参数、结构名称或体验评价（如具体座位数、燃油标号、油耗数值、悬挂形式），禁止用“核实/先记下/得看具体标定/得结合实际情况/不跟您含糊”等产品兜底过渡话术——第一句只能是直播间身份句，第二句只能是固定承接句。"
        )
    elif source == "in_sale":
        # 主题可答 → 三段（事实+转化+回拉直播车），只答事实块里有的字段
        return_subject = return_to_live.get("series_name") or "当前主推车型"
        lines.append("")
        lines.append(
            f"【本轮执行铁律（最高优先级）】本主题可答。reply 按三段输出：先答【在售车型事实】中的事实（只答事实块里有的字段，禁止补事实块没有的具体数值/标号，如“92号/95号”“几个油”“多少公里”）→ 转化入口引导 → 最后一句必须是回拉句“咱们直播间我继续带大家看{return_subject}”（禁止省略、禁止以服务结果句收尾）。"
        )
    elif source == "not_in_sale":
        # 不在售：身份句开场，禁用"没有在做/不售"类表述
        return_subject = return_to_live.get("series_name") or "当前主推车型"
        series_name = _norm_text(match.get("series_name")) or "这款车"
        lines.append("")
        lines.append(
            f"【本轮执行铁律（最高优先级，覆盖前文一切回复组织规则）】该车不在售、无可答事实。reply 必须逐句按此模板输出：第一句“这里是{own_brand_name or '本店'}官方直播间，今天直播主推的是{return_subject}”；第二句“想要了解{series_name}的朋友，{{conversion_action}}，咱们门店的专属顾问，会把这款车最新的资料、现车情况直接发给你”（{{conversion_action}}必须替换为 lead_capture_policy.conversion_action 原文）。禁止以“{series_name}我们门店目前没有在做/不售/没有这款车”等任何拒绝式表述作为第一句；禁止输出用户所问主题（如空间、动力、油耗、价格、配置等）的任何技术描述、参数、结构名称或体验评价；禁止以“得核实/得结合实际情况核实/需要核实准确数据/不跟您含糊/我先记下”等产品兜底过渡话术作为第一句——第一句只能是直播间身份句，第二句只能是固定承接句。"
        )
    elif source == "external":
        # 目录外：身份句开场 + 固定承接句（与 not_in_sale 一致）+ 留资收尾
        return_subject = return_to_live.get("series_name") or "当前主推车型"
        series_name = _norm_text(match.get("series_name")) or "这款车"
        lines.append("")
        lines.append(
            f"【本轮执行铁律（最高优先级）】reply 按三段输出：第一句“这里是{own_brand_name or '本店'}官方直播间，今天直播主推的是{return_subject}”（禁止以被问车型承接句或拒绝式说明开场）；第二句做【主题相关的简要价值植入】——只从主推车{return_subject}的可核验事实中挑选与用户问题主题对应的 1-2 个要点，价格/优惠/金融问题优先使用主推车的门店价格口径与金融事实，空间/动力/智能/外观/服务问题使用对应分类卖点，泛介绍才使用通用卖点；禁止固定对所有问题重复同一组卖点，禁止编造、禁止展开被问车型的任何事实。第三句引导留资，参考“{{conversion_action}}，咱们门店的专属顾问，会把{return_subject}的资料和现车情况直接发给你”（{{conversion_action}}必须替换为 lead_capture_policy.conversion_action 原文）。禁止用“想要了解{series_name}的朋友”式中性承接替代第二句价值植入，禁止反问预算、用途、配置偏好等业务追问。"
        )
    return "\n".join(lines)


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
    "build_answer_vehicle_context_control_message",
    "build_intent_classification_control_message",
    "build_store_price_scope_control_message",
    "build_vehicle_match_control_message",
]
