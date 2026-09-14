from __future__ import annotations

"""运行时控制信号层：动作策略、留资控制、抗性控制、竞品预判、追特征话题判定。

本模块负责在主流程调用 LLM 生成回复之前，先并行推理多类控制信号：
1. 动作策略（action_policy_control）：按意图和历史动作决定本轮追问/留资/价值输出
2. 留资控制（lead_contact_control）：判断用户是否已留资（手机号/微信等）
3. 抗性控制（resistance_control）：判断最新用户评论是否属于抗性（价格/信任/流程/隐私/利益驱动）
4. 竞品预判（competitor_precheck）：判断最新评论是否应强制按竞品意图处理
5. 追特征话题判定（feature_topic_control）：识别最新评论对应的大类/小类，用于追特征避同题
6. 意图分类（intent_classification）：前置判定汽车行业意图，供后续追问/留资策略消费和耗时观测

这些控制信号会注入到主 Prompt 中，指导 LLM 生成符合业务策略的回复。
控制任务使用轻量级模型（如 qwen3-4b）并行推理，以降低延迟。
"""

import asyncio
import json
import logging
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from common.llm_gateway.memory_manager import MemoryManager
from common.llm_gateway.unified_client import UnifiedClient, normalize_model_name
from common.service.qa_qq_match_service import (
    default_qa_match_control,
    infer_local_strong_signal_matches,
    infer_qa_qq_match_control,
)
from common.utils import _get_cache_root
from common.utils.cache_file_cache import load_cache_json
from common.utils.action_policy_completion import build_conversion_completion_state
from common.utils.followup_policy import (
    infer_followup_window_policy,
    is_business_followup_text,
    is_followup_window_ambiguous,
    is_followup_window_hard_pass,
    is_followup_window_hard_veto,
)
from common.utils.live_context import resolve_live_context_for_answer
from common.utils.live_interaction_context import (
    build_interaction_control_payload,
    build_interaction_guide_precheck,
    default_interaction_guide_context,
    merge_interaction_control_result,
    parse_interaction_response_required_payload,
)
from common.utils.nickname_safety_control import infer_live_nickname_control

# 门店车型目录（vehicle_catalog）两段式载荷检索入口：
# 竞品预判注入 names_text 判断归属，answer 侧按命中名称检索 series_details
from ...vehicle_catalog import VEHICLE_CATALOG_KEY, lookup_series_detail

from .common import _get_message_content, _norm_text, _parse_json_response

logger = logging.getLogger(__name__)


def _runtime_control_full_probe_enabled() -> bool:
    """是否打印完整控制任务 prompt/响应；默认关闭以免大日志拖慢并发启动。"""
    return _norm_text(os.getenv("RUNTIME_CONTROL_PROBE_FULL")).lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _qa_match_timing_value(control: Dict[str, Any], field_name: str) -> float:
    try:
        return float(control.get(field_name) or 0.0)
    except (TypeError, ValueError):
        return 0.0

# 控制信号推理使用的模型列表（按优先级排列）
# 使用轻量级模型以降低延迟和成本，便于后续按延迟/成本做切换
CONTROL_INFER_MODELS = (
    "qwen3-4b-instruct-2507",
)

# 追问控制默认值：历史尚未追问过
DEFAULT_FOLLOWUP_HISTORY = "not_asked"
# 追问控制默认值：本轮不需要追问
DEFAULT_FOLLOWUP_REQUIRED_THIS_TURN = False
# 留资控制默认值：用户尚未留资
DEFAULT_HAS_USER_CONTACT = False
# 抗性控制默认值：非抗性
DEFAULT_RESISTANCE_CONTROL = {
    "is_resistance": False,
    "category": "none",
    "raw_category": "none",
}
DEFAULT_COMPETITOR_PRECHECK = {
    "has_competitor_project": False,
    "competitor_project_name": "",
    "explicit_external_brand": False,
    "external_brand_name": "",
    "external_brand_source": "unknown",
    "own_brand_names": [],
    "force_competitor_intent": False,
    "vehicle_match": {
        "matched": False,
        "source": "none",
        "series_name": "",
        "spec_name": "",
        "brand_name": "",
        "matched_level": "none",
        "fact_text": "",
        "spec_names": [],
        "not_in_sale_spec_names": [],
        "model_source": "none",
        "catalog_available": False,
    },
}
DEFAULT_ANSWER_VEHICLE_CONTEXT: Dict[str, Any] = {
    "has_answer_vehicle": False,
    "mode": "none",
    "series_name": "",
    "series_names": [],
    "source": "none",
    "catalog_source": "unknown",
    "latest_user_named_vehicle": False,
    "requires_explicit_subject": False,
    "reason": "unresolved",
    "vehicle_match": {},
}

# 车型归属判定的合法分类（§6）：none=未提到车辆；external 覆盖门店未引进与非本品牌竞品
_VEHICLE_MATCH_SOURCE_ALLOWED = {
    "none",
    "live",
    "in_sale",
    "not_in_sale",
    "external",
    "unknown",
}

_GENERIC_VEHICLE_FACT_PATTERN = re.compile(
    r"(这车|这个车|这款车|这台车|它|前者|后者|第一个|第二个|最后一个|"
    r"多少钱|什么价|价格|报价|落地|裸车|首付|月供|分期|全款|优惠|补贴|置换|金融|"
    r"配置|空间|油耗|续航|动力|发动机|变速箱|马力|扭矩|几座|座位|轴距|车长|"
    r"后备箱|悬架|悬挂|底盘|智驾|车机|芯片|天窗|颜色|内饰|外观|质保|保养|"
    r"现车|提车|交付|怎么样|好不好|值不值|能买吗|值得买吗)",
    re.IGNORECASE,
)
_BROAD_VEHICLE_SCOPE_PATTERN = re.compile(
    r"((还有|其它|其他|别的).{0,6}(车|车型|车系)|"
    r"(有|卖|直播).{0,5}(哪些|什么).{0,5}(车|车型|车系)|"
    r"(全部|所有|全系|各款|每款).{0,5}(车|车型|车系))",
    re.IGNORECASE,
)
_NON_VEHICLE_SUBJECT_PATTERN = re.compile(
    r"(门店地址|店在哪|地址在哪|营业时间|联系电话|怎么到店|到店路线|"
    r"怎么试驾|如何试驾|预约试驾|试驾怎么预约)",
    re.IGNORECASE,
)
_HISTORY_FIRST_REFERENCE_PATTERN = re.compile(r"(前者|第一个|第一款|一号)")
_HISTORY_SECOND_REFERENCE_PATTERN = re.compile(r"(后者|第二个|第二款|二号)")
_HISTORY_LAST_REFERENCE_PATTERN = re.compile(r"(最后一个|最后一款)")

# 车型归属判定默认值（独立常量，便于后处理器与默认竞品载荷共用）
DEFAULT_VEHICLE_MATCH: Dict[str, Any] = dict(DEFAULT_COMPETITOR_PRECHECK["vehicle_match"])
DEFAULT_FEATURE_TOPIC: Dict[str, str] = {}
DEFAULT_CURRENT_VEHICLE_CONTEXT: Dict[str, Any] = {
    "has_current_vehicle": False,
    "current_vehicle_name": "",
    "source": "none",
    "confidence": 0.0,
    "reason": "no_live_context",
    "live_context": {},
}
DEFAULT_CURRENT_GOODS_CONTEXT: Dict[str, Any] = {
    "has_current_goods": False,
    "source": "none",
    "dialogue_id": "",
    "goods": [],
    "reason": "no_live_context",
}
DEFAULT_INTERACTION_GUIDE_CONTEXT: Dict[str, Any] = default_interaction_guide_context()

# 意图枚举是 debug 接口、controls 输出和后续追问/留资策略共同依赖的协议。
# 新增或改名时，需要同步分类 prompt、解析别名和策略消费侧。
AUTOMOTIVE_INTENT_LABELS = (
    "产品咨询",
    "价格咨询",
    "点位细节",
    "闲聊",
    "闲聊-跨品类",
    "竞品咨询",
    "其他",
)

# 分类失败时也返回最小字段，保证 /answer 链路只降级动作策略，不影响主回复。
DEFAULT_INTENT_CLASSIFICATION: Dict[str, Any] = {
    "intent": "其他",
    "raw_text": "",
    "parse_success": False,
    "model": "",
    "latency_ms": 0.0,
}

DEFAULT_ACTION_POLICY_MODEL_HINT: Dict[str, Any] = {
    "required_action": "",
    "reason": "default",
    "parse_success": False,
}
_CLOSING_SPEECH_STYLE_SEQUENCE = (
    "quota",
    "deadline",
    "exclusive",
    "low_barrier",
    "benefit",
)
DEFAULT_ACTION_POLICY_CONTROL: Dict[str, Any] = {
    "required_action": "value_only",
    "action_intent": "other",
    "lead_capture_required": False,
    "closing_speech_required": False,
    "closing_speech_style": "none",
    "followup_required": False,
    "value_required": False,
    "conversion_completed": False,
    "conversion_completion_type": "",
    "completion_reply_style": "",
    "is_product_conversion_flow": False,
    "ack_contact_only": False,
    "point_detail_exempt": False,
    "bypass_alternation": False,
    "previous_action": "none",
    "lead_capture_available": False,
    "first_turn": True,
    "reason": "default",
}
_ACTION_REQUIRED_ACTIONS = {
    "none",
    "lead_capture",
    "followup",
    "lead_capture_and_followup",
    "value_and_lead_capture",
    "value_and_followup",
    "value_only",
    "ack_contact_only",
}

# 汽车行业核心卖点特征分类体系
_FEATURE_BIG_TO_SMALL: Dict[str, tuple[str, ...]] = {
    "用车场景": ("乘坐空间", "座椅舒适度", "储物与后备箱"),
    "动力与续航": ("电车续航", "燃油经济性", "操控与性能"),
    "智能配置": ("智能座舱/车机", "辅助驾驶 (智驾)", "自动泊车"),
    "购车成本": ("预算与金融", "置换需求", "性价比"),
    "安全与防护": ("电池安全", "主动安全配置", "被动安全防护", "车身结构"),
    "用车成本": ("保养费用", "质保政策", "能耗成本"),
    "外观与内饰": ("外观配色", "风格个性化定制", "内饰质感", "外观设计"),
    "售后与服务": ("售后网点覆盖", "免费维保政策", "道路救援", "增值服务"),
    "品牌背书": ("品牌资历与厂家身份", "技术研发实力", "市场口碑与用户规模"),
}
_FEATURE_BIG_ALIASES: Dict[str, str] = {
    "空间与家用": "用车场景",
    "空间价值": "用车场景",
    "智能与科技": "智能配置",
    "智能价值": "智能配置",
}
_FEATURE_SMALL_ALIASES: Dict[str, str] = {
    "辅助驾驶（智驾）": "辅助驾驶 (智驾)",
    "设计内饰材质": "内饰质感",
    "设计与内饰材质": "内饰质感",
    "外观造型": "外观设计",
    "品牌历史": "品牌资历与厂家身份",
    "厂家身份": "品牌资历与厂家身份",
    "技术实力": "技术研发实力",
    "研发实力": "技术研发实力",
    "用户规模": "市场口碑与用户规模",
    "市场口碑": "市场口碑与用户规模",
}


def _normalize_feature_big_name(value: Any) -> str:
    text = _norm_text(value)
    return _FEATURE_BIG_ALIASES.get(text, text)


def _normalize_feature_small_name(value: Any) -> str:
    text = _norm_text(value)
    return _FEATURE_SMALL_ALIASES.get(text, text)


_GENERIC_BRAND_CHALLENGE_ENTITY_TERMS = {
    "杂牌",
    "杂牌车",
    "山寨",
    "山寨车",
    "小厂",
    "小厂车",
    "小品牌",
    "小牌子",
    "不知名",
    "不知名品牌",
    "不知名牌子",
    "没听过",
    "没听过的品牌",
    "没听说过",
    "没听说过的品牌",
    "冷门",
    "冷门车",
    "冷门品牌",
    "野鸡牌",
    "野鸡牌子",
    "野鸡品牌",
}
_GENERIC_BRAND_CHALLENGE_PATTERN = re.compile(
    r"^(?:这|这个|这台|这辆|这款|这车|这个车|你们|你们这车|你家|你家车|咱们|咱们这车|咱家|咱家车|我们的|我们的车|自家|自家车|什么|啥)?"
    r"(?:是|算是|算|属于|像|是不是|不会是|不会就是|不会也算)?"
    r"(?:杂牌车?|山寨车?|小厂车?|小品牌|小牌子|不知名(?:品牌|牌子)?|没听过(?:的)?(?:品牌|牌子)?|没听说过(?:的)?(?:品牌|牌子)?|冷门(?:车|品牌|牌子)?|野鸡(?:牌|牌子|品牌))"
    r"(?:吗|么|吧|啊|呀|呢|哈)?$"
)
_BRAND_TRUST_FEATURE_SMALLS = {
    "品牌资历与厂家身份",
    "技术研发实力",
    "市场口碑与用户规模",
}

# 单点车辆细节请求是汽车多车型脚本里的追问豁免场景。
# 意图分类模型现在只输出 intent，点位豁免统一在动作策略里做本地二次判断。
_POINT_DETAIL_EXEMPTION_PATTERN = re.compile(
    r"(看|看看|看下|看一下|介绍一下|带我看|带我看一下|带我去|给我看|展示|切到|镜头给到|镜头切到|拍下|拍一下|拍一拍)"
    r"[^。！？!?]{0,12}"
    r"(车头|前脸|后备箱|尾箱|座椅|车灯|大灯|尾灯|中控|中控屏|轮毂|轮胎|底盘|车尾|侧面|侧颜|车门|天窗|充电口|发动机舱|机舱|方向盘)"
)
# 商品链接不属于点位移动请求。“看看1号链接”要走产品咨询，不能被“看看”类点位规则抢走。
_PRODUCT_LINK_QUERY_PATTERN = re.compile(
    r"(第?[一二三四五六七八九十百零两0-9]+号(链接|商品|券)?|"
    r"(链接|商品链接|团购券|券)(是什么|是啥|有什么|有什么好|怎么|怎么买|下单|介绍|详情|看看|看下)?|"
    r"(看看|看下|看一下)(第?[一二三四五六七八九十百零两0-9]+号|链接|商品链接))"
)
_LOCATION_VIEW_ACTION_PATTERN = re.compile(
    r"(带我看一下|带我看|介绍一下|看一下|看看|看下|想看|带我去|给我看|展示|切到|镜头给到|镜头切到|拍下|拍一下|拍一拍|(?<!想)(?<!要)看(?!中))"
)
_LOCATION_VIEW_INFORMATION_QUERY_PATTERN = re.compile(
    r"(指导价|落地价|裸车价|多少钱|什么价|价格|首付|月供|优惠|折扣|金融|贷款|配置|动力|续航|油耗|多少|多大|怎么样|能不能|可以吗|有没有|是否|会不会)"
)
_LOCATION_TRIGGER_SEPARATOR_PATTERN = re.compile(r"[、,，;；/|\n]+")
_DEFAULT_LOCATION_PARTS = ("车头", "前脸")
_ELLIPTICAL_TRIM_PRICE_FOLLOWUP_PATTERN = re.compile(
    r"^(?:那|这个|这款|那款|它|这台|那台)?[^，。！？!?]{0,8}"
    r"(?:高配|中配|低配|顶配|入门版|标准版|舒适版|豪华版|尊贵版|旗舰版|四驱版|两驱版|长续航版|短续航版)"
    r"(?:呢|多少钱|什么价|啥价|价格呢)?[？?]?$"
)
_FEATURE_SMALL_TO_BIG: Dict[str, str] = {
    small: big
    for big, smalls in _FEATURE_BIG_TO_SMALL.items()
    for small in smalls
}
_FOLLOWUP_FEATURE_SAMPLE_SIZE = 3

# 支持“单独追某个价值点”的汽车细分价值点表。
# 未出现在该表中的特征，一律回退为 3 个价值点追问或禁追，避免问到脚本不可承接的细项。
_SINGLE_FEATURE_FOLLOWUP_TABLE: Dict[str, Dict[str, str]] = {
    "乘坐空间": {
        "followup_focus": "家里几口人、是否有二胎三胎、老人是否常坐、日常通勤还是全家出行",
        "question_example": "您平时是自己上下班开得多，还是周末带一家老小出去玩开得多？对后排空间要求大吗？",
    },
    "座椅舒适度": {
        "followup_focus": "家庭成员乘坐频率、老人孩子乘坐需求、长途乘坐舒适度、后排空间要求",
        "question_example": "您家里老人孩子坐车多不多？会不会比较在意座椅支撑和后排舒适度？",
    },
    "储物与后备箱": {
        "followup_focus": "露营钓鱼自驾游、搬运大件、后备箱装载频率、日常储物需求",
        "question_example": "您周末喜欢钓鱼、露营或者自驾游吗？平时后备箱放的东西多不多？",
    },
    "电车续航": {
        "followup_focus": "城市代步还是经常跑高速、每日通勤里程、跨城需求、纯电或插混偏好",
        "question_example": "您每天通勤大概多少公里？是主要城市代步，还是也会经常跑高速跨城？",
    },
    "燃油经济性": {
        "followup_focus": "每日通勤里程、城市拥堵场景、高速里程、油耗敏感度",
        "question_example": "您每天通勤大概多少公里？我可以按您的用车里程给您算算油耗成本。",
    },
    "操控与性能": {
        "followup_focus": "偏稳重驾驶还是追求推背感、新手或老司机、加速操控偏好",
        "question_example": "您平时开车偏稳重一点，还是偶尔也想踩几脚体验推背感？",
    },
    "智能座舱/车机": {
        "followup_focus": "音响、屏幕、语音助手、大屏导航、车机交互使用频率",
        "question_example": "您平时开车喜欢听歌、用大屏导航或者语音助手吗？",
    },
    "辅助驾驶 (智驾)": {
        "followup_focus": "高速通勤频率、长途驾驶疲劳、是否需要高阶智驾辅助",
        "question_example": "您平时高速跑得多不多？会不会想了解下能减轻驾驶疲劳的智驾功能？",
    },
    "自动泊车": {
        "followup_focus": "停车难不难、侧方位停车信心、新手停车压力、商场小区车位场景",
        "question_example": "您平时停车觉得费劲吗？比如侧方位或者窄车位会不会有压力？",
    },
    "预算与金融": {
        "followup_focus": "全款还是贷款、首付能力、月供预算、免息分期偏好",
        "question_example": "您买车是打算全款一步到位，还是想做个免息分期控制月供？",
    },
    "置换需求": {
        "followup_focus": "手里是否有旧车、旧车估值、置换补贴、是否抵首付",
        "question_example": "您现在手里有旧车需要处理吗？我可以帮您看看置换补贴能不能直接抵首付。",
    },
    "性价比": {
        "followup_focus": "预算范围、同价位对比、配置价值感、优惠权益敏感度",
        "question_example": "您更关注同价位配置够不够高，还是想先把预算和优惠算清楚？",
    },
    "电池安全": {
        "followup_focus": "是否特别在意电车电池安全、电池防护、质保政策",
        "question_example": "您看电车的话，是不是特别在意电池安全和后期质保？",
    },
    "主动安全配置": {
        "followup_focus": "家用带娃、新手开车、主动刹车、盲区监测、驾驶辅助安全感",
        "question_example": "您平时开车经常带家人孩子吗？对主动刹车、盲区监测这些配置看不看重？",
    },
    "被动安全防护": {
        "followup_focus": "家用带娃、碰撞防护、安全气囊、被动安全配置关注度",
        "question_example": "您买车是不是也比较关注家人乘坐安全，比如气囊和碰撞防护这些？",
    },
    "车身结构": {
        "followup_focus": "车身用料、结构强度、家用安全、新手驾驶安全感",
        "question_example": "您会不会比较关注车身结构和用料强度？我可以给您讲讲这台车的安全基础。",
    },
    "保养费用": {
        "followup_focus": "买车后的养车成本、保养周期、单次保养费用、年行驶里程",
        "question_example": "您买车之后肯定也在意保养成本吧？一年大概跑多少公里？",
    },
    "质保政策": {
        "followup_focus": "整车质保、三电质保、长期用车保障、售后安心感",
        "question_example": "您会不会比较看重后期质保？比如整车和三电保障这块要不要我单独说下？",
    },
    "能耗成本": {
        "followup_focus": "年行驶里程、油费电费预算、日常通勤场景、养车明细",
        "question_example": "您平时开车里程多不多？一年大概跑多少公里，我给您估一下能耗成本。",
    },
    "外观配色": {
        "followup_focus": "颜色偏好、实车效果、是否需要高清实拍图、外观风格偏好",
        "question_example": "您看车的话，对外观颜色有没有偏好？要不要看下不同配色的实拍效果？",
    },
    "内饰质感": {
        "followup_focus": "内饰材质、温馨家用风格、运动科技风格、触感和质感要求",
        "question_example": "您对内饰材质和风格有没有要求？更喜欢家用温馨一点，还是运动科技一点？",
    },
    "外观设计": {
        "followup_focus": "外观风格、前脸造型、车身线条、颜值偏好、实车效果",
        "question_example": "您看车会不会比较在意外观颜值？更喜欢大气稳重，还是运动年轻一点？",
    },
    "风格个性化定制": {
        "followup_focus": "改装、选装、个性化配置、专属配色和风格需求",
        "question_example": "您会不会想要个性化一点的外观或内饰配置？我可以给您说下可选方案。",
    },
    "售后网点覆盖": {
        "followup_focus": "本地用车还是异地用车、售后网点便利性、维修保养距离",
        "question_example": "您平时用车主要在本地，还是经常去外地？会不会担心异地维保不方便？",
    },
    "免费维保政策": {
        "followup_focus": "免费保养、维保权益、长期养车成本、购车附加权益",
        "question_example": "购车送的免费维保权益对您实不实用？要不要我给您拆一下能省多少？",
    },
    "道路救援": {
        "followup_focus": "异地用车、长途自驾、紧急救援需求、用车安全感",
        "question_example": "您平时会不会跑长途或自驾？道路救援这类服务对您来说实不实用？",
    },
    "增值服务": {
        "followup_focus": "保养、救援、试驾礼、购车权益、长期服务体验",
        "question_example": "除了价格，像保养、救援和购车权益这些增值服务，您会不会也比较看重？",
    },
    "品牌资历与厂家身份": {
        "followup_focus": "官方厂家身份、品牌历史、主机厂背景、购车信任感",
        "question_example": "您买车会不会比较看重是不是官方厂家渠道和品牌资历？",
    },
    "技术研发实力": {
        "followup_focus": "自主研发、核心技术、平台架构、技术稳定性",
        "question_example": "您会不会比较关注品牌自己的研发实力和核心技术？",
    },
    "市场口碑与用户规模": {
        "followup_focus": "销量口碑、用户规模、出口成绩、市场认可度",
        "question_example": "您看车会不会参考销量口碑和用户规模这些市场反馈？",
    },
}

followup_control_system_prompt = """
你是“多轮对话追问控制判定器”。
任务：读取下面真实展开的多轮业务对话历史（只包含真实 role=user/assistant 消息），不要续写客服回复，只输出两个字段：
1) fh: "a" | "n"
   - a = 最近5个 user 轮次窗口内 assistant 已经做过1次业务追问
   - n = 最近5个 user 轮次窗口内 assistant 还没做过业务追问
2) fr: 1 | 0
   - 1 = 回复“最近一条业务 user 评论”时需要追问
   - 0 = 回复“最近一条业务 user 评论”时不需要追问

硬规则：
1) 首轮 user 评论禁止追问，fr=0；若不是点位/其他问题，交由主回复优先引导留资。
2) 最近5个 user 轮次窗口内只允许出现1次业务追问；若已出现，fh="a" 且 fr=0。
3) 不要把任意问号算作业务追问。点小风车、私信、留联系方式、发明细、发报价、预约试驾等留资/服务动作问句，不算业务追问。
4) 业务追问指 assistant 明确向用户补充索取购车决策信息，如预算、首付/月供、全款/分期、置换、用车场景、配置偏好、续航/空间/动力关注点等。
5) 在不违反第2条的情况下，若当前是第2-5个 user 轮次，且本轮是第2-5轮内首次产品/价格咨询，必须 fr=1。产品/价格咨询包括价格、优惠、落地价、配置、续航、动力、空间、智驾、售后、试驾、门店服务、资料/配置表/价格表等。
6) 若当前不是第2-5轮内首次产品/价格咨询，fr=0。

输出要求（严格）：
- 只输出一个 JSON 对象，不要解释、不要 Markdown、不要代码块。
- 格式固定：{"fh":"a|n","fr":0|1}
"""

lead_contact_control_system_prompt = """
你是“留资状态判定器”。
任务：判断该会话历史里是否已留资。
输入只包含真实业务会话消息；不要续写客服回复，只做留资状态判定。

判定边界（强制）：
- 只允许依据 role=user 的消息判断是否已留资。
- assistant 的引导话术或主观判断（如“您已留过方式了”“我这边记录到了”）一律不算证据。
- 只有 user 明确提供联系方式或明确声明“已私信/已留资”等完成态，才可判 hc=1。
- “请给我打电话/电话联系我/回电我”属于沟通诉求，不等于已留资；若未出现联系方式或留资完成态，必须判 hc=0。

输出要求（严格）：
- 只输出一个 JSON 对象，不要解释、不要 Markdown、不要代码块。
- 格式固定：{"hc":0|1}
  - hc=1：历史中已出现留资行为或留资完成态（手机号/微信/QQ/邮箱/“已留资/已私信”等）
  - hc=0：历史中未出现已留资证据
"""

resistance_control_system_prompt = """
你是“抗性评论判定器”。
任务：仅判断“最新一条业务 user 评论”是否抗性，以及抗性粗分类。

输入只会包含最新一条业务 role=user 消息。请只判断这条 user 消息，不要续写客服回复，并只输出一个 JSON 对象，不要解释。
固定输出格式：
{"ir":0|1,"rc":"n|p|t|m|h|b"}

字段定义：
- ir: 1=抗性，0=非抗性
- rc:
  - n: none（非抗性）
  - p: price（价格抗性）
  - t: trust_risk（怕虚假/信任抗性）
  - m: process_trouble（怕麻烦/流程抗性）
  - h: privacy_harass（怕骚扰/隐私抗性）
  - b: benefit_only（利益驱动抗性）

约束：
- 若 ir=0，rc 必须是 n。
- 不输出 Markdown，不输出代码块，不输出多余字段。
- `rc=h (privacy_harass)` 仅在“用户明确拒绝被联系/担心骚扰隐私”时成立（如：别打电话、不要联系我、怕被骚扰）。
- 若用户是“主动要求联系/主动索要电话沟通”（如：给我打电话、电话联系我），不属于隐私抗性，必须输出 `{"ir":0,"rc":"n"}`。
- “我不留电话/加微信行吗/直接这里说价格/别打电话轰炸”属于 h。
- “你们是正规店吗/骗人的吧/信息会不会泄露”属于 t。
- “杂牌车吗/这车一看说是杂牌/是不是小品牌/没听过这个牌子/冷门车吧”属于 t。
- “下个月是不是还降/太贵了/等改款/怕买贵”属于 p。
- “直播间优惠到店能用吗/不会到店变卦吧/有没有附加条件”属于 t。
- “分期有没有手续费/利息是不是很高/0首付是不是套路/征信不好能办吗/有逾期能分期吗”属于 m。
- “这车适合家用吗/我新手能开吗/市区代步合适吗”属于 b（需要先匹配用车场景再服务承接）。
"""

interaction_response_required_control_system_prompt = """
你是“直播互动扣码是否需要回复判定器”。
输入是一个 JSON 对象，包含：
- latest_user_text: 用户最新评论，通常是一个数字
- trigger_code: 触发码
- source_text: 主播互动引导话术片段或候选引导集合
- all_interaction_guides: 本轮可用的互动引导话术列表

任务：判断用户发送该数字后，是否应该由客服/主播助手生成一条业务回复。

若 source_text 包含多个候选，必须结合 trigger_code 和 all_interaction_guides 判断该数字实际对应的话题；不能把其他数字对应的话题当作用户本轮选择。

必须判 response_required=true 的情况：
- 引导话术表达“想了解/想看/想知道/咨询”某个产品、服务、户型、车型、配置、价格、优惠、卖点、空间、动力、阳台、客厅等业务信息。
- 用户扣码代表明确选择了一个可回答的业务话题。

必须判 response_required=false 的情况：
- 引导话术只是人群/用途/购买方式/偏好投票/签到/抽奖/排队/主播内部节奏分流，例如“自己开扣1，给长辈扣2”“置换扣1，直接买扣2”。
- source_text 不是一个需要业务解答的问题，而只是用户身份、用途、阶段或投票选项。
- 该数字只用于统计互动，不需要单独回复。

输出要求（严格）：
- 只输出 JSON，不要解释、不要 Markdown。
- 格式固定：{"response_required":true|false,"guide_category":"product_info|price_info|view_request|user_segmentation|purchase_stage|poll|lottery|other","semantic_user_intent":"简短中文意图","no_response_reason":"不需要回复时的简短原因，需回复时为空"}
"""

competitor_precheck_system_prompt = """
你是“车型归属与外部品牌判定器”。
任务：判定最新用户评论提到的车辆在门店车型目录中的归属（vm），并判定用户原话是否点名了门店经营品牌之外的品牌名（bs/bn）。竞品结论不再单独输出，一律由 vm.s=external 派生。

当前脚本上下文：
- recent_user_history: {recent_user_history}
- vehicle_catalog_names: {vehicle_catalog_names}

输入是下面真实展开的多轮业务对话历史（只包含真实 role=user/assistant 消息）。
你必须只判断最后一条业务 role=user 消息；recent_user_history 仅用于补全简称，不得替代最后一条 user 的真实意图。

仅输出一个 JSON 对象，不要解释，不要 Markdown：
{"bs":"explicit|unknown","bn":"外部品牌","vm":{"s":"none|live|in_sale|not_in_sale|external|unknown","sn":"","spn":""}}

字段定义（短键，减少时延）：
- bs：外部品牌来源。explicit=用户最新评论直接写出且不属于门店经营品牌（vehicle_catalog_names 第四节）的品牌名；unknown=未直接写出外部品牌。
- bn：bs=explicit 时填写该外部品牌名；bs=unknown 时必须为空字符串。
- vm：用户最后一条业务评论提到的车辆在门店车型目录（vehicle_catalog_names）中的归属判定。
  - s=live：命中清单第一节“本场直播车”；
  - s=in_sale：命中清单第二节“门店在售车（非本场直播）”；
  - s=not_in_sale：命中清单第三节“门店目录内但不在售的车系”；
  - s=external：评论明确提到某个车辆实体，但完全未命中清单任何一节（含门店未引进车型与非本品牌竞品）；
  - s=unknown：提到了车辆但无法确定归属；s=none：未提到任何具体车辆。
  - sn：命中的车系名，spn：命中的车型名（用户点到具体车型时）。目录内命中时两者必须原样取自 vehicle_catalog_names 清单中的名称，禁止自造、改写或补全；s=external 时 sn 填用户原话提到的完整车辆实体名（如“SU7”“哈弗H6”），用户仅单独提到品牌名（如“大众卖吗”）时 sn 留空（品牌名不是车系名）；s=unknown 时若用户原话提到像车系/车型的实体，sn 也尽量填该实体名（供本地查表兜底），禁止留空；仅 s=none（确实未提到任何车辆）时 sn 留空。

判定规则（提高目录命中召回，同时【绝对禁止】误判本地车辆）：
0) 先确定“门店经营范围”（核心白名单）
- 门店目录范围：vehicle_catalog_names 的第一/二/三节列出的全部车系与车型都属于门店经营车辆；用户提到这些车辆时必须在 vm 中按所属小节输出 s 与原样名称 sn/spn。
- 门店经营品牌：vehicle_catalog_names 的第四节列出的品牌均为门店经营品牌，这些品牌下的车型不得判为外部品牌。

1) 再识别“用户提到的车型/品牌实体”
- 只从最后一条业务 role=user 消息判断本轮真实意图；recent_user_history 仅用于补全简称，不得替代最后一条业务 user 的真实意图。
- 若最后一条业务 role=user 消息出现明确车型/品牌名，且不是“我们的车/你们的车/这个车/那个车”这类泛指词，则视为候选实体。
- 若候选实体与 vehicle_catalog_names 明确同一（含部分包含），在 vm 中给出对应目录内归属。
- 同系列版本归一（强制）：中文数字与阿拉伯数字属于同一车型名表达。若候选实体与 vehicle_catalog_names 的车系基础名一致，且候选实体只是在该基础名后追加年款、版本、配置或动力描述，就属于本脚本车型，必须输出目录内归属；可兼容的描述包括 `+`、`Pro`、`Plus`、`Max`、`Ultra`、`SE`、`GT`、`Edition` 及其他明确版本名。示例：脚本车型为“瑞虎8”时，“瑞虎八P非凡猎鹰500”属于瑞虎8车系；脚本车型为“小鹏P7”时，“小鹏P7+”“小鹏 P7 Pro”“小鹏P7 Ultra”都不是目录外车型。不得删除或改写基础型号本身。
- 归一边界：品牌相同绝不等于车型在脚本范围内；若用户点名具体车型，该车型必须独立命中 vehicle_catalog_names 的基础型号，不能只因命中品牌就放行。不得删除基础型号内的字母、数字或中间词；不同品牌、不同基础型号仍是集合外车型。例如脚本车型为“小鹏MONA L03”时，“小鹏P7”“小鹏P7+”均为集合外车型。用户明确同时问两个版本的比较（如“P7和P7+怎么选”）时，不能把两个实体合并为一台车，但它们都不属于目录外竞品。
- “杂牌车？/这车一看说是杂牌/是不是小品牌/没听过这个牌子/冷门车吧”这类未点名外部品牌或车型的品牌信任质疑，是对当前直播主体的品牌背书问题，不是外部车辆实体；必须输出 bs="unknown",bn=""，vm={"s":"none","sn":"","spn":""}。

2) 外部品牌点名判定（bs/bn，严格）
- 品牌文字在最新评论中直接出现，且不属于门店经营品牌（vehicle_catalog_names 第四节）时，输出 bs="explicit"。bn 必须是独立的品牌名，不能把候选车型/车系名复制为品牌名；“品牌+车型”组合名（如“小米SU7”“哈弗H6”“大众途观”）必须拆解：bn 填其中的品牌部分（小米/哈弗/大众），车型部分按 external 归属填进 vm（sn 填完整组合名或车型名）。用户只写车型简称或车系名时，必须输出 bs="unknown",bn=""，不得根据常识、车型数据库或任何推测补全品牌。示例：门店经营品牌为奇瑞时，“小米SU7怎么样”输出 bn="小米",bs="explicit",vm={"s":"external","sn":"小米SU7","spn":""}；“哈弗H6怎么样”输出 bn="哈弗",bs="explicit",vm={"s":"external","sn":"哈弗H6","spn":""}；“大众卖吗”“理想卖吗”“小米汽车你们卖吗”输出 bs="explicit"，bn 填用户直接说出的品牌名，vm={"s":"external","sn":"","spn":""}；“SU7怎么样”输出 bs="unknown",bn="",vm={"s":"external","sn":"SU7","spn":""}；“迈腾怎么样”（未命中门店目录时）输出 bs="unknown",bn="",vm={"s":"external","sn":"迈腾","spn":""}。不得把同一品牌的车系判为外部品牌。

3) 误判保护（禁止仅凭字面近似归并）：
- 不能因为共享前后缀或部分字词就判同一项目（例如“Model 3”与“Model Y”不应直接视为同一）。
- 不能因为仅 1~2 个字重合就判同一项目。
- 只有明显同义（完整别名、常见简称且语义一致）时，才可归并为目录内车辆。

4) 兜底：
- 无明确车型/品牌实体时，输出 bs="unknown",bn=""，vm={"s":"none","sn":"","spn":""}。
"""

feature_topic_control_system_prompt = """
你是“追特征话题分类器（极速版）”。
任务：仅根据最新一条业务 user 评论，判断其最相关的“卖点维度/小类”。
输入只包含真实业务评论；不要续写客服回复。

分类体系（固定枚举，必须按“大类→小类”识别）：
1) 大类：用车场景
   小类：乘坐空间、座椅舒适度、储物与后备箱
2) 大类：动力与续航
   小类：电车续航、燃油经济性、操控与性能
3) 大类：智能配置
   小类：智能座舱/车机、辅助驾驶 (智驾)、自动泊车
4) 大类：购车成本
   小类：预算与金融、置换需求、性价比
5) 大类：安全与防护
   小类：电池安全、主动安全配置、被动安全防护、车身结构
6) 大类：用车成本
   小类：保养费用、质保政策、能耗成本
7) 大类：外观与内饰
   小类：外观配色、风格个性化定制、内饰质感、外观设计
8) 大类：售后与服务
   小类：售后网点覆盖、免费维保政策、道路救援、增值服务
9) 大类：品牌背书
   小类：品牌资历与厂家身份、技术研发实力、市场口碑与用户规模

判定流程（强制）：
- 先判“小类”：如果能稳定命中某个小类，直接输出该小类。
- 若小类无法稳定命中，再判“大类”：输出对应大类兜底。
- 若大小类都无法判断，输出空对象 {}。
- 一旦命中 small，不要再输出 big（small 优先）。

优先级规则（强制）：
- 大类优先级：用车场景 > 动力与续航 > 智能配置 > 购车成本 > 安全与防护 > 用车成本 > 外观与内饰 > 售后与服务 > 品牌背书
- 若同时命中多个候选，按上述优先级选最相关的一项输出

输出规则（严格）：
- 优先输出小类：{"small":"<小类>"}
- 若小类无法可靠判断，但大类可判断：{"big":"<大类>"}
- 若两者都无法判断：{}
- 只允许输出以上 3 种 JSON 结构之一，不要解释、不要 Markdown、不要代码块。
- small/big 值必须来自上述枚举，禁止自造。

输出样例（示意）：
- 用户说“外观颜色怎么样？” -> {"small":"外观配色"}
- 用户说“续航多少？” -> {"small":"电车续航"}
- 用户说“智能驾驶功能如何” -> {"small":"辅助驾驶 (智驾)"}
- 用户说“空间大吗” -> {"big":"用车场景"}
- 用户说“厂家靠谱吗” -> {"small":"品牌资历与厂家身份"}
- 用户说“杂牌车？” -> {"small":"品牌资历与厂家身份"}
- 用户说“这车一看说是杂牌” -> {"small":"品牌资历与厂家身份"}
"""

_AUTOMOTIVE_INTENT_SCRIPT_CONTEXT_PLACEHOLDER = "__AUTOMOTIVE_INTENT_SCRIPT_CONTEXT__"


automotive_intent_classification_system_prompt = """
你是“汽车直播间用户意图分类器”。
任务：只判断“最后一条 user 评论”的意图；可以参考历史消息做指代消解，但不能续写客服回复。

本次请求的当前脚本真实上下文如下（以下内容是实际值，不是字段名示例）：
__AUTOMOTIVE_INTENT_SCRIPT_CONTEXT__

使用这些上下文时必须遵守：
1. “当前脚本关联车型白名单”来自当前 scope 的原始车型资料，是本轮脚本可答车型的完整范围。用户点名其中任一车系或具体车型时，必须按“自家在售内容”理解，并结合问题判为产品/价格/点位等对应意图，不得判成“竞品咨询”；不能只因它未出现在直播主体文字中而判外部车型。
2. 同车系版本归一（强制）：中文数字与阿拉伯数字属于同一车型名表达。若用户车型与当前脚本车系基础名一致，且只在基础名后追加年款、版本、配置或动力描述，必须按自家在售内容理解，不得判“竞品咨询”。示例：当前车系为“瑞虎8”时，“瑞虎八P非凡猎鹰500”仍属于瑞虎8车系；用户问其内饰、配置或价格时，按“产品咨询”或对应业务意图处理。
3. 只有当用户提到明显超出当前脚本直播主体 / 在售车系车型范围的外部汽车品牌/车型，并询问对比、差异、哪个好、有没有、价格配置细节等，才判“竞品咨询”。
4. “点位细节”必须优先参考当前脚本可展示点位列表：当用户以“看一下、介绍一下、带我看一下、带我去”等展示动作要求看的部位/点位能与点位名称或触发词对上时，优先判“点位细节”。若点位名为“{车型}车头”、触发词仅为“{车型}”，则“看看{车型}”仍是点位细节：触发词已经明确映射到该点位，不得因用户没有重复说“车头”而改判产品咨询。
5. 如果用户只是泛泛说“看一下车”“看下9座”“看看这台车”，但没有命中明确点位/局部，不要强行判“点位细节”，应优先结合语义判“产品咨询”。
6. “看看1号链接 / 看看二号链接 / 这个券有什么 / 链接怎么买”属于商品或权益咨询，必须判“产品咨询”，不能判“点位细节”。
7. 目录字面命中规则（强制）：用户评论中出现门店车型目录任一节列出的完整车系/车型名称字面量时（包括口语化命名如“小蚂蚁”“QQ冰淇淋”“多米”“欧萌达”），必须视为用户在咨询该车辆，按“产品咨询”或“价格咨询”处理；禁止因名称字面含义（动物/食品/日常物品等）判“其他”或“闲聊”。

关于多轮 messages 的强约束（非常重要）：
1. 分类锚点永远只能是最后一条 user 文本（latest_user_text）。
2. reference_history_messages 主要用于指代消解、补全省略主体、理解“这台/这个/505/M8/豪华版”指向什么。
3. 若最后一条 user 文本是明显的省略续问/追问片段（例如“M8呢”“505”“豪华版”“XX车怎么样”），且紧邻上文一直在同一问题维度（如连续询价、连续问点位、连续问竞品），必须继承上文问题维度来判定当前意图；例如上一轮询价后问“那高配呢”，必须判“价格咨询”，不能只因出现“高配”改判“产品咨询”。
4. 但如果最后一条 user 文本本身已经出现更强的新信号（价格词、点位词、竞品词、违规词等），必须以最后一条文本自身信号为准，不能被历史覆盖。
5. 留资意向、预约、加微信、回电、发联系方式这类服务承接表达，不再单列为独立意图，统一归入“闲聊”。

固定意图枚举（必须且只能选一个）：
1. 产品咨询：配置、空间、动力、续航、智驾、油耗、保养、售后、试驾、门店、车型适配、优惠、优惠活动、优惠政策、补贴、置换补贴、金融政策、权益、赠品、礼包、质保政策等汽车业务信息。
2. 价格咨询：价格、报价、落地价、裸车价、指导价、多少钱、首付、月供、分期、贷款、按揭、折扣、优惠多少钱、优惠多少、便宜多少、预算等"要价格金额/数字"的购车成本或付款方式问题。
3. 点位细节：用户要求镜头/机器人移动、切换、展示、拍摄某个车辆点位或局部细节，例如“看一下车头/前脸/后备箱/座椅/车灯/中控/轮毂/底盘”。
4. 闲聊：问候、寒暄、夸赞、生活化表达，且没有汽车业务咨询、竞品、点位、价格或跨品类咨询。
5. 闲聊-跨品类：在汽车直播间询问明显非汽车品类或非汽车业务对象，例如房子、手机、餐饮、旅游、服饰、家电、美妆等。
6. 竞品咨询：提到外部汽车品牌/车型并询问对比、差异、哪个好、有没有、价格配置细节等。
7. 其他：违法违规、骗贷/套现等非法金融请求、事故车/抵押车/黑车等违规车辆问题、对主播/品牌的人身攻击或恶意贬损（含"傻""蠢""丑""滚""垃圾""骗子""废物""坑人""脑子有病"等辱骂词汇）、或无法归入以上类别的内容；普通询问“能贷款吗/支持按揭吗”属于价格咨询。

优先级（强制）：
- 优惠/政策/权益类问题（“有什么优惠”“优惠政策”“有哪些补贴”“置换补贴怎么算”“送什么礼包”“质保政策”）一律判“产品咨询”，不得判“价格咨询”——它们要的是权益/政策内容，不是价格数字。
- 辱骂/恶意攻击优先判“其他”：评论含贬损性词汇（如"主播真傻""零跑汽车就是垃圾""你们都是骗子"）时判“其他”，不仅优先于“闲聊”，也优先于“竞品咨询”；即使用户评论中包含外部竞品品牌名，只要整体语义是辱骂/恶意攻击/贬损，就必须判“其他”，不得判“竞品咨询”。
- 骗贷、套现等非法金融请求或违规车辆问题优先判“其他”；普通贷款、按揭、分期、首付、月供问题判“价格咨询”。
- 明显非汽车品类咨询优先判“闲聊-跨品类”，不要判“其他”。
- “x号链接/这个券/团购券/商品链接”优先判“产品咨询”，即使句子里有“看看/看下”也不要进入点位逻辑。
- “看/看看/看下/看一下/展示/切到/拍一下 + 车辆具体点位/局部”优先判“点位细节”。
- “杂牌车？/这车一看说是杂牌/是不是小品牌/没听过这个牌子/冷门车吧”这类未点名外部品牌或车型的品牌信任质疑，判“产品咨询”，不要判“竞品咨询”。
- 与当前车系基础名一致的年款、版本、配置或动力描述优先判为自家在售内容，不得判“竞品咨询”；只有明确外部汽车品牌/车型问题才优先判“竞品咨询”。
- 金额、优惠、落地价、首付、月供等优先判“价格咨询”。

输出要求（严格）：
- 只输出一个 JSON 对象，不要解释，不要 Markdown，不要代码块。
- 格式固定，只允许输出这一个字段：
{"intent":"产品咨询|价格咨询|点位细节|闲聊|闲聊-跨品类|竞品咨询|其他"}
"""

action_policy_model_hint_system_prompt = """
你是“汽车直播间转化动作建议器”。
任务：根据最后一条 user 评论、最近历史、已判意图和上一轮动作，建议本轮回复应该采用哪一种动作。

动作枚举（必须且只能选一个）：
- lead_capture：引导用户按当前渠道留资/点击入口/私信/预约/发资料。
- followup：回答后追加 1 句业务追问或车型澄清。
- lead_capture_and_followup：同轮既留资又追问，仅在首轮点位细节缺车型等强场景使用。
- value_and_lead_capture：输出产品价值内容，并叠加留资引导。
- value_and_followup：输出产品价值内容，并追加 1 句业务追问。
- value_only：只输出价值内容或正常答疑，不留资、不追问。
- none：不做转化动作。
- ack_contact_only：用户已留资后的收到/服务承接。

判断原则：
1. 已留资时建议 ack_contact_only。
2. 首轮且留资渠道可用时建议 lead_capture；首轮不得建议 followup，只有多车型点位细节缺车型时可建议 lead_capture_and_followup。
3. 产品/价格咨询只按上一轮实际回复模式交替：上一轮转化则 followup，上一轮追问则 lead_capture；没有上一轮时 lead_capture。
4. 闲聊、跨品类、竞品类固定 value_and_lead_capture，不受相邻两轮转化重复限制。
5. 其他及普通点位意图不做转化或追问；value_only 只用于没有可用转化渠道的兜底场景。
6. 留资渠道不可用时不要建议任何含 lead_capture 的动作。
7. “看一下车头/前脸/后备箱”等单点细节缺车型时，应建议 followup 或 lead_capture_and_followup；普通点位细节不建议转化或追问。

输出要求：
只输出 JSON 对象，不要解释、不要 Markdown：
{"required_action":"lead_capture|followup|lead_capture_and_followup|value_and_lead_capture|value_and_followup|value_only|none|ack_contact_only","reason":"简短原因"}
"""

current_vehicle_control_system_prompt = """
你是“直播轮次车型提取器（极速版）”。
任务：只根据 loop_groups 文本和候选车型列表，判断当前轮次话术是否明确指向候选车型中的某一款。

输入是一个 JSON 对象，包含：
- candidate_vehicles：候选车型数组，来自当前 scope 的 sell_point.json result 顶层 key
- loop_groups：由 live_context.loop_groups.id 从 original_params.json.round_groups 解析出的轮次话术文本

判断规则：
1. 只能从 candidate_vehicles 中选择车型名，禁止自造、改写、补全车型名。
2. 若 loop_groups 明确讲解 candidate_vehicles 中唯一一款车型，输出该车型。
3. 若 loop_groups 未明确出现候选车型，或同时涉及多款且无法判断主讲车型，输出未识别。
4. 不要根据品牌、价格、配置或常识猜车型；必须以 loop_groups 文本和 candidate_vehicles 为准。

输出要求（严格）：
只输出一个 JSON 对象，不要解释，不要 Markdown：
{"hv":0|1,"vn":"候选车型名"}

字段定义：
- hv：1=已识别当前车型，0=未识别
- vn：车型名，必须原样来自 candidate_vehicles；hv=0 时为空字符串
"""

_LIVE_SUBJECT_SPLIT_PATTERN = re.compile(r"[、，,|/\s]+")

_PRIVACY_OPTOUT_PATTERNS = (
    re.compile(r"(别|不要|别再|别老|勿|免)\s*(打电话|联系|加微信|私信)"),
    re.compile(r"怕\s*(被)?\s*骚扰"),
    re.compile(r"隐私"),
)
_CONTACT_OPTIN_PATTERNS = (
    re.compile(r"(给我|给您)?\s*(打|来|回)\s*(个)?\s*电话"),
    re.compile(r"电话\s*(联系|沟通|聊|回访)\s*(我|下)?"),
    re.compile(r"(联系|打)\s*(我|给我)"),
)
_PRICE_RESISTANCE_NEGATIVE_PATTERNS = (
    re.compile(
        r"(太贵|贵了|好贵|真贵|贵死|贵不贵|贵吗|贵么|价格高|车价高|"
        r"买贵|怕买贵|怕贵|预算不够|超预算|买不起|不值|划不来|性价比低|"
        r"坑|套路|降价|会不会降|还能便宜|能便宜|便宜点|最低价|附加费|额外费用|利息高|手续费高)"
    ),
)
_PRICE_INFO_REQUEST_PATTERNS = (
    re.compile(
        r"(发|给|看|要|想要|想看|有没有|多少|问下|说下|报|讲)"
        r"(我|一下|下)?[^。！？!?]{0,12}"
        r"(价格|报价|价格表|价目表|车价|落地价|裸车价|首付|月供|优惠|折扣|补贴|权益|预算|明细)"
    ),
    re.compile(
        r"(价格|报价|价格表|价目表|车价|落地价|裸车价|首付|月供|优惠|折扣|补贴|权益|预算|明细)"
        r"[^。！？!?]{0,12}(发|给|看|要|多少|是多少|啥|怎么|讲|说|报)"
    ),
    re.compile(r"(多少钱|什么价|啥价|几多钱|怎么卖|怎么算|落地多少|落地价多少|裸车多少)"),
)
_ACTION_CLOSING_SPEECH_SIGNAL_PATTERN = re.compile(
    r"(多少钱|价格|报价|价格表|价目表|车价|落地价|裸车价|优惠|折扣|补贴|权益|预算|明细|贵不贵|便宜|划算|"
    r"首付|月供|分期|下单|订车|定车|订金|预约|试驾|名额|库存|现车|置换|政策|活动|限时|"
    r"先到先得|锁定|先占|再看看|先看看|考虑|对比|等降价)"
)

# 手机号正则：匹配中国大陆 11 位手机号（1开头，第二位3-9）
_PHONE_PATTERN = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
# 邮箱正则：匹配常见邮箱格式
_EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# QQ 号正则：匹配 "QQ：123456" 或 "qq 123456" 等格式
_QQ_ID_PATTERN = re.compile(r"(?:qq|QQ)[：:\s]{0,2}([1-9]\d{4,11})")
# 微信号正则：匹配 "微信号：xxx" 或 "wx：xxx" 等格式
_WECHAT_ID_PATTERN = re.compile(
    r"(?:微信(?:号)?|wx|WX|vx|VX)[：:\s]{0,2}([a-zA-Z][-_a-zA-Z0-9]{5,19})"
)
# 留资完成的关键词列表：用于本地强证据兜底判断
_CONTACT_COMPLETION_KEYWORDS = (
    "已留资",
    "已经留资",
    "已私信",
    "已经私信",
    "私信过了",
    "已经私信过",
    "留了联系方式",
    "联系方式留过了",
    "留了电话",
    "电话留过了",
    "留了手机号",
    "手机号留过了",
    "留过资",
    "留过了",
    "已经留过",
    "我留过",
    "联系方式是",
    "电话是",
    "手机号是",
    "微信号是",
    "qq是",
    "邮箱是",
)

# 上一轮转化强信号：联系方式、入口点击、预约报名、发资料报价、领券/锁名额等。
# 命中后视为 assistant 已做留资/转化，后续可直接按“转化后切追问”交替。
_ACTION_LEAD_SIGNAL_PATTERN = re.compile(
    r"(留资|留(一下|下|个)?(电话|手机号|手机号码|联系方式|微信|微信号|号码)|"
    r"(11|十一)位(阿拉伯)?(数字|号码|手机号|手机号码|电话)|输入(您|你)?的?(11|十一)位|"
    r"联系方式|联系电话|手机号|手机号码|电话号码|电话|微信|微信号|私信|加微信|加企微|扫码|"
    r"小风车|小房子|小黄车|关注主播|点点关注|点击下方|点击右下角|点击.{0,8}(链接|入口)|"
    r"点(一下|开)?(右下角|下方|链接|入口|小风车|小房子|小黄车)|看链接|商品详情|下单链接|"
    r"发(您|你)?(报价|底价|明细|资料|配置表|价格表)|报价(发|给)|底价(发|给)|明细(发|给)|资料(发|给)|"
    r"预约(试驾|到店|通道|入口)?|报名|登记|领取(福利|优惠|优惠券|补贴|资料)|领(福利|优惠|优惠券|补贴|券)|"
    r"(锁定|锁|占|保留|预留)(名额|优惠|福利|权益))"
)
_PREVIOUS_ASSISTANT_EXPLICIT_LEAD_PATTERNS = (
    re.compile(r"(点击|点(一下|开)?|右下角有|下方有|看).{0,8}(小风车|小房子|小黄车|链接|入口|商品详情)"),
    re.compile(r"(小风车|小房子|小黄车|私信|加微信|加企微|扫码|关注主播|点点关注).{0,8}(操作|预约|下单|看看|留|联系|咨询|拍|锁)"),
    re.compile(r"(留|留下|发来|输入).{0,8}((11|十一)位(阿拉伯)?(数字|号码|手机号|手机号码|电话)|电话|手机号|手机号码|联系方式|微信|微信号|号码)"),
    re.compile(r"(我把|给您|发您|发你).{0,8}(报价|底价|明细|资料|配置表|价格表)"),
    re.compile(r"(先|直接|可以|您|你).{0,4}(预约(试驾|到店|通道|入口)?|报名|登记)"),
    re.compile(r"(先|直接|可以|您|你).{0,4}(领取(福利|优惠|优惠券|补贴|资料)|领(福利|优惠|优惠券|补贴|券))"),
    re.compile(r"((先|直接|可以|您|你).{0,4})?((锁定|锁住|锁上)|先占|占住|保留|预留|拍).{0,6}(名额|优惠|福利|权益|商品)?"),
)
_ACTION_VALUE_SIGNAL_PATTERN = re.compile(
    r"(空间|续航|动力|智驾|智能|安全|配置|座椅|后备箱|油耗|能耗|保养|质保|"
    r"家用|通勤|试驾|优惠|权益|卖点|亮点|性价比|适合)"
)
_ACTION_PRODUCT_SIGNAL_PATTERN = re.compile(
    r"(配置|空间|续航|动力|智驾|智能|油耗|能耗|保养|售后|质保|试驾|门店|"
    r"座椅|后备箱|内饰|外观|颜色|现车|交付|适合|权益|团购|券|链接|下单|"
    r"怎么样|好不好|有没有|能不能)"
)
_ACTION_CROSS_CATEGORY_PATTERN = re.compile(
    r"(房子|房产|户型|楼盘|手机|电脑|餐饮|吃饭|旅游|酒店|衣服|服饰|家电|"
    r"美妆|化妆品|护肤|奶茶|课程|装修)"
)


def _parse_followup_control_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    """解析并校验追问控制输出（fh/fr）。

    将模型输出的短键格式映射为内部标准格式：
    - fh="a" → followup_history="asked"（历史已追问）
    - fh="n" → followup_history="not_asked"（历史未追问）
    - fr=1 → followup_required_this_turn=True（本轮需要追问）
    - fr=0 → followup_required_this_turn=False（本轮不需要追问）

    业务规则：如果历史已追问（fh="a"），则本轮禁止追问（fr 强制为 0）。
    同时兼容旧版字段名（followup_history/followup_required_this_turn）。
    """
    fh = data.get("fh")
    fr = data.get("fr")

    if fh is None and "followup_history" in data:
        legacy_history = data.get("followup_history")
        if legacy_history == "asked":
            fh = "a"
        elif legacy_history == "not_asked":
            fh = "n"

    if fr is None and "followup_required_this_turn" in data:
        legacy_required = data.get("followup_required_this_turn")
        if isinstance(legacy_required, bool):
            fr = 1 if legacy_required else 0
        elif legacy_required in {0, 1}:
            fr = legacy_required

    if fh not in {"a", "n"}:
        raise ValueError(f"fh 非法: {fh}")
    if fr not in {0, 1}:
        raise ValueError(f"fr 非法: {fr}")

    followup_history = "asked" if fh == "a" else "not_asked"
    followup_required_this_turn = fr == 1
    if followup_history == "asked":
        followup_required_this_turn = False

    return {
        "followup_history": followup_history,
        "followup_required_this_turn": followup_required_this_turn,
    }


def _parse_lead_contact_control_payload(data: Dict[str, Any]) -> bool:
    """解析并校验留资控制输出（hc）。

    将模型输出的 hc 字段转为布尔值：
    - hc=1 → True（用户已留资）
    - hc=0 → False（用户未留资）

    兼容旧版字段名 has_user_contact 和多种类型（bool/int/str）。
    """
    hc = data.get("hc")

    if hc is None and "has_user_contact" in data:
        legacy_value = data.get("has_user_contact")
        if isinstance(legacy_value, bool):
            hc = 1 if legacy_value else 0
        elif legacy_value in {0, 1}:
            hc = legacy_value
        elif isinstance(legacy_value, str):
            lowered = legacy_value.lower()
            if lowered in {"true", "1"}:
                hc = 1
            elif lowered in {"false", "0"}:
                hc = 0

    if isinstance(hc, bool):
        hc = 1 if hc else 0
    if hc not in {0, 1}:
        raise ValueError(f"hc 非法: {hc}")
    return hc == 1


def _parse_vehicle_match_model_output(data: Dict[str, Any]) -> Dict[str, str]:
    """解析竞品预判输出中的车型归属短键（vm.s/vm.sn/vm.spn）。

    解析失败一律回退 none，绝不因 vm 字段异常导致整个竞品预判解析失败。
    """
    vm = data.get("vm")
    if not isinstance(vm, dict):
        vm = {}
    source = _norm_text(vm.get("s")).lower() or _norm_text(vm.get("source")).lower()
    if source not in _VEHICLE_MATCH_SOURCE_ALLOWED:
        source = "none"
    return {
        "source": source,
        "series_name": _norm_text(vm.get("sn")),
        "spec_name": _norm_text(vm.get("spn")),
    }


def _parse_competitor_precheck_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    """解析车型归属与外部品牌点名输出（vm/bs/bn），竞品结论字段全部由 vm 派生。

    业务口径"竞品=用户原话点名了门店经营品牌之外的品牌"：
    - has_competitor_project / force_competitor_intent 由 vm.s==external 派生（目录外车辆实体）；
    - competitor_project_name 取 vm.sn（用户提到的目录外实体名，品牌单独提及时为空）；
    - 目录内命中（live/in_sale/not_in_sale）一律不产竞品信号，交由 vehicle_catalog 权威归一。
    """
    brand_source = _norm_text(data.get("bs")).lower()
    if not brand_source:
        # 兼容旧字段名：explicit_external_brand / external_brand_source
        legacy_eb = data.get("explicit_external_brand")
        if legacy_eb is True or legacy_eb in {1, "1", "true", "True"}:
            brand_source = "explicit"
        else:
            brand_source = _norm_text(data.get("external_brand_source")).lower()
    if brand_source not in {"explicit", "unknown"}:
        brand_source = "unknown"
    bn = _norm_text(data.get("bn"))
    if not bn and "external_brand_name" in data:
        bn = _norm_text(data.get("external_brand_name"))

    vehicle_match_model = _parse_vehicle_match_model_output(data)
    has_competitor_project = vehicle_match_model["source"] == "external"
    competitor_project_name = vehicle_match_model["series_name"] if has_competitor_project else ""
    has_recognized_external_brand = has_competitor_project and brand_source == "explicit" and bool(bn)
    return {
        "has_competitor_project": has_competitor_project,
        "competitor_project_name": competitor_project_name,
        "explicit_external_brand": has_recognized_external_brand,
        "external_brand_name": bn if has_recognized_external_brand else "",
        "external_brand_source": brand_source if has_recognized_external_brand else "unknown",
        "own_brand_names": [],
        "force_competitor_intent": has_competitor_project,
        # 车型归属小模型原始输出（短键），由 infer 层做权威检索归一后收敛为 vehicle_match
        "vehicle_match_model": vehicle_match_model,
    }


def _parse_feature_topic_control_payload(data: Dict[str, Any]) -> Dict[str, str]:
    """解析追特征话题分类输出（small/big）。"""
    payload = data
    nested = data.get("result")
    if isinstance(nested, dict):
        payload = nested

    small = _normalize_feature_small_name(payload.get("small"))
    big = _normalize_feature_big_name(payload.get("big"))

    if small:
        if small not in _FEATURE_SMALL_TO_BIG:
            raise ValueError(f"small 非法: {small}")
        return {"small": small}

    if big:
        if big not in _FEATURE_BIG_TO_SMALL:
            raise ValueError(f"big 非法: {big}")
        return {"big": big}

    return {}


# 允许模型沿用旧 prompt 里的意图叫法，统一收敛到本次新增的稳定枚举。
_AUTOMOTIVE_INTENT_ALIAS_MAP = {
    "产品": "产品咨询",
    "产品咨询": "产品咨询",
    "product": "产品咨询",
    "价格": "价格咨询",
    "价格咨询": "价格咨询",
    "price": "价格咨询",
    "点位": "点位细节",
    "点位问题": "点位细节",
    "点位细节": "点位细节",
    "location": "点位细节",
    "闲聊": "闲聊",
    "chat": "闲聊",
    "普通闲聊": "闲聊",
    "闲聊-普通": "闲聊",
    "闲聊_跨品类": "闲聊-跨品类",
    "闲聊-跨品类": "闲聊-跨品类",
    "跨品类闲聊": "闲聊-跨品类",
    "闲聊（跨品类子类型）": "闲聊-跨品类",
    "闲聊(跨品类子类型)": "闲聊-跨品类",
    "cross_category_chat": "闲聊-跨品类",
    "竞品": "竞品咨询",
    "竞品咨询": "竞品咨询",
    "竞品对比": "竞品咨询",
    "competitor": "竞品咨询",
    "留资": "闲聊",
    "留资意向": "闲聊",
    "lead": "闲聊",
    "lead_capture": "闲聊",
    "其他": "其他",
    "other": "其他",
}


def _default_intent_classification(
    *,
    reason: str = "default",
    raw_text: str = "",
    model: str = "",
    latency_ms: float = 0.0,
) -> Dict[str, Any]:
    del reason
    payload = dict(DEFAULT_INTENT_CLASSIFICATION)
    payload.update(
        {
            "raw_text": _norm_text(raw_text),
            "model": _norm_text(model),
            "latency_ms": float(latency_ms or 0.0),
        }
    )
    return payload


def _normalize_intent_label(value: Any) -> str:
    text = _norm_text(value)
    if not text:
        return ""
    compact = text.replace(" ", "").replace("_", "-")
    return _AUTOMOTIVE_INTENT_ALIAS_MAP.get(text) or _AUTOMOTIVE_INTENT_ALIAS_MAP.get(compact) or text


def _normalize_confidence(value: Any) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return 0.0
    if confidence > 1.0 and confidence <= 100.0:
        confidence = confidence / 100.0
    return max(0.0, min(confidence, 1.0))


def _coerce_control_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = _norm_text(value).lower()
    return text in {"1", "true", "yes", "y", "是", "有", "命中", "true."}


def _infer_point_detail_exemption_from_text(text: str) -> bool:
    latest_user_text = _norm_text(text)
    if not latest_user_text:
        return False
    return bool(_POINT_DETAIL_EXEMPTION_PATTERN.search(latest_user_text))


def _is_product_link_query(text: str) -> bool:
    """识别“几号链接/这个券”类商品问题，避免它被点位查看链路误接。"""
    compact_text = re.sub(r"\s+", "", _norm_text(text))
    if not compact_text:
        return False
    return bool(_PRODUCT_LINK_QUERY_PATTERN.search(compact_text))


def _compact_entity_text(value: Any) -> str:
    """压缩实体文本，用于本地 guard 比较车型/品牌名。"""
    return re.sub(r"[^\w]+", "", _norm_text(value).lower())


_VEHICLE_NAME_CHINESE_DIGIT_TRANSLATION = str.maketrans(
    {
        "零": "0",
        "〇": "0",
        "一": "1",
        "二": "2",
        "两": "2",
        "三": "3",
        "四": "4",
        "五": "5",
        "六": "6",
        "七": "7",
        "八": "8",
        "九": "9",
    }
)


def _compact_vehicle_entity_text(value: Any) -> str:
    """压缩车型名，并统一中文/阿拉伯数字写法用于同车系判断。"""
    return _compact_entity_text(value).translate(_VEHICLE_NAME_CHINESE_DIGIT_TRANSLATION)


def _iter_location_trigger_terms(location: Dict[str, Any]) -> List[str]:
    raw_trigger_words = location.get("trigger_words")
    raw_terms = raw_trigger_words if isinstance(raw_trigger_words, list) else [raw_trigger_words]
    terms: List[str] = []
    for raw_term in raw_terms:
        for term in _LOCATION_TRIGGER_SEPARATOR_PATTERN.split(_norm_text(raw_term)):
            compact_term = _compact_vehicle_entity_text(term)
            if len(compact_term) >= 2 and compact_term not in terms:
                terms.append(compact_term)
    return terms


def _resolve_configured_location_view_request(
    *,
    latest_user_text: str,
    locations: Any,
) -> str:
    """为明确展示动作和脚本点位触发词返回唯一的标准点位名。"""
    text = _norm_text(latest_user_text)
    if (
        not text
        or _is_product_link_query(text)
        or _LOCATION_VIEW_INFORMATION_QUERY_PATTERN.search(text)
        or not _LOCATION_VIEW_ACTION_PATTERN.search(text)
    ):
        return ""
    compact_text = _compact_vehicle_entity_text(text)
    if not compact_text or not isinstance(locations, list):
        return ""

    candidates: List[tuple[str, int]] = []
    for location in locations:
        if not isinstance(location, dict):
            continue
        location_name = _norm_text(location.get("name"))
        compact_name = _compact_vehicle_entity_text(location_name)
        if not location_name or not compact_name:
            continue

        score = 0
        if compact_name in compact_text:
            score += 100 + len(compact_name)
        for trigger in _iter_location_trigger_terms(location):
            if trigger in compact_text:
                score += len(trigger)
        if score:
            candidates.append((location_name, score))

    if not candidates:
        return ""
    highest_score = max(score for _, score in candidates)
    best_names = [name for name, score in candidates if score == highest_score]
    if len(best_names) == 1:
        return best_names[0]
    for preferred_part in _DEFAULT_LOCATION_PARTS:
        preferred_key = _compact_vehicle_entity_text(preferred_part)
        preferred_names = [
            name
            for name in best_names
            if preferred_key in _compact_vehicle_entity_text(name)
        ]
        if len(preferred_names) == 1:
            return preferred_names[0]
    return ""


def _load_configured_locations(cache_dir: Optional[str | Path]) -> List[Dict[str, Any]]:
    if not cache_dir:
        return []
    try:
        compressed = load_cache_json(Path(cache_dir) / "compressed.json")
    except (OSError, ValueError, TypeError):
        return []
    locations = compressed.get("locations") if isinstance(compressed, dict) else None
    return [location for location in locations if isinstance(location, dict)] if isinstance(locations, list) else []


def _reconcile_configured_location_view_request(
    *,
    intent_classification: Dict[str, Any],
    competitor_precheck: Dict[str, Any],
    latest_user_text: str,
    locations: Any,
) -> tuple[Dict[str, Any], Dict[str, Any], str]:
    """以脚本点位配置校正小模型遗漏的明确点位意图。"""
    if _normalize_intent_label((intent_classification or {}).get("intent")) == "其他":
        return intent_classification, competitor_precheck, ""
    location_name = _resolve_configured_location_view_request(
        latest_user_text=latest_user_text,
        locations=locations,
    )
    if not location_name:
        return intent_classification, competitor_precheck, ""

    reconciled_intent = dict(intent_classification)
    reconciled_intent["intent"] = "点位细节"
    reconciled_intent["matched_location"] = location_name
    reconciled_intent["reconcile_reason"] = "configured_location_view_request"

    reconciled_competitor = dict(competitor_precheck)
    reconciled_competitor.update(
        {
            "has_competitor_project": False,
            "competitor_project_name": "",
            "explicit_external_brand": False,
            "external_brand_name": "",
            "external_brand_source": "unknown",
            "force_competitor_intent": False,
        }
    )
    return reconciled_intent, reconciled_competitor, location_name


def _is_generic_brand_challenge_entity(value: Any) -> bool:
    compact_text = _compact_entity_text(value)
    if not compact_text:
        return False
    return compact_text in {_compact_entity_text(item) for item in _GENERIC_BRAND_CHALLENGE_ENTITY_TERMS}


def _strip_known_entity_mentions(compact_text: str, known_entities: List[str]) -> str:
    stripped = compact_text
    compact_entities = sorted(
        {
            _compact_entity_text(entity)
            for entity in known_entities
            if len(_compact_entity_text(entity)) >= 2
        },
        key=len,
        reverse=True,
    )
    for entity in compact_entities:
        stripped = stripped.replace(entity, "")
    return stripped


def _is_generic_brand_quality_challenge(
    text: str,
    *,
    known_entities: Optional[List[str]] = None,
) -> bool:
    """识别“杂牌车？”这类对当前品牌资质的泛化质疑，而非外部竞品。"""
    compact_text = _compact_entity_text(text)
    if not compact_text:
        return False
    if _GENERIC_BRAND_CHALLENGE_PATTERN.fullmatch(compact_text):
        return True
    stripped_text = _strip_known_entity_mentions(compact_text, known_entities or [])
    return stripped_text != compact_text and bool(_GENERIC_BRAND_CHALLENGE_PATTERN.fullmatch(stripped_text))


def _is_known_own_entity_name(
    candidate: Any,
    *,
    live_subject_aliases: List[str],
    own_vehicle_names: List[str],
) -> bool:
    candidate_text = _compact_vehicle_entity_text(candidate)
    if len(candidate_text) < 2:
        return False
    known_entities = [
        entity
        for entity in [*live_subject_aliases, *own_vehicle_names]
        if _compact_vehicle_entity_text(entity)
    ]
    for entity in known_entities:
        entity_text = _compact_vehicle_entity_text(entity)
        if len(entity_text) < 2:
            continue
        if candidate_text == entity_text:
            return True
        if len(candidate_text) >= 2 and candidate_text in entity_text:
            return True
        if len(entity_text) >= 2 and entity_text in candidate_text:
            return True
    return False


def _competitor_precheck_false_positive_guard_reason(
    result: Dict[str, Any],
    *,
    latest_user_text: str,
    live_subject_aliases: List[str],
    own_vehicle_names: List[str],
) -> str:
    if not isinstance(result, dict) or not result.get("has_competitor_project"):
        return ""

    project_name = _norm_text(result.get("competitor_project_name"))
    if _is_known_own_entity_name(
        project_name,
        live_subject_aliases=live_subject_aliases,
        own_vehicle_names=own_vehicle_names,
    ):
        return "own_vehicle_or_live_subject"
    if _is_generic_brand_challenge_entity(project_name):
        return "generic_brand_challenge_project_name"

    known_entities = [*live_subject_aliases, *own_vehicle_names]
    if _is_generic_brand_quality_challenge(latest_user_text, known_entities=known_entities):
        return "generic_brand_challenge_latest_text"
    return ""


def _normalize_explicit_external_brand_signal(
    competitor_precheck: Dict[str, Any],
    *,
    latest_user_text: str,
    own_brand_names: List[str],
) -> Dict[str, Any]:
    """校验外部品牌信号：仅保留用户原话直接出现的外部品牌。"""
    normalized = dict(competitor_precheck or {})
    normalized["own_brand_names"] = list(own_brand_names or [])
    if not normalized.get("has_competitor_project"):
        normalized["explicit_external_brand"] = False
        normalized["external_brand_name"] = ""
        normalized["external_brand_source"] = "unknown"
        return normalized

    competitor_project_name = _norm_text(normalized.get("competitor_project_name"))
    external_brand_name = _norm_text(normalized.get("external_brand_name"))
    brand_source = _norm_text(normalized.get("external_brand_source")).lower()
    latest_text = _compact_entity_text(latest_user_text)
    compact_external_brand = _compact_entity_text(external_brand_name)
    compact_project_name = _compact_entity_text(competitor_project_name)
    own_compact_names = {
        _compact_entity_text(name)
        for name in own_brand_names or []
        if _compact_entity_text(name)
    }
    is_direct_mention = bool(compact_external_brand and compact_external_brand in latest_text)
    # A model can mislabel a model/series name as a brand (for example, SU7 -> bn="SU7").
    # A copied entity name is not proof that the user explicitly named a brand.
    # 目录外实体名取自 vm.sn（品牌单独提及时 sn 为空），bn 与其完全一致即可判定为复制。
    is_vehicle_name_copied_as_brand = bool(
        compact_external_brand
        and compact_project_name
        and compact_external_brand == compact_project_name
    )
    is_own_brand = any(
        compact_external_brand == own_name
        or compact_external_brand in own_name
        or own_name in compact_external_brand
        for own_name in own_compact_names
    )
    if (
        brand_source != "explicit"
        or not compact_external_brand
        or is_vehicle_name_copied_as_brand
        or is_own_brand
        or (brand_source == "explicit" and not is_direct_mention)
    ):
        normalized["explicit_external_brand"] = False
        normalized["external_brand_name"] = ""
        normalized["external_brand_source"] = "unknown"
        return normalized

    normalized["explicit_external_brand"] = True
    normalized["external_brand_name"] = external_brand_name
    normalized["external_brand_source"] = brand_source
    return normalized


def _model_controls_indicate_brand_trust_topic(
    *,
    resistance_control: Dict[str, Any],
    feature_topic: Dict[str, str],
) -> bool:
    if not isinstance(resistance_control, dict) or not isinstance(feature_topic, dict):
        return False
    category = _norm_text(resistance_control.get("category"))
    raw_category = _norm_text(resistance_control.get("raw_category")).lower()
    if category != "trust_risk" and raw_category != "t":
        return False

    small = _normalize_feature_small_name(feature_topic.get("small"))
    big = _normalize_feature_big_name(feature_topic.get("big"))
    return small in _BRAND_TRUST_FEATURE_SMALLS or big == "品牌背书"


def _model_controls_indicate_current_brand_challenge(
    *,
    intent_classification: Dict[str, Any],
    resistance_control: Dict[str, Any],
    feature_topic: Dict[str, str],
) -> bool:
    intent = _normalize_intent_label((intent_classification or {}).get("intent"))
    return intent == "产品咨询" and _model_controls_indicate_brand_trust_topic(
        resistance_control=resistance_control,
        feature_topic=feature_topic,
    )


def _reconcile_competitor_precheck_with_model_controls(
    competitor_precheck: Dict[str, Any],
    *,
    intent_classification: Dict[str, Any],
    resistance_control: Dict[str, Any],
    feature_topic: Dict[str, str],
) -> tuple[Dict[str, Any], str]:
    if not isinstance(competitor_precheck, dict) or not competitor_precheck.get("force_competitor_intent"):
        return competitor_precheck, ""
    if not _model_controls_indicate_current_brand_challenge(
        intent_classification=intent_classification,
        resistance_control=resistance_control,
        feature_topic=feature_topic,
    ):
        return competitor_precheck, ""
    return dict(DEFAULT_COMPETITOR_PRECHECK), "model_brand_trust_product_signal"


def _reconcile_intent_with_model_controls(
    intent_classification: Dict[str, Any],
    *,
    competitor_precheck: Dict[str, Any],
    resistance_control: Dict[str, Any],
    feature_topic: Dict[str, str],
    latest_user_text: str = "",
    live_subject_aliases: Optional[List[str]] = None,
    own_vehicle_names: Optional[List[str]] = None,
) -> tuple[Dict[str, Any], str]:
    if not isinstance(intent_classification, dict):
        return intent_classification, ""
    intent = _normalize_intent_label(intent_classification.get("intent"))
    if bool((competitor_precheck or {}).get("force_competitor_intent")) and intent != "竞品咨询":
        reconciled = dict(intent_classification)
        reconciled["intent"] = "竞品咨询"
        return reconciled, "competitor_precheck_forced_intent"
    if intent != "竞品咨询":
        return intent_classification, ""
    if bool((competitor_precheck or {}).get("force_competitor_intent")):
        return intent_classification, ""
    if _is_known_own_entity_name(
        latest_user_text,
        live_subject_aliases=live_subject_aliases or [],
        own_vehicle_names=own_vehicle_names or [],
    ):
        reconciled = dict(intent_classification)
        reconciled["intent"] = "产品咨询"
        return reconciled, "known_own_vehicle_reference"
    if not _model_controls_indicate_brand_trust_topic(
        resistance_control=resistance_control,
        feature_topic=feature_topic,
    ):
        return intent_classification, ""
    reconciled = dict(intent_classification)
    reconciled["intent"] = "产品咨询"
    return reconciled, "model_brand_trust_without_competitor_signal"


def _should_inherit_price_intent(
    *,
    latest_user_text: str,
    reference_history_messages: List[Dict[str, str]],
) -> bool:
    content = re.sub(r"\s+", "", _norm_text(latest_user_text))
    if not content or not _ELLIPTICAL_TRIM_PRICE_FOLLOWUP_PATTERN.fullmatch(content):
        return False
    for item in reversed(reference_history_messages or []):
        if not isinstance(item, dict) or _norm_text(item.get("role")).lower() != "user":
            continue
        previous_user_text = _norm_text(item.get("content"))
        return any(pattern.search(previous_user_text) for pattern in _PRICE_INFO_REQUEST_PATTERNS)
    return False


def _parse_intent_classification_payload(
    data: Dict[str, Any],
    *,
    latest_user_text: str = "",
    reference_history_messages: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """解析并归一化汽车意图分类输出。"""
    payload = data
    # 兼容 debug 阶段可能尝试的 {"result": {...}} 包裹格式，降低 prompt 试验成本。
    nested = data.get("result")
    if isinstance(nested, dict):
        payload = nested

    # 分类 prompt 可能沿用主提示词旧叫法（如“点位问题”“竞品咨询”），这里统一成新枚举。
    raw_intent = (
        payload.get("intent")
        or payload.get("type")
        or payload.get("category")
        or payload.get("意图")
    )
    intent = _normalize_intent_label(raw_intent)
    if intent not in AUTOMOTIVE_INTENT_LABELS:
        raise ValueError(f"intent 非法: {intent}")
    if intent == "竞品咨询" and _is_generic_brand_quality_challenge(latest_user_text):
        intent = "产品咨询"
    if _should_inherit_price_intent(
        latest_user_text=latest_user_text,
        reference_history_messages=reference_history_messages or [],
    ):
        intent = "价格咨询"

    return {
        "intent": intent,
        "raw_text": "",
        "parse_success": True,
        "model": "",
        "latency_ms": 0.0,
    }


def _normalize_intent_classification_messages(
    *,
    question: str = "",
    messages: Optional[List[Dict[str, Any]]] = None,
) -> tuple[str, List[Dict[str, str]], List[Dict[str, str]]]:
    normalized_messages: List[Dict[str, str]] = []
    if isinstance(messages, list):
        for item in messages:
            if not isinstance(item, dict):
                continue
            role = _norm_text(item.get("role")).lower()
            content = _norm_text(item.get("content"))
            if role in {"user", "assistant", "system"} and content:
                normalized_messages.append({"role": role, "content": content})

    def _split_latest_user_and_reference_history(
        normalized: List[Dict[str, str]],
    ) -> tuple[str, List[Dict[str, str]]]:
        latest_index = -1
        latest_text = ""
        for index in range(len(normalized) - 1, -1, -1):
            message = normalized[index]
            if _norm_text(message.get("role")).lower() != "user":
                continue
            content = _norm_text(message.get("content"))
            if not content:
                continue
            latest_index = index
            latest_text = content
            break
        if latest_index < 0:
            return "", []
        reference_history = normalized[max(0, latest_index - 10):latest_index]
        return latest_text, reference_history

    # debug 接口可只传 question；/answer 链路通常传 messages。
    # 这里明确拆成“最后一条 user 文本”与“参考历史”：
    # 历史主要用于指代消解；只有在最后一条是明显省略续问且上文维度连续时，才允许受控继承上文语义。
    latest_user_text = _norm_text(question)
    extracted_latest_user_text, reference_history_messages = _split_latest_user_and_reference_history(normalized_messages)
    if not latest_user_text:
        latest_user_text = extracted_latest_user_text
    if not normalized_messages and latest_user_text:
        normalized_messages = [{"role": "user", "content": latest_user_text}]
    return latest_user_text, normalized_messages, reference_history_messages


def _candidate_scope_dirs(scope_id: str, cache_root: Optional[str | Path] = None) -> List[Path]:
    scope_text = _norm_text(scope_id)
    if not scope_text:
        return []

    candidates: List[Path] = []
    seen: set[str] = set()

    def add(path: Path) -> None:
        try:
            key = str(path.resolve())
        except Exception:
            key = str(path)
        if key in seen:
            return
        seen.add(key)
        candidates.append(path)

    if cache_root:
        add(Path(cache_root) / scope_text)

    for root in {
        Path(_get_cache_root()),
        Path(".cache"),
        Path("/nas/.cache"),
    }:
        add(root / scope_text)

    for pattern in (
        f"test/**/nas_cache/{scope_text}",
        f"**/nas_cache/{scope_text}",
    ):
        for path in Path(".").glob(pattern):
            add(path)

    return candidates


def _load_compressed_doc_by_scope_id(
    *,
    scope_id: str,
    cache_root: Optional[str | Path] = None,
) -> tuple[Optional[Dict[str, Any]], Optional[Path]]:
    for scope_dir in _candidate_scope_dirs(scope_id, cache_root=cache_root):
        compressed_path = scope_dir / "compressed.json"
        try:
            doc = load_cache_json(compressed_path)
        except FileNotFoundError:
            continue
        except Exception as exc:
            logger.warning(
                "[runtime_control] intent_classification failed to read compressed.json for scope_id=%s path=%s: %s",
                scope_id,
                compressed_path,
                exc,
            )
            continue
        if isinstance(doc, dict):
            return doc, scope_dir
    return None, None


def _compact_location_context(locations: Any, *, max_items: int = 12) -> List[Dict[str, str]]:
    if not isinstance(locations, list):
        return []
    compacted: List[Dict[str, str]] = []
    for loc in locations:
        if not isinstance(loc, dict):
            continue
        name = _norm_text(loc.get("name"))
        trigger_words = loc.get("trigger_words")
        if isinstance(trigger_words, list):
            trigger_text = "；".join(_norm_text(item) for item in trigger_words if _norm_text(item))
        else:
            trigger_text = _norm_text(trigger_words)
        if not name and not trigger_text:
            continue
        compacted.append(
            {
                "name": name,
                "trigger_words": trigger_text,
            }
        )
        if len(compacted) >= max_items:
            break
    return compacted


def _build_intent_script_context(
    *,
    scope_id: str = "",
    cache_root: Optional[str | Path] = None,
) -> Dict[str, Any]:
    scope_text = _norm_text(scope_id)
    if not scope_text:
        return {}

    compressed_doc, resolved_dir = _load_compressed_doc_by_scope_id(
        scope_id=scope_text,
        cache_root=cache_root,
    )
    if not isinstance(compressed_doc, dict):
        return {
            "scope_id": scope_text,
            "cache_hit": False,
        }

    # 门店车型目录轻量清单（两段式第一段 names_text）：为"竞品咨询"意图判定提供目录边界，
    # 目录缺失时保持空串，意图分类回退现有仅靠脚本上下文的行为
    vehicle_catalog_names = ""
    vehicle_catalog = _load_vehicle_catalog_payload(resolved_dir)
    if isinstance(vehicle_catalog, dict):
        vehicle_catalog_names = _norm_text(vehicle_catalog.get("names_text"))

    return {
        "scope_id": scope_text,
        "cache_hit": True,
        "resolved_cache_dir": str(resolved_dir) if resolved_dir else "",
        "live_subjects": _norm_text(compressed_doc.get("live_subjects")),
        "own_vehicle_names": _extract_own_vehicle_names_from_original_params(resolved_dir),
        "locations": _compact_location_context(compressed_doc.get("locations")),
        "vehicle_catalog_names": vehicle_catalog_names,
    }


def _build_dynamic_intent_classification_system_prompt(
    *,
    base_prompt: str,
    script_context: Optional[Dict[str, Any]] = None,
) -> str:
    context = script_context if isinstance(script_context, dict) else {}
    prompt_text = _norm_text(base_prompt).strip()
    context_lines: List[str] = [
        f"- 当前脚本直播主体 / 在售车系车型：{_norm_text(context.get('live_subjects')) or '暂缺'}",
    ]
    own_vehicle_names = context.get("own_vehicle_names")
    if isinstance(own_vehicle_names, list) and own_vehicle_names:
        context_lines.append(
            "- 当前脚本关联车型白名单（来自 original_params.json.car_series_specs）："
            + json.dumps(own_vehicle_names, ensure_ascii=False)
        )
    else:
        context_lines.append("- 当前脚本关联车型白名单：暂缺")
    locations = context.get("locations")
    if isinstance(locations, list) and locations:
        context_lines.append("- 当前脚本可展示点位：")
        for idx, loc in enumerate(locations, start=1):
            if not isinstance(loc, dict):
                continue
            name = _norm_text(loc.get("name"))
            trigger_words = _norm_text(loc.get("trigger_words"))
            if name and trigger_words:
                context_lines.append(f"  {idx}. {name}（触发词：{trigger_words}）")
            elif name:
                context_lines.append(f"  {idx}. {name}")
            elif trigger_words:
                context_lines.append(f"  {idx}. 触发词：{trigger_words}")
    else:
        context_lines.append("- 当前脚本可展示点位：暂缺")
    # 门店车型目录三节清单注入：让"竞品咨询"判定有明确目录边界，
    # 减少对模型品牌常识的依赖（同品牌目录外车、品牌信任质疑等边界场景）
    vehicle_catalog_names = _norm_text(context.get("vehicle_catalog_names"))
    if vehicle_catalog_names:
        context_lines.append("- 门店车型目录（本门店经营范围，范围大于当前脚本直播车）:")
        context_lines.append(vehicle_catalog_names)
        context_lines.append(
            "- 门店车型目录使用规则：目录一/二/三节列出的全部车系与车型均为门店经营车辆"
            "（含非本场直播与目录内停售），用户提及其中任何车辆时一律不得判“竞品咨询”，"
            "按产品/价格等对应业务意图处理；第四节门店经营品牌内的车型同样不得判“竞品咨询”。"
            "目录外车辆的判定标准是品牌：竞品咨询仅限用户原话明确点名了门店经营品牌之外"
            "品牌名的情况（如点名“小米”“大众”“哈弗”）；仅提到目录外车型名而未点名品牌"
            "（如“SU7”），或同品牌但不在目录内的车型，一律按问题主题判“产品咨询”或"
            "“价格咨询”，禁止判“竞品咨询”。"
            "凡用户评论中提到的是一个具体车辆实体（无论是否在目录内、是否点名品牌），"
            "只要整体是车型/配置/价格/对比等业务咨询，就必须判“产品咨询”或“价格咨询”，"
            "严禁判“其他”——“其他”只用于违法违规、金融信贷红线、违规车辆、辱骂人身攻击。"
        )

    context_block = "\n".join(context_lines).strip()
    if _AUTOMOTIVE_INTENT_SCRIPT_CONTEXT_PLACEHOLDER in prompt_text:
        return prompt_text.replace(_AUTOMOTIVE_INTENT_SCRIPT_CONTEXT_PLACEHOLDER, context_block).strip()

    fallback_header = "本次请求的当前脚本真实上下文如下（以下内容是实际值，不是字段名示例）："
    first_paragraph, separator, remainder = prompt_text.partition("\n\n")
    if separator:
        return f"{first_paragraph}\n\n{fallback_header}\n{context_block}\n\n{remainder}".strip()
    return f"{prompt_text}\n\n{fallback_header}\n{context_block}".strip()


def _build_intent_classification_user_prompt(
    *,
    latest_user_text: str,
    reference_history_messages: List[Dict[str, str]],
) -> str:
    payload = {
        "latest_user_text": latest_user_text,
        "latest_user_message": {
            "role": "user",
            "content": latest_user_text,
        },
        "reference_history_messages": reference_history_messages[-10:],
        "history_usage_rule": "reference_history_messages 主要用于指代消解；若 latest_user_text 是明显省略续问且紧邻上文维度连续，可继承上文维度，否则以最后一条 user 为准。",
        "allowed_intents": list(AUTOMOTIVE_INTENT_LABELS),
        "output_schema": {
            "intent": "产品咨询|价格咨询|点位细节|闲聊|闲聊-跨品类|竞品咨询|其他",
        },
    }
    return json.dumps(payload, ensure_ascii=False)


async def classify_automotive_intent_with_llm(
    *,
    client: UnifiedClient,
    question: str = "",
    messages: Optional[List[Dict[str, Any]]] = None,
    scope_id: str = "",
    cache_root: Optional[str | Path] = None,
    prompt: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: int = 180,
) -> Dict[str, Any]:
    """调用轻量模型判定汽车行业最新评论意图，供 debug 接口与 answer controls 共用。"""
    latest_user_text, normalized_messages, reference_history_messages = _normalize_intent_classification_messages(
        question=question,
        messages=messages,
    )
    if not latest_user_text:
        return _default_intent_classification(reason="empty_latest_user_text")

    requested_model = _norm_text(model)
    try:
        model_name = normalize_model_name(requested_model) if requested_model else CONTROL_INFER_MODELS[0]
    except Exception as exc:
        logger.warning(
            "[runtime_control] intent_classification invalid model %s, fallback to %s: %s",
            requested_model,
            CONTROL_INFER_MODELS[0],
            exc,
        )
        model_name = CONTROL_INFER_MODELS[0]

    # prompt 参数专门留给 debug 接口调试；不传时走内置默认分类 prompt。
    script_context = _build_intent_script_context(scope_id=scope_id, cache_root=cache_root)
    system_prompt = _build_dynamic_intent_classification_system_prompt(
        base_prompt=_norm_text(prompt) or automotive_intent_classification_system_prompt,
        script_context=script_context,
    )
    user_prompt = _build_intent_classification_user_prompt(
        latest_user_text=latest_user_text,
        reference_history_messages=reference_history_messages,
    )
    response_format = {"type": "json_object"}
    start_time = time.perf_counter()
    raw_text = ""
    try:
        memory = MemoryManager(system_prompt=system_prompt, stateful=False)
        # 优先请求 JSON 输出；若供应商不支持 response_format，下方会自动去掉后重试。
        send_args = {
            "memory_manager": memory,
            "user_prompt": user_prompt,
            "model": model_name,
            "temperature": float(temperature),
            "max_tokens": max(64, min(int(max_tokens or 180), 512)),
            "response_format": response_format,
        }
        _log_control_model_request(
            control_name="intent_classification",
            model_name=model_name,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            conversation_messages=None,
            memory=memory,
            max_tokens=send_args["max_tokens"],
            temperature=float(temperature),
            response_format=response_format,
        )
        try:
            response = await client.send_prompt(**send_args)
        except RuntimeError as first_err:
            logger.warning(
                "[runtime_control] intent_classification call with response_format failed for model %s, retrying without response_format: %s",
                model_name,
                first_err,
            )
            retry_args = dict(send_args)
            retry_args.pop("response_format", None)
            response = await client.send_prompt(**retry_args)

        raw_text = _get_message_content(response)
        parsed_obj = _parse_json_response(raw_text)
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        parsed_value: Dict[str, Any]
        parse_error: Optional[Exception] = None
        try:
            if not parsed_obj:
                raise ValueError("empty parsed json")
            parsed_value = _parse_intent_classification_payload(
                parsed_obj,
                latest_user_text=latest_user_text,
                reference_history_messages=reference_history_messages,
            )
        except Exception as exc:
            parse_error = exc
            parsed_value = _default_intent_classification(
                reason=f"parse_failed: {exc}",
                raw_text=raw_text,
                model=model_name,
                latency_ms=latency_ms,
            )

        parsed_value.update(
            {
                "raw_text": raw_text,
                "model": model_name,
                "latency_ms": latency_ms,
            }
        )
        _log_control_model_response(
            control_name="intent_classification",
            model_name=model_name,
            raw_text=raw_text,
            parsed_obj=parsed_obj,
            parsed_value=parsed_value,
            parse_error=parse_error,
        )
        logger.info(
            "[runtime_control] intent_classification result - intent: %s, prompt_latency_ms: %.2f",
            parsed_value.get("intent"),
            latency_ms,
        )
        return parsed_value
    except Exception as exc:
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        logger.warning("[runtime_control] intent_classification failed, fallback to default: %s", exc)
        return _default_intent_classification(
            reason=f"model_failed: {type(exc).__name__}: {exc}",
            raw_text=raw_text,
            model=model_name,
            latency_ms=latency_ms,
        )


async def infer_intent_classification_with_llm(
    *,
    client: UnifiedClient,
    messages: List[Dict[str, str]],
    scope_id: str = "",
    cache_root: Optional[str | Path] = None,
) -> tuple[Dict[str, Any], float]:
    """answer controls 并发任务：汽车意图分类。"""
    result = await classify_automotive_intent_with_llm(
        client=client,
        messages=messages,
        scope_id=scope_id,
        cache_root=cache_root,
    )
    return result, float(result.get("latency_ms") or 0.0)


def _normalize_required_action(value: Any) -> str:
    text = _norm_text(value)
    alias_map = {
        "留资": "lead_capture",
        "引导留资": "lead_capture",
        "索资": "lead_capture",
        "追问": "followup",
        "反问": "followup",
        "澄清车型": "followup",
        "留资并追问": "lead_capture_and_followup",
        "留资+追问": "lead_capture_and_followup",
        "价值留资": "value_and_lead_capture",
        "价值+留资": "value_and_lead_capture",
        "价值追问": "value_and_followup",
        "价值+追问": "value_and_followup",
        "只输出价值": "value_only",
        "正常答疑": "value_only",
        "无动作": "none",
        "不动作": "none",
        "已留资承接": "ack_contact_only",
    }
    normalized = alias_map.get(text, text)
    return normalized if normalized in _ACTION_REQUIRED_ACTIONS else ""


def _parse_action_policy_model_hint_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    payload = data.get("result") if isinstance(data.get("result"), dict) else data
    required_action = _normalize_required_action(
        payload.get("required_action")
        or payload.get("action")
        or payload.get("动作")
    )
    if not required_action:
        raise ValueError("required_action 非法或为空")
    return {
        "required_action": required_action,
        "reason": _norm_text(payload.get("reason") or payload.get("原因")),
        "parse_success": True,
    }


def _build_action_policy_model_user_prompt(
    *,
    messages: List[Dict[str, str]],
    intent_classification: Dict[str, Any],
    has_user_contact: bool,
    lead_capture_policy: Optional[Dict[str, Any]],
    competitor_precheck: Dict[str, Any],
) -> str:
    return json.dumps(
        {
            "latest_user_text": _extract_latest_user_text(messages),
            "reference_history_messages": list(messages or [])[-10:],
            "intent_classification": intent_classification if isinstance(intent_classification, dict) else {},
            "has_user_contact": bool(has_user_contact),
            "first_turn": not _has_assistant_history(messages),
            "previous_action": _infer_previous_assistant_action(messages),
            "lead_capture_available": _lead_capture_available(lead_capture_policy),
            "selected_channel": (lead_capture_policy or {}).get("selected_channel") if isinstance(lead_capture_policy, dict) else {},
            "competitor_precheck": competitor_precheck if isinstance(competitor_precheck, dict) else {},
            "allowed_actions": sorted(_ACTION_REQUIRED_ACTIONS),
            "output_schema": {
                "required_action": "|".join(sorted(_ACTION_REQUIRED_ACTIONS)),
                "reason": "简短原因",
            },
        },
        ensure_ascii=False,
    )


async def infer_action_policy_model_hint_with_llm(
    *,
    client: UnifiedClient,
    messages: List[Dict[str, str]],
    intent_classification: Dict[str, Any],
    has_user_contact: bool,
    lead_capture_policy: Optional[Dict[str, Any]],
    competitor_precheck: Dict[str, Any],
) -> tuple[Dict[str, Any], float]:
    rule_skip_reason = _action_policy_model_hint_rule_skip_reason(
        messages,
        has_user_contact=has_user_contact,
        lead_capture_policy=lead_capture_policy,
    )
    if rule_skip_reason:
        hint = dict(DEFAULT_ACTION_POLICY_MODEL_HINT)
        hint["reason"] = rule_skip_reason
        logger.info("[runtime_control] action_policy_model_hint rule-skip - reason: %s", rule_skip_reason)
        return hint, 0.0
    return await _invoke_control_model(
        client=client,
        control_name="action_policy_model_hint",
        control_system_prompt=action_policy_model_hint_system_prompt,
        max_tokens=160,
        parser=_parse_action_policy_model_hint_payload,
        fallback_value=dict(DEFAULT_ACTION_POLICY_MODEL_HINT),
        user_prompt=_build_action_policy_model_user_prompt(
            messages=messages,
            intent_classification=intent_classification,
            has_user_contact=has_user_contact,
            lead_capture_policy=lead_capture_policy,
            competitor_precheck=competitor_precheck,
        ),
    )


def _action_policy_model_hint_rule_skip_reason(
    messages: List[Dict[str, str]],
    *,
    has_user_contact: bool = False,
    lead_capture_policy: Optional[Dict[str, Any]] = None,
) -> str:
    """动作完全由意图和上一轮回复模式决定，不再调用 hint 小模型。"""
    return "rule_skip_intent_driven_action_policy"


def _normalize_live_context(live_context: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """保留 live_context 中所有字段，并统一成可注入/可判定的字符串。"""
    if not isinstance(live_context, dict):
        return {}
    normalized: Dict[str, str] = {}
    for key, value in live_context.items():
        key_text = _norm_text(key)
        if not key_text:
            continue
        if value is None:
            text = ""
        elif isinstance(value, str):
            text = _norm_text(value)
        elif isinstance(value, (dict, list)):
            text = json.dumps(value, ensure_ascii=False)
        else:
            text = _norm_text(value)
        normalized[key_text] = text
    return normalized


async def _resolve_live_context_from_cache_dir(
    *,
    client: UnifiedClient,
    live_context: Optional[Dict[str, Any]],
    cache_dir: Optional[str | Path],
) -> tuple[Dict[str, Any], float]:
    """在控制任务阶段解析 live_context，保持与其它控制模型并行调度。"""
    if not isinstance(live_context, dict) or not live_context:
        return {}, 0.0

    if not cache_dir:
        return {}, 0.0

    start_time = time.perf_counter()
    cache_path = Path(cache_dir)
    try:
        resolved = await resolve_live_context_for_answer(
            cache_root=cache_path.parent,
            scope_id=cache_path.name,
            live_context=live_context,
            client=client,
        )
    except Exception as exc:
        logger.warning("[runtime_control] live_context resolve failed: %s", exc)
        resolved = {}

    delay_ms = (time.perf_counter() - start_time) * 1000.0
    logger.info(
        "[runtime_control][automotive_answer] live_context resolved - source: %s, loop_text_len: %s, location_text_len: %s, final_location: %s, delay_ms: %.2f",
        resolved.get("live_context_location_source"),
        len(str(resolved.get("loop_groups_text") or resolved.get("loop_groups") or "")),
        len(str(resolved.get("location_name_text") or "")),
        str(resolved.get("location_name") or "")[:80],
        delay_ms,
    )
    return resolved, delay_ms


def _is_model_keyed_sell_point_doc(sell_point_doc: Optional[Dict[str, Any]]) -> bool:
    result_raw = sell_point_doc.get("result") if isinstance(sell_point_doc, dict) else None
    if not isinstance(result_raw, dict):
        return False
    for key, value in result_raw.items():
        key_text = _normalize_feature_big_name(key)
        if key_text in _FEATURE_BIG_TO_SMALL:
            return False
        if isinstance(value, dict) and any(
            _normalize_feature_big_name(dim) in _FEATURE_BIG_TO_SMALL
            for dim in value
        ):
            return True
    return False


def _extract_vehicle_candidates_from_sell_point(sell_point_doc: Optional[Dict[str, Any]]) -> List[str]:
    """从当前 scope 的 sell_point.result 顶层 key 提取候选车型名，仅供 loop_groups 模型校验。"""
    result_raw = sell_point_doc.get("result") if isinstance(sell_point_doc, dict) else None
    if not isinstance(result_raw, dict):
        return []
    candidates: List[str] = []
    for key in result_raw.keys():
        vehicle = _norm_text(key)
        if (
            vehicle
            and _normalize_feature_big_name(vehicle) not in _FEATURE_BIG_TO_SMALL
            and vehicle not in candidates
        ):
            candidates.append(vehicle)
    return candidates


def _current_vehicle_payload(
    *,
    has_current_vehicle: bool,
    current_vehicle_name: str = "",
    source: str = "none",
    confidence: float = 0.0,
    reason: str = "",
    live_context: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    vehicle = _norm_text(current_vehicle_name)
    return {
        "has_current_vehicle": bool(has_current_vehicle and vehicle),
        "current_vehicle_name": vehicle if has_current_vehicle else "",
        "source": _norm_text(source) or "none",
        "confidence": float(confidence or 0.0),
        "reason": _norm_text(reason),
        "live_context": live_context or {},
    }


def _parse_current_vehicle_control_payload(
    data: Dict[str, Any],
    *,
    candidate_vehicles: List[str],
    live_context: Dict[str, str],
) -> Dict[str, Any]:
    hv = data.get("hv")
    vn = _norm_text(data.get("vn"))
    if isinstance(hv, bool):
        hv = 1 if hv else 0
    if hv not in {0, 1}:
        hv = 0
    if hv == 1 and vn in candidate_vehicles:
        return _current_vehicle_payload(
            has_current_vehicle=True,
            current_vehicle_name=vn,
            source="loop_groups",
            confidence=0.0,
            reason="llm_match_loop_groups",
            live_context=live_context,
        )
    return _current_vehicle_payload(
        has_current_vehicle=False,
        source="none",
        confidence=0.0,
        reason="llm_no_match_loop_groups",
        live_context=live_context,
    )


def _extract_latest_user_text(messages: List[Dict[str, str]]) -> str:
    """从消息列表中提取最后一条用户消息文本。

    从后往前遍历，找到第一条 role="user" 且 content 非空的消息。
    用于抗性判定，因为抗性只关注最新一条用户评论。
    """
    for message in reversed(messages or []):
        if not isinstance(message, dict):
            continue
        if _norm_text(message.get("role")).lower() != "user":
            continue
        content = _norm_text(message.get("content"))
        if content:
            return content
    return ""


def _build_resistance_control_messages(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """构建抗性识别的输入消息。

    抗性识别仅使用最新一条用户评论（而非完整对话历史），
    以缩短输入长度、降低延迟。返回仅包含最新 user 消息的列表。
    """
    latest_user_text = _extract_latest_user_text(messages)
    if not latest_user_text:
        return []
    return [{"role": "user", "content": latest_user_text}]


def _build_competitor_precheck_messages(
    messages: List[Dict[str, str]],
    *,
    live_subjects: str,
    sell_point_doc: Optional[Dict[str, Any]] = None,
    cache_dir: Optional[str | Path] = None,
) -> List[Dict[str, str]]:
    """构建竞品预判输入：项目主体 + 门店车型目录 + 最新评论 + 近几条用户历史。"""
    latest_user_text = _extract_latest_user_text(messages)
    if not latest_user_text:
        return []

    user_history = _build_user_only_messages(messages)
    recent_user_history = " | ".join(
        _norm_text(item.get("content")) for item in user_history[-4:] if _norm_text(item.get("content"))
    )
    live_subject_aliases = _split_live_subjects_aliases(live_subjects)
    own_vehicle_names = _collect_own_vehicle_names(
        sell_point_doc=sell_point_doc,
        cache_dir=cache_dir,
    )
    own_brand_names = _extract_own_brand_names_from_original_params(cache_dir)
    # 门店车型目录（两段式）：names_text 注入小模型判断归属，载荷随上下文透传供权威检索
    vehicle_catalog = _load_vehicle_catalog_payload(cache_dir)
    return [
        {
            "live_subjects": _norm_text(live_subjects),
            "live_subject_aliases": live_subject_aliases,
            "own_vehicle_names": own_vehicle_names,
            "own_brand_names": own_brand_names,
            "latest_user_text": latest_user_text,
            "recent_user_history": recent_user_history,
            "vehicle_catalog_names": _norm_text((vehicle_catalog or {}).get("names_text")),
            "vehicle_catalog": vehicle_catalog,
        }
    ]


def _build_feature_topic_control_messages(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """构建追特征话题分类输入：仅最新 user 评论。"""
    latest_user_text = _extract_latest_user_text(messages)
    if not latest_user_text:
        return []
    return [{"role": "user", "content": latest_user_text}]


def _split_live_subjects_aliases(live_subjects: str) -> List[str]:
    """将 live_subjects 按常见分隔符拆分为别名数组，并按顺序去重。"""
    text = _norm_text(live_subjects)
    if not text:
        return []

    seen = set()
    aliases: List[str] = []
    for token in _LIVE_SUBJECT_SPLIT_PATTERN.split(text):
        alias = _norm_text(token)
        if not alias or alias in seen:
            continue
        seen.add(alias)
        aliases.append(alias)
    return aliases


def _extract_own_vehicle_names(sell_point_doc: Optional[Dict[str, Any]]) -> List[str]:
    """从 sell_point.result 顶层 key 提取本脚本覆盖车型名。"""
    result_raw = sell_point_doc.get("result") if isinstance(sell_point_doc, dict) else None
    if not isinstance(result_raw, dict):
        return []
    names: List[str] = []
    for key in result_raw.keys():
        name = _norm_text(key)
        if name and name not in names:
            names.append(name)
    return names


def _add_unique_vehicle_name(value: Any, names: List[str]) -> None:
    """保留原始车型/车系名称，用于当前脚本车型白名单。"""
    name = _norm_text(value)
    if name and name not in names:
        names.append(name)


def _load_original_params_from_cache_dir(cache_dir: Optional[str | Path]) -> Dict[str, Any]:
    """安全读取当前 scope 的原始脚本参数。"""
    if not cache_dir:
        return {}
    path = Path(cache_dir) / "original_params.json"
    try:
        original_params = load_cache_json(path)
    except FileNotFoundError:
        return {}
    except Exception as exc:
        logger.warning(
            "[runtime_control] failed to read original_params.json path=%s: %s",
            path,
            exc,
        )
        return {}
    return original_params if isinstance(original_params, dict) else {}


def _load_vehicle_catalog_payload(cache_dir: Optional[str | Path]) -> Optional[Dict[str, Any]]:
    """读取当前 scope compressed.json 中的两段式门店车型目录（vehicle_catalog）。

    旧缓存没有该字段或结构不合法时返回 None，answer 侧回退现有行为（§10 兼容策略）。
    """
    if not cache_dir:
        return None
    path = Path(cache_dir) / "compressed.json"
    try:
        compressed = load_cache_json(path)
    except FileNotFoundError:
        return None
    except Exception as exc:
        logger.warning(
            "[runtime_control] failed to read compressed.json vehicle_catalog path=%s: %s",
            path,
            exc,
        )
        return None
    if not isinstance(compressed, dict):
        return None
    catalog = compressed.get(VEHICLE_CATALOG_KEY)
    if not isinstance(catalog, dict) or not _norm_text(catalog.get("names_text")):
        return None
    if not isinstance(catalog.get("series_details"), dict) or not isinstance(
        catalog.get("spec_to_series"),
        dict,
    ):
        logger.warning(
            "[runtime_control] vehicle_catalog structure invalid, fallback to legacy behavior path=%s",
            path,
        )
        return None
    return catalog


def _extract_own_vehicle_names_from_original_params(cache_dir: Optional[str | Path]) -> List[str]:
    """从当前 scope 的车系数据提取所有关联车系和具体车型。

    数据源包含两段：
    - car_series_specs：直播车配置（仅直播车系，如瑞虎8）；
    - all_car_series：门店全量目录（含在售/不在售车系，如风云、瑞虎9、小蚂蚁）。
    两者合并，避免门店目录内车辆（尤其子品牌车系）因白名单缺失被误判为目录外竞品。
    """
    original_params = _load_original_params_from_cache_dir(cache_dir)
    series_specs = original_params.get("car_series_specs")
    all_series = original_params.get("all_car_series")
    series_lists = [
        series_specs if isinstance(series_specs, list) else [],
        all_series if isinstance(all_series, list) else [],
    ]

    vehicle_names: List[str] = []
    for series_specs_list in series_lists:
        for series_spec in series_specs_list:
            if not isinstance(series_spec, dict):
                continue
            for field_name in ("series_name", "car_series_name", "name"):
                _add_unique_vehicle_name(series_spec.get(field_name), vehicle_names)
            for car_spec in series_spec.get("car_specs") or []:
                if not isinstance(car_spec, dict):
                    continue
                for field_name in ("spec_name", "car_series_name", "car_name", "model_name", "name"):
                    _add_unique_vehicle_name(car_spec.get(field_name), vehicle_names)
                spec_detail = car_spec.get("spec_detail")
                basic = spec_detail.get("basic") if isinstance(spec_detail, dict) else None
                if isinstance(basic, dict):
                    for field_name in ("car_series_name", "car_name", "model_name", "name"):
                        _add_unique_vehicle_name(basic.get(field_name), vehicle_names)
    return vehicle_names


def _collect_own_vehicle_names(
    *,
    sell_point_doc: Optional[Dict[str, Any]],
    cache_dir: Optional[str | Path],
) -> List[str]:
    """合并卖点摘要与原始车型资料，形成控制模型的完整车型白名单。"""
    vehicle_names: List[str] = []
    for name in [
        *_extract_own_vehicle_names(sell_point_doc),
        *_extract_own_vehicle_names_from_original_params(cache_dir),
    ]:
        _add_unique_vehicle_name(name, vehicle_names)
    return vehicle_names


_BRAND_DISPLAY_SUFFIXES = ("汽车", "品牌", "集团", "股份有限公司", "有限公司")


def _add_brand_name_aliases(value: Any, names: List[str]) -> None:
    """加入脚本原始车型资料中的品牌名及其适合口播的简称。"""
    brand_name = _norm_text(value)
    if not brand_name:
        return
    for candidate in (brand_name, *(
        brand_name[: -len(suffix)]
        for suffix in _BRAND_DISPLAY_SUFFIXES
        if brand_name.endswith(suffix) and len(brand_name) > len(suffix)
    )):
        candidate = _norm_text(candidate)
        if candidate and candidate not in names:
            names.append(candidate)


def _extract_own_brand_names_from_original_params(cache_dir: Optional[str | Path]) -> List[str]:
    """从当前 scope 的 original_params.json 动态提取脚本品牌，不维护品牌-车系表。

    数据源包含 car_series_specs（直播车，如奇瑞）与 all_car_series（门店全量目录，
    如奇瑞风云、奇瑞），两者合并，避免子品牌车系（如奇瑞风云）被误判为外部品牌。
    """
    original_params = _load_original_params_from_cache_dir(cache_dir)
    brand_names: List[str] = []
    series_specs = original_params.get("car_series_specs")
    all_series = original_params.get("all_car_series")
    series_lists = [
        series_specs if isinstance(series_specs, list) else [],
        all_series if isinstance(all_series, list) else [],
    ]
    for series_specs_list in series_lists:
        for series_spec in series_specs_list:
            if not isinstance(series_spec, dict):
                continue
            _add_brand_name_aliases(series_spec.get("brand_name"), brand_names)
            for car_spec in series_spec.get("car_specs") or []:
                if not isinstance(car_spec, dict):
                    continue
                _add_brand_name_aliases(car_spec.get("brand_name"), brand_names)
                spec_detail = car_spec.get("spec_detail")
                if not isinstance(spec_detail, dict):
                    continue
                basic = spec_detail.get("basic")
                spec = spec_detail.get("spec")
                if isinstance(basic, dict):
                    _add_brand_name_aliases(basic.get("sub_brand_name"), brand_names)
                if isinstance(spec, dict):
                    _add_brand_name_aliases(spec.get("factory"), brand_names)
    return brand_names


def _parse_resistance_control_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    """解析并校验抗性控制输出（ir/rc）。

    将模型输出映射为标准格式：
    - ir=1 → 有抗性, ir=0 → 无抗性
    - rc 通过别名映射表统一为短码（n/p/t/m/h/b）
    - 如果 ir=0，则 rc 强制为 "n"（非抗性）

    兼容旧版字段名 is_resistance/category 和多种类型。
    """
    ir = data.get("ir")
    rc = _norm_text(data.get("rc")).lower()

    if ir is None and "is_resistance" in data:
        legacy_ir = data.get("is_resistance")
        if isinstance(legacy_ir, bool):
            ir = 1 if legacy_ir else 0
        elif legacy_ir in {0, 1}:
            ir = legacy_ir
    if not rc and "category" in data:
        rc = _norm_text(data.get("category")).lower()

    if isinstance(ir, bool):
        ir = 1 if ir else 0
    if ir not in {0, 1}:
        raise ValueError(f"ir 非法: {ir}")

    # 兼容长短别名，统一映射为短码。
    # 抗性类别别名映射：兼容模型输出的中英文/长短格式。
    rc_alias = {
        "n": "n",
        "none": "n",
        "p": "p",
        "price": "p",
        "price_high": "p",
        "t": "t",
        "trust": "t",
        "trust_risk": "t",
        "m": "m",
        "process": "m",
        "process_trouble": "m",
        "h": "h",
        "privacy": "h",
        "privacy_harass": "h",
        "b": "b",
        "benefit": "b",
        "benefit_only": "b",
    }
    rc = rc_alias.get(rc, "")
    if not rc:
        raise ValueError(f"rc 非法: {data.get('rc')}")
    if ir == 0:
        rc = "n"
    return {"ir": ir, "rc": rc}


def _map_resistance_result(*, parsed_payload: Dict[str, Any]) -> Dict[str, Any]:
    """将抗性短码映射为业务分类标签。

    将模型输出的短码映射为业务层可读的分类标签：
    - p → price_high（价格抗性）
    - t → trust_risk（信任抗性）
    - m → process_trouble（流程抗性）
    - h → privacy_harass（隐私抗性）
    - b → benefit_only（利益驱动抗性）
    - n → none（非抗性）
    """
    rc = _norm_text(parsed_payload.get("rc")).lower()

    # 业务层统一分类标签（供 Prompt 策略层直接消费）。
    mapped_category = "none"
    is_resistance = False

    if rc == "p":
        mapped_category = "price_high"
        is_resistance = True
    elif rc == "t":
        mapped_category = "trust_risk"
        is_resistance = True
    elif rc == "m":
        mapped_category = "process_trouble"
        is_resistance = True
    elif rc == "h":
        mapped_category = "privacy_harass"
        is_resistance = True
    elif rc == "b":
        mapped_category = "benefit_only"
        is_resistance = True

    if not is_resistance:
        mapped_category = "none"

    return {
        "is_resistance": is_resistance,
        "category": mapped_category,
        "raw_category": rc or "n",
    }


def _has_privacy_optout_signal(text: str) -> bool:
    content = _norm_text(text)
    if not content:
        return False
    return any(pattern.search(content) for pattern in _PRIVACY_OPTOUT_PATTERNS)


def _has_contact_optin_signal(text: str) -> bool:
    content = _norm_text(text)
    if not content:
        return False
    return any(pattern.search(content) for pattern in _CONTACT_OPTIN_PATTERNS)


def _has_price_resistance_negative_signal(text: str) -> bool:
    content = _norm_text(text)
    if not content:
        return False
    return any(pattern.search(content) for pattern in _PRICE_RESISTANCE_NEGATIVE_PATTERNS)


def _has_price_info_request_signal(text: str) -> bool:
    content = _norm_text(text)
    if not content:
        return False
    return any(pattern.search(content) for pattern in _PRICE_INFO_REQUEST_PATTERNS)


_VIOLATION_ABUSE_PATTERNS = (
    re.compile(r"(傻|蠢|丑|滚|垃圾|骗子|废物|坑人|脑子有病|傻逼|煞笔|白痴|弱智|脑残)"),
)
_VIOLATION_FINANCE_PATTERNS = (
    re.compile(r"(黑户|失信|征信黑|征信花|征信差|逾期|被执行|限高|不看征信|老赖|银行黑名单|抵押贷|搭桥垫资|垫资|过桥资金|非洲)"),
)
_VIOLATION_VEHICLE_PATTERNS = (
    re.compile(r"(抵押车|事故车|泡水车|不过户|黑车)"),
)


def _has_violation_signal(text: str) -> bool:
    """判断评论文本是否含辱骂/金融红线/违规车辆信号（与意图分类“其他”红线词一致）。"""
    content = _norm_text(text)
    if not content:
        return False
    return (
        any(pattern.search(content) for pattern in _VIOLATION_ABUSE_PATTERNS)
        or any(pattern.search(content) for pattern in _VIOLATION_FINANCE_PATTERNS)
        or any(pattern.search(content) for pattern in _VIOLATION_VEHICLE_PATTERNS)
    )


def _apply_privacy_polarity_guard(
    *,
    mapped_payload: Dict[str, Any],
    latest_user_text: str,
) -> Dict[str, Any]:
    """隐私抗性极性纠偏：区分“拒绝联系”与“主动要求联系”。

    目标：避免“给我打电话”这类主动联系诉求被误判为 privacy_harass。
    规则：
    - 仅在模型判为 privacy_harass 时触发纠偏；
    - 若文本存在明确拒绝/隐私担忧信号，保持 privacy_harass；
    - 若存在主动联系信号且不存在拒绝信号，改判为非抗性。
    """
    if not isinstance(mapped_payload, dict):
        return mapped_payload
    if _norm_text(mapped_payload.get("category")) != "privacy_harass":
        return mapped_payload

    if _has_privacy_optout_signal(latest_user_text):
        return mapped_payload
    if _has_contact_optin_signal(latest_user_text):
        return {
            "is_resistance": False,
            "category": "none",
            "raw_category": _norm_text(mapped_payload.get("raw_category")) or "h",
        }
    return mapped_payload


def _apply_price_request_polarity_guard(
    *,
    mapped_payload: Dict[str, Any],
    latest_user_text: str,
) -> Dict[str, Any]:
    """价格抗性极性纠偏：区分“索要价格信息”与“嫌贵/怕买贵”."""
    if not isinstance(mapped_payload, dict):
        return mapped_payload
    if _norm_text(mapped_payload.get("category")) != "price_high":
        return mapped_payload
    if _has_price_resistance_negative_signal(latest_user_text):
        return mapped_payload
    if _has_price_info_request_signal(latest_user_text):
        return {
            "is_resistance": False,
            "category": "none",
            "raw_category": _norm_text(mapped_payload.get("raw_category")) or "p",
        }
    return mapped_payload


def _apply_brand_trust_resistance_guard(
    *,
    mapped_payload: Dict[str, Any],
    latest_user_text: str,
) -> Dict[str, Any]:
    if not isinstance(mapped_payload, dict):
        return mapped_payload
    if bool(mapped_payload.get("is_resistance")):
        return mapped_payload
    if not _is_generic_brand_quality_challenge(latest_user_text):
        return mapped_payload
    return {
        "is_resistance": True,
        "category": "trust_risk",
        "raw_category": _norm_text(mapped_payload.get("raw_category")) or "t",
    }


def _apply_resistance_polarity_guards(
    *,
    mapped_payload: Dict[str, Any],
    latest_user_text: str,
) -> Dict[str, Any]:
    guarded = _apply_privacy_polarity_guard(
        mapped_payload=mapped_payload,
        latest_user_text=latest_user_text,
    )
    guarded = _apply_price_request_polarity_guard(
        mapped_payload=guarded,
        latest_user_text=latest_user_text,
    )
    return _apply_brand_trust_resistance_guard(
        mapped_payload=guarded,
        latest_user_text=latest_user_text,
    )


def _parse_default_resistance_payload() -> Dict[str, Any]:
    """返回抗性默认兜底输出：非抗性。"""
    return {"ir": 0, "rc": "n"}


def _parse_resistance_or_default(raw_text: str) -> Dict[str, Any]:
    """尽力解析抗性输出，失败时回退默认值（非抗性）。

    先尝试 JSON 解析，再尝试解析为抗性控制载荷，
    任何步骤失败都返回默认的非抗性结果。
    """
    parsed_obj = _parse_json_response(raw_text)
    if not parsed_obj:
        return _parse_default_resistance_payload()
    try:
        return _parse_resistance_control_payload(parsed_obj)
    except Exception:
        return _parse_default_resistance_payload()


_FOLLOWUP_DECLARATIVE_MARKERS = (
    "还有别的问题想了解也可以继续问我",
    "有别的问题想了解也可以继续问我",
    "有别的关注点也可以继续问我",
    "有别的问题也可以继续问我",
    "可以继续问我",
    "欢迎继续问我",
    "还有别的想了解哪块",
    "还想先了解哪块",
    "还关心哪块也可以直接说",
)


def _assistant_has_followup_signal(messages: List[Dict[str, str]]) -> bool:
    """保守兜底：检查历史 assistant 消息中是否已出现追问信号。

    追问信号包含两类：
    1. 问句信号："?" 或 "？"
    2. 陈述式互动邀请信号：如“也可以继续问我”“还关心哪块也可以直接说”
    """
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        if message.get("role") != "assistant":
            continue
        content = message.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        if "?" in content or "？" in content:
            return True
        lowered_content = _norm_text(content)
        if any(marker in lowered_content for marker in _FOLLOWUP_DECLARATIVE_MARKERS):
            return True
    return False


def _has_assistant_history(messages: List[Dict[str, str]]) -> bool:
    """判断历史里是否已存在 assistant 回复，用于识别首轮。"""
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        if message.get("role") != "assistant":
            continue
        content = message.get("content", "")
        if isinstance(content, str) and _norm_text(content):
            return True
        if not isinstance(content, str) and content is not None:
            return True
    return False


def _build_control_messages(
    *,
    question: str,
    conversation_messages: List[Dict[str, str]],
) -> List[Dict[str, str]]:
    """构建控制信号判定的输入消息。

    优先使用完整的多轮对话历史（仅保留 user/assistant 角色），
    如果没有对话历史则回退到单条 question 构造 user 消息。
    """
    if conversation_messages:
        filtered: List[Dict[str, str]] = []
        for item in conversation_messages:
            if not isinstance(item, dict):
                continue
            role = _norm_text(item.get("role")).lower()
            content = _norm_text(item.get("content"))
            if role not in {"user", "assistant"} or not content:
                continue
            filtered.append({"role": role, "content": content})
        if filtered:
            return filtered

    user_text = _norm_text(question)
    if user_text:
        return [{"role": "user", "content": user_text}]
    return []


def _build_user_only_messages(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """提取仅包含 user 的消息列表（用于留资判定）。"""
    user_only: List[Dict[str, str]] = []
    for item in messages or []:
        if not isinstance(item, dict):
            continue
        role = _norm_text(item.get("role")).lower()
        if role != "user":
            continue
        content = _norm_text(item.get("content"))
        if not content:
            continue
        user_only.append({"role": "user", "content": content})
    return user_only


def _has_contact_evidence(messages: List[Dict[str, str]]) -> bool:
    """本地强证据兜底：通过正则匹配识别留资证据（仅 user 消息）。

    遍历 user 消息，检查是否包含：
    - 留资完成关键词（"已留资"、"电话是"等）
    - 手机号（11位，1开头）
    - 邮箱地址
    - QQ 号
    - 微信号
    这是模型判断之外的本地兜底，确保不遗漏明显的留资行为。
    """
    for item in messages or []:
        if not isinstance(item, dict):
            continue
        content = _norm_text(item.get("content"))
        if not content:
            continue

        lowered = content.lower()
        if any(token in content for token in _CONTACT_COMPLETION_KEYWORDS):
            return True
        if _PHONE_PATTERN.search(content):
            return True
        if _EMAIL_PATTERN.search(content):
            return True
        if _QQ_ID_PATTERN.search(content):
            return True
        if _WECHAT_ID_PATTERN.search(content):
            return True
        if "email" in lowered and _EMAIL_PATTERN.search(content):
            return True
    return False


def _count_user_turns(messages: List[Dict[str, str]]) -> int:
    """统计 user 轮次数，用于判断首轮默认转化策略。"""
    return sum(
        1
        for item in messages or []
        if isinstance(item, dict)
        and _norm_text(item.get("role")).lower() == "user"
        and _norm_text(item.get("content"))
    )


def _extract_previous_assistant_text(messages: List[Dict[str, str]]) -> str:
    """提取最新 user 之前最近一条 assistant 文本，用于相邻动作交替判断。"""
    latest_user_index = -1
    for index in range(len(messages or []) - 1, -1, -1):
        item = messages[index]
        if not isinstance(item, dict):
            continue
        if _norm_text(item.get("role")).lower() == "user" and _norm_text(item.get("content")):
            latest_user_index = index
            break
    search_end = latest_user_index if latest_user_index >= 0 else len(messages or [])
    for index in range(search_end - 1, -1, -1):
        item = messages[index]
        if not isinstance(item, dict):
            continue
        if _norm_text(item.get("role")).lower() != "assistant":
            continue
        content = item.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        text = _norm_text(content)
        if text:
            return text
    return ""


def _previous_assistant_has_lead_action(previous_text: str) -> bool:
    text = _norm_text(previous_text)
    if not text:
        return False
    return any(pattern.search(text) for pattern in _PREVIOUS_ASSISTANT_EXPLICIT_LEAD_PATTERNS)


def _count_previous_assistant_lead_actions(messages: List[Dict[str, str]]) -> int:
    """统计当前用户消息前已发生的转化动作，用于平衡普通转化与逼单。"""
    latest_user_index = -1
    for index in range(len(messages or []) - 1, -1, -1):
        item = messages[index]
        if not isinstance(item, dict):
            continue
        if _norm_text(item.get("role")).lower() == "user" and _norm_text(item.get("content")):
            latest_user_index = index
            break

    search_end = latest_user_index if latest_user_index >= 0 else len(messages or [])
    lead_action_count = 0
    for item in (messages or [])[:search_end]:
        if not isinstance(item, dict) or _norm_text(item.get("role")).lower() != "assistant":
            continue
        content = item.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        if _previous_assistant_has_lead_action(content):
            lead_action_count += 1
    return lead_action_count


def _infer_previous_assistant_action(messages: List[Dict[str, str]]) -> str:
    """从上一轮回复文本判断留资、业务追问和价值动作。"""
    previous_text = _extract_previous_assistant_text(messages)
    if not previous_text:
        return "none"

    has_lead = _previous_assistant_has_lead_action(previous_text)
    has_followup = _previous_assistant_has_followup_question(previous_text)
    has_value = _previous_assistant_has_value_content(previous_text)

    if has_lead and not has_followup:
        return "value_and_lead" if has_value else "lead_only"
    if has_followup and not has_lead:
        return "value_and_followup" if has_value else "followup_only"
    if has_lead and has_followup:
        return "lead_and_followup"
    if has_value:
        return "value_only"
    return "none"


def _previous_assistant_has_followup_question(previous_text: str) -> bool:
    """业务追问必须带问号；小风车/预约/留资类转化问句不算业务追问。"""
    for unit in re.findall(r"[^。！？!?；;\n]+[。！？!?；;\n]?", previous_text):
        text = _norm_text(unit)
        if not text or ("?" not in text and "？" not in text):
            continue
        if is_business_followup_text(text):
            return True
        question_clause = re.split(r"[，,；;]", text)[-1]
        if _previous_assistant_has_lead_action(question_clause):
            continue
        return True
    return False


def _previous_assistant_has_value_content(previous_text: str) -> bool:
    """判断上一轮除追问/留资动作外，是否已包含产品价值或答疑内容。"""
    for unit in re.findall(r"[^，,。！？!?；;\n]+[，,。！？!?；;\n]?", previous_text):
        text = _norm_text(unit)
        if not text or "?" in text or "？" in text:
            continue
        if _previous_assistant_has_lead_action(text):
            continue
        if _ACTION_VALUE_SIGNAL_PATTERN.search(text) or _ACTION_CLOSING_SPEECH_SIGNAL_PATTERN.search(text):
            return True
    return False


def _previous_action_has_lead(previous_action: str) -> bool:
    return previous_action in {"lead_only", "value_and_lead", "lead_and_followup"}


def _previous_action_has_followup(previous_action: str) -> bool:
    return previous_action in {"followup_only", "value_and_followup", "lead_and_followup"}


def _lead_capture_available(lead_capture_policy: Optional[Dict[str, Any]]) -> bool:
    policy = lead_capture_policy if isinstance(lead_capture_policy, dict) else {}
    selected_channel = policy.get("selected_channel")
    return bool(policy.get("enabled") and isinstance(selected_channel, dict) and selected_channel.get("label"))


def _vehicle_reference_candidates(
    *,
    live_subjects: str,
    sell_point_doc: Optional[Dict[str, Any]],
) -> List[str]:
    candidates: List[str] = []
    def add_candidate(value: str) -> None:
        token = _norm_text(value)
        if token and token not in candidates:
            candidates.append(token)
        # 车型常见写法会省略品牌前缀，如“问界M7”被用户说成“M7”。
        # 这里补一个尾部字母数字别名，仅用于判断“用户是否已点名车型”。
        match = re.search(r"([A-Za-z]+[-\s]?\d+[A-Za-z0-9-]*)$", token)
        if match:
            alias = _norm_text(match.group(1)).replace(" ", "")
            if len(alias) >= 2 and alias not in candidates:
                candidates.append(alias)

    for name in _extract_own_vehicle_names(sell_point_doc):
        add_candidate(name)
    for alias in _split_live_subjects_aliases(live_subjects):
        if len(alias) >= 2:
            add_candidate(alias)
    return candidates


def _is_multi_vehicle_script(
    *,
    live_subjects: str,
    sell_point_doc: Optional[Dict[str, Any]],
) -> bool:
    own_vehicle_names = _extract_own_vehicle_names(sell_point_doc)
    if len(own_vehicle_names) >= 2:
        return True
    return len(_split_live_subjects_aliases(live_subjects)) >= 2


def _latest_text_has_vehicle_reference(
    latest_user_text: str,
    *,
    live_subjects: str,
    sell_point_doc: Optional[Dict[str, Any]],
) -> bool:
    text = _norm_text(latest_user_text)
    if not text:
        return False
    return any(candidate and candidate in text for candidate in _vehicle_reference_candidates(
        live_subjects=live_subjects,
        sell_point_doc=sell_point_doc,
    ))


def _classify_action_intent(
    *,
    latest_user_text: str,
    intent_classification: Dict[str, Any],
    competitor_precheck: Dict[str, Any],
) -> str:
    """把已判定的意图类别映射为动作策略意图。"""
    if bool((competitor_precheck or {}).get("force_competitor_intent")):
        return "competitor"
    intent = _normalize_intent_label((intent_classification or {}).get("intent")) or "其他"

    mapping = {
        "产品咨询": "product",
        "价格咨询": "price",
        "点位细节": "point_detail",
        "闲聊": "chat",
        "闲聊-跨品类": "cross_category_chat",
        "竞品咨询": "competitor",
        "其他": "other",
    }
    return mapping.get(intent, "other")


def _is_point_detail_exempt_for_action(
    *,
    latest_user_text: str,
    action_intent: str,
    live_subjects: str,
    sell_point_doc: Optional[Dict[str, Any]],
) -> bool:
    """汽车多车型缺车型的单点细节请求可连续追问，不受普通交替限制。"""
    if action_intent != "point_detail":
        return False
    if not _infer_point_detail_exemption_from_text(latest_user_text):
        return False
    if not _is_multi_vehicle_script(live_subjects=live_subjects, sell_point_doc=sell_point_doc):
        return False
    return not _latest_text_has_vehicle_reference(
        latest_user_text,
        live_subjects=live_subjects,
        sell_point_doc=sell_point_doc,
    )


def _make_action_policy_control(**overrides: Any) -> Dict[str, Any]:
    payload = dict(DEFAULT_ACTION_POLICY_CONTROL)
    payload.update(overrides)
    payload["lead_capture_required"] = bool(payload.get("lead_capture_required"))
    payload["closing_speech_required"] = bool(payload.get("closing_speech_required"))
    closing_speech_style = _norm_text(payload.get("closing_speech_style"))
    payload["closing_speech_style"] = (
        closing_speech_style
        if payload["closing_speech_required"] and closing_speech_style in _CLOSING_SPEECH_STYLE_SEQUENCE
        else "none"
    )
    payload["followup_required"] = bool(payload.get("followup_required"))
    payload["value_required"] = bool(payload.get("value_required"))
    payload["conversion_completed"] = bool(payload.get("conversion_completed"))
    payload["ack_contact_only"] = bool(payload.get("ack_contact_only"))
    payload["point_detail_exempt"] = bool(payload.get("point_detail_exempt"))
    payload["bypass_alternation"] = bool(payload.get("bypass_alternation"))
    payload["lead_capture_available"] = bool(payload.get("lead_capture_available"))
    payload["first_turn"] = bool(payload.get("first_turn"))
    return payload


def _action_flags(required_action: str) -> Dict[str, bool]:
    return {
        "lead_capture_required": required_action in {
            "lead_capture",
            "lead_capture_and_followup",
            "value_and_lead_capture",
        },
        "followup_required": required_action in {
            "followup",
            "lead_capture_and_followup",
            "value_and_followup",
        },
        "value_required": required_action in {
            "lead_capture",
            "followup",
            "value_only",
            "lead_capture_and_followup",
            "value_and_lead_capture",
            "value_and_followup",
        },
        "ack_contact_only": required_action == "ack_contact_only",
    }


def _closing_speech_style_for_conversion_count(previous_conversion_count: int) -> str:
    """为每次逼单轮换紧迫切面，避免反复使用同一种“先锁”话术。"""
    urgency_turn_index = (previous_conversion_count - 1) // 2
    return _CLOSING_SPEECH_STYLE_SEQUENCE[urgency_turn_index % len(_CLOSING_SPEECH_STYLE_SEQUENCE)]


def _policy_from_action(
    *,
    common: Dict[str, Any],
    required_action: str,
    reason: str,
    force_value_required: bool = False,
    **overrides: Any,
) -> Dict[str, Any]:
    common_payload = dict(common)
    previous_conversion_count = int(common_payload.pop("_previous_conversion_count", 0))
    flags = _action_flags(required_action)
    if force_value_required:
        flags["value_required"] = True
    flags.update(overrides)
    flags.pop("closing_speech_required", None)
    # 首次转化固定为普通收口；其后每出现一次转化便切换一次模式，长期保持五五开。
    closing_speech_required = bool(
        flags.get("lead_capture_required")
        and not common_payload.get("first_turn")
        and previous_conversion_count % 2 == 1
    )
    closing_speech_style = (
        _closing_speech_style_for_conversion_count(previous_conversion_count)
        if closing_speech_required
        else "none"
    )
    return _make_action_policy_control(
        **common_payload,
        required_action=required_action,
        **flags,
        closing_speech_required=closing_speech_required,
        closing_speech_style=closing_speech_style,
        reason=reason,
    )


def _model_required_action(action_policy_model_hint: Optional[Dict[str, Any]]) -> str:
    if not isinstance(action_policy_model_hint, dict):
        return ""
    return _normalize_required_action(action_policy_model_hint.get("required_action"))


def infer_action_policy_control(
    *,
    messages: List[Dict[str, str]],
    live_subjects: str,
    sell_point_doc: Optional[Dict[str, Any]],
    lead_capture_policy: Optional[Dict[str, Any]],
    has_user_contact: bool,
    competitor_precheck: Dict[str, Any],
    intent_classification: Dict[str, Any],
    action_policy_model_hint: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """根据意图类别和上一轮回复模式生成汽车行业动作策略。"""
    latest_user_text = _extract_latest_user_text(messages)
    first_turn = not _has_assistant_history(messages)
    previous_action = _infer_previous_assistant_action(messages)
    lead_available = _lead_capture_available(lead_capture_policy)
    action_intent = _classify_action_intent(
        latest_user_text=latest_user_text,
        intent_classification=intent_classification,
        competitor_precheck=competitor_precheck,
    )
    point_detail_exempt = _is_point_detail_exempt_for_action(
        latest_user_text=latest_user_text,
        action_intent=action_intent,
        live_subjects=live_subjects,
        sell_point_doc=sell_point_doc,
    )
    model_action = _model_required_action(action_policy_model_hint)
    completion_state = build_conversion_completion_state(
        messages=messages,
        lead_capture_policy=lead_capture_policy,
        has_user_contact=has_user_contact,
    )
    common = {
        "action_intent": action_intent,
        "previous_action": previous_action,
        "lead_capture_available": lead_available,
        "first_turn": first_turn,
        "point_detail_exempt": point_detail_exempt,
        "conversion_completion_type": _norm_text(completion_state.get("conversion_completion_type")),
        "completion_reply_style": _norm_text(completion_state.get("completion_reply_style")),
        "is_product_conversion_flow": bool(completion_state.get("is_product_conversion_flow")),
        "_previous_conversion_count": _count_previous_assistant_lead_actions(messages),
        "model_required_action": model_action,
        "model_reason": _norm_text((action_policy_model_hint or {}).get("reason")) if isinstance(action_policy_model_hint, dict) else "",
        "model_parse_success": bool((action_policy_model_hint or {}).get("parse_success")) if isinstance(action_policy_model_hint, dict) else False,
    }

    if completion_state.get("conversion_completed"):
        return _policy_from_action(
            common=common,
            required_action="ack_contact_only",
            reason=_norm_text(completion_state.get("conversion_completion_type")) or "conversion_already_completed",
            conversion_completed=True,
            force_value_required=True,
        )

    if point_detail_exempt:
        # 单点细节缺车型时，本轮必须做可见答疑+车型选择反问；首轮再叠加当前渠道留资。
        lead_required = bool(first_turn and lead_available)
        return _policy_from_action(
            common=common,
            required_action="lead_capture_and_followup" if lead_required else "followup",
            reason="point_detail_missing_vehicle_exemption",
            bypass_alternation=True,
            force_value_required=True,
        )

    if action_intent == "other":
        return _policy_from_action(
            common=common,
            required_action="none",
            reason="other_intent_no_conversion_action",
        )

    if action_intent == "point_detail":
        return _policy_from_action(
            common=common,
            required_action="none",
            reason="point_detail_location_reply_empty_no_conversion_action",
        )

    if first_turn:
        lead_required = bool(lead_available)
        required_action = (
            "value_and_lead_capture"
            if lead_required and action_intent in {"chat", "cross_category_chat", "competitor"}
            else ("lead_capture" if lead_required else "value_only")
        )
        return _policy_from_action(
            common=common,
            required_action=required_action,
            reason="first_turn_default_lead_capture" if lead_required else "first_turn_no_lead_channel",
            force_value_required=action_intent in {"chat", "cross_category_chat", "competitor"} or not lead_required,
        )

    if action_intent in {"product", "price"}:
        if _previous_action_has_followup(previous_action):
            lead_required = bool(lead_available)
            return _policy_from_action(
                common=common,
                required_action="lead_capture" if lead_required else "followup",
                reason="alternate_after_previous_followup" if lead_required else "lead_unavailable_keep_followup",
            )
        if _previous_action_has_lead(previous_action):
            return _policy_from_action(
                common=common,
                required_action="followup",
                reason="alternate_after_previous_lead",
            )
        lead_required = bool(lead_available)
        return _policy_from_action(
            common=common,
            required_action="lead_capture" if lead_required else "followup",
            reason="product_price_default_conversion" if lead_required else "product_price_no_conversion_channel",
        )

    if action_intent in {"chat", "cross_category_chat", "competitor"}:
        lead_required = bool(lead_available)
        return _policy_from_action(
            common=common,
            required_action="value_and_lead_capture" if lead_required else "value_only",
            reason="chat_competitor_forced_conversion" if lead_required else "chat_competitor_no_conversion_channel",
            force_value_required=True,
        )

    return _policy_from_action(
        common=common,
        required_action="value_only",
        reason="fallback_value_only",
        force_value_required=True,
    )


def _build_effective_request_messages(
    *,
    memory: MemoryManager,
    user_prompt: Optional[str] = None,
    conversation_messages: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """按当前 send_prompt 用法预估最终发给模型的消息数组，便于排查 system_prompt 是否重复。"""
    effective_messages: List[Dict[str, Any]] = []
    for item in memory.get_conversation_history():
        if isinstance(item, dict):
            effective_messages.append(dict(item))

    if conversation_messages is not None:
        normalized_conversation: List[Dict[str, Any]] = []
        for item in conversation_messages:
            if not isinstance(item, dict):
                continue
            role = _norm_text(item.get("role")).lower()
            content = item.get("content")
            if role not in {"system", "user", "assistant"} or not isinstance(content, str):
                continue
            normalized_content = _norm_text(content)
            if not normalized_content:
                continue
            normalized_conversation.append({"role": role, "content": normalized_content})
        effective_messages.extend(normalized_conversation)
    else:
        normalized_user_prompt = _norm_text(user_prompt)
        if normalized_user_prompt:
            effective_messages.append({"role": "user", "content": normalized_user_prompt})
    return effective_messages


def _log_control_model_request(
    *,
    control_name: str,
    model_name: str,
    system_prompt: str,
    user_prompt: Optional[str],
    conversation_messages: Optional[List[Dict[str, Any]]],
    memory: MemoryManager,
    max_tokens: int,
    temperature: float,
    response_format: Optional[Dict[str, Any]],
) -> None:
    """打印控制模型调用摘要；完整 payload 仅在排查 prompt 时按环境变量打开。"""
    memory_history = memory.get_conversation_history()
    effective_messages = _build_effective_request_messages(
        memory=memory,
        user_prompt=user_prompt,
        conversation_messages=conversation_messages,
    )
    if not _runtime_control_full_probe_enabled():
        logger.info(
            "[runtime_control][probe] %s request summary - model: %s, temperature: %s, max_tokens: %s, response_format: %s, system_prompt_len: %s, user_prompt_len: %s, conversation_messages_count: %s, memory_history_count: %s, effective_messages_count: %s",
            control_name,
            model_name,
            temperature,
            max_tokens,
            1 if response_format else 0,
            len(system_prompt or ""),
            len(user_prompt or ""),
            len(conversation_messages or []),
            len(memory_history),
            len(effective_messages),
        )
        return

    payload = {
        "industry": "automotive",
        "control_name": control_name,
        "model": model_name,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": response_format,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "conversation_messages": conversation_messages or [],
        "memory_history": memory_history,
        "effective_messages": effective_messages,
    }
    logger.info(
        "[runtime_control][probe] %s request payload: %s",
        control_name,
        json.dumps(payload, ensure_ascii=False, default=str),
    )


def _log_control_model_response(
    *,
    control_name: str,
    model_name: str,
    raw_text: str,
    parsed_obj: Any,
    parsed_value: Any,
    parse_error: Optional[Exception] = None,
) -> None:
    if not _runtime_control_full_probe_enabled():
        logger.info(
            "[runtime_control][probe] %s response summary - model: %s, raw_text_len: %s, parse_error: %s, mapped_value: %s",
            control_name,
            model_name,
            len(raw_text or ""),
            str(parse_error) if parse_error else "",
            json.dumps(parsed_value, ensure_ascii=False, default=str),
        )
        return

    payload = {
        "industry": "automotive",
        "control_name": control_name,
        "model": model_name,
        "raw_text": raw_text,
        "parsed_obj": parsed_obj,
        "mapped_value": parsed_value,
        "parse_error": str(parse_error) if parse_error else "",
    }
    logger.info(
        "[runtime_control][probe] %s response payload: %s",
        control_name,
        json.dumps(payload, ensure_ascii=False, default=str),
    )


async def _invoke_control_model(
    *,
    client: UnifiedClient,
    control_name: str,
    control_system_prompt: str,
    max_tokens: int,
    parser,
    fallback_value,
    user_prompt: Optional[str] = None,
    conversation_messages: Optional[List[Dict[str, Any]]] = None,
) -> tuple[Any, float]:
    """统一执行控制任务模型调用。

    通用控制模型调用框架，支持：
    - 按优先级遍历 CONTROL_INFER_MODELS 中的模型列表
    - 固定使用 temperature=0.0 追求稳定输出
    - 调用失败时自动重试（去除 response_format 后重试）
    - 模型不可用时自动切换到下一个模型
    - 返回解析结果和调用耗时（毫秒）

    参数：
        client: LLM 客户端
        control_name: 控制任务名称（用于日志）
        control_system_prompt: 控制任务的系统提示词
        max_tokens: 最大输出 token 数
        parser: 解析函数，将 JSON dict 转为业务对象
        fallback_value: 解析失败时的兜底值
    """
    start_time = time.perf_counter()
    last_error: Optional[Exception] = None
    request_count = len(conversation_messages) if conversation_messages is not None else (1 if _norm_text(user_prompt) else 0)

    for idx, model_name in enumerate(CONTROL_INFER_MODELS):
        logger.info(
            "[runtime_control] %s started - model: %s, messages_count: %s",
            control_name,
            model_name,
            request_count,
        )
        if control_name == "competitor_precheck" and user_prompt is not None:
            logger.info(
                "[runtime_control] competitor_precheck request payload: %s",
                user_prompt,
            )
        memory = MemoryManager(system_prompt=control_system_prompt, stateful=False)
        # 控制任务固定低温度，追求稳定输出。
        response_format = {"type": "json_object"}
        send_args = {
            "memory_manager": memory,
            "model": model_name,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "response_format": response_format,
        }
        if conversation_messages is not None:
            send_args["conversation_messages"] = conversation_messages
        else:
            send_args["user_prompt"] = user_prompt or ""
        _log_control_model_request(
            control_name=control_name,
            model_name=model_name,
            system_prompt=control_system_prompt,
            user_prompt=user_prompt,
            conversation_messages=conversation_messages,
            memory=memory,
            max_tokens=max_tokens,
            temperature=0.0,
            response_format=response_format,
        )

        try:
            try:
                resp = await client.send_prompt(**send_args)
            except RuntimeError as first_err:
                if "response_format" in send_args:
                    logger.warning(
                        "[runtime_control] %s call with response_format failed for model %s, retrying without response_format: %s",
                        control_name,
                        model_name,
                        first_err,
                    )
                else:
                    logger.warning(
                        "[runtime_control] %s call failed for model %s, retrying once with same args: %s",
                        control_name,
                        model_name,
                        first_err,
                    )
                retry_args = dict(send_args)
                retry_args.pop("response_format", None)
                resp = await client.send_prompt(**retry_args)

            raw_text = _get_message_content(resp)
            parsed_obj = _parse_json_response(raw_text)
            parsed_value = fallback_value
            parse_error: Optional[Exception] = None
            if parsed_obj:
                try:
                    parsed_value = parser(parsed_obj)
                except Exception as exc:
                    parse_error = exc
                    parsed_value = fallback_value
            _log_control_model_response(
                control_name=control_name,
                model_name=model_name,
                raw_text=raw_text,
                parsed_obj=parsed_obj,
                parsed_value=parsed_value,
                parse_error=parse_error,
            )

            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            logger.info(
                "[runtime_control] %s completed - model: %s, prompt_latency_ms: %.2f",
                control_name,
                model_name,
                elapsed_ms,
            )
            return parsed_value, elapsed_ms
        except Exception as exc:
            last_error = exc
            has_next = idx < len(CONTROL_INFER_MODELS) - 1
            if has_next:
                logger.warning(
                    "[runtime_control] %s failed with model %s, falling back to next model: %s",
                    control_name,
                    model_name,
                    exc,
                )
                continue
            break

    if last_error is not None:
        raise last_error
    raise RuntimeError(f"{control_name} failed without a concrete error")


async def infer_followup_control_with_llm(
    *,
    client: UnifiedClient,
    messages: List[Dict[str, str]],
) -> tuple[str, bool, float]:
    """追问控制判定：规则优先，灰区再调用小模型确认。"""
    window_policy = infer_followup_window_policy(messages, industry="automotive")
    if is_followup_window_hard_veto(window_policy):
        logger.info(
            "[runtime_control] followup_control hard-veto - source: %s, user_turn_count: %s, fh: %s, fr: %s",
            window_policy.source,
            window_policy.user_turn_count,
            "a" if window_policy.followup_history == "asked" else "n",
            1 if window_policy.followup_required_this_turn else 0,
        )
        return (
            window_policy.followup_history,
            window_policy.followup_required_this_turn,
            0.0,
        )
    if is_followup_window_hard_pass(window_policy):
        logger.info(
            "[runtime_control] followup_control hard-pass - source: %s, user_turn_count: %s, fh: %s, fr: %s",
            window_policy.source,
            window_policy.user_turn_count,
            "a" if window_policy.followup_history == "asked" else "n",
            1 if window_policy.followup_required_this_turn else 0,
        )
        return (
            window_policy.followup_history,
            window_policy.followup_required_this_turn,
            0.0,
        )
    if not is_followup_window_ambiguous(window_policy):
        logger.info(
            "[runtime_control] followup_control policy-fallback - source: %s, user_turn_count: %s, fh: %s, fr: %s",
            window_policy.source,
            window_policy.user_turn_count,
            "a" if window_policy.followup_history == "asked" else "n",
            1 if window_policy.followup_required_this_turn else 0,
        )
        return (
            window_policy.followup_history,
            window_policy.followup_required_this_turn,
            0.0,
        )

    inferred, delay_ms = await _invoke_control_model(
        client=client,
        control_name="followup_control",
        control_system_prompt=followup_control_system_prompt,
        max_tokens=120,
        parser=_parse_followup_control_payload,
        fallback_value={
            "followup_history": window_policy.followup_history,
            "followup_required_this_turn": window_policy.followup_required_this_turn,
        },
        conversation_messages=messages,
    )
    followup_history = inferred.get("followup_history", window_policy.followup_history)
    followup_required_this_turn = inferred.get(
        "followup_required_this_turn",
        window_policy.followup_required_this_turn,
    )
    if followup_history == "asked":
        followup_required_this_turn = False
    logger.info(
        "[runtime_control] followup_control model-confirmed - source: %s, user_turn_count: %s, fh: %s, fr: %s, prompt_latency_ms: %.2f",
        window_policy.source,
        window_policy.user_turn_count,
        "a" if followup_history == "asked" else "n",
        1 if followup_required_this_turn else 0,
        delay_ms,
    )
    return (
        followup_history,
        bool(followup_required_this_turn),
        delay_ms,
    )


async def infer_lead_contact_with_llm(
    *,
    client: UnifiedClient,
    messages: List[Dict[str, str]],
) -> tuple[bool, float]:
    """留资状态判定：模型输出 + 本地强证据兜底。

    调用轻量级模型判断用户是否已留资，
    额外的本地兜底：即使模型判断为「未留资」，
    如果 user 消息中包含手机号/邮箱/微信号/QQ/留资关键词，也强制标记为「已留资」。
    """
    lead_contact_messages = _build_user_only_messages(messages)
    if _has_contact_evidence(lead_contact_messages):
        # 强证据命中时无需再请求小模型，既降低延迟，也避免已留资场景被模型误判。
        logger.info(
            "[runtime_control] lead_contact_control local-evidence hit - hc: 1, prompt_latency_ms: 0.00"
        )
        return True, 0.0

    has_user_contact, delay_ms = await _invoke_control_model(
        client=client,
        control_name="lead_contact_control",
        control_system_prompt=lead_contact_control_system_prompt,
        max_tokens=80,
        parser=_parse_lead_contact_control_payload,
        fallback_value=DEFAULT_HAS_USER_CONTACT,
        conversation_messages=messages,
    )
    fallback_contact_hit = _has_contact_evidence(lead_contact_messages)
    # 留资状态采用“单向强证据兜底”：
    # - 模型判未留资但命中强证据 -> 修正为已留资。
    # 不做“模型判已留资但未命中强证据 -> 回退未留资”，
    # 以避免依赖可枚举规则导致的漏判。
    if not has_user_contact and fallback_contact_hit:
        has_user_contact = True
    logger.info(
        "[runtime_control] lead_contact_control result - hc: %s, fallback_contact_hit: %s, prompt_latency_ms: %.2f",
        1 if has_user_contact else 0,
        fallback_contact_hit,
        delay_ms,
    )
    return bool(has_user_contact), delay_ms


async def infer_resistance_with_llm(
    *,
    client: UnifiedClient,
    messages: List[Dict[str, str]],
) -> tuple[Dict[str, Any], float]:
    """抗性判定：仅识别最新评论并返回映射后的业务类别。

    与追问/留资控制不同，抗性判定只关注最新一条用户评论，
    以缩短输入、降低延迟。返回包含 is_resistance/category/raw_category 的字典。
    """
    resistance_messages = _build_resistance_control_messages(messages)
    if not resistance_messages:
        return dict(DEFAULT_RESISTANCE_CONTROL), 0.0

    start_time = time.perf_counter()
    last_error: Optional[Exception] = None
    for idx, model_name in enumerate(CONTROL_INFER_MODELS):
        logger.info(
            "[runtime_control] resistance_control started - model: %s, messages_count: %s",
            model_name,
            len(resistance_messages),
        )
        try:
            memory = MemoryManager(system_prompt=resistance_control_system_prompt, stateful=False)
            response_format = {"type": "json_object"}
            _log_control_model_request(
                control_name="resistance_control",
                model_name=model_name,
                system_prompt=resistance_control_system_prompt,
                user_prompt=None,
                conversation_messages=resistance_messages,
                memory=memory,
                max_tokens=80,
                temperature=0.0,
                response_format=response_format,
            )
            send_args = {
                "memory_manager": memory,
                "conversation_messages": resistance_messages,
                "model": model_name,
                "temperature": 0.0,
                "max_tokens": 80,
                "response_format": response_format,
            }
            try:
                resp = await client.send_prompt(**send_args)
            except RuntimeError as first_err:
                logger.warning(
                    "[runtime_control] resistance_control call with response_format failed for model %s, retrying without response_format: %s",
                    model_name,
                    first_err,
                )
                retry_args = dict(send_args)
                retry_args.pop("response_format", None)
                resp = await client.send_prompt(**retry_args)
            raw_text = _get_message_content(resp)
            raw_payload = _parse_resistance_or_default(raw_text)
            mapped_payload = _map_resistance_result(parsed_payload=raw_payload)
            latest_user_text = _norm_text(resistance_messages[0].get("content")) if resistance_messages else ""
            guarded_payload = _apply_resistance_polarity_guards(
                mapped_payload=mapped_payload,
                latest_user_text=latest_user_text,
            )
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            _log_control_model_response(
                control_name="resistance_control",
                model_name=model_name,
                raw_text=raw_text,
                parsed_obj=raw_payload,
                parsed_value=guarded_payload,
            )
            logger.info(
                "[runtime_control] resistance_control mapped output - model: %s, raw: %s, mapped: %s, guarded: %s, prompt_latency_ms: %.2f",
                model_name,
                json.dumps(raw_payload, ensure_ascii=False),
                json.dumps(mapped_payload, ensure_ascii=False),
                json.dumps(guarded_payload, ensure_ascii=False),
                elapsed_ms,
            )
            return guarded_payload, elapsed_ms
        except Exception as exc:
            last_error = exc
            has_next = idx < len(CONTROL_INFER_MODELS) - 1
            if has_next:
                logger.warning(
                    "[runtime_control] resistance_control failed with model %s, falling back to next model: %s",
                    model_name,
                    exc,
                )
                continue
            break

    if last_error is not None:
        logger.warning(
            "[runtime_control] resistance_control failed, fallback to default: %s",
            last_error,
        )
    return dict(DEFAULT_RESISTANCE_CONTROL), 0.0


def _build_competitor_precheck_system_prompt(
    *,
    recent_user_history: str,
    vehicle_catalog_names: str = "",
) -> str:
    return (
        competitor_precheck_system_prompt
        .replace("{recent_user_history}", _norm_text(recent_user_history) or "无")
        .replace("{vehicle_catalog_names}", _norm_text(vehicle_catalog_names) or "无")
    )


def _match_comment_against_catalog(
    latest_user_text: str,
    vehicle_catalog: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """规则兜底：直接用用户评论文本匹配门店目录（不依赖小模型抽名）。

    按「车型名 > 车系名」且「更长名优先」的顺序，在 spec_to_series / series_details
    中找评论里出现过的目录名；命中则走 lookup_series_detail 权威检索（含车型级停售修正）。
    用于小模型漏抽/漏判车名（sn/spn 为空或判成 none/unknown）时的确定性补齐。
    """
    if not latest_user_text or not isinstance(vehicle_catalog, dict):
        return None
    details = vehicle_catalog.get("series_details")
    spec_map = vehicle_catalog.get("spec_to_series")
    if not isinstance(details, dict):
        return None
    compact_text = _compact_vehicle_entity_text(latest_user_text)
    if not compact_text:
        return None
    # 车型名更具体，优先匹配；更长名优先避免"瑞虎8"抢在"瑞虎8 PLUS"前
    if isinstance(spec_map, dict):
        for spec_name in sorted(spec_map.keys(), key=len, reverse=True):
            if spec_name and _compact_vehicle_entity_text(spec_name) in compact_text:
                hit = lookup_series_detail(vehicle_catalog, spec_name=spec_name)
                if hit:
                    return hit
    # 车系名匹配
    for series_key in sorted(details.keys(), key=len, reverse=True):
        if series_key and _compact_vehicle_entity_text(series_key) in compact_text:
            return dict(details[series_key])
    return None


_EXTERNAL_VEHICLE_SUFFIX_PATTERN = re.compile(
    r"[\u4e00-\u9fffA-Za-z0-9·.+-]{2,24}(?:旅行车|轿车|SUV|MPV|越野车)"
)
_EXTERNAL_VEHICLE_VERSION_PATTERN = re.compile(
    r"[\u4e00-\u9fffA-Za-z]{1,12}(?:Plus|plus|Pro|pro|Max|max|Ultra|ultra|GT)(?![A-Za-z])"
)
_EXTERNAL_VEHICLE_ALNUM_PATTERN = re.compile(
    r"[A-Za-z]{1,8}\s*\d{1,4}(?![A-Za-z0-9])"
)
_EXTERNAL_VEHICLE_CJK_ALNUM_PATTERN = re.compile(
    r"[\u4e00-\u9fff]{2,8}[A-Za-z]{1,8}\s*\d{1,4}(?![A-Za-z0-9])"
)
_EXTERNAL_VEHICLE_LEADING_WORDS_PATTERN = re.compile(
    r"^(?:我想|帮我|想|请)?(?:介绍(?:下|一下)?|说说|讲讲|了解(?:下|一下)?|看看|看下|问下|请问|新款|全新)"
)


def _extract_external_vehicle_entity(latest_user_text: str) -> str:
    """从未命中目录的评论中提取明确车辆实体，避免把泛问升级为 external。

    这里只覆盖可观察的车型形态（旅行车/Plus/Pro/字母数字车型），不尝试用常识补全
    品牌或车型，因此“最大载重多少”等没有车辆实体的泛问仍保持 unknown/none。
    """
    text = _norm_text(latest_user_text)
    if not text:
        return ""
    candidates: List[str] = []
    for pattern in (
        _EXTERNAL_VEHICLE_SUFFIX_PATTERN,
        _EXTERNAL_VEHICLE_VERSION_PATTERN,
        _EXTERNAL_VEHICLE_CJK_ALNUM_PATTERN,
        _EXTERNAL_VEHICLE_ALNUM_PATTERN,
    ):
        candidates.extend(match.group(0) for match in pattern.finditer(text))

    def candidate_rank(value: str) -> tuple[int, int, str]:
        has_cjk = bool(re.search(r"[\u4e00-\u9fff]", value))
        has_latin_or_digit = bool(re.search(r"[A-Za-z0-9]", value))
        # “小米SU7”优先于同一文本里被短正则抽出的“SU7”；其余按最长实体优先。
        return (0 if has_cjk and has_latin_or_digit else 1, -len(value), value)

    for candidate in sorted(candidates, key=candidate_rank):
        normalized = _norm_text(candidate)
        previous = ""
        while normalized and normalized != previous:
            previous = normalized
            normalized = _EXTERNAL_VEHICLE_LEADING_WORDS_PATTERN.sub("", normalized)
        normalized = normalized.strip(" ，,。！？!?：:；;()（）")
        if len(normalized) >= 2:
            return normalized
    return ""


def _extract_external_brand_from_entity(entity_name: str) -> str:
    """仅从“品牌+车型”明显组合中提取用户直写的品牌，不为单字车型补品牌。"""
    entity = _norm_text(entity_name)
    if not entity:
        return ""
    match = re.fullmatch(
        r"([\u4e00-\u9fff]{2,8})(?:旅行车|轿车|SUV|MPV|越野车|[A-Za-z]{1,8}\s*\d{1,4})",
        entity,
    )
    return _norm_text(match.group(1)) if match else ""


def _resolve_vehicle_match_context(
    competitor_precheck: Dict[str, Any],
    *,
    vehicle_catalog: Optional[Dict[str, Any]],
    latest_user_text: str = "",
) -> Dict[str, Any]:
    """把小模型车型归属输出解析为权威 vehicle_match 上下文（§6 两段判定的第二段）。

    权威分类以本地检索为准：小模型只负责对照 names_text 做模糊名称匹配，
    source/fact_text 由 series_details 检索结果决定（车型级停售修正含在内）；
    模型判 external 时用目录外实体名（vm.sn）兜底再检索一次，防目录内车辆被误判为竞品。
    """
    match = dict(DEFAULT_VEHICLE_MATCH)
    model_output = (
        competitor_precheck.get("vehicle_match_model")
        if isinstance(competitor_precheck, dict)
        else None
    )
    if not isinstance(model_output, dict):
        model_output = {}
    model_source = _norm_text(model_output.get("source")) or "none"
    match["model_source"] = model_source
    match["catalog_available"] = isinstance(vehicle_catalog, dict)
    series_name = _norm_text(model_output.get("series_name"))
    spec_name = _norm_text(model_output.get("spec_name"))
    if not match["catalog_available"]:
        # 旧缓存无目录：无法做权威检索；external 分类原样保留（目录外竞品承接不回退），
        # 其余来源不做强制分类
        if model_source == "external":
            match["matched"] = False
            match["source"] = "external"
            match["series_name"] = series_name
        return match

    entry: Optional[Dict[str, Any]] = None
    if model_source in {"live", "in_sale", "not_in_sale"} and (series_name or spec_name):
        entry = lookup_series_detail(vehicle_catalog, series_name=series_name, spec_name=spec_name)
    elif model_source in {"external", "unknown"} and (series_name or spec_name):
        # external：防模型误判，目录外实体名（vm.sn 车型/车系名）再试一次本地检索，命中按目录权威分类；
        # unknown：规则兜底，小模型抽到了车名也本地检索一次，命中按目录分类、未命中下方判 external。
        entity_name = series_name or spec_name
        entry = lookup_series_detail(
            vehicle_catalog,
            series_name=entity_name,
            spec_name=entity_name,
        )

    if entry is None and latest_user_text:
        # 规则兜底：小模型没抽出车名或判成 none/unknown 时，直接用评论文本匹配门店目录，
        # 命中即按目录权威分类（覆盖"艾瑞泽8颜色/瑞虎7空间"这类被小模型漏判的场景）。
        entry = _match_comment_against_catalog(latest_user_text, vehicle_catalog)

    if entry is None and model_source in {"none", "unknown"}:
        # 目录外实体兜底：只识别带明确车型后缀/版本形态的文本，避免“最大载重多少”
        # 这类泛问被误判为竞品。实体仍不携带任何推测出的品牌或事实。
        external_entity = _extract_external_vehicle_entity(latest_user_text)
        if external_entity:
            match["matched"] = False
            match["source"] = "external"
            match["series_name"] = external_entity
            return match

    if entry is None:
        # 未命中门店目录：external 保持目录边界判定，其余无法确认的按 unknown 承接
        if model_source == "external":
            match["matched"] = False
            match["source"] = "external"
            # 目录外实体名原样保留（用户提到的车型/车系名），供 external 话术与后处理使用
            match["series_name"] = series_name
        elif model_source in {"live", "in_sale", "not_in_sale"}:
            # 小模型已判目录内类别但漏填车系/车型名（sn/spn 空），无法精确检索 fact_text。
            # 保留其目录内语义，避免门店在售/不在售车被降级 unknown 后走无约束链路；
            # series_name 缺省时由控制块兜底为"这款车"。
            match["matched"] = False
            match["source"] = model_source
        elif model_source == "unknown" and (series_name or spec_name):
            # 规则兜底：小模型判 unknown 但抽到了车名、目录查不到 → 判 external，
            # 避免落到 unknown 后走"产品兜底"而不是"门店非在售"承接。
            match["matched"] = False
            match["source"] = "external"
            match["series_name"] = series_name
        elif model_source == "unknown":
            match["source"] = "unknown"
        return match

    source = _norm_text(entry.get("source"))
    if source not in {"live", "in_sale", "not_in_sale"}:
        source = "unknown"
    match.update(
        {
            "matched": True,
            "source": source,
            "series_name": _norm_text(entry.get("series_name")),
            "spec_name": _norm_text(entry.get("matched_spec_name")),
            "brand_name": _norm_text(entry.get("brand_name")),
            "matched_level": _norm_text(entry.get("matched_by")) or "series",
            "fact_text": _norm_text(entry.get("fact_text")),
            "spec_names": [name for name in (entry.get("spec_names") or []) if _norm_text(name)],
            "not_in_sale_spec_names": [
                name for name in (entry.get("not_in_sale_spec_names") or []) if _norm_text(name)
            ],
        }
    )
    return match


def _apply_vehicle_match_to_precheck(
    result: Dict[str, Any],
    *,
    vehicle_catalog: Optional[Dict[str, Any]],
    latest_user_text: str = "",
) -> Dict[str, Any]:
    """车型归属权威归一：写入 vehicle_match，并把门店目录命中的车辆从竞品标记中摘出（§7.3）。"""
    if not isinstance(result, dict):
        return result
    # 先让 resolve 消费 vehicle_match_model，再移除临时中转字段（顺序颠倒会导致小模型输出丢失）
    match = _resolve_vehicle_match_context(
        result,
        vehicle_catalog=vehicle_catalog,
        latest_user_text=latest_user_text,
    )
    result.pop("vehicle_match_model", None)
    result["vehicle_match"] = match
    # 门店价格口径透传：供价格泛问（未命中具体车）兜底，随竞品载荷一起供 answer 侧消费
    if isinstance(vehicle_catalog, dict):
        result["store_price_scope"] = vehicle_catalog.get("store_price_scope")
    if (
        match.get("source") in {"live", "in_sale", "not_in_sale"}
        and result.get("has_competitor_project")
    ):
        logger.info(
            "[runtime_control] competitor_precheck reset by vehicle_catalog hit - series: %s, spec: %s, source: %s",
            match.get("series_name"),
            match.get("spec_name"),
            match.get("source"),
        )
        result.update(
            {
                "has_competitor_project": False,
                "competitor_project_name": "",
                "explicit_external_brand": False,
                "external_brand_name": "",
                "external_brand_source": "unknown",
                "force_competitor_intent": False,
            }
        )
    # 目录外车辆且用户原话未点名外部品牌（external_brand_source=unknown）：
    # 按业务口径"竞品=明确点名了不同品牌"，该场景不是明确竞品，
    # 解除竞品强制意图让意图回归产品/价格咨询；竞品标记与 bs=unknown
    # 中性承接口径保留（约束话术：不猜品牌、不说不卖），回复结构仍走 external 固定承接句式
    if (
        match.get("source") == "external"
        and result.get("has_competitor_project")
        and result.get("force_competitor_intent")
        and not result.get("explicit_external_brand")
    ):
        logger.info(
            "[runtime_control] competitor_precheck external without explicit brand - release forced competitor intent: %s",
            result.get("competitor_project_name"),
        )
        result["force_competitor_intent"] = False
    if (
        match.get("source") == "external"
        and not result.get("explicit_external_brand")
        and not _norm_text(result.get("external_brand_name"))
    ):
        # 规则识别到“捷途旅行车/小米SU7”这类品牌+车型组合时，补齐明确品牌信号；
        # 单独“秦Plus”等不满足两字品牌前缀，继续保持 unknown，避免常识猜品牌。
        inferred_brand = _extract_external_brand_from_entity(match.get("series_name"))
        own_brand_names = result.get("own_brand_names") if isinstance(result.get("own_brand_names"), list) else []
        own_compact = {_compact_entity_text(name) for name in own_brand_names if _compact_entity_text(name)}
        if inferred_brand and _compact_entity_text(inferred_brand) not in own_compact:
            result.update(
                {
                    "has_competitor_project": True,
                    "competitor_project_name": _norm_text(match.get("series_name")),
                    "explicit_external_brand": True,
                    "external_brand_name": inferred_brand,
                    "external_brand_source": "explicit",
                    "force_competitor_intent": True,
                }
            )
    return result


def _parse_vehicle_answerability_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    """解析门店在售车可答性判定输出（answerable/topic）。解析失败回退不可答。"""
    if not isinstance(data, dict):
        return {"answerable": False, "topic": ""}
    raw = data.get("answerable")
    if isinstance(raw, bool):
        answerable = raw
    elif isinstance(raw, str):
        answerable = raw.strip().lower() in {"true", "1", "yes", "可答"}
    else:
        answerable = False
    return {
        "answerable": bool(answerable),
        "topic": _norm_text(data.get("topic")),
    }


def _build_vehicle_answerability_system_prompt(fact_text: str) -> str:
    """门店在售车可答性判定系统提示词：只看事实块、禁止用常识补判。"""
    return (
        "你是“门店在售车可答性判定器”。\n"
        "任务：判断用户最新评论所问的主题，是否被下面【在售车型事实】覆盖。\n"
        "只看【在售车型事实】，禁止用你自己的汽车常识补判。\n\n"
        "【在售车型事实】\n"
        f"{fact_text or '（空）'}\n\n"
        "只输出一个 JSON 对象：{\"answerable\":true|false,\"topic\":\"用户所问主题\"}\n"
        "判定规则：\n"
        "- answerable=true：用户问的主题（价格/优惠/金融/置换/补贴/质保/提车/级别/能源类型/续航/变速箱/颜色/排量/年款等）在事实块里有对应信息。\n"
        "- 是非问（如“是不是纯电”“是燃油还是电动”“有没有天窗”）：问的是某个属性（能源类型/天窗），只要事实块里有该属性字段（如“能源类型：增程式”“能源类型：燃油车”），就 answerable=true，可答“不是纯电、是增程式”等。\n"
        "- answerable=false：用户问的主题（座位数/几座/燃油标号/加几号油/油耗数值/悬挂/空间数值/发动机型号/气囊数等）在事实块里没有对应信息。\n"
        "- 关键：事实块只有定性字段（如“能源类型：燃油车”），但用户问具体数值/标号（如“加几号油”“油耗几个油”“续航多少公里”）→ answerable=false，topic 填该具体主题。\n"
        "- 事实块有具体数值且用户问该数值 → answerable=true。\n"
        "- 禁止用常识判断：事实块里没有的，一律 answerable=false。\n"
    )


async def infer_vehicle_answerability_with_llm(
    *,
    client: UnifiedClient,
    messages: List[Dict[str, str]],
    fact_text: str,
) -> tuple[Dict[str, Any], float]:
    """门店在售车可答性判定：用户所问主题是否被命中车系 fact_text 覆盖。

    仅在 source=in_sale 且 fact_text 非空时调用；返回 answerable（bool）+ topic（主题名）。
    """
    latest_user_text = _extract_latest_user_text(messages)
    if not latest_user_text or not _norm_text(fact_text):
        return {"answerable": False, "topic": ""}, 0.0
    system_prompt = _build_vehicle_answerability_system_prompt(fact_text)
    result, delay_ms = await _invoke_control_model(
        client=client,
        control_name="vehicle_answerability",
        control_system_prompt=system_prompt,
        max_tokens=80,
        parser=_parse_vehicle_answerability_payload,
        fallback_value={"answerable": False, "topic": ""},
        conversation_messages=messages,
    )
    return result, delay_ms


async def infer_competitor_precheck_with_llm(
    *,
    client: UnifiedClient,
    messages: List[Dict[str, str]],
    live_subjects: str,
    sell_point_doc: Optional[Dict[str, Any]] = None,
    cache_dir: Optional[str | Path] = None,
) -> tuple[Dict[str, Any], float]:
    """竞品预判：识别最新评论中的外部车型/品牌，并判断是否强制按竞品意图处理。"""
    competitor_messages = _build_competitor_precheck_messages(
        messages,
        live_subjects=live_subjects,
        sell_point_doc=sell_point_doc,
        cache_dir=cache_dir,
    )
    if not competitor_messages:
        return dict(DEFAULT_COMPETITOR_PRECHECK), 0.0
    competitor_context = competitor_messages[0] if isinstance(competitor_messages[0], dict) else {}
    competitor_system_prompt = _build_competitor_precheck_system_prompt(
        recent_user_history=_norm_text(competitor_context.get("recent_user_history")),
        vehicle_catalog_names=_norm_text(competitor_context.get("vehicle_catalog_names")),
    )

    latest_user_text = _extract_latest_user_text(messages)
    vehicle_catalog = competitor_context.get("vehicle_catalog")
    # 本地直配拿 preliminary fact_text（纯本地，无 LLM），让 B 与竞品预判并行，省掉串行时延
    preliminary_entry = (
        _match_comment_against_catalog(latest_user_text, vehicle_catalog)
        if isinstance(vehicle_catalog, dict)
        else None
    )
    preliminary_fact_text = (
        _norm_text(preliminary_entry.get("fact_text")) if preliminary_entry else ""
    )
    b_task = None
    if preliminary_fact_text:
        b_task = asyncio.create_task(
            infer_vehicle_answerability_with_llm(
                client=client,
                messages=messages,
                fact_text=preliminary_fact_text,
            )
        )

    result, delay_ms = await _invoke_control_model(
        client=client,
        control_name="competitor_precheck",
        control_system_prompt=competitor_system_prompt,
        # vm 归属判定与竞品短键共用一次输出，预留输出长度
        max_tokens=160,
        parser=_parse_competitor_precheck_payload,
        fallback_value=dict(DEFAULT_COMPETITOR_PRECHECK),
        conversation_messages=messages,
    )
    guard_reason = _competitor_precheck_false_positive_guard_reason(
        result,
        latest_user_text=latest_user_text,
        live_subject_aliases=list(competitor_context.get("live_subject_aliases") or []),
        own_vehicle_names=list(competitor_context.get("own_vehicle_names") or []),
    )
    if guard_reason:
        logger.info(
            "[runtime_control] competitor_precheck guard reset - reason: %s, latest_user_text: %s, raw_result: %s",
            guard_reason,
            latest_user_text,
            json.dumps(result, ensure_ascii=False, default=str),
        )
        result = dict(DEFAULT_COMPETITOR_PRECHECK)
    result = _normalize_explicit_external_brand_signal(
        result,
        latest_user_text=latest_user_text,
        own_brand_names=list(competitor_context.get("own_brand_names") or []),
    )
    # 车型归属权威归一：本地检索 series_details 定 source/fact_text，
    # 门店目录命中的车辆不得按外部竞品处理
    result = _apply_vehicle_match_to_precheck(
        result,
        vehicle_catalog=vehicle_catalog if isinstance(vehicle_catalog, dict) else None,
        latest_user_text=latest_user_text,
    )
    vehicle_match = result.get("vehicle_match") if isinstance(result.get("vehicle_match"), dict) else {}
    # 门店在售车可答性判定（B）：source=in_sale 且事实块非空时消费 B 结果；
    # 权威 fact_text 与本地直配一致则复用并行结果，否则重跑（罕见）。
    authoritative_fact_text = _norm_text(vehicle_match.get("fact_text"))
    if _norm_text(vehicle_match.get("source")) == "in_sale" and authoritative_fact_text:
        if b_task is not None and authoritative_fact_text == preliminary_fact_text:
            answerability_result, answerability_delay = await b_task
        else:
            answerability_result, answerability_delay = await infer_vehicle_answerability_with_llm(
                client=client,
                messages=messages,
                fact_text=authoritative_fact_text,
            )
        vehicle_match["answerability_judgment"] = answerability_result
        result["vehicle_match"] = vehicle_match
        delay_ms = delay_ms + answerability_delay
    elif b_task is not None:
        b_task.cancel()
    logger.info(
        "[runtime_control] competitor_precheck result - cp: %s, pn: %s, force_competitor_intent: %s, vehicle_match_source: %s, vehicle_series: %s, prompt_latency_ms: %.2f",
        1 if result.get("has_competitor_project") else 0,
        result.get("competitor_project_name"),
        1 if result.get("force_competitor_intent") else 0,
        vehicle_match.get("source"),
        vehicle_match.get("series_name"),
        delay_ms,
    )
    return result, delay_ms


def _resolve_session_main_push_series(
    *,
    current_vehicle_context: Optional[Dict[str, Any]],
    sell_point_doc: Optional[Dict[str, Any]],
    live_subjects: str,
) -> Dict[str, str]:
    """解析场次主推车（§7.5 兜底链）。

    优先级固定：live_context 当前展示车（轮次级）> sell_point.json 顶层车型
    （场次兜底一）> live_subjects 唯一车系（场次兜底二）；兜底全无返回空。
    """
    current = _norm_text((current_vehicle_context or {}).get("current_vehicle_name"))
    if current:
        return {"series_name": current, "source": "live_context"}
    current_candidates = _unique_vehicle_names(
        (current_vehicle_context or {}).get("car_series_names") or []
    )
    if len(current_candidates) == 1:
        return {"series_name": current_candidates[0], "source": "live_context"}
    result_raw = (sell_point_doc or {}).get("result")
    if isinstance(result_raw, dict):
        sell_point_names = _unique_vehicle_names(result_raw.keys())
        normalized_live_subject = _norm_text(live_subjects)
        exact_live_subject = next(
            (name for name in sell_point_names if name == normalized_live_subject),
            "",
        )
        if exact_live_subject:
            return {"series_name": exact_live_subject, "source": "live_subjects"}
        if len(sell_point_names) == 1:
            return {"series_name": sell_point_names[0], "source": "sell_point"}
    aliases = _split_live_subjects_aliases(live_subjects)
    if len(aliases) == 1:
        return {"series_name": aliases[0], "source": "live_subjects"}
    return {"series_name": "", "source": "none"}


# in_sale 主题级不可答关键词：事实块通常只含版本+价格，这些技术主题超出事实块范围；
# 用户原话命中且事实块中无对应字样时由控制层直接判不可答——
# 主模型对热门车型有强先验知识，仅靠提示词压制不住编造（实测"前麦弗逊后多连杆"反复出现）
_IN_SALE_TOPIC_KEYWORDS = (
    # 原有主题（顺序保持不变，兼容既有测试）
    "悬挂", "悬架", "底盘", "空间", "轴距", "车长", "油耗", "发动机", "变速箱",
    "马力", "功率", "扭矩", "续航", "充电", "气囊", "刹车", "轮胎", "天窗",
    "座椅", "屏幕", "辅助驾驶", "自动驾驶", "后备箱", "隔音", "加速", "百公里",
    # 底盘悬架同义补充
    "减震", "避震", "独立悬架",
    # 空间与尺寸补充
    "行李舱", "行李箱", "离地间隙", "整备质量", "车高", "车宽", "座位", "几座",
    # 动力与能耗补充
    "破百", "百公里加速",
    # 新能源补充
    "电池", "电机", "电池容量", "快充", "慢充",
    # 安全补充
    "胎压", "主动刹车", "车身稳定", "防抱死",
    # 座椅与舒适补充
    "方向盘",
    # 智能与娱乐补充
    "中控", "车机", "芯片", "智驾", "抬头显示", "HUD", "音响", "扬声器", "USB", "无线充电",
    # 其他补充
    "车窗", "后视镜", "电动尾门", "四驱", "两驱", "油箱", "备胎",
)

def _detect_unanswerable_topic_keyword(latest_user_text: str, fact_text: str) -> str:
    """in_sale 主题级硬判定：命中关键词且事实块无对应字样时返回该关键词，否则空串。

    判定前剔除 fact_text 中的"销售卖点："行：卖点是营销形容词（"大空间/长续航/低油耗"），
    不含具体数值，不能作为技术主题（空间/续航/油耗等）可答性的证据——否则用户问
    "续航多少"时，主模型会因事实块里只有"长续航"三字被误判可答，进而凭先验编造数值。
    """
    if not latest_user_text:
        return ""
    judge_text = "\n".join(
        line for line in fact_text.splitlines() if not line.lstrip().startswith("销售卖点：")
    )
    for keyword in _IN_SALE_TOPIC_KEYWORDS:
        if keyword in latest_user_text and keyword not in judge_text:
            return keyword
    return ""


# 价格主题硬判定（§5.3 第4条）：门店在售车无价格字段时，用户索要价格数字判为不可答。
# 直播车价格是硬性存在的（§5.3 前置假设），本判定只针对 in_sale 命中但事实块无价格口径的场景。
_PRICE_AMOUNT_REQUEST_PATTERNS = (
    re.compile(r"(多少钱|什么价|啥价|几多钱|怎么卖|怎么算|落地多少|落地价多少|裸车多少)"),
    re.compile(r"(价格|报价|车价|落地价|裸车价|首付|月供|指导价|价格表|价目表)"),
)

# fact_text 中的价格口径字样：与 vehicle_catalog._render_price_text 输出保持一致
# （自定义价「综合优惠后 xx 万起」、官方价「官方指导价 xx 万」），
# 另兼容 CompressionAgent 车系行的「厂商指导价」口径。
_PRICE_BASIS_MARKERS = ("综合优惠后", "官方指导价", "厂商指导价")


def _detect_unanswerable_price_topic(latest_user_text: str, fact_text: str) -> str:
    """in_sale 价格主题硬判定：用户索要价格数字、但事实块无任何价格口径时返回"价格"，否则空串。

    与 _detect_unanswerable_topic_keyword 并列：前者覆盖悬挂/空间/油耗等技术主题，
    本函数覆盖价格主题。二者任一命中都把 answerability 降为 none（§14.5 三档可答性）。
    仅识别"要价格数字"的请求（多少钱/价格/落地价/裸车价等），不把"优惠/政策/权益"
    这类泛问误判为价格不可答——泛政策主题有政策字段时应走 partial/full。
    """
    content = _norm_text(latest_user_text)
    if not content:
        return ""
    if not any(pattern.search(content) for pattern in _PRICE_AMOUNT_REQUEST_PATTERNS):
        return ""
    judge_text = fact_text or ""
    if any(marker in judge_text for marker in _PRICE_BASIS_MARKERS):
        return ""
    return "价格"


def _unique_vehicle_names(values: Any) -> List[str]:
    result: List[str] = []
    for value in values or []:
        name = _norm_text(value)
        if name and name not in result:
            result.append(name)
    return result


def _catalog_vehicle_mentions(text: str, vehicle_catalog: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """按文本出现顺序提取目录车型，长车型名优先且不重复命中其短车系名。"""
    content = _compact_vehicle_entity_text(text)
    if not content or not isinstance(vehicle_catalog, dict):
        return []
    details = vehicle_catalog.get("series_details")
    if not isinstance(details, dict):
        return []

    candidates: List[tuple[str, str, Dict[str, Any]]] = []
    for entry in details.values():
        if not isinstance(entry, dict):
            continue
        series_name = _norm_text(entry.get("series_name"))
        for candidate_name in [*(entry.get("spec_names") or []), series_name]:
            compact_name = _compact_vehicle_entity_text(candidate_name)
            if compact_name and len(compact_name) >= 2:
                candidates.append((compact_name, series_name, entry))
    candidates.sort(key=lambda item: len(item[0]), reverse=True)

    matches: List[tuple[int, int, str, Dict[str, Any]]] = []
    occupied: List[tuple[int, int]] = []
    for compact_name, series_name, entry in candidates:
        start = 0
        while True:
            index = content.find(compact_name, start)
            if index < 0:
                break
            end = index + len(compact_name)
            if not any(index < used_end and end > used_start for used_start, used_end in occupied):
                matches.append((index, end, series_name, entry))
                occupied.append((index, end))
            start = index + 1

    result: List[Dict[str, Any]] = []
    seen = set()
    for _, _, series_name, entry in sorted(matches, key=lambda item: item[0]):
        if not series_name or series_name in seen:
            continue
        seen.add(series_name)
        result.append(
            {
                "series_name": series_name,
                "catalog_source": _norm_text(entry.get("source")) or "unknown",
                "vehicle_match": dict(entry),
            }
        )
    return result


def _catalog_vehicle_entry(
    series_name: str,
    vehicle_catalog: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    entry = lookup_series_detail(vehicle_catalog, series_name=series_name)
    if not isinstance(entry, dict):
        return {
            "series_name": _norm_text(series_name),
            "catalog_source": "unknown",
            "vehicle_match": {},
        }
    return {
        "series_name": _norm_text(entry.get("series_name")) or _norm_text(series_name),
        "catalog_source": _norm_text(entry.get("source")) or "unknown",
        "vehicle_match": entry,
    }


def _history_vehicle_candidates(
    messages: List[Dict[str, str]],
    *,
    latest_user_text: str,
    vehicle_catalog: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    history = list(messages or [])
    latest_index = -1
    for index in range(len(history) - 1, -1, -1):
        item = history[index]
        if (
            isinstance(item, dict)
            and _norm_text(item.get("role")).lower() == "user"
            and _norm_text(item.get("content")) == _norm_text(latest_user_text)
        ):
            latest_index = index
            break
    if latest_index >= 0:
        history = history[:latest_index]

    for item in reversed(history):
        if not isinstance(item, dict):
            continue
        mentions = _catalog_vehicle_mentions(_norm_text(item.get("content")), vehicle_catalog)
        if not mentions:
            continue
        if _HISTORY_FIRST_REFERENCE_PATTERN.search(latest_user_text):
            return mentions[:1]
        if _HISTORY_SECOND_REFERENCE_PATTERN.search(latest_user_text):
            return mentions[1:2]
        if _HISTORY_LAST_REFERENCE_PATTERN.search(latest_user_text):
            return mentions[-1:]
        return mentions
    return []


def _live_catalog_entries(vehicle_catalog: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not isinstance(vehicle_catalog, dict):
        return []
    details = vehicle_catalog.get("series_details")
    if not isinstance(details, dict):
        return []
    result: List[Dict[str, Any]] = []
    for entry in details.values():
        if not isinstance(entry, dict) or _norm_text(entry.get("source")) != "live":
            continue
        series_name = _norm_text(entry.get("series_name"))
        if series_name and all(item["series_name"] != series_name for item in result):
            result.append(
                {
                    "series_name": series_name,
                    "catalog_source": "live",
                    "vehicle_match": dict(entry),
                }
            )
    return result


def _single_answer_vehicle_context(
    entry: Dict[str, Any],
    *,
    source: str,
    latest_user_named_vehicle: bool,
    reason: str,
) -> Dict[str, Any]:
    series_name = _norm_text(entry.get("series_name"))
    vehicle_match = entry.get("vehicle_match")
    vehicle_match = vehicle_match if isinstance(vehicle_match, dict) else {}
    compact_vehicle_match = {
        "source": _norm_text(vehicle_match.get("source")) or _norm_text(entry.get("catalog_source")),
        "brand_name": _norm_text(vehicle_match.get("brand_name")),
        "series_name": _norm_text(vehicle_match.get("series_name")) or series_name,
        "fact_text": _norm_text(vehicle_match.get("fact_text")),
    }
    payload = dict(DEFAULT_ANSWER_VEHICLE_CONTEXT)
    payload.update(
        {
            "has_answer_vehicle": bool(series_name),
            "mode": "single" if series_name else "none",
            "series_name": series_name,
            "series_names": [series_name] if series_name else [],
            "source": source if series_name else "none",
            "catalog_source": _norm_text(entry.get("catalog_source")) or "unknown",
            "latest_user_named_vehicle": bool(latest_user_named_vehicle),
            "requires_explicit_subject": bool(series_name),
            "reason": reason,
            "vehicle_match": compact_vehicle_match,
        }
    )
    return payload


def _multiple_answer_vehicle_context(
    entries: List[Dict[str, Any]],
    *,
    source: str,
    reason: str,
) -> Dict[str, Any]:
    series_names = _unique_vehicle_names(entry.get("series_name") for entry in entries)
    payload = dict(DEFAULT_ANSWER_VEHICLE_CONTEXT)
    payload.update(
        {
            "mode": "multiple" if series_names else "none",
            "series_names": series_names,
            "source": source if series_names else "none",
            "reason": reason,
        }
    )
    return payload


def resolve_answer_vehicle_context(
    *,
    messages: List[Dict[str, str]],
    current_vehicle_context: Optional[Dict[str, Any]],
    vehicle_catalog: Optional[Dict[str, Any]],
    action_policy_control: Optional[Dict[str, Any]],
    latest_vehicle_match: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """确定本轮事实回答车型：最新评论 > 唯一 live_context > 历史 > 唯一直播车。"""
    latest_user_text = _extract_latest_user_text(messages)
    latest_mentions = _catalog_vehicle_mentions(latest_user_text, vehicle_catalog)
    if len(latest_mentions) == 1:
        return _single_answer_vehicle_context(
            latest_mentions[0],
            source="latest_explicit",
            latest_user_named_vehicle=True,
            reason="latest_user_named_single_vehicle",
        )
    if len(latest_mentions) > 1:
        return _multiple_answer_vehicle_context(
            latest_mentions,
            source="latest_explicit_multiple",
            reason="latest_user_named_multiple_vehicles",
        )
    latest_match = latest_vehicle_match if isinstance(latest_vehicle_match, dict) else {}
    latest_match_source = _norm_text(latest_match.get("source"))
    latest_match_series = _norm_text(latest_match.get("series_name"))
    if latest_match_source in {"live", "in_sale", "not_in_sale", "external"}:
        if latest_match_series:
            entry = _catalog_vehicle_entry(latest_match_series, vehicle_catalog)
            if entry["catalog_source"] == "unknown":
                entry.update(
                    {
                        "catalog_source": latest_match_source,
                        "vehicle_match": dict(latest_match),
                    }
                )
            return _single_answer_vehicle_context(
                entry,
                source="latest_explicit",
                latest_user_named_vehicle=True,
                reason="latest_vehicle_match_single_vehicle",
            )
        return dict(
            DEFAULT_ANSWER_VEHICLE_CONTEXT,
            latest_user_named_vehicle=True,
            reason="latest_vehicle_match_without_series_name",
        )

    action_policy = action_policy_control if isinstance(action_policy_control, dict) else {}
    if action_policy.get("point_detail_exempt"):
        return dict(DEFAULT_ANSWER_VEHICLE_CONTEXT, reason="point_detail_requires_vehicle_selection")
    if _BROAD_VEHICLE_SCOPE_PATTERN.search(latest_user_text):
        return dict(DEFAULT_ANSWER_VEHICLE_CONTEXT, reason="explicit_broad_vehicle_scope")
    if _NON_VEHICLE_SUBJECT_PATTERN.search(latest_user_text):
        return dict(DEFAULT_ANSWER_VEHICLE_CONTEXT, reason="non_vehicle_subject_question")
    if not (
        _GENERIC_VEHICLE_FACT_PATTERN.search(latest_user_text)
        or _norm_text(action_policy.get("action_intent")) in {"product", "price"}
    ):
        return dict(DEFAULT_ANSWER_VEHICLE_CONTEXT, reason="not_vehicle_fact_question")

    current = current_vehicle_context if isinstance(current_vehicle_context, dict) else {}
    current_names = _unique_vehicle_names(current.get("car_series_names") or [])
    if not current_names and current.get("has_current_vehicle"):
        current_names = _unique_vehicle_names(
            entry.get("series_name")
            for entry in _catalog_vehicle_mentions(
                _norm_text(current.get("current_vehicle_name")),
                vehicle_catalog,
            )
        )
    current_entries = [_catalog_vehicle_entry(name, vehicle_catalog) for name in current_names]
    if len(current_entries) == 1:
        return _single_answer_vehicle_context(
            current_entries[0],
            source="live_context",
            latest_user_named_vehicle=False,
            reason="live_context_unique_vehicle",
        )

    history_entries = _history_vehicle_candidates(
        messages,
        latest_user_text=latest_user_text,
        vehicle_catalog=vehicle_catalog,
    )
    if len(current_entries) > 1:
        current_name_set = {entry["series_name"] for entry in current_entries}
        history_in_current = [
            entry for entry in history_entries if entry.get("series_name") in current_name_set
        ]
        if len(history_in_current) == 1:
            return _single_answer_vehicle_context(
                history_in_current[0],
                source="history_within_live_context",
                latest_user_named_vehicle=False,
                reason="history_resolved_live_context_candidates",
            )
        return _multiple_answer_vehicle_context(
            current_entries,
            source="live_context_multiple",
            reason="live_context_has_multiple_vehicles",
        )

    if len(history_entries) == 1:
        return _single_answer_vehicle_context(
            history_entries[0],
            source="history",
            latest_user_named_vehicle=False,
            reason="history_unique_vehicle",
        )
    if len(history_entries) > 1:
        return _multiple_answer_vehicle_context(
            history_entries,
            source="history_multiple",
            reason="history_has_multiple_vehicles",
        )

    live_entries = _live_catalog_entries(vehicle_catalog)
    if len(live_entries) == 1:
        return _single_answer_vehicle_context(
            live_entries[0],
            source="single_live_series",
            latest_user_named_vehicle=False,
            reason="single_live_series_fallback",
        )
    if len(live_entries) > 1:
        return _multiple_answer_vehicle_context(
            live_entries,
            source="multiple_live_series",
            reason="multiple_live_series_unresolved",
        )
    return dict(DEFAULT_ANSWER_VEHICLE_CONTEXT, reason="no_vehicle_source_resolved")


def _resolve_answerable_vehicle_qa(
    *,
    runtime_controls: Dict[str, Any],
    qa: Optional[List[Any]],
    latest_user_text: str,
) -> tuple[List[int], str]:
    qa_source = qa if isinstance(qa, list) else []
    if not qa_source:
        return [], ""

    qa_match_control = runtime_controls.get("qa_match")
    qa_match_control = qa_match_control if isinstance(qa_match_control, dict) else {}
    matched_indices: List[int] = []
    match_source = ""
    if qa_match_control.get("enabled") and qa_match_control.get("status") == "ok":
        raw_indices = qa_match_control.get("matched_source_indices")
        if raw_indices is None:
            raw_indices = qa_match_control.get("matched_indices")
        if isinstance(raw_indices, list):
            for raw_index in raw_indices:
                try:
                    source_index = int(raw_index)
                except (TypeError, ValueError):
                    continue
                if 1 <= source_index <= len(qa_source) and source_index not in matched_indices:
                    matched_indices.append(source_index)
        match_source = _norm_text(qa_match_control.get("match_source")) or "qa_match"
    else:
        qa_questions = []
        for source_index, item in enumerate(qa_source, start=1):
            if not isinstance(item, dict):
                continue
            question = _norm_text(item.get("question") or item.get("q"))
            if question:
                qa_questions.append({"q": question, "source_index": source_index})
        matched_indices, _ = infer_local_strong_signal_matches(
            last_user_comment=latest_user_text,
            qa_questions=qa_questions,
        )
        if matched_indices:
            match_source = "local_strong"

    answerable_indices = []
    for source_index in matched_indices:
        item = qa_source[source_index - 1]
        if isinstance(item, dict) and _norm_text(item.get("answer") or item.get("a")):
            answerable_indices.append(source_index)
    return answerable_indices, match_source if answerable_indices else ""


def apply_vehicle_reply_policy(
    runtime_controls: Dict[str, Any],
    *,
    messages: Optional[List[Dict[str, str]]] = None,
    live_subjects: str = "",
    sell_point_doc: Optional[Dict[str, Any]] = None,
    cache_dir: Optional[str | Path] = None,
    qa: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """门店车型回复策略后处理器（§14）：由 vehicle_match 派生 vehicle_reply_policy 并覆盖动作策略。

    车型策略是门店级需求，不依赖转化类型：标准链路（小风车留资等）与 xfz
    商品链路的全量汽车 runtime 均接入本处理器。
    覆盖范围：in_sale/not_in_sale 命中非空 QA 时优先回答，否则沿用车型事实或留资承接；
    external 保持固定承接句式。
    live/none/unknown 不生成车型回复策略，走现有链路。
    """
    if not isinstance(runtime_controls, dict):
        return runtime_controls
    competitor = runtime_controls.get("competitor_precheck")
    competitor = competitor if isinstance(competitor, dict) else {}
    match = competitor.get("vehicle_match")
    match = match if isinstance(match, dict) else {}
    answer_vehicle_context = resolve_answer_vehicle_context(
        messages=messages or [],
        current_vehicle_context=runtime_controls.get("current_subject_context")
        or runtime_controls.get("current_vehicle_context"),
        vehicle_catalog=_load_vehicle_catalog_payload(cache_dir),
        action_policy_control=runtime_controls.get("action_policy_control"),
        latest_vehicle_match=match,
    )
    runtime_controls["answer_vehicle_context"] = answer_vehicle_context
    competitor["answer_vehicle_context"] = answer_vehicle_context
    runtime_controls["competitor_precheck"] = competitor
    source = _norm_text(match.get("source"))
    if source not in {"in_sale", "not_in_sale", "external"}:
        return runtime_controls

    action_policy = runtime_controls.get("action_policy_control")
    action_policy = action_policy if isinstance(action_policy, dict) else {}
    # 已留资/转化完成链路优先于车型策略，不做覆盖（保持 ack_contact_only 承接）
    if action_policy.get("conversion_completed") or runtime_controls.get("has_user_contact"):
        return runtime_controls

    latest_user_text = _extract_latest_user_text(messages or [])
    # 意图归一（§14.2）：门店目录命中的车辆不再是竞品咨询，保持现有意图枚举不变；
    # 目录外但未点名外部品牌的车辆（external_brand_source=unknown）不属于明确竞品，意图一并归一
    intent_classification = runtime_controls.get("intent_classification")
    should_reset_intent = source in {"in_sale", "not_in_sale"} or (
        source == "external" and not competitor.get("explicit_external_brand")
    )
    # 归一目标：命中目录的车、或目录外但未点名外部品牌的车，都是"具体车辆业务咨询"，
    # 意图分类小模型偶尔会误判成"其他"（把不认识的车型名归入无法分类），也要纠回产品/价格；
    # 真正的违规/辱骂/红线通过 _has_violation_signal 保护，不做归一。
    if (
        should_reset_intent
        and isinstance(intent_classification, dict)
        and _norm_text(intent_classification.get("intent")) == "竞品咨询"
    ):
        intent_classification = dict(intent_classification)
        intent_classification["intent"] = (
            "价格咨询" if _has_price_info_request_signal(latest_user_text) else "产品咨询"
        )
        intent_classification["reconcile_reason"] = "vehicle_catalog_hit_reset_intent"
        runtime_controls["intent_classification"] = intent_classification
        logger.info(
            "[runtime_control] xfz vehicle intent reset - source: %s, series: %s, intent: %s",
            source,
            match.get("series_name"),
            intent_classification.get("intent"),
        )
    elif (
        should_reset_intent
        and isinstance(intent_classification, dict)
        and _norm_text(intent_classification.get("intent")) == "其他"
        and not _has_violation_signal(latest_user_text)
    ):
        intent_classification = dict(intent_classification)
        intent_classification["intent"] = (
            "价格咨询" if _has_price_info_request_signal(latest_user_text) else "产品咨询"
        )
        intent_classification["reconcile_reason"] = "vehicle_catalog_hit_reset_other_intent"
        runtime_controls["intent_classification"] = intent_classification
        logger.info(
            "[runtime_control] xfz vehicle intent reset(other) - source: %s, series: %s, intent: %s",
            source,
            match.get("series_name"),
            intent_classification.get("intent"),
        )

    qa_matched_indices: List[int] = []
    qa_match_source = ""
    if source in {"in_sale", "not_in_sale"} and match.get("matched") is True:
        qa_matched_indices, qa_match_source = _resolve_answerable_vehicle_qa(
            runtime_controls=runtime_controls,
            qa=qa,
            latest_user_text=latest_user_text,
        )
    qa_answerable = bool(qa_matched_indices)

    answerability = (
        "full"
        if qa_answerable or (source == "in_sale" and _norm_text(match.get("fact_text")))
        else "none"
    )
    topic_keyword = ""
    if answerability == "full" and not qa_answerable:
        judgment = match.get("answerability_judgment")
        judgment = judgment if isinstance(judgment, dict) else {}
        if not judgment.get("answerable"):
            answerability = "none"
            topic_keyword = _norm_text(judgment.get("topic"))
    # 场次主推兜底链（§7.5）：回拉/承接目标车
    return_to_live_subject = _resolve_session_main_push_series(
        current_vehicle_context=runtime_controls.get("current_subject_context")
        or runtime_controls.get("current_vehicle_context"),
        sell_point_doc=sell_point_doc,
        live_subjects=live_subjects,
    )

    # 动作覆盖（§14.2 第二层协议）：覆盖无价值的追问动作，统一转为答疑/承接 + 转化
    lead_available = bool(action_policy.get("lead_capture_available"))
    if answerability == "full":
        required_action = "value_and_lead_capture" if lead_available else "value_only"
        override_reason = "vehicle_qa_answer" if qa_answerable else "xfz_in_sale_facts_answer"
    else:
        required_action = "lead_capture" if lead_available else "value_only"
        override_reason = f"xfz_{source}_lead_capture_fallback"
    overridden_policy = dict(action_policy)
    overridden_policy.update(_action_flags(required_action))
    overridden_policy["required_action"] = required_action
    overridden_policy["reason"] = override_reason
    overridden_policy["vehicle_reply_override"] = True
    overridden_policy = _make_action_policy_control(**overridden_policy)

    vehicle_reply_policy = {
        "source": source,
        "series_name": _norm_text(match.get("series_name")),
        "spec_name": _norm_text(match.get("spec_name")),
        "answerability": answerability,
        "qa_answerable": qa_answerable,
        "qa_matched_indices": qa_matched_indices,
        "qa_match_source": qa_match_source,
        # 主题级硬判定结果：topic_keyword 非空表示用户所问技术主题不在事实块中
        "topic_unanswerable": bool(topic_keyword),
        "topic_keyword": topic_keyword,
        "return_to_live_subject": return_to_live_subject,
        "required_action_override": required_action,
        "override_reason": override_reason,
    }
    runtime_controls["action_policy_control"] = overridden_policy
    # 覆盖后本轮不再追问（followup 类动作已被替换）
    runtime_controls["followup_required_this_turn"] = False
    runtime_controls["vehicle_reply_policy"] = vehicle_reply_policy
    # 同步挂到竞品载荷内，供 xfz Prompt 构建器与竞品控制块一起消费
    competitor["vehicle_reply_policy"] = vehicle_reply_policy
    runtime_controls["competitor_precheck"] = competitor
    logger.info(
        "[runtime_control] xfz vehicle_reply_policy applied - source: %s, series: %s, answerability: %s, action: %s, return_to: %s(%s)",
        source,
        vehicle_reply_policy["series_name"],
        answerability,
        required_action,
        return_to_live_subject.get("series_name"),
        return_to_live_subject.get("source"),
    )
    return runtime_controls


async def infer_feature_topic_control_with_llm(
    *,
    client: UnifiedClient,
    messages: List[Dict[str, str]],
) -> tuple[Dict[str, str], float]:
    """追特征话题分类：识别最新评论对应的卖点维度/小类。"""
    feature_messages = _build_feature_topic_control_messages(messages)
    if not feature_messages:
        return dict(DEFAULT_FEATURE_TOPIC), 0.0

    result, delay_ms = await _invoke_control_model(
        client=client,
        control_name="feature_topic_control",
        control_system_prompt=feature_topic_control_system_prompt,
        max_tokens=100,
        parser=_parse_feature_topic_control_payload,
        fallback_value=dict(DEFAULT_FEATURE_TOPIC),
        conversation_messages=feature_messages,
    )
    logger.info(
        "[runtime_control] feature_topic_control result - %s, prompt_latency_ms: %.2f",
        json.dumps(result, ensure_ascii=False),
        delay_ms,
    )
    return result, delay_ms


async def infer_interaction_response_required_control(
    *,
    client: UnifiedClient,
    messages: List[Dict[str, str]],
    live_context: Optional[Dict[str, Any]] = None,
    precheck_context: Optional[Dict[str, Any]] = None,
) -> tuple[Dict[str, Any], float]:
    """判断直播互动扣码是否需要回复；未满足前置条件时不调用小模型。"""
    if isinstance(precheck_context, dict):
        context = dict(precheck_context)
    else:
        context = build_interaction_guide_precheck(
            latest_user_text=_extract_latest_user_text(messages),
            interaction_guides=(live_context or {}).get("interaction_guides"),
        )
    if not context.get("has_interaction_match"):
        logger.info(
            "[runtime_control] interaction_response_required_control skipped - reason: %s",
            context.get("parse_reason"),
        )
        return context, 0.0

    payload = build_interaction_control_payload(context)
    try:
        result, delay_ms = await _invoke_control_model(
            client=client,
            control_name="interaction_response_required_control",
            control_system_prompt=interaction_response_required_control_system_prompt,
            max_tokens=160,
            parser=parse_interaction_response_required_payload,
            fallback_value={"response_required": True},
            user_prompt=json.dumps(payload, ensure_ascii=False),
        )
    except Exception as exc:
        logger.warning("[runtime_control] interaction_response_required_control fallback after error: %s", exc)
        return merge_interaction_control_result(
            context=context,
            control_result=None,
            fallback_response_required=True,
        ), 0.0
    merged = merge_interaction_control_result(
        context=context,
        control_result=result if isinstance(result, dict) else None,
        fallback_response_required=True,
    )
    logger.info(
        "[runtime_control] interaction_response_required_control result - trigger_code: %s, source_text: %s, response_required: %s, prompt_latency_ms: %.2f",
        merged.get("trigger_code"),
        merged.get("source_text"),
        merged.get("response_required"),
        delay_ms,
    )
    return merged, delay_ms


async def infer_current_vehicle_context(
    *,
    client: UnifiedClient,
    live_context: Optional[Dict[str, Any]],
    sell_point_doc: Optional[Dict[str, Any]] = None,
    cache_dir: Optional[str | Path] = None,
) -> tuple[Dict[str, Any], float]:
    """解析 live_context，并把最新点位/轮次文本作为直播上下文信号。"""
    start_time = time.perf_counter()
    resolved_live_context, resolve_delay_ms = await _resolve_live_context_from_cache_dir(
        client=client,
        live_context=live_context or {},
        cache_dir=cache_dir,
    )
    normalized_live_context = _normalize_live_context(resolved_live_context)
    dialogue_car_context = (
        resolved_live_context.get("current_car_series_context")
        if isinstance(resolved_live_context, dict)
        else {}
    )
    if (
        isinstance(dialogue_car_context, dict)
        and dialogue_car_context.get("car_series_names")
    ):
        # 新 live_context 入参已经是话术级 id；如果该话术绑定了 car_series_ids，
        # 这里直接使用精确绑定结果，避免再让模型从一整段循环话术里猜当前车型。
        payload = _current_vehicle_payload(
            has_current_vehicle=bool(dialogue_car_context.get("has_current_vehicle")),
            current_vehicle_name=_norm_text(dialogue_car_context.get("current_vehicle_name")),
            source=_norm_text(dialogue_car_context.get("source")) or "dialogue_car_series_ids",
            confidence=1.0,
            reason=_norm_text(dialogue_car_context.get("reason")) or "live_context_dialogue_car_series_ids",
            live_context=normalized_live_context,
        )
        payload["car_series_ids"] = list(dialogue_car_context.get("car_series_ids") or [])
        payload["car_series_names"] = list(dialogue_car_context.get("car_series_names") or [])
        delay_ms = (time.perf_counter() - start_time) * 1000.0
        logger.info(
            "[runtime_control][automotive_answer] current_vehicle_context from dialogue car_series_ids - %s",
            json.dumps(payload, ensure_ascii=False),
        )
        return payload, delay_ms or resolve_delay_ms

    source = _norm_text(normalized_live_context.get("live_context_location_source")) or "none"
    payload = _current_vehicle_payload(
        has_current_vehicle=False,
        source="none",
        confidence=0.0,
        reason="no_live_context_vehicle",
        live_context=normalized_live_context,
    )
    if source == "location_name":
        # location_name 已经由 original_params.locations 的 id 解析为 name + trigger_words。
        # 这里不做车型/点位匹配，直接作为当前直播上下文注入主 Prompt。
        context_text = _norm_text(normalized_live_context.get("location_name"))
        payload = _current_vehicle_payload(
            has_current_vehicle=bool(context_text),
            current_vehicle_name=context_text,
            source="location_name" if context_text else "none",
            confidence=1.0 if context_text else 0.0,
            reason="resolved_live_context_location_name" if context_text else "no_live_context_vehicle",
            live_context=normalized_live_context,
        )
    elif source == "loop_groups":
        # loop_groups 是轮次话术文本，可能包含多款车或泛化表达。
        # 仅在轻量模型抽出的车型原样存在于 sell_point.result 顶层 key 时，才注入主 Prompt。
        loop_groups_text = _norm_text(normalized_live_context.get("loop_groups"))
        candidate_vehicles = _extract_vehicle_candidates_from_sell_point(sell_point_doc)
        if loop_groups_text and candidate_vehicles:
            control_messages = [
                {
                    "candidate_vehicles": candidate_vehicles,
                    "loop_groups": loop_groups_text,
                }
            ]
            payload, model_delay_ms = await _invoke_control_model(
                client=client,
                control_name="current_vehicle_context",
                control_system_prompt=current_vehicle_control_system_prompt,
                max_tokens=120,
                parser=lambda data: _parse_current_vehicle_control_payload(
                    data,
                    candidate_vehicles=candidate_vehicles,
                    live_context=normalized_live_context,
                ),
                fallback_value=_current_vehicle_payload(
                    has_current_vehicle=False,
                    source="loop_groups",
                    confidence=0.0,
                    reason="loop_groups_model_fallback",
                    live_context=normalized_live_context,
                ),
                user_prompt=json.dumps(control_messages[0], ensure_ascii=False),
            )
            logger.info(
                "[runtime_control] current_vehicle_context loop_groups model result - %s, model_ms: %.2f",
                json.dumps(payload, ensure_ascii=False),
                model_delay_ms,
            )
        else:
            payload = _current_vehicle_payload(
                has_current_vehicle=False,
                source="loop_groups" if loop_groups_text else "none",
                confidence=0.0,
                reason="missing_loop_groups_or_candidate_vehicles",
                live_context=normalized_live_context,
            )
    logger.info(
        "[runtime_control][automotive_answer] live_context processing input - raw: %s, resolved: %s, normalized: %s",
        json.dumps(live_context or {}, ensure_ascii=False),
        json.dumps(resolved_live_context or {}, ensure_ascii=False),
        json.dumps(normalized_live_context, ensure_ascii=False),
    )
    delay_ms = (time.perf_counter() - start_time) * 1000.0
    logger.info(
        "[runtime_control][automotive_answer] live_context processed result - %s",
        json.dumps(payload, ensure_ascii=False),
    )
    return payload, delay_ms or resolve_delay_ms


async def infer_current_goods_context(
    *,
    client: UnifiedClient,
    live_context: Optional[Dict[str, Any]],
    cache_dir: Optional[str | Path] = None,
) -> tuple[Dict[str, Any], float]:
    """解析当前话术绑定的商品；这是商品转化场景的精确上下文，不调用模型。"""
    start_time = time.perf_counter()
    resolved_live_context, resolve_delay_ms = await _resolve_live_context_from_cache_dir(
        client=client,
        live_context=live_context or {},
        cache_dir=cache_dir,
    )
    current_goods_context = (
        resolved_live_context.get("current_goods_context")
        if isinstance(resolved_live_context, dict)
        else {}
    )
    payload = dict(DEFAULT_CURRENT_GOODS_CONTEXT)
    if isinstance(current_goods_context, dict):
        payload.update(current_goods_context)
    delay_ms = (time.perf_counter() - start_time) * 1000.0
    logger.info(
        "[runtime_control][automotive_answer] current_goods_context processed result - %s",
        json.dumps(payload, ensure_ascii=False),
    )
    return payload, delay_ms or resolve_delay_ms


def _build_followup_feature_pool(
    *,
    feature_topic: Dict[str, str],
    sell_point_doc: Optional[Dict[str, Any]] = None,
    current_vehicle_name: str = "",
) -> tuple[Dict[str, Any], List[str]]:
    """构建追特征的候选词池（用于生成追问时避同题）。"""
    feature_pool_json = _build_feature_pool_json(
        sell_point_doc,
        current_vehicle_name=current_vehicle_name,
    )
    filtered_feature_pool_json = _filter_feature_pool_by_topic(feature_pool_json, feature_topic)
    return filtered_feature_pool_json, _sample_followup_feature_words(filtered_feature_pool_json)


def _normalize_sell_point_for_feature_pool(
    sell_point_doc: Optional[Dict[str, Any]],
    *,
    current_vehicle_name: str = "",
) -> Dict[str, Dict[str, List[str]]]:
    """清理 sell_point.result：仅保留汽车特征体系内的非空大类/小类。"""
    if not isinstance(sell_point_doc, dict):
        return {}
    result_raw = sell_point_doc.get("result")
    if not isinstance(result_raw, dict):
        return {}

    if _is_model_keyed_sell_point_doc(sell_point_doc):
        vehicle = _norm_text(current_vehicle_name)
        if not vehicle or vehicle not in result_raw:
            return {}
        vehicle_result = result_raw.get(vehicle)
        result_raw = vehicle_result if isinstance(vehicle_result, dict) else {}

    cleaned: Dict[str, Dict[str, List[str]]] = {}

    def _get_dimension_values(values: Dict[str, Any], canonical_big: str) -> Any:
        dim_values = values.get(canonical_big)
        if dim_values is not None:
            return dim_values
        for alias, target_big in _FEATURE_BIG_ALIASES.items():
            if target_big == canonical_big and alias in values:
                return values.get(alias)
        return None

    for big, allowed_smalls in _FEATURE_BIG_TO_SMALL.items():
        dim_raw = _get_dimension_values(result_raw, big)
        dim_clean: Dict[str, List[str]] = {}

        if isinstance(dim_raw, dict):
            for raw_small, raw_values in dim_raw.items():
                small = _normalize_feature_small_name(raw_small)
                if small not in allowed_smalls:
                    continue
                if not isinstance(raw_values, list):
                    continue
                deduped: List[str] = []
                for item in raw_values:
                    text = _norm_text(item)
                    if text and text not in deduped:
                        deduped.append(text)
                if deduped:
                    dim_clean[small] = deduped
        elif isinstance(dim_raw, list):
            # 兼容旧结构：维度直接是 list，挂到该大类默认第一个小类下。
            deduped = []
            for item in dim_raw:
                text = _norm_text(item)
                if text and text not in deduped:
                    deduped.append(text)
            if deduped and allowed_smalls:
                dim_clean[allowed_smalls[0]] = deduped

        if dim_clean:
            cleaned[big] = dim_clean
    return cleaned


def _build_feature_pool_json(
    sell_point_doc: Optional[Dict[str, Any]],
    *,
    current_vehicle_name: str = "",
) -> Dict[str, List[str]]:
    """生成 {"大类": ["小类1", "小类2"]} 格式的可追特征池。"""
    normalized = _normalize_sell_point_for_feature_pool(
        sell_point_doc,
        current_vehicle_name=current_vehicle_name,
    )
    return {big: list(smalls.keys()) for big, smalls in normalized.items() if smalls}


def _filter_feature_pool_by_topic(
    feature_pool_json: Dict[str, List[str]],
    feature_topic: Dict[str, str],
) -> Dict[str, List[str]]:
    """按用户当轮已提及的 small/big 剔除候选，避免回问同题。"""
    filtered: Dict[str, List[str]] = {}
    for raw_big, smalls in feature_pool_json.items():
        big = _normalize_feature_big_name(raw_big)
        if big not in _FEATURE_BIG_TO_SMALL or not isinstance(smalls, list):
            continue
        deduped: List[str] = []
        for small in smalls:
            token = _normalize_feature_small_name(small)
            if token and token not in deduped and token in _FEATURE_SMALL_TO_BIG:
                deduped.append(token)
        if deduped:
            filtered[big] = deduped

    small_hit = _normalize_feature_small_name(feature_topic.get("small"))
    big_hit = _normalize_feature_big_name(feature_topic.get("big"))

    if small_hit:
        for big in list(filtered.keys()):
            filtered[big] = [token for token in filtered[big] if token != small_hit]
            if not filtered[big]:
                filtered.pop(big, None)

    if big_hit:
        filtered.pop(big_hit, None)

    return filtered


def _sample_followup_feature_words(
    feature_pool_json: Dict[str, List[str]],
    sample_size: int = _FOLLOWUP_FEATURE_SAMPLE_SIZE,
) -> List[str]:
    """从剩余小类中随机抽取特征词，优先保证空间/动力/智能等高频购车维度覆盖。"""
    if sample_size <= 0:
        return []

    def _dedupe_tokens(values: List[str]) -> List[str]:
        out: List[str] = []
        for item in values:
            token = _norm_text(item)
            if token and token not in out:
                out.append(token)
        return out

    priority_big_order = (
        "用车场景",
        "动力与续航",
        "智能配置",
        "购车成本",
        "安全与防护",
        "用车成本",
        "外观与内饰",
        "售后与服务",
        "品牌背书",
    )
    per_big_candidates: Dict[str, List[str]] = {}
    all_candidates: List[str] = []
    for big in priority_big_order:
        tokens = feature_pool_json.get(big, [])
        if not isinstance(tokens, list):
            continue
        deduped = _dedupe_tokens(tokens)
        if not deduped:
            continue
        per_big_candidates[big] = deduped
        for token in deduped:
            if token not in all_candidates:
                all_candidates.append(token)

    if not all_candidates:
        return []

    picked: List[str] = []
    for preferred_big in ("用车场景", "动力与续航", "智能配置"):
        preferred = [token for token in per_big_candidates.get(preferred_big, []) if token not in picked]
        if preferred:
            picked.append(random.choice(preferred))
            break

    remaining_candidates = [token for token in all_candidates if token not in picked]
    need = sample_size - len(picked)
    if need > 0 and remaining_candidates:
        if len(remaining_candidates) >= need:
            picked.extend(random.sample(remaining_candidates, need))
        else:
            picked.extend(remaining_candidates)

    random.shuffle(picked)
    return picked[:sample_size]


def _disabled_followup_feature_strategy(reason: str) -> Dict[str, Any]:
    return {
        "mode": "disabled",
        "selected_feature": "",
        "selected_feature_big": "",
        "selected_feature_hint": "",
        "selected_feature_example": "",
        "selected_feature_evidence": [],
        "reason": _norm_text(reason) or "disabled",
    }


def _should_disable_followup_feature_for_missing_vehicle(
    sell_point_doc: Optional[Dict[str, Any]],
    current_vehicle_context: Dict[str, Any],
) -> bool:
    return (
        _is_model_keyed_sell_point_doc(sell_point_doc)
        and not bool((current_vehicle_context or {}).get("has_current_vehicle"))
        and not _norm_text((current_vehicle_context or {}).get("current_vehicle_name"))
    )


def _build_followup_feature_strategy(
    *,
    normalized_feature_pool: Dict[str, Dict[str, List[str]]],
    filtered_feature_pool_json: Dict[str, List[str]],
    disabled_reason: str = "no_candidate_after_filter",
) -> Dict[str, Any]:
    """选择 single_feature / generic_pool / disabled 追特征策略。"""
    for big in _FEATURE_BIG_TO_SMALL.keys():
        smalls = filtered_feature_pool_json.get(big, [])
        if not isinstance(smalls, list):
            continue
        for small in smalls:
            small_text = _norm_text(small)
            if small_text not in _SINGLE_FEATURE_FOLLOWUP_TABLE:
                continue
            evidence = normalized_feature_pool.get(big, {}).get(small_text, [])
            evidence = [item for item in evidence if _norm_text(item)]
            if not evidence:
                continue
            feature_meta = _SINGLE_FEATURE_FOLLOWUP_TABLE[small_text]
            return {
                "mode": "single_feature",
                "selected_feature": small_text,
                "selected_feature_big": big,
                "selected_feature_hint": _norm_text(feature_meta.get("followup_focus")),
                "selected_feature_example": _norm_text(feature_meta.get("question_example")),
                "selected_feature_evidence": evidence[:2],
                "reason": "mapped_and_answerable",
            }

    if filtered_feature_pool_json:
        return {
            "mode": "generic_pool",
            "selected_feature": "",
            "selected_feature_big": "",
            "selected_feature_hint": "",
            "selected_feature_example": "",
            "selected_feature_evidence": [],
            "reason": "no_supported_single_feature",
        }

    return _disabled_followup_feature_strategy(disabled_reason)


async def infer_runtime_controls_with_llm_parallel(
    *,
    client: UnifiedClient,
    messages: List[Dict[str, str]],
    live_subjects: str,
    locations: str = "",
    sell_point_doc: Optional[Dict[str, Any]] = None,
    live_context: Optional[Dict[str, Any]] = None,
    cache_dir: Optional[str | Path] = None,
    qa: Optional[List[Any]] = None,
    lead_capture_policy: Optional[Dict[str, Any]] = None,
    user_nick_name: str = "",
) -> tuple[
    str,
    bool,
    bool,
    Dict[str, Any],
    Dict[str, Any],
    Dict[str, str],
    Dict[str, Any],
    List[str],
    Dict[str, Any],
    Dict[str, Any],
    Dict[str, Any],
    Dict[str, Any],
    Dict[str, Any],
    Dict[str, Any],
    Dict[str, Any],
    Dict[str, float],
]:
    """并行推理扣码前置闸门放行后的其它运行时控制信号。

    同时启动多个控制任务，返回所有控制信号的结果。
    任一任务失败时，对应信号使用默认值。

    返回：
        followup_history: 历史是否已追问（"asked"/"not_asked"）
        followup_required_this_turn: 本轮是否需要追问（True/False）
        has_user_contact: 用户是否已留资（True/False）
        resistance_control: 抗性控制结果
        competitor_precheck: 竞品预判结果
        feature_topic: 追特征话题分类结果
        followup_feature_pool_json: 追特征候选词池（JSON）
        followup_feature_words: 追特征候选词列表
        current_vehicle_context: 当前直播上下文车型判定结果
        interaction_guide_context: 互动扣码响应控制结果
        qa_match_control: QA 匹配控制结果
        intent_classification: 汽车意图分类结果
        action_policy_control: 汽车追问/留资动作策略结果
        current_goods_context: 当前话术级 id 绑定的商品上下文
        nickname_safety_control: 昵称安全控制结果
        latency: 各控制任务的时延（毫秒）
    """
    start_time = time.perf_counter()

    # 互动扣码小模型不再仅由统一前置闸门处理；此处在并行任务中调用
    # infer_interaction_response_required_control 以产出 interaction_guide_context。
    # results 下标与这里的顺序绑定，新增任务要同步下面的解包逻辑。
    tasks = [
        infer_lead_contact_with_llm(client=client, messages=messages),
        infer_resistance_with_llm(client=client, messages=messages),
        infer_competitor_precheck_with_llm(
            client=client,
            messages=messages,
            live_subjects=live_subjects,
            sell_point_doc=sell_point_doc,
            cache_dir=cache_dir,
        ),
        infer_feature_topic_control_with_llm(client=client, messages=messages),
        infer_current_vehicle_context(
            client=client,
            live_context=live_context or {},
            sell_point_doc=sell_point_doc,
            cache_dir=cache_dir,
        ),
        infer_current_goods_context(
            client=client,
            live_context=live_context or {},
            cache_dir=cache_dir,
        ),
        infer_interaction_response_required_control(
            client=client,
            messages=messages,
            live_context=live_context or {},
        ),
        infer_intent_classification_with_llm(
            client=client,
            messages=messages,
            scope_id=Path(cache_dir).name if cache_dir else "",
            cache_root=Path(cache_dir).parent if cache_dir else None,
        ),
        infer_action_policy_model_hint_with_llm(
            client=client,
            messages=messages,
            intent_classification={},
            has_user_contact=False,
            lead_capture_policy=lead_capture_policy,
            competitor_precheck={},
        ),
        infer_live_nickname_control(
            client=client,
            invoke_control_model=_invoke_control_model,
            user_nick_name=user_nick_name,
            messages=messages,
        ),
    ]
    if qa:
        tasks.append(
            infer_qa_qq_match_control(
                client=client,
                messages=messages,
                qa=qa,
            )
        )

    results = await asyncio.gather(*tasks, return_exceptions=True)

    # 处理结果，失败时使用默认值
    followup_history = DEFAULT_FOLLOWUP_HISTORY
    followup_required_this_turn = DEFAULT_FOLLOWUP_REQUIRED_THIS_TURN
    has_user_contact = DEFAULT_HAS_USER_CONTACT
    resistance_control = dict(DEFAULT_RESISTANCE_CONTROL)
    competitor_precheck = dict(DEFAULT_COMPETITOR_PRECHECK)
    feature_topic = dict(DEFAULT_FEATURE_TOPIC)
    current_vehicle_context = dict(DEFAULT_CURRENT_VEHICLE_CONTEXT)
    current_goods_context = dict(DEFAULT_CURRENT_GOODS_CONTEXT)
    interaction_guide_context = dict(DEFAULT_INTERACTION_GUIDE_CONTEXT)
    intent_classification = dict(DEFAULT_INTENT_CLASSIFICATION)
    action_policy_model_hint = dict(DEFAULT_ACTION_POLICY_MODEL_HINT)
    action_policy_control = dict(DEFAULT_ACTION_POLICY_CONTROL)
    nickname_safety_control: Dict[str, Any] = {}
    qa_match_control = default_qa_match_control("skipped_no_qa_groups")

    latency: Dict[str, float] = {}

    if isinstance(results[0], tuple):
        has_user_contact, latency["lead_contact_control_ms"] = results[0]
    else:
        logger.warning("[runtime_control] lead_contact_control failed: %s", results[0])

    if isinstance(results[1], tuple):
        resistance_control, latency["resistance_control_ms"] = results[1]
    else:
        logger.warning("[runtime_control] resistance_control failed: %s", results[1])

    if isinstance(results[2], tuple):
        competitor_precheck, latency["competitor_precheck_ms"] = results[2]
    else:
        logger.warning("[runtime_control] competitor_precheck failed: %s", results[2])

    if isinstance(results[3], tuple):
        feature_topic, latency["feature_topic_control_ms"] = results[3]
    else:
        logger.warning("[runtime_control] feature_topic_control failed: %s", results[3])

    if isinstance(results[4], tuple):
        current_vehicle_context, latency["current_vehicle_control_ms"] = results[4]
        latency["live_context_control_ms"] = latency["current_vehicle_control_ms"]
    else:
        logger.warning("[runtime_control] current_vehicle_context failed: %s", results[4])

    if isinstance(results[5], tuple):
        current_goods_context, latency["current_goods_context_ms"] = results[5]
    else:
        logger.warning("[runtime_control] current_goods_context failed: %s", results[5])

    if isinstance(results[6], tuple):
        interaction_guide_context, latency["interaction_response_required_control_ms"] = results[6]
    else:
        logger.warning("[runtime_control] interaction_response_required_control failed: %s", results[6])

    if isinstance(results[7], tuple):
        intent_classification, latency["intent_classification_ms"] = results[7]
    else:
        logger.warning("[runtime_control] intent_classification failed: %s", results[7])
        latency["intent_classification_ms"] = 0.0

    if isinstance(results[8], tuple):
        action_policy_model_hint, latency["action_policy_model_hint_ms"] = results[8]
    else:
        logger.warning("[runtime_control] action_policy_model_hint failed: %s", results[8])
        latency["action_policy_model_hint_ms"] = 0.0

    if isinstance(results[9], tuple):
        nickname_safety_control, latency["nickname_safety_control_ms"] = results[9]
    else:
        logger.warning("[runtime_control] nickname_safety_control failed: %s", results[9])
        latency["nickname_safety_control_ms"] = 0.0

    # QA 匹配任务是可选追加项；互动扣码已由统一前置闸门独立调用。
    if len(results) > 10 and isinstance(results[10], tuple):
        qa_match_control, qa_match_total_ms = results[10]
        latency["qa_qq_match_local_signal_ms"] = _qa_match_timing_value(
            qa_match_control,
            "local_signal_latency_ms",
        )
        latency["qa_qq_match_model_call_ms"] = _qa_match_timing_value(
            qa_match_control,
            "model_call_latency_ms",
        )
        latency["qa_qq_match_total_ms"] = qa_match_total_ms
        latency["qa_qq_match_ms"] = qa_match_total_ms
    elif len(results) > 10:
        logger.warning("[runtime_control] qa_qq_match failed: %s", results[10])
    else:
        latency["qa_qq_match_local_signal_ms"] = 0.0
        latency["qa_qq_match_model_call_ms"] = 0.0
        latency["qa_qq_match_total_ms"] = 0.0
        latency["qa_qq_match_ms"] = 0.0

    latest_user_text = _extract_latest_user_text(messages)
    competitor_precheck, competitor_reconcile_reason = _reconcile_competitor_precheck_with_model_controls(
        competitor_precheck,
        intent_classification=intent_classification,
        resistance_control=resistance_control,
        feature_topic=feature_topic,
    )
    if competitor_reconcile_reason:
        logger.info(
            "[runtime_control] competitor_precheck model reconciliation reset - reason: %s, latest_user_text: %s",
            competitor_reconcile_reason,
            latest_user_text,
        )
    intent_classification, intent_reconcile_reason = _reconcile_intent_with_model_controls(
        intent_classification,
        competitor_precheck=competitor_precheck,
        resistance_control=resistance_control,
        feature_topic=feature_topic,
        latest_user_text=latest_user_text,
        live_subject_aliases=_split_live_subjects_aliases(live_subjects),
        own_vehicle_names=_collect_own_vehicle_names(
            sell_point_doc=sell_point_doc,
            cache_dir=cache_dir,
        ),
    )
    if intent_reconcile_reason:
        logger.info(
            "[runtime_control] intent_classification model reconciliation - reason: %s, latest_user_text: %s, intent: %s",
            intent_reconcile_reason,
            latest_user_text,
            intent_classification.get("intent") if isinstance(intent_classification, dict) else "",
        )

    intent_classification, competitor_precheck, matched_location = _reconcile_configured_location_view_request(
        intent_classification=intent_classification,
        competitor_precheck=competitor_precheck,
        latest_user_text=latest_user_text,
        locations=_load_configured_locations(cache_dir),
    )
    if matched_location:
        logger.info(
            "[runtime_control] intent_classification deterministic location reconciliation - location: %s, latest_user_text: %s",
            matched_location,
            latest_user_text,
        )

    post_process_start = time.perf_counter()
    current_vehicle_name = _norm_text(current_vehicle_context.get("current_vehicle_name"))
    disable_feature_for_missing_vehicle = _should_disable_followup_feature_for_missing_vehicle(
        sell_point_doc,
        current_vehicle_context,
    )
    feature_pool_prepare_start = time.perf_counter()
    if disable_feature_for_missing_vehicle:
        normalized_feature_pool: Dict[str, Dict[str, List[str]]] = {}
        feature_pool_json: Dict[str, List[str]] = {}
        filtered_feature_pool_json: Dict[str, List[str]] = {}
        followup_feature_words: List[str] = []
        followup_feature_strategy = _disabled_followup_feature_strategy(
            "no_current_vehicle_for_model_keyed_sell_point"
        )
    else:
        normalized_feature_pool = _normalize_sell_point_for_feature_pool(
            sell_point_doc,
            current_vehicle_name=current_vehicle_name,
        )
        feature_pool_json = _build_feature_pool_json(
            sell_point_doc,
            current_vehicle_name=current_vehicle_name,
        )
        filtered_feature_pool_json = _filter_feature_pool_by_topic(feature_pool_json, feature_topic)
        followup_feature_words = _sample_followup_feature_words(filtered_feature_pool_json)
        followup_feature_strategy = _build_followup_feature_strategy(
            normalized_feature_pool=normalized_feature_pool,
            filtered_feature_pool_json=filtered_feature_pool_json,
        )
    latency["feature_pool_prepare_ms"] = (time.perf_counter() - feature_pool_prepare_start) * 1000.0
    enriched_feature_topic = dict(feature_topic)
    enriched_feature_topic.update(
        {
            "followup_feature_mode": _norm_text(followup_feature_strategy.get("mode")),
            "selected_feature": _norm_text(followup_feature_strategy.get("selected_feature")),
            "selected_feature_big": _norm_text(followup_feature_strategy.get("selected_feature_big")),
            "selected_feature_hint": _norm_text(followup_feature_strategy.get("selected_feature_hint")),
            "selected_feature_example": _norm_text(followup_feature_strategy.get("selected_feature_example")),
            "selected_feature_reason": _norm_text(followup_feature_strategy.get("reason")),
            "selected_feature_evidence": list(
                followup_feature_strategy.get("selected_feature_evidence") or []
            ),
        }
    )

    action_policy_start = time.perf_counter()
    try:
        action_policy_control = infer_action_policy_control(
            messages=messages,
            live_subjects=live_subjects,
            sell_point_doc=sell_point_doc,
            lead_capture_policy=lead_capture_policy,
            has_user_contact=has_user_contact,
            competitor_precheck=competitor_precheck,
            intent_classification=intent_classification,
            action_policy_model_hint=action_policy_model_hint,
        )
    except Exception as exc:
        logger.warning("[runtime_control] action_policy_control failed, fallback to default: %s", exc)
        action_policy_control = dict(DEFAULT_ACTION_POLICY_CONTROL)
    latency["action_policy_control_ms"] = (time.perf_counter() - action_policy_start) * 1000.0
    followup_required_this_turn = bool(action_policy_control.get("followup_required"))
    followup_history = (
        "not_asked"
        if followup_required_this_turn
        else ("asked" if _previous_action_has_followup(action_policy_control.get("previous_action")) else "not_asked")
    )

    latency["post_process_ms"] = (time.perf_counter() - post_process_start) * 1000.0
    latency["parallel_total_ms"] = (time.perf_counter() - start_time) * 1000.0
    logger.info(
        "[runtime_control][timing] module summary - lead_contact_control_ms: %s, resistance_control_ms: %s, competitor_precheck_ms: %s, feature_topic_control_ms: %s, current_vehicle_control_ms: %s, current_goods_context_ms: %s, live_context_control_ms: %s, interaction_response_required_control_ms: %s, intent_classification_ms: %s, action_policy_model_hint_ms: %s, nickname_safety_control_ms: %s, action_policy_control_ms: %s, qa_qq_match_local_signal_ms: %s, qa_qq_match_model_call_ms: %s, qa_qq_match_total_ms: %s, feature_pool_prepare_ms: %.2f, post_process_ms: %.2f, parallel_total_ms: %.2f",
        latency.get("lead_contact_control_ms"),
        latency.get("resistance_control_ms"),
        latency.get("competitor_precheck_ms"),
        latency.get("feature_topic_control_ms"),
        latency.get("current_vehicle_control_ms"),
        latency.get("current_goods_context_ms"),
        latency.get("live_context_control_ms"),
        latency.get("interaction_response_required_control_ms"),
        latency.get("intent_classification_ms"),
        latency.get("action_policy_model_hint_ms"),
        latency.get("nickname_safety_control_ms"),
        latency.get("action_policy_control_ms"),
        latency.get("qa_qq_match_local_signal_ms"),
        latency.get("qa_qq_match_model_call_ms"),
        latency.get("qa_qq_match_total_ms"),
        latency.get("feature_pool_prepare_ms", 0.0),
        latency.get("post_process_ms", 0.0),
        latency.get("parallel_total_ms", 0.0),
    )
    logger.info(
        "[runtime_control] followup_feature_pool - current_vehicle: %s, feature_topic: %s, feature_pool_json: %s, filtered_feature_pool_json: %s, followup_feature_words: %s, followup_feature_strategy: %s",
        json.dumps(current_vehicle_context, ensure_ascii=False),
        json.dumps(enriched_feature_topic, ensure_ascii=False),
        json.dumps(feature_pool_json, ensure_ascii=False),
        json.dumps(filtered_feature_pool_json, ensure_ascii=False),
        json.dumps(followup_feature_words, ensure_ascii=False),
        json.dumps(followup_feature_strategy, ensure_ascii=False),
    )
    logger.info(
        "[runtime_control] action_policy_control - %s",
        json.dumps(action_policy_control, ensure_ascii=False),
    )

    return (
        followup_history,
        followup_required_this_turn,
        has_user_contact,
        resistance_control,
        competitor_precheck,
        enriched_feature_topic,
        filtered_feature_pool_json,
        followup_feature_words,
        current_vehicle_context,
        interaction_guide_context,
        qa_match_control,
        intent_classification,
        action_policy_control,
        current_goods_context,
        nickname_safety_control,
        latency,
    )
