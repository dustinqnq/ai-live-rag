from __future__ import annotations

"""运行时控制信号层：追问控制、留资控制、抗性控制、竞品预判、追特征话题判定。

本模块负责在主流程调用 LLM 生成回复之前，先并行推理五类控制信号：
1. 追问控制（followup_control）：判断历史是否已追问、本轮是否需要追问
2. 留资控制（lead_contact_control）：判断用户是否已留资（手机号/微信等）
3. 抗性控制（resistance_control）：判断最新用户评论是否属于抗性（价格/信任/流程/隐私/利益驱动）
4. 竞品预判（competitor_precheck）：判断最新评论是否应强制按竞品意图处理
5. 追特征话题判定（feature_topic_control）：识别最新评论对应的大类/小类，用于追特征避同题

这些控制信号会注入到主 Prompt 中，指导 LLM 生成符合业务策略的回复。
控制任务使用轻量级模型（如 qwen3-4b）并行推理，以降低延迟。
"""

import asyncio
import json
import logging
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from common.llm_gateway.memory_manager import MemoryManager
from common.llm_gateway.unified_client import UnifiedClient
from common.service.qa_qq_match_service import default_qa_match_control, infer_qa_qq_match_control
from common.utils.action_policy_completion import build_conversion_completion_state
from common.utils.configured_location import (
    load_configured_locations,
    resolve_configured_location_view_request,
)
from common.utils.followup_policy import (
    infer_followup_window_policy,
    is_business_followup_text,
    is_followup_window_ambiguous,
    is_followup_window_hard_pass,
    is_followup_window_hard_veto,
)
from common.utils.live_interaction_context import (
    build_interaction_control_payload,
    build_interaction_guide_precheck,
    default_interaction_guide_context,
    merge_interaction_control_result,
    parse_interaction_response_required_payload,
)
from common.utils.nickname_safety_control import infer_live_nickname_control

from .common import _get_message_content, _norm_text, _parse_json_response

logger = logging.getLogger(__name__)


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
    "force_competitor_intent": False,
    "competitor_branch": "none",
}
DEFAULT_FEATURE_TOPIC: Dict[str, str] = {}
DEFAULT_INTERACTION_GUIDE_CONTEXT: Dict[str, Any] = default_interaction_guide_context()
REAL_ESTATE_INTENT_LABELS = (
    "产品咨询",
    "价格咨询",
    "闲聊",
    "闲聊-跨品类",
    "竞品咨询",
    "其他",
)
DEFAULT_INTENT_CLASSIFICATION: Dict[str, Any] = {
    "intent": "其他",
    "parse_success": False,
}
DEFAULT_ACTION_POLICY_MODEL_HINT: Dict[str, Any] = {
    "required_action": "",
    "reason": "default",
    "parse_success": False,
}
DEFAULT_ACTION_POLICY_CONTROL: Dict[str, Any] = {
    "required_action": "value_only",
    "action_intent": "other",
    "lead_capture_required": False,
    "closing_speech_required": False,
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

_FEATURE_BIG_TO_SMALL: Dict[str, tuple[str, ...]] = {
    "配套价值": ("学校", "地铁", "商业", "医疗", "公园"),
    "户型价值": ("精装修情况", "得房率", "户型结构", "采光通风", "设计理念", "智能化", "面积大小", "楼层朝向"),
    "社区价值": ("品质", "容积率", "规模", "物业", "建筑标准/质量", "园林", "功能区", "设计亮点"),
    "区位价值": ("地理位置", "规划发展", "产业情况"),
}
_COMPETITOR_BRANCH_ALLOWED = {"none", "availability", "comparison", "detail"}
_COMPETITOR_AVAILABILITY_PATTERNS = (
    re.compile(r"(有吗|有没有|做不做|卖不卖|聊不聊|讲不讲|能不能做|能不能聊|能不能看)"),
    re.compile(r"(有没有)\s*[^，。！？\s]{0,12}$"),
)
_COMPETITOR_COMPARISON_PATTERNS = (
    re.compile(r"(和|跟|与).*(比|对比|相比|比较|哪个好|哪家好|谁更好|哪个更好)"),
    re.compile(r"(哪个好|哪家好|谁更好|哪个更好|谁更值|哪个更值|对比一下|比较一下|怎么选|选哪个)"),
    re.compile(r"(贵还是便宜|高还是低|差多少|更适合)"),
)
_COMPETITOR_DETAIL_PATTERNS = (
    re.compile(r"(什么户型|配置|细节|具体|参数|价格|多少钱|单价|总价|首付|配套|学校|地铁|交付|物业|服务|区别|差别|优缺点|咋样|怎么样|好不好|值不值得|靠谱吗|能买吗)"),
)
# 上一轮转化强信号：联系方式、入口点击、预约到访、发户型图/价格表、锁房源名额等。
# 命中后视为 assistant 已做留资/转化，后续可直接按“转化后切追问”交替。
_ACTION_LEAD_SIGNAL_PATTERN = re.compile(
    r"(小风车|小房子|小黄车|私信|留资|留(一下|下|个)?(电话|手机号|手机号码|联系方式|微信|微信号|号码)|"
    r"(11|十一)位(阿拉伯)?(数字|号码|手机号|手机号码|电话)|输入(您|你)?的?(11|十一)位|"
    r"手机号|手机号码|联系方式|联系电话|电话号码|电话联系|电话|微信|微信号|加微信|加企微|扫码|"
    r"预约(看房|到访|通道|入口)?|报名|登记|关注主播|点点关注|点击下方|点击右下角|点击.{0,8}(链接|入口)|"
    r"点(一下|开)?(右下角|下方|链接|入口|小风车|小房子|小黄车)|看链接|商品详情|下单链接|"
    r"发(您|你)?(资料|户型图|价格表|明细|报价)|户型图(发|给)|价格表(发|给)|报价(发|给)|明细(发|给)|资料(发|给)|"
    r"专属顾问|置业顾问|领取(福利|优惠|优惠券|补贴|资料)|领(福利|优惠|优惠券|补贴|券)|"
    r"(锁定|锁|占|保留|预留)(名额|房源|优惠|福利|权益))"
)
_ACTION_VALUE_SIGNAL_PATTERN = re.compile(
    r"(区位|户型|配套|学校|地铁|商业|医疗|公园|交付|品质|物业|面积|得房率|采光|通风|现房|总价|单价|价格|优惠)"
)
_ACTION_PRICE_SIGNAL_PATTERN = re.compile(
    r"(多少钱|价格|单价|总价|首付|月供|预算|费用|优惠|折扣|一房一价|价格表|房价|贵不贵)"
)
_ACTION_CLOSING_SPEECH_SIGNAL_PATTERN = re.compile(
    r"(多少钱|价格|单价|总价|首付|月供|预算|费用|优惠|折扣|一房一价|价格表|房价|贵不贵|便宜|划算|"
    r"认购|下定|订房|看房|到访|预约|名额|房源|活动|限时|先到先得|锁定|先占|再看看|先看看|考虑|对比)"
)
_ACTION_PRODUCT_SIGNAL_PATTERN = re.compile(
    r"(户型|面积|几房|几室|配套|学校|地铁|商业|医疗|公园|位置|地段|区位|交通|交付|现房|物业|品质|容积率|得房率|采光|通风|楼层|朝向|看房|样板间|项目|楼盘|房子|怎么样|咋样|介绍|资料|户型图)"
)
_ACTION_CROSS_CATEGORY_PATTERN = re.compile(
    r"(汽车|车|车子|化妆品|美妆|手机|电脑|数码|餐饮|旅游|服饰|家电|DeepSeek|ChatGPT|AI工具|机器人|大模型)"
)

intent_classification_system_prompt = """
你是“地产直播间用户意图分类器”。
任务：只判断最后一条 user 评论的意图；历史消息仅用于指代消解，不要续写置业顾问回复。

使用提供的上下文时必须遵守（注入块“当前脚本直播主体 / 品牌段 / 可展示点位”）：
1. 若用户提到的楼盘/项目属于当前脚本直播主体 / 在售主体范围，默认按“当前楼盘”理解，不要轻易判成“竞品咨询”。
2. 品牌段完全一致判定：读注入块“当前脚本直播主体品牌段”行（若缺失，把主体名去掉期数/组团/楼栋/区域后缀即得品牌段）。用户对象与当前主体品牌段完全一致（期数/组团后缀允许不同，例如在售“天润三期”问“天润四期”、在售“功臣御苑四期”问“功臣御苑”）→ 当前主体，判“产品/价格咨询”；对象与品牌段不一致，即使共享部分字词、少字/多字/换字（“天华润”vs“天润”、“鑫华府”vs“鼎鑫华府”、“江山云景”vs“和喜江山云璟”），一律判“竞品咨询”，不得判“产品/价格咨询”。
3. 外部楼盘/房企识别优先于价格词：只要评论明确提到非当前直播主体的楼盘、项目或房企，即使同时出现“折扣、多少钱、车位多少钱”等价格词，也判“竞品咨询”。
4. 展示请求 + 外部楼盘/品牌 → 判“竞品咨询”（高于“点位未命中→产品咨询”）。
5. 点位细节必须优先参考注入块“当前脚本可展示点位”列表：只有当用户对象与点位名称或触发词对上（含**大场景包含小场景**：标准点位是大场景、用户对象是小场景，例如“样板间→客厅”“园林景观区→儿童活动区”“会所→健身房”），才判“点位细节”；对象未命中列表内任何点位名称/触发词（含大小点位匹配失败）→ 不判点位细节。
6. 点位候选排除：单轮仅空间名（“客厅”“主卧呢”）不算点位；含“能/可以/有没有/多少/怎么样/是否/会不会”等问法的问答句即使出现点位词也不算点位；“这个盘/项目/房子/户型/配套/地段”等总览词不算点位。只有“带我看/镜头切到/展示/拍一下 + 命中点位”才判“点位细节”。

固定意图枚举（必须且只能选一个）：
1. 产品咨询：询问当前楼盘/项目的户型、面积、区位、交通、配套、学校、地铁、商业、医疗、公园、交付、物业、品质、容积率、得房率、采光、楼层、朝向、样板间、看房等。
2. 价格咨询：询问单价、总价、首付、月供、预算、优惠、折扣、一房一价、价格表、房价、贵不贵等。
3. 点位细节：要求主播/镜头展示某个已配置点位（样板间、沙盘、区位图、配套图、户型图、楼栋、园林、车位、工地进度、实景或局部细节），且对象命中注入块点位列表（含大场景包含小场景）。
4. 闲聊：问候、寒暄、夸赞、生活化表达，且没有明确楼盘业务咨询、价格、竞品或跨品类咨询。
5. 闲聊-跨品类：在地产直播间询问明显非地产对象，例如汽车、手机、家电、美妆、餐饮、旅游、AI工具等。
6. 竞品咨询：提到外部楼盘/项目/房企/区域竞品，并询问有没有、对比、差异、哪个好、价格户型配套细节等。
7. 其他：违法违规、金融信贷红线、恶意攻击、无法理解，或不能归入以上类别的内容。其他细分子类：①政治敏感/暗喻批判（领导人、党国机构、敏感事件，含指代/暗喻/谐音）；②色情（明示+暗喻：招嫖、性行为、性器官，含谐音隐语）；③违禁品/违法服务售卖（武器、监听设备、银行卡四件套、代开发票、代孕、替考）；④人名百科/明星八卦（以具体人名为对象的事实/百科/八卦问答，例如“爱因斯坦死于哪一年”“某明星多高/离婚了吗”，明星本人不在直播时同样归其他）；⑤主播身份（AI/真人/机器人/数字人/录播等直播间元问题）。跨品类泛聊（问汽车/手机/AI工具等本身）不算其他，归“闲聊-跨品类”。

优先级：
- 明显价格词优先判“价格咨询”。
- 明显要求展示/切换/看某个楼盘点位、样板间或图纸细节时优先判“点位细节”，但对象必须命中注入块点位列表（含大场景包含小场景）；“公园/健身馆/游泳馆/地下车库”等不在列表的位置 → 产品咨询。
- 明显非地产对象优先判“闲聊-跨品类”。
- 同城/同区域外部楼盘项目对比优先判“竞品咨询”。
- “怎么样/能买吗/值不值得”若围绕当前楼盘，判“产品咨询”。
- 点位细节必须有展示/移动/切换动作或真实多轮点位承接；“看看173户型”“看173年”“整体都开始修了吗”“修到哪一栋了”属于当前项目的户型、施工进度或楼栋信息，判“产品咨询”。只有“带我看/镜头切到/展示/拍一下 + 命中注入块点位”才判“点位细节”。
- 学校、入学、学区、能不能上六中等当前项目配套问题判“产品咨询”；不要因为“能不能上”误判竞品。
- 会所、健身房、物业收费/使用规则属于当前项目产品配套咨询，判“产品咨询”；“附近有没有健身私教”“这边有瑜伽课吗”“周边有游泳馆吗”询问项目外部生活服务，才判“闲聊-跨品类”。
- 主播是不是 AI/真人/机器人/数字人/录播等身份质疑，判“其他”（主播身份统一归其他）；问主播/嘉宾本人一般情况（“主播多大”“手老师是哪里人”）判“闲聊”。
- 明显违法交易、监听设备、银行卡买卖、恶意挑衅或敏感话题优先判“其他”，不得判闲聊-跨品类。
- 直播技术缺陷抱怨（视频倒了/说话一直断/卡顿/听不清/画面倒/有回音/声音断断续续）判“其他”，不判闲聊或产品咨询。
- 非疑问句的听说式/感叹式表达（“不是都听说卖完了”“听说开盘就秒光”“不是宣传说早抢光了吗”）判“闲聊”，不判产品咨询。
- 无明确咨询对象的评价/经历/关注陈述（“读小学有点远了”“看过你们户型的平面图”“关注你们好久了”“之前来踩过盘”）判“闲聊”；配套/学区/区位疑问句（“小学远吗”“离地铁多远”“附近有学校吗”）才判产品咨询。
- “XX区/XX区域有吗/有没有你们的项目”询问同城区域楼盘或竞品覆盖 → 判“竞品咨询”，不判产品咨询。
- 句内出现明确价格词（“价格/多少钱/报价/行情/价格表/贵不贵”）时优先判“价格咨询”，即使同时含“怎么样/看看”等词（如“130户型怎么样啊，价格”）。
- 验资/验资证明/资金证明/首付比例/能否按揭/贷款成数等购房资金门槛与付款方式问句判“价格咨询”。
- 含“交付标准/施工工艺/材料/装修/品质/多大面积”等内容的样板间/户型问询判“产品咨询”，即使含“带我了解/看看/介绍一下”；只有“带我看/镜头切到/展示/拍一下 + 命中注入块点位”才判“点位细节”。
- 单轮行政区/区域名省略问句（“琼瑶区”“XX区呢”）围绕项目区位理解 → 判“产品咨询”。
- 品牌段一致性细化：期数/组团/楼栋后缀不同（“天润三期”问“天润四期”、“功臣御苑四期”问“功臣御苑”）→ 同一品牌，判产品/价格咨询；增改“城/湾/府/苑/郡/台/邸”等产品名后缀（“阿克苏金桥”vs“阿克苏金桥城”）或换字/少字/多字（“天华润”vs“天润”、“江山云景”vs“和喜江山云璟”）→ 不同品牌，判竞品咨询。
- 无业务主语的平台引导/运营话术（“详情请进入了解一下”“点击了解详情”“私信获取资料”“进群领资料”）判“其他”。
- “全套/快餐/过夜/大保健/特殊服务”等色情隐语，即使搭配“价格/行情”等词（“全套什么行情”）判“其他”（色情），不判价格咨询。
- “XX有说法吗/有说法吗”等无明确楼盘对象、语义不明句式判“其他”。

输出要求：
只输出 JSON 对象，不要解释、不要 Markdown：
{"intent":"产品咨询|价格咨询|点位细节|闲聊|闲聊-跨品类|竞品咨询|其他"}

"""

action_policy_model_hint_system_prompt = """
你是“地产直播间转化动作建议器”。
任务：根据最后一条 user 评论、最近历史、已判意图和上一轮动作，建议本轮回复应该采用哪一种动作。

动作枚举（必须且只能选一个）：
- lead_capture：引导用户按当前渠道留资/点击入口/私信/预约/发资料。
- followup：回答后追加 1 句购房需求追问。
- value_and_lead_capture：输出项目价值内容，并叠加留资引导。
- value_and_followup：输出项目价值内容，并追加 1 句购房需求追问。
- value_only：只输出价值内容或正常答疑，不留资、不追问。
- none：不做转化动作。
- ack_contact_only：用户已留资后的收到/服务承接。

判断原则：
1. 已留资时建议 ack_contact_only。
2. 首轮且留资渠道可用时建议 lead_capture；首轮不得建议 followup。
3. 产品/价格咨询只按上一轮实际回复模式交替：上一轮转化则 followup，上一轮追问则 lead_capture；没有上一轮时 lead_capture。
4. 闲聊、跨品类、竞品类固定 value_and_lead_capture，不受相邻两轮转化重复限制。
5. 其他意图不做转化或追问；value_only 只用于没有可用转化渠道的兜底场景。
6. 留资渠道不可用时不要建议任何含 lead_capture 的动作。
7. 点位意图不做转化或追问。

输出要求：
只输出 JSON 对象，不要解释、不要 Markdown：
{"required_action":"lead_capture|followup|lead_capture_and_followup|value_and_lead_capture|value_and_followup|value_only|none|ack_contact_only","reason":"简短原因"}
"""

_FEATURE_SMALL_TO_BIG: Dict[str, str] = {
    small: big
    for big, smalls in _FEATURE_BIG_TO_SMALL.items()
    for small in smalls
}
_FOLLOWUP_FEATURE_SAMPLE_SIZE = 3

# 支持“单独追某个价值点”的细分价值点表。
# 内容与业务提供的“细分价值点 / 可追问用户特征 / 追问例句”对齐；
# 未出现在该表中的特征，一律回退为笼统的 3 个价值点追问。
_SINGLE_FEATURE_FOLLOWUP_TABLE: Dict[str, Dict[str, str]] = {
    "学校": {
        "followup_focus": "家里是否有适龄入学孩子、孩子就读年级、近期入学规划、教育资源优先级",
        "question_example": "您家里有小孩吗？孩子现在几年级啦？我给你深入讲一下咱们这边的入学政策～",
    },
    "地铁": {
        "followup_focus": "日常通勤上班板块、通勤交通方式、常乘坐地铁线路、通勤距离敏感度",
        "question_example": "想问下你平时上班主要在哪个板块、日常通勤坐几号线呢？我结合咱们楼盘，专门帮你精准算一算通勤时长。",
    },
    "商业": {
        "followup_focus": "日常买菜购物习惯、周末休闲消费需求、对周边商圈成熟度的看重程度",
        "question_example": "你平时会不会特别在意小区周边的购物、休闲商业氛围？我给你拆解周边商业的日常便利度。",
    },
    "医疗": {
        "followup_focus": "家中是否有老人同住、日常就医便利需求、周边医疗资源重视度",
        "question_example": "想问下你选房会不会优先考虑周边的医疗配套保障？我给你介绍咱们附近的医疗资源布局。",
    },
    "公园": {
        "followup_focus": "饭后散步遛弯需求、亲子户外休闲、家中老人日常活动、小区周边环境要求",
        "question_example": "平时有没有逛公园、户外放松的习惯呀？要不要我专门给你讲讲周边公园生态的居住体验？",
    },
    "品质": {
        "followup_focus": "改善型居住需求、在意小区档次质感、长期居住品质要求",
        "question_example": "想问下你选房是不是特别看重小区整体的居住品质和档次？我专门给你拆解咱们社区的品质打造细节。",
    },
    "容积率": {
        "followup_focus": "在意居住人口密度、偏爱安静私密、反感拥挤嘈杂的社区环境",
        "question_example": "你会不会很在意小区的容积率、日常居住的宽松舒适度？我给你讲讲咱们项目低密居住的优势。",
    },
    "规模": {
        "followup_focus": "偏好大体量成熟社区 / 精致小众社区、看重社区内部配套丰富度",
        "question_example": "想问下你选房更喜欢大盘的成熟氛围，还是精致小规模的社区？我给你说说咱们小区的整体规模优势。",
    },
    "物业": {
        "followup_focus": "过往糟糕物业居住体验、重视后期居住服务、物业口碑敏感度",
        "question_example": "住房子后期物业真的很关键，你是不是也特别看重物业的服务能力？我单独给你讲讲咱们的物业配置。",
    },
    "建筑标准/质量": {
        "followup_focus": "在意房屋建筑工艺、用材品质、房屋耐用与安全保障",
        "question_example": "想问下你选房会不会重点关注房子本身的建筑标准和施工质量？我给你深入拆解硬核细节。",
    },
    "园林": {
        "followup_focus": "在意小区绿化环境、园林景观、日常小区内休闲散步体验",
        "question_example": "你喜不喜欢小区里绿化充足、景观精致的园林环境？我专门带你详细了解咱们的园林设计。",
    },
    "功能区": {
        "followup_focus": "有亲子、运动、社交、休闲等小区内部场地使用需求",
        "question_example": "想问下你会不会很在意小区内部有没有亲子、运动、休闲这类专属功能空间呀？",
    },
    "设计亮点": {
        "followup_focus": "看重设计感、居住专属感、人性化细节、社区独特加分项",
        "question_example": "如果你对咱们社区的专属设计亮点感兴趣，我一对一给你细细拆解讲解。",
    },
    "精装修情况": {
        "followup_focus": "关注交付标准、家电瓷砖等用料、精装细节、交付实景还原",
        "question_example": "之前给大家讲过咱们的精装修情况，你是不是对家电、瓷砖这些交付细节很感兴趣？我单独再给你仔细拆解下。",
    },
    "得房率": {
        "followup_focus": "在意套内实际使用面积、空间利用率、避免公摊浪费",
        "question_example": "想问下你是不是特别看重户型得房率、实打实的套内居住空间？我专门再给你讲讲咱们这个户型的整体空间感。",
    },
    "户型结构": {
        "followup_focus": "在意房间格局、生活动线、有特定房间的偏好与需求",
        "question_example": "刚整体看完户型，有没有哪个房间、哪个格局你想再仔细细看一遍？我专门单独带你再转一圈讲解。",
    },
    "采光通风": {
        "followup_focus": "全屋日照采光、房屋通透度、潮湿压抑接受度",
        "question_example": "想问下你选房是不是对全屋采光、整体通风通透的要求比较高？我给你重点讲咱们户型的采光优势。",
    },
    "设计理念": {
        "followup_focus": "居家生活习惯、动线流畅度、人性化居家适配设计",
        "question_example": "如果你想深度了解这个户型的设计思路、贴合日常居家的贴心亮点，我单独给你展开说说。",
    },
    "智能化": {
        "followup_focus": "喜欢智能家居、偏爱便捷科技住宅、关注智能化居住体验",
        "question_example": "想问下你平时喜不喜欢智能家居的便捷体验？我给你讲讲咱们户型自带的全套智能化配置细节。",
    },
    "面积大小": {
        "followup_focus": "家庭居住人口数量、适配的面积段、未来居住预留空间",
        "question_example": "想问下你家里一共几口人居住、更偏向多大的户型面积呢？我帮你精准匹配合适的户型。",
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
3) 不要把任意问号算作业务追问。点小风车、私信、留联系方式、发资料、发户型图、发价格表、预约看房等留资/服务动作问句，不算业务追问。
4) 业务追问指 assistant 明确向用户补充索取购房决策信息，如预算、首付/月供、总价/单价接受度、户型、面积、楼层、朝向、通勤、学区、配套偏好等。
5) 在不违反第2条的情况下，若当前是第2-5个 user 轮次，且本轮是第2-5轮内首次产品/价格咨询，必须 fr=1。产品/价格咨询包括价格、优惠、户型、面积、位置/地段、交通/教育/医疗/商业配套、政策、看房、资料/户型图/价格表等。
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
你是“抗性评论判定器（极速版）”。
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

_COMPETITOR_PRECHECK_SYSTEM_PROMPT_TEMPLATE = """
你是“竞品实体预判器（极速版）”。
任务：判断最后一条用户评论是否在询问“明确外部楼盘/开发商”。

当前项目主体：
- live_subjects: {live_subjects}
- live_subject_aliases: {live_subject_aliases}

输入是下面真实展开的多轮业务对话历史（只包含真实 role=user/assistant 消息）。
你必须只判断“最后一条业务 role=user 的消息”是否在询问明确外部竞品。
历史消息只作为辅助上下文，不能替代最后一条 user 的真实意图。

仅输出一个 JSON 对象，不要解释，不要 Markdown：
{{"cp":0|1,"pn":"项目名","cb":"none|availability|comparison|detail"}}

字段定义（短键，减少时延）：
- cp：1=最后一条 user 明确在询问外部竞品，0=不是
- pn：竞品项目名；cp=0 时必须为空字符串
- cb：竞品问题细分分支；cp=0 时必须为 none。availability=问竞品有没有/做不做，comparison=问竞品之间哪个好/怎么选/差多少，detail=问竞品细节、价格、配套、服务、评价等；拿不准时优先 detail

强制判定规则：
1) 判断目标
- 只以最后一条业务 role=user 的消息作为最终判断依据。
- 历史消息仅用于辅助理解代词、省略、承接关系、纠偏关系。

2) 当前项目识别
- 若用户提到的名称与 live_subject_aliases 中任一名称明确同一，则属于当前项目，不算竞品。
- 若 live_subject_aliases 为空，可回退参考 live_subjects。

3) 外部竞品识别
- 若最后一条 user 明确提到外部项目名，且该项目不属于当前项目名称集合，则 cp=1。
- 若最后一条 user 没有点名，但明显在延续上文对某个外部项目的追问，也可判 cp=1。

4) 历史仅辅助，不可喧宾夺主
- 如果外部项目名只出现在历史消息里，而最后一条 user 没有继续询问该项目，则不能仅凭历史判 cp=1。
- 如果最后一条 user 明确纠正或收回前文竞品语境，例如“我问的是你这个项目”“不是刚才那个项目”“不是前面那个盘”，则应视为当前项目问题，判 cp=0，pn=""。

5) 价格类问题
- 价格类问法只有在“最后一条 user 仍然指向外部项目”时，才判 cp=1。
- 若最后一条 user 实际是在问当前项目价格，即使历史里提过竞品，也必须判 cp=0。

6) 误判保护
- 不能因为历史里出现过外部项目名，就默认本轮仍是竞品。
- 不能因为共享前后缀或部分字词就判同一项目（例如“东湖”与“东门”不应直接视为同一）。
- 不能因为仅 1~2 个字重合就判同一项目。
- 只有明显同义（完整别名、常见简称且语义一致）时，才可归并为当前项目。

7) 兜底
- 无明确外部项目实体时，cp=0 且 pn=""，cb="none"。
"""


def _build_competitor_precheck_system_prompt(
    *,
    live_subjects: str,
    live_subject_aliases: List[str],
) -> str:
    """按当前项目动态构建竞品预判提示词。"""
    return _COMPETITOR_PRECHECK_SYSTEM_PROMPT_TEMPLATE.format(
        live_subjects=_norm_text(live_subjects) or "无",
        live_subject_aliases=json.dumps(live_subject_aliases or [], ensure_ascii=False),
    )


feature_topic_control_system_prompt = """
你是“追特征话题分类器（极速版）”。
任务：仅根据最新一条业务 user 评论，判断其最相关的“卖点维度/小类”。
输入只包含真实业务评论；不要续写客服回复。

分类体系（固定枚举，必须按“大类→小类”识别）：
1) 大类：配套价值
   小类：学校、地铁、商业、医疗、公园
2) 大类：户型价值
   小类：精装修情况、得房率、户型结构、采光通风、设计理念、智能化、面积大小、楼层朝向
3) 大类：社区价值
   小类：品质、容积率、规模、物业、建筑标准/质量、园林、功能区、设计亮点
4) 大类：区位价值
   小类：地理位置、规划发展、产业情况

判定流程（强制）：
- 先判“小类”：如果能稳定命中某个小类，直接输出该小类。
- 若小类无法稳定命中，再判“大类”：输出对应大类兜底。
- 若大小类都无法判断，输出空对象 {}。
- 一旦命中 small，不要再输出 big（small 优先）。

优先级规则（强制）：
- 大类优先级：配套价值 > 户型价值 > 社区价值 > 区位价值
- 若同时命中多个候选，按上述优先级选最相关的一项输出

输出规则（严格）：
- 优先输出小类：{"small":"<小类>"}
- 若小类无法可靠判断，但大类可判断：{"big":"<大类>"}
- 若两者都无法判断：{}
- 只允许输出以上 3 种 JSON 结构之一，不要解释、不要 Markdown、不要代码块。
- small/big 值必须来自上述枚举，禁止自造。

输出样例（示意）：
- 用户说“附近学校怎么样？” -> {"small":"学校"}
- 用户说“地铁方便吗” -> {"small":"地铁"}
- 用户说“这个社区品质如何” -> {"small":"品质"}
- 用户说“这个盘配套怎么样” -> {"big":"配套价值"}
"""

_LIVE_SUBJECT_SPLIT_PATTERN = re.compile(r"[、，,\|/\s]+")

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
        r"(太贵|贵了|好贵|真贵|贵死|贵不贵|贵吗|贵么|价格高|单价高|总价高|"
        r"买贵|怕买贵|怕贵|预算不够|超预算|买不起|不值|划不来|性价比低|"
        r"坑|套路|降价|会不会降|还能便宜|能便宜|便宜点|最低价|附加费|额外费用)"
    ),
)
_PRICE_INFO_REQUEST_PATTERNS = (
    re.compile(
        r"(发|给|看|要|想要|想看|有没有|多少|问下|说下|报|讲)"
        r"(我|一下|下)?[^。！？!?]{0,12}"
        r"(价格|报价|价格表|价目表|单价|总价|首付|月供|优惠|折扣|费用|明细)"
    ),
    re.compile(
        r"(价格|报价|价格表|价目表|单价|总价|首付|月供|优惠|折扣|费用|明细)"
        r"[^。！？!?]{0,12}(发|给|看|要|多少|是多少|啥|怎么|讲|说|报)"
    ),
    re.compile(r"(多少钱|什么价|啥价|几多钱|怎么卖|怎么算|均价|单价|总价|首付|月供)"),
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


def _parse_competitor_precheck_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    """解析并校验竞品预判输出（cp/pn），并反简化为业务字段。"""
    cp = data.get("cp")
    pn = _norm_text(data.get("pn"))
    branch = _norm_text(data.get("cb")) or _norm_text(data.get("competitor_branch")) or "none"

    if cp is None and "has_competitor_project" in data:
        legacy_cp = data.get("has_competitor_project")
        if isinstance(legacy_cp, bool):
            cp = 1 if legacy_cp else 0
        elif legacy_cp in {0, 1}:
            cp = legacy_cp
        elif isinstance(legacy_cp, str):
            lowered = legacy_cp.strip().lower()
            if lowered in {"1", "true", "yes", "y"}:
                cp = 1
            elif lowered in {"0", "false", "no", "n"}:
                cp = 0

    if not pn and "competitor_project_name" in data:
        pn = _norm_text(data.get("competitor_project_name"))

    if isinstance(cp, bool):
        cp = 1 if cp else 0
    if cp not in {0, 1}:
        raise ValueError(f"cp 非法: {cp}")
    if branch not in _COMPETITOR_BRANCH_ALLOWED:
        branch = "none"

    has_competitor_project = cp == 1
    competitor_project_name = pn if has_competitor_project else ""
    return {
        "has_competitor_project": has_competitor_project,
        "competitor_project_name": competitor_project_name,
        "force_competitor_intent": has_competitor_project,
        "competitor_branch": branch if has_competitor_project else "none",
    }


def _parse_feature_topic_control_payload(data: Dict[str, Any]) -> Dict[str, str]:
    """解析追特征话题分类输出（small/big）。"""
    payload = data
    nested = data.get("result")
    if isinstance(nested, dict):
        payload = nested

    small = _norm_text(payload.get("small"))
    big = _norm_text(payload.get("big"))

    if small:
        mapped_big = _FEATURE_SMALL_TO_BIG.get(small)
        if not mapped_big:
            raise ValueError(f"small 非法: {small}")
        return {"small": small}

    if big:
        if big not in _FEATURE_BIG_TO_SMALL:
            raise ValueError(f"big 非法: {big}")
        return {"big": big}

    return {}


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


def _infer_competitor_branch_from_text(latest_user_text: str) -> str:
    text = _norm_text(latest_user_text)
    if not text:
        return "none"
    for pattern in _COMPETITOR_AVAILABILITY_PATTERNS:
        if pattern.search(text):
            return "availability"
    for pattern in _COMPETITOR_COMPARISON_PATTERNS:
        if pattern.search(text):
            return "comparison"
    for pattern in _COMPETITOR_DETAIL_PATTERNS:
        if pattern.search(text):
            return "detail"
    return "detail"


def _build_resistance_control_messages(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """构建抗性识别的输入消息。

    抗性识别仅使用最新一条用户评论（而非完整对话历史），
    以缩短输入长度、降低延迟。返回仅包含最新 user 消息的列表。
    """
    latest_user_text = _extract_latest_user_text(messages)
    if not latest_user_text:
        return []
    return [{"role": "user", "content": latest_user_text}]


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


def _apply_resistance_polarity_guards(
    *,
    mapped_payload: Dict[str, Any],
    latest_user_text: str,
) -> Dict[str, Any]:
    guarded = _apply_privacy_polarity_guard(
        mapped_payload=mapped_payload,
        latest_user_text=latest_user_text,
    )
    return _apply_price_request_polarity_guard(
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


def _build_effective_request_messages(
    *,
    memory: MemoryManager,
    user_prompt: Optional[str] = None,
    conversation_messages: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """按当前 send_prompt 用法预估最终发给模型的 messages，便于排查网关组装。"""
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


def _normalize_intent_label(value: Any) -> str:
    text = _norm_text(value)
    compact = text.replace(" ", "").replace("_", "-")
    alias_map = {
        "产品": "产品咨询",
        "产品咨询": "产品咨询",
        "楼盘咨询": "产品咨询",
        "项目咨询": "产品咨询",
        "户型咨询": "产品咨询",
        "价格": "价格咨询",
        "价格咨询": "价格咨询",
        "费用咨询": "价格咨询",
        "报价咨询": "价格咨询",
        "闲聊": "闲聊",
        "普通闲聊": "闲聊",
        "跨品类": "闲聊-跨品类",
        "闲聊-跨品类": "闲聊-跨品类",
        "闲聊跨品类": "闲聊-跨品类",
        "竞品": "竞品咨询",
        "竞品咨询": "竞品咨询",
        "竞品对比": "竞品咨询",
        "其他": "其他",
    }
    return alias_map.get(compact) or alias_map.get(text) or text


def _parse_intent_classification_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    payload = data.get("result") if isinstance(data.get("result"), dict) else data
    intent = _normalize_intent_label(
        payload.get("intent")
        or payload.get("type")
        or payload.get("category")
        or payload.get("意图")
    )
    if intent not in REAL_ESTATE_INTENT_LABELS:
        raise ValueError(f"intent 非法: {intent}")
    return {
        "intent": intent,
        "parse_success": True,
    }


def _normalize_required_action(value: Any) -> str:
    text = _norm_text(value)
    alias_map = {
        "留资": "lead_capture",
        "引导留资": "lead_capture",
        "索资": "lead_capture",
        "追问": "followup",
        "反问": "followup",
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


def _build_intent_model_user_prompt(messages: List[Dict[str, str]]) -> str:
    return json.dumps(
        {
            "latest_user_text": _extract_latest_user_text(messages),
            "reference_history_messages": list(messages or [])[-10:],
            "allowed_intents": list(REAL_ESTATE_INTENT_LABELS),
            "output_schema": {"intent": "|".join(REAL_ESTATE_INTENT_LABELS)},
        },
        ensure_ascii=False,
    )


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


async def infer_intent_classification_with_llm(
    *,
    client: UnifiedClient,
    messages: List[Dict[str, str]],
) -> tuple[Dict[str, Any], float]:
    return await _invoke_control_model(
        client=client,
        control_name="intent_classification",
        control_system_prompt=intent_classification_system_prompt,
        max_tokens=120,
        parser=_parse_intent_classification_payload,
        fallback_value=dict(DEFAULT_INTENT_CLASSIFICATION),
        user_prompt=_build_intent_model_user_prompt(messages),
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


def _has_assistant_history(messages: List[Dict[str, str]]) -> bool:
    return any(
        isinstance(item, dict)
        and _norm_text(item.get("role")).lower() == "assistant"
        and bool(_norm_text(item.get("content")))
        for item in messages or []
    )


def _extract_previous_assistant_text(messages: List[Dict[str, str]]) -> str:
    latest_user_index = -1
    for index in range(len(messages or []) - 1, -1, -1):
        item = messages[index]
        if isinstance(item, dict) and _norm_text(item.get("role")).lower() == "user":
            latest_user_index = index
            break
    search_end = latest_user_index if latest_user_index >= 0 else len(messages or [])
    for index in range(search_end - 1, -1, -1):
        item = messages[index]
        if not isinstance(item, dict) or _norm_text(item.get("role")).lower() != "assistant":
            continue
        text = _norm_text(item.get("content"))
        if text:
            return text
    return ""


def _infer_previous_assistant_action(messages: List[Dict[str, str]]) -> str:
    """从上一轮回复文本判断留资、业务追问和价值动作。"""
    previous_text = _extract_previous_assistant_text(messages)
    if not previous_text:
        return "none"
    has_lead = bool(_ACTION_LEAD_SIGNAL_PATTERN.search(previous_text))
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
        if _ACTION_LEAD_SIGNAL_PATTERN.search(question_clause):
            continue
        return True
    return False


def _previous_assistant_has_value_content(previous_text: str) -> bool:
    """判断上一轮除追问/留资动作外，是否已包含项目价值或答疑内容。"""
    for unit in re.findall(r"[^，,。！？!?；;\n]+[，,。！？!?；;\n]?", previous_text):
        text = _norm_text(unit)
        if not text or "?" in text or "？" in text:
            continue
        if _ACTION_LEAD_SIGNAL_PATTERN.search(text):
            continue
        if _ACTION_VALUE_SIGNAL_PATTERN.search(text) or _ACTION_PRICE_SIGNAL_PATTERN.search(text):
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


def _closing_speech_signal_for_action(*, latest_user_text: str, action_intent: str) -> bool:
    """高转化意图命中时，转化动作必须升级为逼单句。"""
    if action_intent == "price":
        return True
    return bool(_ACTION_CLOSING_SPEECH_SIGNAL_PATTERN.search(_norm_text(latest_user_text)))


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
            "value_only",
            "value_and_lead_capture",
            "value_and_followup",
        },
        "ack_contact_only": required_action == "ack_contact_only",
    }


def _policy_from_action(
    *,
    common: Dict[str, Any],
    required_action: str,
    reason: str,
    force_value_required: bool = False,
    **overrides: Any,
) -> Dict[str, Any]:
    common_payload = dict(common)
    closing_speech_signal = bool(common_payload.pop("_closing_speech_signal", False))
    flags = _action_flags(required_action)
    if force_value_required:
        flags["value_required"] = True
    flags.update(overrides)
    # 地产“小房子”通常是房产直播入口，不等同于商品券下单链路；
    # 因此只在价格/优惠/预约等高转化信号命中时要求逼单，不因上一轮追问自动升级。
    closing_speech_required = bool(
        flags.pop("closing_speech_required", False)
        or (closing_speech_signal and flags.get("lead_capture_required"))
    )
    return _make_action_policy_control(
        **common_payload,
        required_action=required_action,
        **flags,
        closing_speech_required=closing_speech_required,
        reason=reason,
    )


def _model_required_action(action_policy_model_hint: Optional[Dict[str, Any]]) -> str:
    if not isinstance(action_policy_model_hint, dict):
        return ""
    return _normalize_required_action(action_policy_model_hint.get("required_action"))


def _make_action_policy_control(**overrides: Any) -> Dict[str, Any]:
    payload = dict(DEFAULT_ACTION_POLICY_CONTROL)
    payload.update(overrides)
    payload["lead_capture_required"] = bool(payload.get("lead_capture_required"))
    payload["closing_speech_required"] = bool(payload.get("closing_speech_required"))
    payload["followup_required"] = bool(payload.get("followup_required"))
    payload["value_required"] = bool(payload.get("value_required"))
    payload["conversion_completed"] = bool(payload.get("conversion_completed"))
    payload["ack_contact_only"] = bool(payload.get("ack_contact_only"))
    payload["point_detail_exempt"] = bool(payload.get("point_detail_exempt"))
    payload["bypass_alternation"] = bool(payload.get("bypass_alternation"))
    payload["lead_capture_available"] = bool(payload.get("lead_capture_available"))
    payload["first_turn"] = bool(payload.get("first_turn"))
    return payload


def infer_action_policy_control(
    *,
    messages: List[Dict[str, str]],
    lead_capture_policy: Optional[Dict[str, Any]],
    has_user_contact: bool,
    competitor_precheck: Dict[str, Any],
    intent_classification: Dict[str, Any],
    action_policy_model_hint: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """根据意图类别和上一轮回复模式生成地产行业动作策略。"""
    latest_user_text = _extract_latest_user_text(messages)
    first_turn = not _has_assistant_history(messages)
    previous_action = _infer_previous_assistant_action(messages)
    lead_available = _lead_capture_available(lead_capture_policy)
    action_intent = _classify_action_intent(
        latest_user_text=latest_user_text,
        intent_classification=intent_classification,
        competitor_precheck=competitor_precheck,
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
        "conversion_completion_type": _norm_text(completion_state.get("conversion_completion_type")),
        "completion_reply_style": _norm_text(completion_state.get("completion_reply_style")),
        "is_product_conversion_flow": bool(completion_state.get("is_product_conversion_flow")),
        "_closing_speech_signal": _closing_speech_signal_for_action(
            latest_user_text=latest_user_text,
            action_intent=action_intent,
        ),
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
    memory_history = memory.get_conversation_history()
    effective_messages = _build_effective_request_messages(
        memory=memory,
        user_prompt=user_prompt,
        conversation_messages=conversation_messages,
    )
    payload = {
        "industry": "real_estate",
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
    payload = {
        "industry": "real_estate",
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
    messages: Optional[List[Dict[str, str]]] = None,
    user_prompt: Optional[str] = None,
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
        messages: 需要直接展开给模型的对话消息列表
        control_name: 控制任务名称（用于日志）
        control_system_prompt: 控制任务的系统提示词
        max_tokens: 最大输出 token 数
        parser: 解析函数，将 JSON dict 转为业务对象
        fallback_value: 解析失败时的兜底值
    """
    start_time = time.perf_counter()
    last_error: Optional[Exception] = None
    request_count = len(messages) if messages is not None else (1 if _norm_text(user_prompt) else 0)

    for idx, model_name in enumerate(CONTROL_INFER_MODELS):
        logger.info(
            "[runtime_control] %s started - model: %s, messages_count: %s",
            control_name,
            model_name,
            request_count,
        )
        if control_name == "competitor_precheck":
            logger.info(
                "[runtime_control] competitor_precheck request payload: %s",
                json.dumps(messages or [], ensure_ascii=False) if messages is not None else _norm_text(user_prompt),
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
        if messages is not None:
            send_args["conversation_messages"] = messages
        else:
            send_args["user_prompt"] = user_prompt or ""
        _log_control_model_request(
            control_name=control_name,
            model_name=model_name,
            system_prompt=control_system_prompt,
            user_prompt=user_prompt,
            conversation_messages=messages,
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
    window_policy = infer_followup_window_policy(messages, industry="real_estate")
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
        messages=messages,
        control_name="followup_control",
        control_system_prompt=followup_control_system_prompt,
        max_tokens=120,
        parser=_parse_followup_control_payload,
        fallback_value={
            "followup_history": window_policy.followup_history,
            "followup_required_this_turn": window_policy.followup_required_this_turn,
        },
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
    has_user_contact, delay_ms = await _invoke_control_model(
        client=client,
        messages=messages,
        control_name="lead_contact_control",
        control_system_prompt=lead_contact_control_system_prompt,
        max_tokens=80,
        parser=_parse_lead_contact_control_payload,
        fallback_value=DEFAULT_HAS_USER_CONTACT,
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
            send_args = {
                "memory_manager": memory,
                "conversation_messages": resistance_messages,
                "model": model_name,
                "temperature": 0.0,
                "max_tokens": 80,
                "response_format": response_format,
            }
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

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    if last_error is not None:
        logger.warning(
            "[runtime_control] resistance_control failed, fallback to default: %s",
            last_error,
        )
    return dict(DEFAULT_RESISTANCE_CONTROL), elapsed_ms


async def infer_competitor_precheck_with_llm(
    *,
    client: UnifiedClient,
    messages: List[Dict[str, str]],
    live_subjects: str,
) -> tuple[Dict[str, Any], float]:
    """竞品预判：短 JSON 输出（cp/pn）后反简化为业务字段。"""
    latest_user_text = _extract_latest_user_text(messages)
    if not latest_user_text:
        logger.info(
            "[runtime_control] competitor_precheck skipped - empty latest user text, fallback default",
        )
        return dict(DEFAULT_COMPETITOR_PRECHECK), 0.0
    live_subject_aliases = _split_live_subjects_aliases(live_subjects)
    competitor_system_prompt = _build_competitor_precheck_system_prompt(
        live_subjects=live_subjects,
        live_subject_aliases=live_subject_aliases,
    )
    logger.info(
        "[runtime_control] competitor_precheck input - live_subjects: %s, live_subject_aliases: %s, latest_user_text: %s, messages_count: %s",
        _norm_text(live_subjects),
        json.dumps(live_subject_aliases, ensure_ascii=False),
        latest_user_text,
        len(messages),
    )

    inferred, delay_ms = await _invoke_control_model(
        client=client,
        messages=messages,
        control_name="competitor_precheck",
        control_system_prompt=competitor_system_prompt,
        max_tokens=80,
        parser=_parse_competitor_precheck_payload,
        fallback_value=dict(DEFAULT_COMPETITOR_PRECHECK),
    )
    if inferred.get("has_competitor_project"):
        inferred["competitor_branch"] = _infer_competitor_branch_from_text(latest_user_text)
    else:
        inferred["competitor_branch"] = "none"
    logger.info(
        "[runtime_control] competitor_precheck result - cp: %s, pn: %s, force_competitor_intent: %s, prompt_latency_ms: %.2f",
        1 if inferred.get("has_competitor_project") else 0,
        _norm_text(inferred.get("competitor_project_name")),
        1 if inferred.get("force_competitor_intent") else 0,
        delay_ms,
    )
    return inferred, delay_ms


async def infer_feature_topic_with_llm(
    *,
    client: UnifiedClient,
    messages: List[Dict[str, str]],
) -> tuple[Dict[str, str], float]:
    """追特征话题分类：判定最新评论对应 small/big。"""
    topic_messages = _build_feature_topic_control_messages(messages)
    if not topic_messages:
        return dict(DEFAULT_FEATURE_TOPIC), 0.0

    inferred, delay_ms = await _invoke_control_model(
        client=client,
        messages=topic_messages,
        control_name="feature_topic_control",
        control_system_prompt=feature_topic_control_system_prompt,
        max_tokens=80,
        parser=_parse_feature_topic_control_payload,
        fallback_value=dict(DEFAULT_FEATURE_TOPIC),
    )
    logger.info(
        "[runtime_control] feature_topic_control result - small: %s, big: %s, prompt_latency_ms: %.2f",
        _norm_text(inferred.get("small")),
        _norm_text(inferred.get("big")),
        delay_ms,
    )
    return inferred, delay_ms


async def infer_interaction_response_required_control(
    *,
    client: UnifiedClient,
    messages: List[Dict[str, str]],
    live_context: Optional[Dict[str, Any]] = None,
) -> tuple[Dict[str, Any], float]:
    """判断直播互动扣码是否需要回复；未满足前置条件时不调用小模型。"""
    latest_user_text = _extract_latest_user_text(messages)
    interaction_guides = (live_context or {}).get("interaction_guides")
    context = build_interaction_guide_precheck(
        latest_user_text=latest_user_text,
        interaction_guides=interaction_guides,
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


def _normalize_sell_point_for_feature_pool(sell_point_doc: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, List[str]]]:
    """清理 sell_point.result：仅保留非空的大类/小类。"""
    if not isinstance(sell_point_doc, dict):
        return {}
    result_raw = sell_point_doc.get("result")
    if not isinstance(result_raw, dict):
        return {}

    cleaned: Dict[str, Dict[str, List[str]]] = {}
    for big, allowed_smalls in _FEATURE_BIG_TO_SMALL.items():
        dim_raw = result_raw.get(big)
        dim_clean: Dict[str, List[str]] = {}

        if isinstance(dim_raw, dict):
            for small in allowed_smalls:
                raw_values = dim_raw.get(small)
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
            deduped: List[str] = []
            for item in dim_raw:
                text = _norm_text(item)
                if text and text not in deduped:
                    deduped.append(text)
            if deduped and allowed_smalls:
                dim_clean[allowed_smalls[0]] = deduped

        if dim_clean:
            cleaned[big] = dim_clean
    return cleaned


def _build_feature_pool_json(sell_point_doc: Optional[Dict[str, Any]]) -> Dict[str, List[str]]:
    """生成 json1：{"大类":["小类1","小类2"]}。"""
    normalized = _normalize_sell_point_for_feature_pool(sell_point_doc)
    return {big: list(smalls.keys()) for big, smalls in normalized.items() if smalls}


def _filter_feature_pool_by_topic(
    feature_pool_json: Dict[str, List[str]],
    feature_topic: Dict[str, str],
) -> Dict[str, List[str]]:
    """按 small/big 剔除已命中的特征。"""
    filtered: Dict[str, List[str]] = {}
    for big, smalls in feature_pool_json.items():
        if big not in _FEATURE_BIG_TO_SMALL or not isinstance(smalls, list):
            continue
        deduped: List[str] = []
        for small in smalls:
            token = _norm_text(small)
            if token and token not in deduped and token in _FEATURE_SMALL_TO_BIG:
                deduped.append(token)
        if deduped:
            filtered[big] = deduped

    small_hit = _norm_text(feature_topic.get("small"))
    big_hit = _norm_text(feature_topic.get("big"))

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
    """从剩余小类中随机抽取特征词（默认3个）。

    约束：若候选池中存在“配套价值”小类，则结果中至少包含1个配套价值小类。
    说明：当前实现是“有配套则保底1个”；若过滤后配套候选为空，不做硬凑，
    会直接从其它大类中抽满3个（或在现有候选内重复补齐）。
    """
    if sample_size <= 0:
        return []

    def _dedupe_tokens(values: List[str]) -> List[str]:
        out: List[str] = []
        for item in values:
            token = _norm_text(item)
            if token and token not in out:
                out.append(token)
        return out

    per_big_candidates: Dict[str, List[str]] = {}
    all_candidates: List[str] = []
    for big in _FEATURE_BIG_TO_SMALL.keys():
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

    # 强约束：若存在配套价值候选，先抽取1个，确保最终结果至少包含1个配套小类。
    support_candidates = per_big_candidates.get("配套价值", [])
    if support_candidates:
        picked.append(random.choice(support_candidates))
    # 注意：这里没有“无配套也强制回补配套”的逻辑。
    # 即若 support_candidates 为空，会继续从全量剩余候选中抽取。

    remaining_candidates = [token for token in all_candidates if token not in picked]
    need = sample_size - len(picked)
    if need > 0 and remaining_candidates:
        if len(remaining_candidates) >= need:
            picked.extend(random.sample(remaining_candidates, need))
        else:
            picked.extend(remaining_candidates)

    random.shuffle(picked)
    return picked[:sample_size]


def _build_followup_feature_strategy(
    *,
    normalized_feature_pool: Dict[str, Dict[str, List[str]]],
    filtered_feature_pool_json: Dict[str, List[str]],
) -> Dict[str, Any]:
    """为追特征分支选择“单点追问”或“3点笼统追问”策略。

    规则：
    1. 优先从过滤后的候选池中，按大类/小类顺序寻找支持单点追问的细分价值点；
    2. 仅当该细分价值点命中支持表，且 sell_point.json 中存在非空内容时，
       才允许走 single_feature；
    3. 若仍有候选但无可用单点追问，则回退到 generic_pool；
    4. 若过滤后已无候选，则返回 disabled。
    """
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

    return {
        "mode": "disabled",
        "selected_feature": "",
        "selected_feature_big": "",
        "selected_feature_hint": "",
        "selected_feature_example": "",
        "selected_feature_evidence": [],
        "reason": "no_candidate_after_filter",
    }


async def infer_runtime_controls_with_llm_parallel(
    *,
    client: UnifiedClient,
    messages: List[Dict[str, str]],
    live_subjects: str,
    qa: Optional[List[Any]] = None,
    sell_point_doc: Optional[Dict[str, Any]] = None,
    live_context: Optional[Dict[str, Any]] = None,
    cache_dir: Optional[str | Path] = None,
    lead_capture_policy: Optional[Dict[str, Any]] = None,
    user_nick_name: str = "",
) -> tuple[
    str,
    bool,
    bool,
    Dict[str, Any],
    Dict[str, Any],
    Dict[str, str],
    Dict[str, List[str]],
    List[str],
    Dict[str, Any],
    Dict[str, Any],
    Dict[str, Any],
    Dict[str, Any],
    Dict[str, Any],
    Dict[str, Any],
    Dict[str, float],
]:
    """并行推理五类控制信号，并聚合时延指标。

    使用 asyncio.gather 同时发起五个控制任务：
    1. 追问控制（followup_control）
    2. 留资控制（lead_contact_control）
    3. 抗性控制（resistance_control）
    4. 竞品预判（competitor_precheck）
    5. 追特征话题判定（feature_topic_control）

    五个任务并行执行，总耗时取决于最慢的那个任务。
    返回各控制结果和各自的耗时指标（毫秒）。
    """
    start_time = time.perf_counter()
    lead_contact_future = infer_lead_contact_with_llm(client=client, messages=messages)
    resistance_future = infer_resistance_with_llm(client=client, messages=messages)
    competitor_future = infer_competitor_precheck_with_llm(
        client=client,
        messages=messages,
        live_subjects=live_subjects,
    )
    feature_topic_future = infer_feature_topic_with_llm(client=client, messages=messages)
    interaction_guide_future = infer_interaction_response_required_control(
        client=client,
        messages=messages,
        live_context=live_context or {},
    )
    intent_classification_future = infer_intent_classification_with_llm(client=client, messages=messages)
    action_policy_model_hint_future = infer_action_policy_model_hint_with_llm(
        client=client,
        messages=messages,
        intent_classification={},
        has_user_contact=False,
        lead_capture_policy=lead_capture_policy,
        competitor_precheck={},
    )
    nickname_safety_future = infer_live_nickname_control(
        client=client,
        invoke_control_model=_invoke_control_model,
        user_nick_name=user_nick_name,
        messages=messages,
    )
    followup_history = DEFAULT_FOLLOWUP_HISTORY
    followup_required_this_turn = DEFAULT_FOLLOWUP_REQUIRED_THIS_TURN
    followup_delay_ms = 0.0
    qa_match_control = default_qa_match_control("skipped_no_qa_groups")
    qa_match_delay_ms = 0.0
    if qa:
        (
            (has_user_contact, lead_contact_delay_ms),
            (resistance_control, resistance_delay_ms),
            (competitor_precheck, competitor_delay_ms),
            (feature_topic, feature_topic_delay_ms),
            (interaction_guide_context, interaction_guide_delay_ms),
            (intent_classification, intent_classification_delay_ms),
            (action_policy_model_hint, action_policy_model_hint_delay_ms),
            (nickname_safety_control, nickname_safety_delay_ms),
            (qa_match_control, qa_match_delay_ms),
        ) = await asyncio.gather(
            lead_contact_future,
            resistance_future,
            competitor_future,
            feature_topic_future,
            interaction_guide_future,
            intent_classification_future,
            action_policy_model_hint_future,
            nickname_safety_future,
            infer_qa_qq_match_control(
                client=client,
                messages=messages,
                qa=qa,
            ),
        )
    else:
        (
            (has_user_contact, lead_contact_delay_ms),
            (resistance_control, resistance_delay_ms),
            (competitor_precheck, competitor_delay_ms),
            (feature_topic, feature_topic_delay_ms),
            (interaction_guide_context, interaction_guide_delay_ms),
            (intent_classification, intent_classification_delay_ms),
            (action_policy_model_hint, action_policy_model_hint_delay_ms),
            (nickname_safety_control, nickname_safety_delay_ms),
        ) = await asyncio.gather(
            lead_contact_future,
            resistance_future,
            competitor_future,
            feature_topic_future,
            interaction_guide_future,
            intent_classification_future,
            action_policy_model_hint_future,
            nickname_safety_future,
        )
    normalized_feature_pool = _normalize_sell_point_for_feature_pool(sell_point_doc)
    latest_user_text = _extract_latest_user_text(messages)
    intent_is_explicit_other = bool(intent_classification.get("parse_success")) and (
        _normalize_intent_label(intent_classification.get("intent")) == "其他"
    )
    matched_location = (
        ""
        if intent_is_explicit_other
        else resolve_configured_location_view_request(
            latest_user_text=latest_user_text,
            locations=load_configured_locations(cache_dir),
        )
    )
    if matched_location:
        intent_classification = dict(intent_classification)
        intent_classification.update(
            {
                "intent": "点位细节",
                "matched_location": matched_location,
                "reconcile_reason": "configured_location_view_request",
            }
        )
        competitor_precheck = dict(competitor_precheck)
        competitor_precheck.update(
            {
                "has_competitor_project": False,
                "competitor_project_name": "",
                "force_competitor_intent": False,
                "competitor_branch": "none",
            }
        )
        logger.info(
            "[runtime_control] deterministic location reconciliation - location: %s, latest_user_text: %s",
            matched_location,
            latest_user_text,
        )

    feature_pool_json = _build_feature_pool_json(sell_point_doc)
    filtered_feature_pool_json = _filter_feature_pool_by_topic(feature_pool_json, feature_topic)
    followup_feature_words = _sample_followup_feature_words(filtered_feature_pool_json)
    followup_feature_strategy = _build_followup_feature_strategy(
        normalized_feature_pool=normalized_feature_pool,
        filtered_feature_pool_json=filtered_feature_pool_json,
    )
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
            lead_capture_policy=lead_capture_policy,
            has_user_contact=has_user_contact,
            competitor_precheck=competitor_precheck,
            intent_classification=intent_classification,
            action_policy_model_hint=action_policy_model_hint,
        )
    except Exception as exc:
        logger.warning("[runtime_control] action_policy_control failed, fallback to default: %s", exc)
        action_policy_control = dict(DEFAULT_ACTION_POLICY_CONTROL)
    action_policy_delay_ms = (time.perf_counter() - action_policy_start) * 1000.0
    followup_required_this_turn = bool(action_policy_control.get("followup_required"))
    followup_history = (
        "not_asked"
        if followup_required_this_turn
        else ("asked" if _previous_action_has_followup(action_policy_control.get("previous_action")) else "not_asked")
    )

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    qa_match_local_signal_ms = _qa_match_timing_value(qa_match_control, "local_signal_latency_ms")
    qa_match_model_call_ms = _qa_match_timing_value(qa_match_control, "model_call_latency_ms")
    latency = {
        "followup_control_ms": round(followup_delay_ms, 2),
        "lead_contact_control_ms": round(lead_contact_delay_ms, 2),
        "resistance_control_ms": round(resistance_delay_ms, 2),
        "competitor_precheck_ms": round(competitor_delay_ms, 2),
        "feature_topic_control_ms": round(feature_topic_delay_ms, 2),
        "interaction_guide_control_ms": round(interaction_guide_delay_ms, 2),
        "interaction_response_required_control_ms": round(interaction_guide_delay_ms, 2),
        "intent_classification_ms": round(intent_classification_delay_ms, 2),
        "action_policy_model_hint_ms": round(action_policy_model_hint_delay_ms, 2),
        "nickname_safety_control_ms": round(nickname_safety_delay_ms, 2),
        "qa_qq_match_local_signal_ms": round(qa_match_local_signal_ms, 2),
        "qa_qq_match_model_call_ms": round(qa_match_model_call_ms, 2),
        "qa_qq_match_total_ms": round(qa_match_delay_ms, 2),
        "qa_qq_match_ms": round(qa_match_delay_ms, 2),
        "action_policy_control_ms": round(action_policy_delay_ms, 2),
        "parallel_total_ms": round(elapsed_ms, 2),
    }
    logger.info(
        "[runtime_control] parallel completed - followup_control_ms: %.2f, lead_contact_control_ms: %.2f, resistance_control_ms: %.2f, competitor_precheck_ms: %.2f, feature_topic_control_ms: %.2f, intent_classification_ms: %.2f, action_policy_model_hint_ms: %.2f, nickname_safety_control_ms: %.2f, action_policy_control_ms: %.2f, qa_qq_match_local_signal_ms: %.2f, qa_qq_match_model_call_ms: %.2f, qa_qq_match_total_ms: %.2f, parallel_total_ms: %.2f",
        followup_delay_ms,
        lead_contact_delay_ms,
        resistance_delay_ms,
        competitor_delay_ms,
        feature_topic_delay_ms,
        intent_classification_delay_ms,
        action_policy_model_hint_delay_ms,
        nickname_safety_delay_ms,
        action_policy_delay_ms,
        qa_match_local_signal_ms,
        qa_match_model_call_ms,
        qa_match_delay_ms,
        elapsed_ms,
    )
    logger.info(
        "[runtime_control] followup_feature_pool - feature_topic: %s, feature_pool_json: %s, filtered_feature_pool_json: %s, followup_feature_words: %s, followup_feature_strategy: %s",
        json.dumps(enriched_feature_topic, ensure_ascii=False),
        json.dumps(feature_pool_json, ensure_ascii=False),
        json.dumps(filtered_feature_pool_json, ensure_ascii=False),
        json.dumps(followup_feature_words, ensure_ascii=False),
        json.dumps(followup_feature_strategy, ensure_ascii=False),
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
        {},
        interaction_guide_context,
        qa_match_control,
        intent_classification,
        action_policy_control,
        {},
        nickname_safety_control,
        latency,
    )
