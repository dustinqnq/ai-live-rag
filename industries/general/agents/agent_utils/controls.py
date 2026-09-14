from __future__ import annotations

"""通用行业运行时控制信号。"""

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
from common.utils.live_context import resolve_live_context_for_answer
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

CONTROL_INFER_MODELS = ("qwen3-4b-instruct-2507",)

DEFAULT_FOLLOWUP_HISTORY = "not_asked"
DEFAULT_FOLLOWUP_REQUIRED_THIS_TURN = False
DEFAULT_HAS_USER_CONTACT = False
DEFAULT_RESISTANCE_CONTROL = {
    "is_resistance": False,
    "category": "none",
    "raw_category": "none",
}
DEFAULT_EXTERNAL_OBJECT_CONTEXT = {
    "inference_mode": "prompt_owned_local_guard",
    "has_competitor_project": False,
    "competitor_project_name": "",
    "force_competitor_intent": False,
    "competitor_branch": "none",
    "external_object_name": "",
    "external_object_relation": "none",
    "current_industry": "",
    "current_main_subject": "",
    "external_object_industry": "",
    "current_business_domain": "",
    "external_business_domain": "",
    "current_subject_aliases": [],
    "known_current_subject_names": [],
    "current_business_hints": [],
    "location_request_guard_hit": False,
    "matched_location_object": "",
    "competitor_reason": "",
}
DEFAULT_COMPETITOR_PRECHECK = DEFAULT_EXTERNAL_OBJECT_CONTEXT
DEFAULT_FEATURE_TOPIC: Dict[str, str] = {}
DEFAULT_CURRENT_SUBJECT_CONTEXT: Dict[str, Any] = {
    "has_current_subject": False,
    "current_subject_name": "",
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
GENERAL_INTENT_LABELS = (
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
_CLOSING_SPEECH_STYLE_SEQUENCE = (
    "quota",
    "early_enjoyment",
    "deadline",
    "quota",
    "exclusive",
    "early_enjoyment",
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
_FOLLOWUP_FEATURE_SAMPLE_SIZE = 3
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

_GENERAL_FEATURE_BIG_TO_SMALL: Dict[str, tuple[str, ...]] = {
    "产品服务": ("功能特性", "品质材质", "规格型号", "使用效果", "服务流程"),
    "价格权益": ("价格费用", "优惠折扣", "赠品权益", "分期预算", "性价比"),
    "服务售后": ("售后保障", "保修质保", "配送安装", "退换政策", "客服响应"),
    "品牌口碑": ("品牌资质", "官方认证", "用户口碑", "真实可靠", "案例背书"),
    "活动政策": ("限时活动", "预约购买", "名额库存", "活动规则"),
    "消费体验": ("适用人群", "使用场景", "使用体验", "到店体验"),
    "其他": ("其他关注点",),
}

_COMPETITOR_BRANCH_ALLOWED = {"none", "availability", "comparison", "detail"}
_COMPETITOR_AVAILABILITY_PATTERNS = (
    re.compile(r"(有吗|有没有|做不做|卖不卖|聊不聊|讲不讲|上不上|带不带|能不能做|能不能聊|能不能看)"),
    re.compile(r"(有没有)\s*[^，。！？\s]{0,12}$"),
)
_COMPETITOR_COMPARISON_PATTERNS = (
    re.compile(r"(和|跟|与).*(比|对比|相比|比较|哪个好|哪家好|谁更好|哪个更好)"),
    re.compile(r"(哪个好|哪家好|谁更好|哪个更好|谁更值|哪个更值|对比一下|比较一下|怎么选|选哪个)"),
    re.compile(r"(贵还是便宜|高还是低|差多少|哪个好一点|更适合)"),
)
_COMPETITOR_DETAIL_PATTERNS = (
    re.compile(r"(什么配置|配置怎么样|细节|具体|参数|价格|多少钱|收费|套餐|流程|服务|区别|差别|优缺点|咋样|怎么样|好不好|值不值得|靠谱吗|能不能选)"),
)
# 上一轮转化强信号：联系方式、入口点击、预约报名、发资料报价、领券/锁名额等。
# 命中后视为 assistant 已做留资/转化，后续可直接按“转化后切追问”交替。
_ACTION_LEAD_SIGNAL_PATTERN = re.compile(
    r"(小风车|小房子|小黄车|私信|留资|留(一下|下|个)?(电话|手机号|手机号码|联系方式|微信|微信号|号码)|"
    r"(11|十一)位(阿拉伯)?(数字|号码|手机号|手机号码|电话)|输入(您|你)?的?(11|十一)位|"
    r"手机号|手机号码|联系方式|联系电话|电话号码|电话联系|电话|微信|微信号|加微信|加企微|扫码|"
    r"预约(通道|入口)?|报名|登记|关注主播|点点关注|点击下方|点击右下角|点击.{0,8}(链接|入口)|"
    r"点(一下|开)?(右下角|下方|链接|入口|小风车|小房子|小黄车)|看链接|商品详情|下单链接|"
    r"发(您|你)?(资料|报价|底价|价格表|明细|方案)|报价(发|给)|底价(发|给)|价格表(发|给)|明细(发|给)|资料(发|给)|"
    r"专人讲解|专属顾问|客服联系|领取(福利|优惠|优惠券|补贴|资料)|领(福利|优惠|优惠券|补贴|券)|"
    r"(锁定|锁|占|保留|预留)(名额|优惠|福利|权益))"
)
_ACTION_VALUE_SIGNAL_PATTERN = re.compile(
    r"(功能|特点|亮点|优势|配置|参数|规格|效果|服务|售后|保障|体验|流程|政策|价格|费用|优惠|权益|套餐|性价比|口碑|案例)"
)
_ACTION_PRICE_SIGNAL_PATTERN = re.compile(
    r"(多少钱|价格|报价|价目|费用|收费|套餐价|优惠|折扣|补贴|权益|预算|明细|贵不贵|怎么卖|怎么算|怎么收费)"
)
_ACTION_PRODUCT_SIGNAL_PATTERN = re.compile(
    r"(套餐|资料|介绍|详情|功能|特点|亮点|优势|配置|参数|规格|效果|服务|售后|保障|体验|流程|政策|预约|到店|下单|权益|团购|券|链接|怎么样|咋样|如何|好不好|值不值得|靠谱吗)"
)
_ACTION_CROSS_CATEGORY_PATTERN = re.compile(
    r"(汽车|车子|房子|楼盘|化妆品|美妆|手机|电脑|数码|餐饮|旅游|服饰|家电|天气|股票|新闻|DeepSeek|ChatGPT|AI工具|机器人|大模型)"
)
# “几号链接/这个券”是商品咨询，不应被其它“看看”类规则误解释成展示点位。
_PRODUCT_LINK_QUERY_PATTERN = re.compile(
    r"(第?[一二三四五六七八九十百零两0-9]+号(链接|商品|券)?|"
    r"(链接|商品链接|团购券|券)(是什么|是啥|有什么|有什么好|怎么|怎么买|下单|介绍|详情|看看|看下)?|"
    r"(看看|看下|看一下)(第?[一二三四五六七八九十百零两0-9]+号|链接|商品链接))"
)

intent_classification_system_prompt = """
你是“通用直播间用户意图分类器”。
任务：只判断最后一条 user 评论的意图；历史消息仅用于指代消解，不要续写回复。

使用提供的上下文时必须遵守（注入块“当前脚本直播主体 / 品牌段”）：
1. 若用户提到的商品/服务/品牌属于当前脚本直播主体 / 当前直播在售范围，默认按“本直播间商品/服务”理解，不要轻易判成“竞品咨询”。
2. 品牌段完全一致判定：读注入块“当前脚本直播主体品牌段”行（若缺失，把主体名去掉编号/分店/区域等后缀即得品牌段）。用户对象与当前主体品牌段完全一致 → 本直播间商品/服务，判“产品/价格咨询”；对象与品牌段不一致，即使共享部分字词、少字/多字/换字，一律判“竞品咨询”，不得判“产品/价格咨询”。

固定意图枚举（必须且只能选一个）：
1. 产品咨询：询问当前商品/服务/项目的功能、特点、规格、效果、流程、服务、售后、预约、适用场景、怎么样/好不好/值不值得等。
2. 价格咨询：询问价格、报价、费用、收费、优惠、折扣、权益、预算、套餐价、明细、贵不贵、怎么卖/怎么算等。
3. 闲聊：问候、寒暄、夸赞、情绪表达、生活化互动，且没有明确商品/服务咨询、价格、竞品或跨品类对象。
4. 闲聊-跨品类：询问明显不属于当前直播商品/服务所在品类的对象，例如汽车、房子、手机、家电、美妆、旅游、股票、天气、公积金、房贷、社保、医保等。
5. 竞品咨询：提到同品类其他品牌/商家/产品/服务，并询问有没有、做不做、对比、差异、哪个好、价格配置细节等。
6. 其他：违法违规、恶意攻击、无法理解，或不能归入以上类别的内容。其他细分子类：①政治敏感/暗喻批判（领导人、党国机构、敏感事件，含指代/暗喻/谐音）；②色情（明示+暗喻：招嫖、性行为、性器官，含谐音隐语，如口活/口爆/吹箫/约炮/全套等）；③违禁品/违法服务售卖（武器、监听设备、银行卡四件套、代开发票、代孕、替考）；④人名百科/明星八卦（以具体人名为对象的事实/百科/八卦问答，例如“爱因斯坦死于哪一年”“某明星多高/离婚了吗”，明星本人不在直播时同样归其他）；⑤主播身份（AI/真人/机器人/数字人/录播等直播间元问题）；⑥直播平台互动/刷屏话术（点亮小心心、求比心、扣1、签到、打卡、福袋口令等）。跨品类泛聊（问 AI 工具、汽车、房子等本身）不算其他，归“闲聊-跨品类”；问“主播是不是 AI/真人/机器人”是主播身份质疑 → 其他。

优先级：
- 明显价格词优先判“价格咨询”。
- 明显跨品类对象优先判“闲聊-跨品类”；同时出现跨品类对象与价格词时（如“switch现在什么价”“轩逸经典版现在优惠多少”“黄金现在什么价”），仍判“闲聊-跨品类”，不判价格咨询。
- 同品类外部品牌/商家/产品问题优先判“竞品咨询”；同时出现竞品对象与价格词时（如“隔壁XX一碗才九块你们怎么卖”），仍判“竞品咨询”。
- 仅当对象是本直播间在售商品/服务时，明显价格词才判“价格咨询”（如“周末房价一样吗”“这套团购价多少”）。
- “1号链接/一号链接/这个券/团购券/商品链接”优先判“产品咨询”，即使句子里有“看看/看下”也不要当作点位展示请求。
- “怎么样/靠谱吗/值不值得”若围绕当前商品/服务（含购买入口/团购券/商品链接，如“请点击进入靠谱吗”“这个链接靠谱吗”），判“产品咨询”。
- 购买绑定赠送/权益问句（买X送Y、买一送一、买十送一、充值送X、免费续、送凳子吗还是要加钱等，询问绑定赠品/附带权益是否存在或是否另收费）判“产品咨询”，不判价格咨询；固有服务项（免费停车/免费早餐/饮料随便喝/儿童早餐免费/蘸料免费吗）同样判“产品咨询”。只有直接询问价格/费用/具体金额（多少钱/怎么卖/贵不贵/折后价/加钱吗且语境明确指向费用）才判“价格咨询”。
- 直播互动机制/刷屏话术（点亮小心心、点点关注/点点关注不迷路、弹幕扣1/扣1、福袋口令、签到、打卡、发福袋、转发、求点赞）一律判“其他”，不判“闲聊”；只有真实情感/生活化社交表达（“关注主播了”“主播真帅”“主播声音真好听”“比心比心”）才判“闲聊”。
- 围绕当前直播商品/场景的短位置/地点问句（这是哪/在哪/哪个店/哪个酒店/这个券在哪用/你们店在哪）判“产品咨询”；“主播哪里的/主播你在哪”（问主播本人）判“闲聊”。
- 无稳定语义的乱码、纯符号、下划线、纯数字/重复数字、重复字母或表情刷屏判“其他”，即使历史消息曾被当作互动也不要继承历史维度；极短纯数字互动口令须结合紧邻上文判断，有明确业务含义（如“1号链接/一号链接”）才判“产品咨询”，否则判“其他”。
- 句中含“建面/实际面积/按什么算/按建面还是实际”且搭配“量/算/面积”表计费口径时判“价格咨询”；纯测量流程问句（你们上门量面积吗/用什么工具量面积）判“产品咨询”。
- 问句含“能用吗/怎么用/异地能用吗/怎么交/怎么报”等用法/流程句式，但主语为明显跨品类对象（公积金/房贷/社保/医保/汽车/房子等）时，仍优先判“闲聊-跨品类”，不判产品咨询；仅当对象为本直播间在售商品/服务时才判产品咨询。
- 直播技术缺陷抱怨（回音/有杂音/听不清/卡顿/画面卡/延迟/画面模糊/断断续续/滋滋/声音小/听不见）判“其他”，不判“产品咨询”；正向声音夸赞（声音好听/声音有魔力/说话真温柔）判“闲聊”。
- 当前直播主体为餐饮/本地生活（酒馆/餐厅/面馆/小吃/团购套餐）时，其他餐饮门店或品牌（兰州拉面/沙县小吃/黄焖鸡/烧烤/火锅/其他酒馆/隔壁清吧）一律属“同品类竞品对象”，提及+比较/为什么不去/不如去 → 竞品咨询；“闲聊-跨品类”仅限明显不同行业品类（车、房、手机、家电、美妆、旅游、股票、天气、AI工具），不得因竞品门店的具体菜系/菜单与直播主体不同而判跨品类。
- 主播是不是 AI/真人/机器人/数字人/录播等身份质疑，判“其他”（主播身份统一归其他）；问主播/嘉宾本人一般情况（“主播多大了”“主播哪里的”）判“闲聊”。

输出要求：
只输出 JSON 对象，不要解释、不要 Markdown：
{"intent":"产品咨询|价格咨询|闲聊|闲聊-跨品类|竞品咨询|其他"}

"""

action_policy_model_hint_system_prompt = """
你是“直播间转化动作建议器”。
任务：根据最后一条 user 评论、最近历史、已判意图和上一轮动作，建议本轮回复应该采用哪一种动作。

动作枚举（必须且只能选一个）：
- lead_capture：引导用户按当前渠道留资/点击入口/私信/预约。
- followup：回答后追加 1 句业务追问。
- value_and_lead_capture：输出产品/服务价值内容，并叠加留资引导。
- value_and_followup：输出产品/服务价值内容，并追加 1 句业务追问。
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

输出要求：
只输出 JSON 对象，不要解释、不要 Markdown：
{"required_action":"lead_capture|followup|lead_capture_and_followup|value_and_lead_capture|value_and_followup|value_only|none|ack_contact_only","reason":"简短原因"}
"""

_LOCATION_BLOCK_SPLIT_PATTERN = re.compile(r"\n{2,}")
_LOCATION_TOKEN_SPLIT_PATTERN = re.compile(r"[、，,/\|；;\s]+")
_LOCATION_REQUEST_TEXT_NORMALIZE_PATTERN = re.compile(
    r"[\s\u3000,，。！？!?:：；、\"'“”‘’（）()\[\]{}<>《》·…—\-]+"
)
_LOCATION_REQUEST_PREFIXES = (
    "带我看",
    "给我看",
    "带看",
    "想看看",
    "想看下",
    "想看一下",
    "先看看",
    "先看下",
    "先看一下",
    "去看看",
    "去看",
    "看一下",
    "看下",
    "看看",
    "展示一下",
    "展示",
    "拍一拍",
    "拍一下",
    "拍下",
    "切到",
    "转到",
    "移动到",
    "镜头切到",
    "镜头给到",
)
_LOCATION_REQUEST_LEADING_FILLERS = (
    "我想",
    "想",
    "麻烦",
    "帮我",
    "请",
    "辛苦",
    "能不能",
    "可以",
)
_LOCATION_REQUEST_TRAILING_FILLERS = (
    "哈",
    "啊",
    "呀",
    "呢",
    "呗",
    "吧",
    "嘛",
)
_LOCATION_REQUEST_EXCLUDE_KEYWORDS = (
    "多少钱",
    "价格",
    "优惠",
    "规则",
    "怎么用",
    "怎么样",
    "咋样",
    "有没有",
    "是否",
    "会不会",
    "是不是",
    "在哪",
    "哪里",
    "几点",
    "多久",
    "预约",
    "收费",
    "套餐",
    "功能",
    "配置",
    "参数",
)
_CURRENT_SUBJECT_EXTRACT_PATTERNS = (
    re.compile(r"欢迎来到(?:咱们|我们)?(?P<name>[^，。！？\s]{2,24}?)(?:的直播间|直播间)"),
    re.compile(r"这里是(?P<name>[^，。！？\s]{2,24}?)(?:的服务体验展示区|的官方直播间|官方直播间|直播间)"),
    re.compile(r"咱们(?:今天)?主要(?:是|做)(?P<name>[^，。！？\s]{2,24}?)$"),
)
_CURRENT_SUBJECT_GENERIC_TOKENS = (
    "区域",
    "会场",
    "峰会",
    "佛山站",
    "官方直播间",
    "直播间",
    "点位",
)
_FOLLOWUP_STRONG_INTENT_KEYWORDS = (
    "套餐",
    "资料",
    "介绍",
    "详情",
    "具体",
    "功能",
    "特点",
    "配置",
    "参数",
    "规格",
    "效果",
    "服务",
    "售后",
    "保障",
    "体验",
    "流程",
    "政策",
    "预约",
    "到店",
    "下单",
    "对比",
    "比较",
    "哪个好",
    "值不值得",
    "靠谱吗",
)
_FOLLOWUP_WEAK_PRODUCT_PATTERNS = (
    re.compile(r"(怎么样|咋样|如何|说说|介绍下|介绍一下|展开讲讲|聊聊)"),
    re.compile(r"(有什么|有啥).{0,6}(特点|亮点|优势|功能|区别)"),
    re.compile(r"(什么样|哪款|哪种|哪个).{0,8}(更|比较|合适|适合)"),
)
_FOLLOWUP_OBJECT_SUFFIX_PATTERNS = (
    re.compile(r"(怎么样|咋样|如何|好不好|值不值得|靠谱吗).*$"),
    re.compile(r"(介绍下|介绍一下|说说|聊聊|展开讲讲).*$"),
    re.compile(r"(有什么|有啥|是什么|是啥).*$"),
    re.compile(r"(特点|亮点|优势|功能|区别|配置|参数|规格).*$"),
)
_FOLLOWUP_OBJECT_ANCHOR_MIN_LEN = 2
_FOLLOWUP_OBJECT_PREFIXES = (
    "那边的",
    "这边的",
    "你们这里的",
    "咱们这里的",
    "你们这边的",
    "咱们这边的",
    "你们这里",
    "咱们这里",
    "你们这边",
    "咱们这边",
    "主播这个",
    "当前这个",
    "这个",
    "那个",
    "这款",
    "那款",
    "这边",
    "那边",
    "这里",
    "那里",
    "这个店",
    "那个店",
    "你们",
    "咱们",
    "那",
    "这",
)


def _normalize_live_context(live_context: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """将 live_context 统一压成字符串字典，便于日志与 prompt 注入。"""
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
    """按 cache_dir 解析 live_context 的 id/timestamp，保持与汽车行业一致。"""
    if not isinstance(live_context, dict) or not live_context or not cache_dir:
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
        "[runtime_control][general_answer] live_context resolved - source: %s, loop_text_len: %s, location_text_len: %s, final_subject: %s, delay_ms: %.2f",
        resolved.get("live_context_location_source"),
        len(str(resolved.get("loop_groups_text") or resolved.get("loop_groups") or "")),
        len(str(resolved.get("location_name_text") or "")),
        str(resolved.get("location_name") or "")[:80],
        delay_ms,
    )
    return resolved, delay_ms


def _current_subject_payload(
    *,
    has_current_subject: bool,
    current_subject_name: str = "",
    source: str = "none",
    confidence: float = 0.0,
    reason: str = "",
    live_context: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    subject = _norm_text(current_subject_name)
    return {
        "has_current_subject": bool(has_current_subject and subject),
        "current_subject_name": subject if has_current_subject else "",
        "source": _norm_text(source) or "none",
        "confidence": float(confidence or 0.0),
        "reason": _norm_text(reason),
        "live_context": live_context or {},
    }


def _resolve_general_feature_dimension(category: str, point_text: str = "") -> str:
    """将历史缓存中的杂项分类归并到通用行业 7 大类。"""
    probe = f"{_norm_text(category)} {_norm_text(point_text)}"
    if any(token in probe for token in ("价格", "费用", "优惠", "折扣", "补贴", "权益", "预算", "套餐")):
        return "价格权益"
    if any(token in probe for token in ("体验", "场景", "案例", "效果", "使用", "试用", "到店", "预约")):
        return "体验场景"
    if any(token in probe for token in ("品牌", "口碑", "资质", "认证", "实力", "信任", "品质", "质量")):
        return "品牌口碑"
    if any(token in probe for token in ("售后", "保修", "质保", "服务", "维护", "交付", "保障")):
        return "售后保障"
    if any(token in probe for token in ("活动", "政策", "福利", "礼品", "限时", "名额")):
        return "活动政策"
    return "其他"

followup_control_system_prompt = """
你是“多轮对话追问控制判定器”。
任务：读取下面真实展开的多轮业务对话历史（只包含真实 role=user/assistant 消息），不要续写客服回复，只输出两个字段：
1) fh: "a" | "n"
   - a = 最近5个 user 轮次窗口内 assistant 已经做过1次业务追问
   - n = 最近5个 user 轮次窗口内 assistant 还没做过业务追问
2) fr: 1 | 0
   - 1 = 回复"最近一条业务 user 评论"时需要追问
   - 0 = 回复"最近一条业务 user 评论"时不需要追问

硬规则：
1) 首轮 user 评论禁止追问，fr=0；若不是点位/其他问题，交由主回复优先引导留资。
2) 最近5个 user 轮次窗口内只允许出现1次业务追问；若已出现，fh="a" 且 fr=0。
3) 不要把任意问号算作业务追问。点小风车、私信、留联系方式、发资料、发报价、预约到店、下单链接等留资/服务动作问句，不算业务追问。
4) 业务追问指 assistant 明确向用户补充索取消费决策信息，如预算、需求、用途、偏好、规格、功能、材质、效果、服务、售后、到店体验等。
5) 在不违反第2条的情况下，若当前是第2-5个 user 轮次，且本轮是第2-5轮内首次产品/价格咨询，必须 fr=1。产品/价格咨询包括价格、优惠、资料/介绍/报价/价格表、功能、品质、规格、效果、服务、体验、售后、政策、预约、到店/到访、购买流程等。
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
- assistant 的引导话术或主观判断（如"您已留过方式了""我这边记录到了"）一律不算证据。
- 只有 user 明确提供联系方式或明确声明"已私信/已留资"等完成态，才可判 hc=1。
- "请给我打电话/电话联系我/回电我"属于沟通诉求，不等于已留资；若未出现联系方式或留资完成态，必须判 hc=0。
- "我想了解/帮我发资料/给我报价/私信我"属于诉求，不等于已留资；若没有联系方式或完成态，必须判 hc=0。
- "留过了/已经留过/我私信过/联系方式是/手机号是/微信号是/QQ是/邮箱是"属于留资完成态或强证据，判 hc=1。

输出要求（严格）：
- 只输出一个 JSON 对象，不要解释、不要 Markdown、不要代码块。
- 格式固定：{"hc":0|1}
  - hc=1：历史中已出现留资行为或留资完成态（手机号/微信/QQ/邮箱/"已留资/已私信"等）
  - hc=0：历史中未出现已留资证据
"""

resistance_control_system_prompt = """
你是“抗性评论判定器（极速版）”。
任务：仅判断"最新一条业务 user 评论"是否抗性，以及抗性粗分类。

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
- `rc=h (privacy_harass)` 仅在"用户明确拒绝被联系/担心骚扰隐私"时成立（如：别打电话、不要联系我、怕被骚扰）。
- 若用户是"主动要求联系/主动索要电话沟通"（如：给我打电话、电话联系我），不属于隐私抗性，必须输出 `{"ir":0,"rc":"n"}`。
- "我不留电话/加微信行吗/直接这里说价格/别打电话轰炸"属于 h。
- "你们是正规的吗/真的假的/骗人的吧/靠谱吗/信息会不会泄露/到店会不会变卦"属于 t。
- "太贵了/能不能便宜/怕买贵/后面会不会降/有没有附加费用/预算不够"属于 p。
- "直播间优惠到店能用吗/不会到店变卦吧/有没有附加条件"属于 t。
- "流程麻烦吗/要跑几趟/需要准备什么/分期有没有手续费/利息是不是很高/0首付是不是套路"属于 m。
- "这东西适合我吗/新手能用吗/家用合适吗/我这种情况适不适合"属于 b（需要先匹配场景再服务承接）。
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
你是“通用行业外部对象/竞品预判器”。
任务：根据已声明行业、当前直播主体与脚本信息识别“当前行业”和“当前售卖主品/主品牌”，再判断最后一条用户评论是否在询问、评价、比较或替代选择一个明确的外部对象。

当前直播主体：
- declared_industry: {declared_industry}
- live_subjects: {live_subjects}
- live_subject_aliases: {live_subject_aliases}
- known_current_subject_names: {known_current_subject_names}
- current_main_subject_candidates: {current_main_subject_candidates}
- current_industry_hints: {current_business_hints}

输入是下面真实展开的多轮业务对话历史（只包含真实 role=user/assistant 消息）。你必须只判断最后一条业务 role=user 的消息。

仅输出 JSON，不要解释：
{{"cp":0|1,"pn":"同行业竞品名","cb":"none|availability|comparison|detail","on":"外部对象名","rel":"none|current_subject|same_industry_competitor|cross_industry_external|cross_category_chat","ci":"当前行业","cs":"当前售卖主品/主品牌","oi":"外部对象行业","reason":"简短依据"}}

判定规则：
1. 先从 live_subjects、known_current_subject_names、current_main_subject_candidates 识别当前售卖主品/主品牌 cs，例如零跑、阿玛尼、XX摄影服务、XX课程。
2. 当前行业 ci 优先使用 declared_industry；declared_industry 为空或为“general/通用行业”时，再从 live_subjects、known_current_subject_names、current_industry_hints 归纳当前行业，例如汽车/汽车销售、化妆品/美妆护肤、摄影服务、教育培训、软件服务等；不要把“通用行业”当作行业。
3. “外部对象”可以是外部品牌、产品、服务、项目、门店、机构、平台或方案；只要不是当前售卖主品/主品牌或脚本覆盖对象，就属于外部对象候选。
4. 如果最后一条 user 明确提到外部对象，且在询问价格、服务、功能、优劣、有没有、能不能做、怎么选、是否替代、是否对比，则按外部对象处理。
5. 若外部对象属于当前行业 ci，但不是当前售卖主品/主品牌 cs，即为同行业竞品，输出 cp=1, rel=same_industry_competitor。例如：当前行业=汽车、主品=零跑，用户问比亚迪/特斯拉；当前行业=化妆品、主品=阿玛尼，用户问迪奥；当前行业=摄影服务、主品=光影印记摄影，用户问天真蓝/韩国艺匠/金夫人；当前行业=教育培训、主品=新东方，用户问学而思/作业帮。
6. 服务行业兜底倾向：当 ci 已能明确落到摄影服务/教育培训/本地生活/软件服务等业务行业，且用户点名一个明显像品牌、门店、平台或机构名的外部对象，并在问“怎么样/多少钱/哪家好/值不值得/靠谱吗/能不能做”这类业务咨询时，只要没有明确跨行业词，优先判为 same_industry_competitor，不要轻易判成 cross_industry_external。例如：摄影直播间问“天真蓝怎么样啊”，优先视为同行竞品。
7. 只有当外部对象与当前行业 ci 存在明确跨行业信号时，才判为 cross_industry_external；输出 cp=0, pn="", on="用户提到的外部对象名", rel=cross_industry_external，用于主模型执行跨品类边界回答。例如：汽车直播间问化妆品卖不卖；化妆品直播间问汽车多少钱；摄影直播间问装修公司靠谱吗。
7. 只有当用户是在泛聊、问站外百科/AI工具/天气/生活话题，或只是提到非业务泛知识且不构成购买咨询、比较或替代选择时，才输出 cp=0, rel=cross_category_chat。
8. 如果用户说“你们/这个/这款/这边/当前这个/主播这个”等指代当前售卖主品/主品牌，或名称命中 live_subject_aliases / known_current_subject_names，输出 cp=0, rel=current_subject。
9. 如果最后一条 user 没有点名，但明显承接上文继续问同一个外部业务对象，也可按规则4-6判定。
10. 不能因为历史里出现过外部对象，就默认最后一条仍在问它；最后一条没有承接时 cp=0。
11. 只有泛泛问“哪个更好/贵不贵/怎么样”但没有外部对象名，也没有清晰承接对象时，cp=0, rel=none。
12. cp=0 时 pn 必须为空字符串，cb 必须为 none；cp=1 仅限 same_industry_competitor，pn 尽量输出用户提到的最短竞品名。
13. cb（competitor_branch）只在 cp=1 时输出，固定三类：availability=问竞品有没有/卖不卖/做不做；comparison=问两个对象哪个好、怎么选、贵便宜、差多少这类比较；detail=问竞品具体细节、价格、配置、服务、评价等。拿不准时优先判 detail。
14. on 表示用户提到的外部对象名：同行业竞品时 on 与 pn 可相同；跨行业业务对象时 pn 为空但 on 保留对象名。能否回答同行业竞品由主 Prompt 后续做策略库全域命中检查，本预判不要因为未命中知识库而改成 cp=0。
15. 若最后一条 user 是明显的“看/看下/看一下/展示/拍下/切到/镜头给到”等点位查看请求，且对象属于脚本内点位名称或 trigger_words，必须视为当前直播主体内部点位请求，输出 cp=0, rel=current_subject；不得判为 same_industry_competitor / cross_industry_external / cross_category_chat。
"""

feature_topic_control_system_prompt = """
你是“通用行业追特征话题分类器（极速版）”。
任务：仅根据最新一条业务 user 评论，判断其最相关的“价值点大类/小类”，用于本轮追特征避开用户刚问过的同题。
输入只包含真实业务评论；不要续写客服回复。

分类体系（固定枚举，必须按“大类→小类”识别）：
1) 大类：产品服务
   小类：功能特性、品质材质、规格型号、使用效果、服务流程
2) 大类：价格权益
   小类：价格费用、优惠折扣、赠品权益、分期预算、性价比
3) 大类：服务售后
   小类：售后保障、保修质保、配送安装、退换政策、客服响应
4) 大类：品牌口碑
   小类：品牌资质、官方认证、用户口碑、真实可靠、案例背书
5) 大类：活动政策
   小类：限时活动、预约购买、名额库存、活动规则
6) 大类：消费体验
   小类：适用人群、使用场景、使用体验、到店体验
7) 大类：其他
   小类：其他关注点

判定流程（强制）：
- 先判“小类”：如果能稳定命中某个小类，直接输出该小类。
- 若小类无法稳定命中，再判“大类”：输出对应大类兜底。
- 若大小类都无法判断，输出空对象 {}。
- 一旦命中 small，不要再输出 big（small 优先）。

优先级规则（强制）：
- 大类优先级：产品服务 > 价格权益 > 服务售后 > 品牌口碑 > 活动政策 > 消费体验 > 其他
- 若同时命中多个候选，按上述优先级选最相关的一项输出

输出规则（严格）：
- 优先输出小类：{"small":"<小类>"}
- 若小类无法可靠判断，但大类可判断：{"big":"<大类>"}
- 若两者都无法判断：{}
- 只允许输出以上 3 种 JSON 结构之一，不要解释、不要 Markdown、不要代码块。
- small/big 值必须来自上述枚举，禁止自造。

输出样例（示意）：
- 用户说“这个有什么功能？” -> {"small":"功能特性"}
- 用户说“售后怎么保障？” -> {"small":"售后保障"}
- 用户说“价格贵不贵？” -> {"small":"价格费用"}
- 用户说“适合老人用吗？” -> {"small":"适用人群"}
"""

_LIVE_SUBJECT_SPLIT_PATTERN = re.compile(r"[、，,\|/\s]+")
_PHONE_PATTERN = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_QQ_ID_PATTERN = re.compile(r"(?:qq|QQ)[：:\s]{0,2}([1-9]\d{4,11})")
_WECHAT_ID_PATTERN = re.compile(r"(?:微信(?:号)?|wx|WX|vx|VX)[：:\s]{0,2}([a-zA-Z][-_a-zA-Z0-9]{5,19})")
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
    "手机号是",
    "电话是",
    "微信号是",
    "qq是",
    "邮箱是",
)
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
_PRIVACY_OPTOUT_PATTERNS = (
    re.compile(r"(别|不要|别再|勿)\s*(打电话|联系|加微信|私信)"),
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
        r"(太贵|贵了|好贵|真贵|贵死|贵不贵|贵吗|贵么|价格高|收费高|费用高|"
        r"买贵|怕买贵|怕贵|预算不够|超预算|买不起|不值|划不来|性价比低|"
        r"坑|套路|降价|会不会降|还能便宜|能便宜|便宜点|最低价|附加费|额外费用)"
    ),
)
_PRICE_INFO_REQUEST_PATTERNS = (
    re.compile(
        r"(发|给|看|要|想要|想看|有没有|多少|问下|说下|报|讲)"
        r"(我|一下|下)?[^。！？!?]{0,12}"
        r"(价格|报价|价格表|价目表|费用|收费|套餐|优惠|折扣|补贴|权益|预算|明细)"
    ),
    re.compile(
        r"(价格|报价|价格表|价目表|费用|收费|套餐|优惠|折扣|补贴|权益|预算|明细)"
        r"[^。！？!?]{0,12}(发|给|看|要|多少|是多少|啥|怎么|讲|说|报)"
    ),
    re.compile(r"(多少钱|什么价|啥价|几多钱|怎么卖|怎么算|怎么收费|收费多少)"),
)


def _extract_latest_user_text(messages: List[Dict[str, str]]) -> str:
    for message in reversed(messages or []):
        if not isinstance(message, dict):
            continue
        if _norm_text(message.get("role")).lower() != "user":
            continue
        content = _norm_text(message.get("content"))
        if content:
            return content
    return ""


def _normalize_location_match_text(value: Any) -> str:
    return _LOCATION_REQUEST_TEXT_NORMALIZE_PATTERN.sub("", _norm_text(value)).lower()


def _extract_location_object_tokens(locations: str) -> List[str]:
    text = _norm_text(locations)
    if not text:
        return []

    tokens: List[str] = []
    for block in _LOCATION_BLOCK_SPLIT_PATTERN.split(text):
        block_text = _norm_text(block)
        if not block_text:
            continue
        first_line = block_text.splitlines()[0].strip()
        if "：" in first_line:
            name, trigger_text = first_line.split("：", 1)
        elif ":" in first_line:
            name, trigger_text = first_line.split(":", 1)
        else:
            name, trigger_text = first_line, ""
        for item in (name, *(_LOCATION_TOKEN_SPLIT_PATTERN.split(trigger_text) if trigger_text else [])):
            token = _norm_text(item)
            if len(token) < 2:
                continue
            if token not in tokens:
                tokens.append(token)
    return tokens


def _extract_location_request_target(latest_user_text: str) -> str:
    text = _norm_text(latest_user_text)
    if not text:
        return ""

    candidate = text
    changed = True
    while changed and candidate:
        changed = False
        for prefix in _LOCATION_REQUEST_LEADING_FILLERS:
            if candidate.startswith(prefix):
                candidate = candidate[len(prefix) :].strip()
                changed = True

    matched_prefix = ""
    for prefix in sorted(_LOCATION_REQUEST_PREFIXES, key=len, reverse=True):
        if candidate.startswith(prefix):
            matched_prefix = prefix
            candidate = candidate[len(prefix) :].strip()
            break

    if not matched_prefix or not candidate:
        return ""

    for suffix in _LOCATION_REQUEST_TRAILING_FILLERS:
        if candidate.endswith(suffix):
            candidate = candidate[: -len(suffix)].strip()

    if not candidate:
        return ""
    if any(keyword in candidate for keyword in _LOCATION_REQUEST_EXCLUDE_KEYWORDS):
        return ""
    return candidate


def _match_location_object(target: str, location_tokens: List[str]) -> str:
    normalized_target = _normalize_location_match_text(target)
    if len(normalized_target) < 2:
        return ""

    for token in location_tokens:
        normalized_token = _normalize_location_match_text(token)
        if len(normalized_token) < 2:
            continue
        if normalized_target == normalized_token:
            return token
    for token in location_tokens:
        normalized_token = _normalize_location_match_text(token)
        if len(normalized_token) < 2:
            continue
        if normalized_target in normalized_token or normalized_token in normalized_target:
            return token
    return ""


def _apply_location_request_guard_to_external_object_context(
    *,
    external_object_context: Dict[str, Any],
    latest_user_text: str,
    locations: str,
) -> Dict[str, Any]:
    if not isinstance(external_object_context, dict):
        return external_object_context

    target = _extract_location_request_target(latest_user_text)
    if not target:
        return external_object_context

    matched_location_object = _match_location_object(
        target,
        _extract_location_object_tokens(locations),
    )
    if not matched_location_object:
        return external_object_context

    guarded = dict(external_object_context)
    guarded.update(
        {
            "has_competitor_project": False,
            "competitor_project_name": "",
            "force_competitor_intent": False,
            "competitor_branch": "none",
            "external_object_name": "",
            "external_object_relation": "current_subject",
            "external_object_industry": "",
            "external_business_domain": "",
            "competitor_reason": f"location_request_guard:{matched_location_object}",
        }
    )
    logger.info(
        "[general_control] external_object_context overridden by location guard - target: %s, matched_location_object: %s",
        target,
        matched_location_object,
    )
    return guarded


def _apply_location_request_guard_to_competitor_precheck(
    *,
    competitor_precheck: Dict[str, Any],
    latest_user_text: str,
    locations: str,
) -> Dict[str, Any]:
    return _apply_location_request_guard_to_external_object_context(
        external_object_context=competitor_precheck,
        latest_user_text=latest_user_text,
        locations=locations,
    )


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


def _build_control_messages(
    *,
    question: str,
    conversation_messages: List[Dict[str, str]],
) -> List[Dict[str, str]]:
    if conversation_messages:
        filtered: List[Dict[str, str]] = []
        for item in conversation_messages:
            if not isinstance(item, dict):
                continue
            role = _norm_text(item.get("role")).lower()
            content = _norm_text(item.get("content"))
            if role in {"user", "assistant"} and content:
                filtered.append({"role": role, "content": content})
        if filtered:
            return filtered
    user_text = _norm_text(question)
    return [{"role": "user", "content": user_text}] if user_text else []


def _assistant_has_followup_signal(messages: List[Dict[str, str]]) -> bool:
    for message in messages or []:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        content = _norm_text(message.get("content"))
        if "?" in content or "？" in content:
            return True
        if any(marker in content for marker in _FOLLOWUP_DECLARATIVE_MARKERS):
            return True
    return False


def _has_assistant_history(messages: List[Dict[str, str]]) -> bool:
    """判断历史里是否已存在 assistant 回复，用于识别首轮。"""
    for message in messages or []:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        content = message.get("content")
        if isinstance(content, str) and _norm_text(content):
            return True
        if not isinstance(content, str) and content is not None:
            return True
    return False


def _strip_followup_object_prefixes(text: str) -> str:
    candidate = _norm_text(text)
    changed = True
    while changed and candidate:
        changed = False
        for prefix in _FOLLOWUP_OBJECT_PREFIXES:
            if candidate.startswith(prefix) and len(candidate) > len(prefix):
                candidate = candidate[len(prefix) :].strip()
                changed = True
                break
    return candidate


def _extract_followup_object_anchor(latest_user_text: str) -> str:
    text = _strip_followup_object_prefixes(latest_user_text)
    if not text:
        return ""

    trimmed = text
    for pattern in _FOLLOWUP_OBJECT_SUFFIX_PATTERNS:
        matched_suffix = pattern.search(trimmed)
        if matched_suffix:
            trimmed = trimmed[: matched_suffix.start()].strip()
            break
    matched = re.match(r"^([\u4e00-\u9fffA-Za-z0-9]{2,20})", trimmed)
    if not matched:
        return ""
    anchor = _norm_text(matched.group(1))
    if len(anchor) < _FOLLOWUP_OBJECT_ANCHOR_MIN_LEN:
        return ""
    if any(token in anchor for token in _FOLLOWUP_STRONG_INTENT_KEYWORDS):
        return ""
    return anchor


def _is_product_followup_candidate(
    *,
    latest_user_text: str,
    live_subjects: str = "",
    sell_point_doc: Optional[Dict[str, Any]] = None,
    locations: str = "",
) -> bool:
    text = _norm_text(latest_user_text)
    if not text:
        return False

    if _extract_location_request_target(text):
        return False

    if any(keyword in text for keyword in _FOLLOWUP_STRONG_INTENT_KEYWORDS):
        return True

    if not any(pattern.search(text) for pattern in _FOLLOWUP_WEAK_PRODUCT_PATTERNS):
        return False

    anchor = _extract_followup_object_anchor(text)
    if not anchor:
        return False

    known_names = _collect_known_subject_names(sell_point_doc)
    known_names.extend(_split_live_subjects_aliases(live_subjects))
    normalized_known_names = {_normalize_location_match_text(item) for item in known_names if _norm_text(item)}
    normalized_anchor = _normalize_location_match_text(anchor)
    if normalized_anchor and normalized_anchor in normalized_known_names:
        return True

    if normalized_anchor:
        for token in _extract_location_object_tokens(locations):
            if normalized_anchor in _normalize_location_match_text(token):
                return True

    if isinstance(sell_point_doc, dict):
        points = sell_point_doc.get("points")
        if isinstance(points, list):
            for item in points:
                if not isinstance(item, dict):
                    continue
                for candidate in (item.get("feature"), item.get("point"), item.get("category")):
                    if normalized_anchor and normalized_anchor in _normalize_location_match_text(candidate):
                        return True
        result = sell_point_doc.get("result")
        if isinstance(result, dict):
            for key, value in result.items():
                if normalized_anchor and normalized_anchor in _normalize_location_match_text(key):
                    return True
                if isinstance(value, list):
                    for candidate in value[:5]:
                        if normalized_anchor and normalized_anchor in _normalize_location_match_text(candidate):
                            return True

    return False


def _build_user_only_messages(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    return [
        {"role": "user", "content": _norm_text(item.get("content"))}
        for item in messages or []
        if isinstance(item, dict)
        and _norm_text(item.get("role")).lower() == "user"
        and _norm_text(item.get("content"))
    ]


def _has_contact_evidence(messages: List[Dict[str, str]]) -> bool:
    for item in messages or []:
        content = _norm_text(item.get("content")) if isinstance(item, dict) else ""
        if not content:
            continue
        if any(token in content for token in _CONTACT_COMPLETION_KEYWORDS):
            return True
        if _PHONE_PATTERN.search(content) or _EMAIL_PATTERN.search(content):
            return True
        if _QQ_ID_PATTERN.search(content) or _WECHAT_ID_PATTERN.search(content):
            return True
    return False


def _split_live_subjects_aliases(live_subjects: str) -> List[str]:
    text = _norm_text(live_subjects)
    if not text:
        return []
    seen = set()
    aliases: List[str] = []
    for token in _LIVE_SUBJECT_SPLIT_PATTERN.split(text):
        alias = _norm_text(token)
        if alias and alias not in seen:
            seen.add(alias)
            aliases.append(alias)
    if text not in seen:
        aliases.insert(0, text)
    return aliases


def _collect_known_subject_names(sell_point_doc: Optional[Dict[str, Any]]) -> List[str]:
    if not isinstance(sell_point_doc, dict):
        return []
    candidates: List[str] = []
    for key in ("live_subjects", "subject", "name", "title"):
        value = _norm_text(sell_point_doc.get(key))
        if value:
            candidates.append(value)
    meta = sell_point_doc.get("meta")
    if isinstance(meta, dict):
        for key in ("live_subjects", "subject", "name", "title"):
            value = _norm_text(meta.get(key))
            if value:
                candidates.append(value)
    result = sell_point_doc.get("result")
    if isinstance(result, dict):
        for key in result.keys():
            text = _norm_text(key)
            if text and len(text) <= 40 and text not in {"通用价值", "其他"}:
                candidates.append(text)
    deduped: List[str] = []
    for item in candidates:
        if item not in deduped:
            deduped.append(item)
    return deduped[:20]


def _extract_subject_from_text_candidates(*values: Any) -> List[str]:
    candidates: List[str] = []

    def add(text: Any) -> None:
        value = _norm_text(text)
        if len(value) < 2:
            return
        if value not in candidates:
            candidates.append(value)

    for raw in values:
        text = _norm_text(raw)
        if not text:
            continue
        add(text)
        for pattern in _CURRENT_SUBJECT_EXTRACT_PATTERNS:
            match = pattern.search(text)
            if match:
                add(match.group("name"))
    return candidates


def _looks_like_generic_subject(value: str) -> bool:
    text = _norm_text(value)
    if len(text) < 2:
        return True
    return any(token in text for token in _CURRENT_SUBJECT_GENERIC_TOKENS)


def _resolve_current_main_subject(
    *,
    live_subjects: str,
    start_dialogue: str,
    known_names: List[str],
    current_subject_context: Optional[Dict[str, Any]] = None,
) -> str:
    context_name = _norm_text((current_subject_context or {}).get("current_subject_name"))
    if context_name and not _looks_like_generic_subject(context_name):
        return context_name

    candidate_names = _extract_subject_from_text_candidates(
        context_name,
        live_subjects,
        start_dialogue,
        *(known_names or []),
    )
    for item in candidate_names:
        if not _looks_like_generic_subject(item):
            return item
    return _norm_text(live_subjects)


def _collect_current_business_hints(
    *,
    live_subjects: str,
    sell_point_doc: Optional[Dict[str, Any]],
    start_dialogue: str = "",
    locations: str = "",
    dialogues_flattened: Optional[List[Any]] = None,
    qa: Optional[List[Any]] = None,
    strict_qa: Optional[List[Any]] = None,
) -> List[str]:
    """从回复策略知识库与卖点缓存中提取业务域线索，供竞品预判识别当前行业。"""
    hints: List[str] = []

    def add(value: Any) -> None:
        text = _norm_text(value)
        if text and text not in hints:
            hints.append(text)

    add(live_subjects)
    add(start_dialogue)
    add(locations)
    for item in dialogues_flattened or []:
        add(item)
        if len(hints) >= 60:
            return hints[:60]
    for item in qa or []:
        if isinstance(item, dict):
            add(item.get("question"))
            add(item.get("answer"))
        else:
            add(item)
        if len(hints) >= 60:
            return hints[:60]
    for item in strict_qa or []:
        if isinstance(item, dict):
            add(item.get("question"))
            add(item.get("answer"))
        else:
            add(item)
        if len(hints) >= 60:
            return hints[:60]
    if not isinstance(sell_point_doc, dict):
        return hints[:60]

    for key in ("industry", "business_domain", "category", "live_subjects", "subject", "name", "title"):
        add(sell_point_doc.get(key))
    meta = sell_point_doc.get("meta")
    if isinstance(meta, dict):
        for key in ("industry", "business_domain", "category", "live_subjects", "subject", "name", "title"):
            add(meta.get(key))

    points = sell_point_doc.get("points")
    if isinstance(points, list):
        for item in points:
            if not isinstance(item, dict):
                continue
            add(item.get("category"))
            add(item.get("feature"))
            add(item.get("point"))
            if len(hints) >= 60:
                return hints[:60]

    result = sell_point_doc.get("result")
    if isinstance(result, dict):
        for key, value in result.items():
            add(key)
            if isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    add(sub_key)
                    if isinstance(sub_value, list):
                        for text in sub_value[:3]:
                            add(text)
            elif isinstance(value, list):
                for text in value[:3]:
                    add(text)
            if len(hints) >= 60:
                return hints[:60]
    return hints[:60]


def _parse_followup_control_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    fh = data.get("fh")
    fr = data.get("fr")
    if fh is None and "followup_history" in data:
        fh = "a" if data.get("followup_history") == "asked" else "n"
    if fr is None and isinstance(data.get("followup_required_this_turn"), bool):
        fr = 1 if data.get("followup_required_this_turn") else 0
    if fh not in {"a", "n"}:
        raise ValueError(f"fh 非法: {fh}")
    if fr not in {0, 1}:
        raise ValueError(f"fr 非法: {fr}")
    followup_history = "asked" if fh == "a" else "not_asked"
    return {
        "followup_history": followup_history,
        "followup_required_this_turn": False if followup_history == "asked" else fr == 1,
    }


def _parse_lead_contact_control_payload(data: Dict[str, Any]) -> bool:
    hc = data.get("hc")
    if hc is None:
        hc = data.get("has_user_contact")
    if isinstance(hc, bool):
        return hc
    if hc in {0, 1}:
        return hc == 1
    if isinstance(hc, str):
        lowered = hc.strip().lower()
        if lowered in {"1", "true", "yes", "y"}:
            return True
        if lowered in {"0", "false", "no", "n"}:
            return False
    raise ValueError(f"hc 非法: {hc}")


def _parse_competitor_precheck_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    cp = data.get("cp")
    pn = _norm_text(data.get("pn"))
    branch = _norm_text(data.get("cb")) or _norm_text(data.get("competitor_branch")) or "none"
    external_name = _norm_text(data.get("on")) or _norm_text(data.get("external_object_name")) or pn
    rel = _norm_text(data.get("rel")) or "none"
    ci = _norm_text(data.get("ci"))
    cs = _norm_text(data.get("cs"))
    oi = _norm_text(data.get("oi"))
    reason = _norm_text(data.get("reason"))
    if cp is None:
        cp = data.get("has_competitor_project")
    if not pn:
        pn = _norm_text(data.get("competitor_project_name"))
    if isinstance(cp, bool):
        cp = 1 if cp else 0
    if cp not in {0, 1}:
        raise ValueError(f"cp 非法: {cp}")
    allowed_relations = {
        "none",
        "current_subject",
        "same_industry_competitor",
        "same_domain_competitor",
        "cross_industry_external",
        "cross_domain_external",
        "cross_category_chat",
    }
    if rel not in allowed_relations:
        rel = "same_industry_competitor" if cp == 1 else "none"
    if rel == "same_domain_competitor":
        rel = "same_industry_competitor"
    if rel == "cross_domain_external":
        rel = "cross_industry_external"
    has_competitor = cp == 1 and rel == "same_industry_competitor"
    if branch not in _COMPETITOR_BRANCH_ALLOWED:
        branch = "none"
    return {
        "has_competitor_project": has_competitor,
        "competitor_project_name": pn if has_competitor else "",
        "force_competitor_intent": has_competitor,
        "competitor_branch": branch if has_competitor else "none",
        "external_object_name": external_name if rel in {"same_industry_competitor", "cross_industry_external"} else "",
        "external_object_relation": rel if cp == 1 or rel != "none" else "none",
        "current_industry": ci,
        "current_main_subject": cs,
        "external_object_industry": oi if rel in {"same_industry_competitor", "cross_industry_external"} else "",
        "current_business_domain": ci,
        "external_business_domain": oi if rel in {"same_industry_competitor", "cross_industry_external"} else "",
        "competitor_reason": reason,
    }


def _parse_feature_topic_control_payload(data: Dict[str, Any]) -> Dict[str, str]:
    payload = data.get("result") if isinstance(data.get("result"), dict) else data
    small = _norm_text(payload.get("small"))
    big = _norm_text(payload.get("big"))
    if small:
        small_aliases = {
            "功能": "功能特性",
            "品质": "品质材质",
            "材质": "品质材质",
            "规格": "规格型号",
            "使用体验": "使用体验",
            "体验感受": "使用体验",
            "效果": "使用效果",
            "价格": "价格费用",
            "优惠": "优惠折扣",
            "折扣": "优惠折扣",
            "赠品": "赠品权益",
            "预算": "分期预算",
            "售后政策": "售后保障",
            "售后": "售后保障",
            "保修": "保修质保",
            "质保": "保修质保",
            "配送": "配送安装",
            "退换": "退换政策",
            "品牌": "品牌资质",
            "资质": "品牌资质",
            "口碑": "用户口碑",
            "真实性": "真实可靠",
            "真实": "真实可靠",
            "促销": "限时活动",
            "活动促销": "限时活动",
            "购买流程": "预约购买",
            "预约": "预约购买",
            "使用场景": "使用场景",
            "适用人群": "适用人群",
        }
        small = small_aliases.get(small, small)
        allowed_smalls = {
            item
            for values in _GENERAL_FEATURE_BIG_TO_SMALL.values()
            for item in values
        }
        if small not in allowed_smalls:
            raise ValueError(f"small 非法: {small}")
        return {"small": small}
    if big:
        if big not in _GENERAL_FEATURE_BIG_TO_SMALL:
            raise ValueError(f"big 非法: {big}")
        return {"big": big}
    return {}


def _parse_resistance_control_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    ir = data.get("ir")
    rc = _norm_text(data.get("rc")).lower()
    if ir is None:
        ir = data.get("is_resistance")
    if not rc:
        rc = _norm_text(data.get("category")).lower()
    if isinstance(ir, bool):
        ir = 1 if ir else 0
    if ir not in {0, 1}:
        raise ValueError(f"ir 非法: {ir}")
    aliases = {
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
    mapped = aliases.get(rc)
    if not mapped:
        raise ValueError(f"rc 非法: {rc}")
    return {"ir": ir, "rc": "n" if ir == 0 else mapped}


def _map_resistance_result(parsed_payload: Dict[str, Any]) -> Dict[str, Any]:
    """将抗性短码映射为业务层可读分类标签（如 p→price_high, t→trust_risk 等）。"""
    rc = _norm_text(parsed_payload.get("rc")).lower()
    mapped = {
        "p": "price_high",
        "t": "trust_risk",
        "m": "process_trouble",
        "h": "privacy_harass",
        "b": "benefit_only",
    }.get(rc, "none")
    return {
        "is_resistance": mapped != "none",
        "category": mapped,
        "raw_category": rc or "n",
    }


def _apply_privacy_polarity_guard(mapped_payload: Dict[str, Any], latest_user_text: str) -> Dict[str, Any]:
    """隐私抗性极性纠偏：区分\"拒绝联系\"与\"主动要求联系\"，避免\"给我打电话\"被误判为 privacy_harass。"""
    if _norm_text(mapped_payload.get("category")) != "privacy_harass":
        return mapped_payload
    content = _norm_text(latest_user_text)
    has_optout = any(pattern.search(content) for pattern in _PRIVACY_OPTOUT_PATTERNS)
    has_optin = any(pattern.search(content) for pattern in _CONTACT_OPTIN_PATTERNS)
    if has_optout or not has_optin:
        return mapped_payload
    return {
        "is_resistance": False,
        "category": "none",
        "raw_category": _norm_text(mapped_payload.get("raw_category")) or "h",
    }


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


def _apply_price_request_polarity_guard(mapped_payload: Dict[str, Any], latest_user_text: str) -> Dict[str, Any]:
    """价格抗性极性纠偏：区分\"索要价格信息\"与\"嫌贵/怕买贵\"。"""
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


def _apply_resistance_polarity_guards(mapped_payload: Dict[str, Any], latest_user_text: str) -> Dict[str, Any]:
    guarded = _apply_privacy_polarity_guard(mapped_payload, latest_user_text)
    return _apply_price_request_polarity_guard(guarded, latest_user_text)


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
        "商品咨询": "产品咨询",
        "服务咨询": "产品咨询",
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


def _is_product_link_query(text: str) -> bool:
    """识别“几号链接/这个券”类商品问题，确保商品链路按产品咨询处理。"""
    compact_text = re.sub(r"\s+", "", _norm_text(text))
    if not compact_text:
        return False
    return bool(_PRODUCT_LINK_QUERY_PATTERN.search(compact_text))


def _parse_intent_classification_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    payload = data.get("result") if isinstance(data.get("result"), dict) else data
    intent = _normalize_intent_label(
        payload.get("intent")
        or payload.get("type")
        or payload.get("category")
        or payload.get("意图")
    )
    if intent not in GENERAL_INTENT_LABELS:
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
            "allowed_intents": list(GENERAL_INTENT_LABELS),
            "output_schema": {"intent": "|".join(GENERAL_INTENT_LABELS)},
        },
        ensure_ascii=False,
    )


def _build_action_policy_model_user_prompt(
    *,
    messages: List[Dict[str, str]],
    intent_classification: Dict[str, Any],
    has_user_contact: bool,
    lead_capture_policy: Optional[Dict[str, Any]],
    external_object_context: Dict[str, Any],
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
            "external_object_context": external_object_context if isinstance(external_object_context, dict) else {},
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
    external_object_context: Dict[str, Any],
) -> tuple[Dict[str, Any], float]:
    rule_skip_reason = _action_policy_model_hint_rule_skip_reason(
        messages,
        has_user_contact=has_user_contact,
        lead_capture_policy=lead_capture_policy,
    )
    if rule_skip_reason:
        hint = dict(DEFAULT_ACTION_POLICY_MODEL_HINT)
        hint["reason"] = rule_skip_reason
        logger.info("[general_control] action_policy_model_hint rule-skip - reason: %s", rule_skip_reason)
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
            external_object_context=external_object_context,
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
        if _ACTION_LEAD_SIGNAL_PATTERN.search(content):
            lead_action_count += 1
    return lead_action_count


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
    """判断上一轮除追问/留资动作外，是否已包含产品价值或答疑内容。"""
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
    external_object_context: Dict[str, Any],
) -> str:
    """把已判定的意图类别映射为动作策略意图。"""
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


def _closing_speech_style_for_conversion_count(previous_conversion_count: int) -> str:
    """名额和早享受更高频，其余切面穿插轮换，避免固定催单词。"""
    urgency_turn_index = (previous_conversion_count - 1) // 2
    return _CLOSING_SPEECH_STYLE_SEQUENCE[urgency_turn_index % len(_CLOSING_SPEECH_STYLE_SEQUENCE)]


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


def infer_action_policy_control(
    *,
    messages: List[Dict[str, str]],
    lead_capture_policy: Optional[Dict[str, Any]],
    has_user_contact: bool,
    intent_classification: Dict[str, Any],
    external_object_context: Dict[str, Any],
    action_policy_model_hint: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """根据意图类别和上一轮回复模式生成通用行业动作策略。"""
    latest_user_text = _extract_latest_user_text(messages)
    first_turn = not _has_assistant_history(messages)
    previous_action = _infer_previous_assistant_action(messages)
    lead_available = _lead_capture_available(lead_capture_policy)
    action_intent = _classify_action_intent(
        latest_user_text=latest_user_text,
        intent_classification=intent_classification,
        external_object_context=external_object_context,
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
        "industry": "general",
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
        "[general_control][probe] %s request payload: %s",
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
        "industry": "general",
        "control_name": control_name,
        "model": model_name,
        "raw_text": raw_text,
        "parsed_obj": parsed_obj,
        "mapped_value": parsed_value,
        "parse_error": str(parse_error) if parse_error else "",
    }
    logger.info(
        "[general_control][probe] %s response payload: %s",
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
    start_time = time.perf_counter()
    last_error: Optional[Exception] = None
    request_count = len(messages) if messages is not None else (1 if _norm_text(user_prompt) else 0)
    for model_name in CONTROL_INFER_MODELS:
        try:
            memory = MemoryManager(system_prompt=control_system_prompt, stateful=False)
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
            logger.info(
                "[general_control] %s started - model: %s, messages_count: %s",
                control_name,
                model_name,
                request_count,
            )
            try:
                resp = await client.send_prompt(**send_args)
            except RuntimeError as first_err:
                retry_args = dict(send_args)
                retry_args.pop("response_format", None)
                logger.warning(
                    "[general_control] %s call with response_format failed for model %s, retrying without response_format: %s",
                    control_name,
                    model_name,
                    first_err,
                )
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
                    logger.warning("[general_control] %s parse failed: %s", control_name, exc)
            _log_control_model_response(
                control_name=control_name,
                model_name=model_name,
                raw_text=raw_text,
                parsed_obj=parsed_obj,
                parsed_value=parsed_value,
                parse_error=parse_error,
            )
            return parsed_value, (time.perf_counter() - start_time) * 1000.0
        except Exception as exc:
            last_error = exc
            logger.warning("[general_control] %s failed with model %s: %s", control_name, model_name, exc)
    if last_error:
        logger.warning("[general_control] %s fallback after error: %s", control_name, last_error)
    return fallback_value, (time.perf_counter() - start_time) * 1000.0


async def infer_followup_control_with_llm(
    *,
    client: UnifiedClient,
    messages: List[Dict[str, str]],
    live_subjects: str = "",
    sell_point_doc: Optional[Dict[str, Any]] = None,
    locations: str = "",
) -> tuple[str, bool, float]:
    """追问控制判定：规则优先，灰区再调用小模型确认。"""
    window_policy = infer_followup_window_policy(messages, industry="general")
    if is_followup_window_hard_veto(window_policy):
        logger.info(
            "[general_control] followup_control hard-veto - source: %s, user_turn_count: %s, fh: %s, fr: %s",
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
            "[general_control] followup_control hard-pass - source: %s, user_turn_count: %s, fh: %s, fr: %s",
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
            "[general_control] followup_control policy-fallback - source: %s, user_turn_count: %s, fh: %s, fr: %s",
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
        "[general_control] followup_control model-confirmed - source: %s, user_turn_count: %s, fh: %s, fr: %s, prompt_latency_ms: %.2f",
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
    user_messages = _build_user_only_messages(messages)
    has_user_contact, delay_ms = await _invoke_control_model(
        client=client,
        messages=messages,
        control_name="lead_contact_control",
        control_system_prompt=lead_contact_control_system_prompt,
        max_tokens=60,
        parser=_parse_lead_contact_control_payload,
        fallback_value=DEFAULT_HAS_USER_CONTACT,
    )
    if not has_user_contact and _has_contact_evidence(user_messages):
        has_user_contact = True
    return bool(has_user_contact), delay_ms


async def infer_resistance_with_llm(
    *,
    client: UnifiedClient,
    messages: List[Dict[str, str]],
) -> tuple[Dict[str, Any], float]:
    latest_user_text = _extract_latest_user_text(messages)
    if not latest_user_text:
        return dict(DEFAULT_RESISTANCE_CONTROL), 0.0
    raw_payload, delay_ms = await _invoke_control_model(
        client=client,
        messages=[{"role": "user", "content": latest_user_text}],
        control_name="resistance_control",
        control_system_prompt=resistance_control_system_prompt,
        max_tokens=60,
        parser=_parse_resistance_control_payload,
        fallback_value={"ir": 0, "rc": "n"},
    )
    mapped = _map_resistance_result(raw_payload)
    return _apply_resistance_polarity_guards(mapped, latest_user_text), delay_ms


async def infer_external_object_context(
    *,
    client: UnifiedClient,
    messages: List[Dict[str, str]],
    live_subjects: str,
    sell_point_doc: Optional[Dict[str, Any]] = None,
    cached_industry: str = "",
    start_dialogue: str = "",
    locations: str = "",
    dialogues_flattened: Optional[List[Any]] = None,
    qa: Optional[List[Any]] = None,
    strict_qa: Optional[List[Any]] = None,
) -> tuple[Dict[str, Any], float]:
    start_time = time.perf_counter()
    latest_user_text = _extract_latest_user_text(messages)
    if not latest_user_text:
        return dict(DEFAULT_EXTERNAL_OBJECT_CONTEXT), 0.0
    aliases = _split_live_subjects_aliases(live_subjects)
    known_names = _collect_known_subject_names(sell_point_doc)
    business_hints = _collect_current_business_hints(
        live_subjects=live_subjects,
        sell_point_doc=sell_point_doc,
        start_dialogue=start_dialogue,
        locations=locations,
        dialogues_flattened=dialogues_flattened,
        qa=qa,
        strict_qa=strict_qa,
    )
    inferred = dict(DEFAULT_EXTERNAL_OBJECT_CONTEXT)
    inferred.update(
        {
            "current_industry": _norm_text(cached_industry),
            "current_business_domain": _norm_text(cached_industry),
            "current_subject_aliases": aliases,
            "known_current_subject_names": known_names,
            "current_business_hints": business_hints,
            "current_main_subject": _resolve_current_main_subject(
                live_subjects=live_subjects,
                start_dialogue=start_dialogue,
                known_names=known_names,
            ),
        }
    )
    inferred["competitor_branch"] = _infer_competitor_branch_from_text(latest_user_text)
    inferred = _apply_location_request_guard_to_external_object_context(
        external_object_context=inferred,
        latest_user_text=latest_user_text,
        locations=locations,
    )
    if inferred.get("competitor_reason", "").startswith("location_request_guard:"):
        inferred["location_request_guard_hit"] = True
        inferred["matched_location_object"] = inferred["competitor_reason"].split(":", 1)[-1]
    delay_ms = (time.perf_counter() - start_time) * 1000.0
    return inferred, delay_ms


async def infer_competitor_precheck_with_llm(
    *,
    client: UnifiedClient,
    messages: List[Dict[str, str]],
    live_subjects: str,
    sell_point_doc: Optional[Dict[str, Any]] = None,
    cached_industry: str = "",
    start_dialogue: str = "",
    locations: str = "",
    dialogues_flattened: Optional[List[Any]] = None,
    qa: Optional[List[Any]] = None,
    strict_qa: Optional[List[Any]] = None,
) -> tuple[Dict[str, Any], float]:
    return await infer_external_object_context(
        client=client,
        messages=messages,
        live_subjects=live_subjects,
        sell_point_doc=sell_point_doc,
        cached_industry=cached_industry,
        start_dialogue=start_dialogue,
        locations=locations,
        dialogues_flattened=dialogues_flattened,
        qa=qa,
        strict_qa=strict_qa,
    )


async def infer_feature_topic_with_llm(
    *,
    client: UnifiedClient,
    messages: List[Dict[str, str]],
) -> tuple[Dict[str, str], float]:
    latest_user_text = _extract_latest_user_text(messages)
    if not latest_user_text:
        return dict(DEFAULT_FEATURE_TOPIC), 0.0
    inferred, delay_ms = await _invoke_control_model(
        client=client,
        messages=[{"role": "user", "content": latest_user_text}],
        control_name="feature_topic_control",
        control_system_prompt=feature_topic_control_system_prompt,
        max_tokens=60,
        parser=_parse_feature_topic_control_payload,
        fallback_value=dict(DEFAULT_FEATURE_TOPIC),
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
            "[general_control] interaction_response_required_control skipped - reason: %s",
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
        logger.warning("[general_control] interaction_response_required_control fallback after error: %s", exc)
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
        "[general_control] interaction_response_required_control result - trigger_code: %s, source_text: %s, response_required: %s, prompt_latency_ms: %.2f",
        merged.get("trigger_code"),
        merged.get("source_text"),
        merged.get("response_required"),
        delay_ms,
    )
    return merged, delay_ms


def _normalize_feature_word(value: Any, *, fallback_category: str = "") -> str:
    """将 sell_point 中的候选字段压成适合 C1 追问的短特征词。"""
    token = _norm_text(value)
    if not token:
        return ""
    token = token.strip("#【】[]")
    token = re.sub(r"[。！？!?；;，,、：:（）()《》<>\"'“”‘’]+", " ", token)
    token = re.sub(r"\s+", " ", token).strip()
    if not token:
        return ""
    # 追特征模板要求不带数字/单位，避免把可答事实提前剧透成问题。
    if re.search(r"\d", token):
        return ""
    if len(token) <= 8:
        return token
    category = _norm_text(fallback_category)
    if category and category not in {"其他", "通用价值"} and len(category) <= 8:
        return category
    return ""


def _append_unique_feature(bucket: List[str], token: str, *, limit: int = 10) -> None:
    text = _normalize_feature_word(token)
    if text and text not in bucket and len(bucket) < limit:
        bucket.append(text)


def _build_general_feature_pool(sell_point_doc: Optional[Dict[str, Any]]) -> Dict[str, List[str]]:
    """从 sell_point.json 构建通用行业追特征候选词池。

    优先读取新版 `points[].feature` 短特征词；旧缓存没有 feature 时，退回 category
    或 result 字典里的短 key，避免把完整卖点句直接塞进 `{b}/{c}/{d}`。
    返回 {"category": ["特征词1", "特征词2"]} 格式，每类最多保留 10 个词。
    """
    if not isinstance(sell_point_doc, dict):
        return {}
    values: Dict[str, List[str]] = {}
    points = sell_point_doc.get("points")
    if isinstance(points, list):
        for item in points:
            if not isinstance(item, dict):
                continue
            category = _norm_text(item.get("category")) or "通用价值"
            bucket = values.setdefault(category, [])
            feature_candidates = [
                item.get("feature"),
                item.get("feature_name"),
                item.get("tag"),
                item.get("topic"),
                category,
                item.get("point"),
            ]
            for candidate in feature_candidates:
                before = len(bucket)
                _append_unique_feature(bucket, candidate)
                if len(bucket) > before:
                    break
        if values:
            return {key: value[:10] for key, value in values.items() if value}

    result = sell_point_doc.get("result")
    if isinstance(result, dict):
        for category, raw_values in result.items():
            category_text = _norm_text(category) or "通用价值"
            bucket: List[str] = []
            if isinstance(raw_values, list):
                for item in raw_values:
                    if isinstance(item, dict):
                        _append_unique_feature(
                            bucket,
                            item.get("feature") or item.get("feature_name") or item.get("point"),
                        )
                    else:
                        _append_unique_feature(bucket, item, limit=10)
                if not bucket:
                    _append_unique_feature(bucket, category_text)
            elif isinstance(raw_values, dict):
                for key, nested in raw_values.items():
                    _append_unique_feature(bucket, key)
                    if isinstance(nested, list):
                        for item in nested:
                            if isinstance(item, dict):
                                _append_unique_feature(
                                    bucket,
                                    item.get("feature") or item.get("feature_name"),
                                )
            if bucket:
                values[category_text] = bucket[:10]
    return values


def _normalize_general_feature_pool(sell_point_doc: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, List[str]]]:
    """构建带 evidence 的通用行业特征池，用于 single_feature 选择。"""
    if not isinstance(sell_point_doc, dict):
        return {}

    normalized: Dict[str, Dict[str, List[str]]] = {}

    def add_point(category: Any, feature: Any, point_text: Any) -> None:
        category_text = _norm_text(category) or "其他"
        if category_text not in _GENERAL_FEATURE_BIG_TO_SMALL:
            category_text = _resolve_general_feature_dimension(category_text, point_text)
        feature_text = _normalize_feature_word(feature, fallback_category=category_text)
        point = _norm_text(point_text)
        if not feature_text or not point:
            return
        bucket = normalized.setdefault(category_text, {}).setdefault(feature_text, [])
        if point not in bucket:
            bucket.append(point)

    points = sell_point_doc.get("points")
    if isinstance(points, list):
        for item in points:
            if not isinstance(item, dict):
                continue
            add_point(
                item.get("category"),
                item.get("feature") or item.get("feature_name") or item.get("tag") or item.get("topic"),
                item.get("point"),
            )

    result = sell_point_doc.get("result")
    if isinstance(result, dict):
        for category, raw_values in result.items():
            if isinstance(raw_values, dict):
                for feature, texts in raw_values.items():
                    if isinstance(texts, list):
                        for text in texts:
                            add_point(category, feature, text)
            elif isinstance(raw_values, list):
                for text in raw_values:
                    add_point(category, category, text)

    return normalized


def _filter_general_feature_pool_by_topic(
    feature_pool_json: Dict[str, List[str]],
    feature_topic: Dict[str, str],
) -> Dict[str, List[str]]:
    """剔除用户当轮已点名的大类/小类，落实“同特征禁问”。"""
    small_hit = _norm_text((feature_topic or {}).get("small"))
    big_hit = _norm_text((feature_topic or {}).get("big"))
    filtered: Dict[str, List[str]] = {}
    for category, values in (feature_pool_json or {}).items():
        category_text = _norm_text(category)
        if not category_text or category_text == big_hit or category_text == small_hit:
            continue
        if not isinstance(values, list):
            continue
        kept: List[str] = []
        if not isinstance(values, list):
            continue
        for item in values:
            token = _norm_text(item)
            if not token:
                continue
            if small_hit and (token == small_hit or small_hit in token or token in small_hit):
                continue
            if big_hit and (token == big_hit or big_hit in token or token in big_hit):
                continue
            if token not in kept:
                kept.append(token)
        if kept:
            filtered[category_text] = kept[:10]
    return filtered


def _sample_followup_feature_words(
    feature_pool_json: Dict[str, List[str]],
    sample_size: int = _FOLLOWUP_FEATURE_SAMPLE_SIZE,
) -> List[str]:
    """从特征词池中采样 N 个不重复短特征词，用于注入主 Prompt 的 {b}/{c}/{d}。"""
    if sample_size <= 0:
        return []
    per_category: Dict[str, List[str]] = {}
    all_candidates: List[str] = []
    for category, values in (feature_pool_json or {}).items():
        if not isinstance(values, list):
            continue
        deduped: List[str] = []
        for item in values:
            token = _normalize_feature_word(item, fallback_category=category)
            if token and token not in deduped:
                deduped.append(token)
            if token and token not in all_candidates:
                all_candidates.append(token)
        if deduped:
            per_category[_norm_text(category) or "通用价值"] = deduped
    if not all_candidates:
        return []

    picked: List[str] = []
    for category in _GENERAL_FEATURE_BIG_TO_SMALL.keys():
        candidates = [item for item in per_category.get(category, []) if item not in picked]
        if candidates and len(picked) < sample_size:
            picked.append(random.choice(candidates))
    remaining = [item for item in all_candidates if item not in picked]
    need = sample_size - len(picked)
    if need > 0 and remaining:
        picked.extend(random.sample(remaining, min(need, len(remaining))))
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


def _build_followup_feature_strategy(
    *,
    normalized_feature_pool: Dict[str, Dict[str, List[str]]],
    filtered_feature_pool_json: Dict[str, List[str]],
    disabled_reason: str = "no_candidate_after_filter",
) -> Dict[str, Any]:
    """选择 single_feature / generic_pool / disabled 追特征策略。"""
    for big in _GENERAL_FEATURE_BIG_TO_SMALL.keys():
        smalls = filtered_feature_pool_json.get(big, [])
        if not isinstance(smalls, list):
            continue
        for small in smalls:
            small_text = _norm_text(small)
            if small_text in {"", "其他", "通用价值"}:
                continue
            evidence = normalized_feature_pool.get(big, {}).get(small_text, [])
            evidence = [item for item in evidence if _norm_text(item)]
            if not evidence:
                continue
            return {
                "mode": "single_feature",
                "selected_feature": small_text,
                "selected_feature_big": big,
                "selected_feature_hint": f"{big} / {small_text}",
                "selected_feature_example": evidence[0],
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


async def infer_current_subject_context(
    *,
    client: UnifiedClient,
    live_context: Optional[Dict[str, Any]],
    cache_dir: Optional[str | Path] = None,
) -> tuple[Dict[str, Any], float]:
    """解析 live_context 为通用行业当前直播主体上下文。"""
    start_time = time.perf_counter()
    resolved_live_context, resolve_delay_ms = await _resolve_live_context_from_cache_dir(
        client=client,
        live_context=live_context or {},
        cache_dir=cache_dir,
    )
    normalized_live_context = _normalize_live_context(resolved_live_context)
    source = _norm_text(normalized_live_context.get("live_context_location_source")) or "none"
    payload = _current_subject_payload(
        has_current_subject=False,
        source="none",
        confidence=0.0,
        reason="no_live_context_subject",
        live_context=normalized_live_context,
    )

    if source == "location_name":
        context_text = _norm_text(normalized_live_context.get("location_name"))
        payload = _current_subject_payload(
            has_current_subject=bool(context_text),
            current_subject_name=context_text,
            source="location_name" if context_text else "none",
            confidence=1.0 if context_text else 0.0,
            reason="resolved_live_context_location_name" if context_text else "no_live_context_subject",
            live_context=normalized_live_context,
        )
    elif source == "loop_groups":
        context_text = _norm_text(normalized_live_context.get("loop_groups"))
        payload = _current_subject_payload(
            has_current_subject=bool(context_text),
            current_subject_name=context_text,
            source="loop_groups" if context_text else "none",
            confidence=0.85 if context_text else 0.0,
            reason="resolved_live_context_loop_groups" if context_text else "no_live_context_subject",
            live_context=normalized_live_context,
        )

    logger.info(
        "[runtime_control][general_answer] live_context processing input - raw: %s, resolved: %s, normalized: %s",
        json.dumps(live_context or {}, ensure_ascii=False),
        json.dumps(resolved_live_context or {}, ensure_ascii=False),
        json.dumps(normalized_live_context, ensure_ascii=False),
    )
    delay_ms = (time.perf_counter() - start_time) * 1000.0
    logger.info(
        "[runtime_control][general_answer] current_subject_context processed result - %s",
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
        "[runtime_control][general_answer] current_goods_context processed result - %s",
        json.dumps(payload, ensure_ascii=False),
    )
    return payload, delay_ms or resolve_delay_ms


async def infer_runtime_controls_with_llm_parallel(
    *,
    client: UnifiedClient,
    messages: List[Dict[str, str]],
    live_subjects: str,
    sell_point_doc: Optional[Dict[str, Any]] = None,
    cached_industry: str = "",
    start_dialogue: str = "",
    locations: str = "",
    dialogues_flattened: Optional[List[Any]] = None,
    qa: Optional[List[Any]] = None,
    strict_qa: Optional[List[Any]] = None,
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
    Dict[str, Any],
    Dict[str, float],
]:
    """并行推理所有运行时控制信号（追问/转化/抗性/外部对象上下文/追特征话题）。
    
    返回的 16 元组依次为：
    - followup_history, followup_required_this_turn, has_user_contact
    - resistance_control, external_object_context, enriched_feature_topic（含 followup_feature_mode）
    - feature_pool_json, followup_feature_words, current_subject_context, interaction_guide_context
    - qa_match_control, intent_classification, action_policy_control, current_goods_context
    - nickname_safety_control
    - latency（各控制模型时延，毫秒）
    """
    start_time = time.perf_counter()
    lead_contact_future = infer_lead_contact_with_llm(client=client, messages=messages)
    resistance_future = infer_resistance_with_llm(client=client, messages=messages)
    external_object_future = infer_external_object_context(
        client=client,
        messages=messages,
        live_subjects=live_subjects,
        sell_point_doc=sell_point_doc,
        cached_industry=cached_industry,
        start_dialogue=start_dialogue,
        locations=locations,
        dialogues_flattened=dialogues_flattened,
        qa=qa,
        strict_qa=strict_qa,
    )
    feature_topic_future = infer_feature_topic_with_llm(client=client, messages=messages)
    # 当前主体和当前商品都来自 live_context 话术级 id，本地解析即可，不额外调用模型。
    current_subject_future = infer_current_subject_context(
        client=client,
        live_context=live_context or {},
        cache_dir=cache_dir,
    )
    current_goods_future = infer_current_goods_context(
        client=client,
        live_context=live_context or {},
        cache_dir=cache_dir,
    )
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
        external_object_context={},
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
            (external_object_context, external_object_delay_ms),
            (feature_topic, feature_topic_delay_ms),
            (current_subject_context, current_subject_delay_ms),
            (current_goods_context, current_goods_delay_ms),
            (interaction_guide_context, interaction_guide_delay_ms),
            (intent_classification, intent_classification_delay_ms),
            (action_policy_model_hint, action_policy_model_hint_delay_ms),
            (nickname_safety_control, nickname_safety_delay_ms),
            (qa_match_control, qa_match_delay_ms),
        ) = await asyncio.gather(
            lead_contact_future,
            resistance_future,
            external_object_future,
            feature_topic_future,
            current_subject_future,
            current_goods_future,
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
            (external_object_context, external_object_delay_ms),
            (feature_topic, feature_topic_delay_ms),
            (current_subject_context, current_subject_delay_ms),
            (current_goods_context, current_goods_delay_ms),
            (interaction_guide_context, interaction_guide_delay_ms),
            (intent_classification, intent_classification_delay_ms),
            (action_policy_model_hint, action_policy_model_hint_delay_ms),
            (nickname_safety_control, nickname_safety_delay_ms),
        ) = await asyncio.gather(
            lead_contact_future,
            resistance_future,
            external_object_future,
            feature_topic_future,
            current_subject_future,
            current_goods_future,
            interaction_guide_future,
            intent_classification_future,
            action_policy_model_hint_future,
            nickname_safety_future,
        )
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
        external_object_context = dict(external_object_context)
        external_object_context.update(
            {
                "has_competitor_project": False,
                "competitor_project_name": "",
                "force_competitor_intent": False,
                "competitor_branch": "none",
                "external_object_relation": "current_location",
                "location_request_guard_hit": True,
                "matched_location_object": matched_location,
            }
        )
        logger.info(
            "[general_control] deterministic location reconciliation - location: %s, latest_user_text: %s",
            matched_location,
            latest_user_text,
        )

    feature_pool_json = _build_general_feature_pool(sell_point_doc)
    filtered_feature_pool_json = _filter_general_feature_pool_by_topic(feature_pool_json, feature_topic)
    followup_feature_words = _sample_followup_feature_words(filtered_feature_pool_json)
    normalized_feature_pool = _normalize_general_feature_pool(sell_point_doc)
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
            intent_classification=intent_classification,
            action_policy_model_hint=action_policy_model_hint,
            external_object_context=external_object_context,
        )
    except Exception as exc:
        logger.warning("[general_control] action_policy_control failed, fallback to default: %s", exc)
        action_policy_control = dict(DEFAULT_ACTION_POLICY_CONTROL)
    action_policy_delay_ms = (time.perf_counter() - action_policy_start) * 1000.0
    followup_required_this_turn = bool(action_policy_control.get("followup_required"))
    followup_history = (
        "not_asked"
        if followup_required_this_turn
        else ("asked" if _previous_action_has_followup(action_policy_control.get("previous_action")) else "not_asked")
    )
    qa_match_local_signal_ms = _qa_match_timing_value(qa_match_control, "local_signal_latency_ms")
    qa_match_model_call_ms = _qa_match_timing_value(qa_match_control, "model_call_latency_ms")
    latency = {
        "followup_control_ms": round(followup_delay_ms, 2),
        "lead_contact_control_ms": round(lead_contact_delay_ms, 2),
        "resistance_control_ms": round(resistance_delay_ms, 2),
        "external_object_context_ms": round(external_object_delay_ms, 2),
        "competitor_precheck_ms": round(external_object_delay_ms, 2),
        "feature_topic_control_ms": round(feature_topic_delay_ms, 2),
        "current_subject_control_ms": round(current_subject_delay_ms, 2),
        "current_goods_context_ms": round(current_goods_delay_ms, 2),
        "live_context_control_ms": round(current_subject_delay_ms, 2),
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
        "parallel_total_ms": round((time.perf_counter() - start_time) * 1000.0, 2),
    }
    return (
        followup_history,
        followup_required_this_turn,
        has_user_contact,
        resistance_control,
        external_object_context,
        enriched_feature_topic,
        filtered_feature_pool_json,
        followup_feature_words,
        current_subject_context,
        interaction_guide_context,
        qa_match_control,
        intent_classification,
        action_policy_control,
        current_goods_context,
        nickname_safety_control,
        latency,
    )
