from __future__ import annotations

"""多行业共用的“是否允许业务追问”判定工具。

核心目标：
1. 控制 assistant 在多轮对话里何时可以向用户补充追问业务信息。
2. 用统一规则约束汽车 / 地产 / 通用行业，避免各行业重复维护同一套窗口逻辑。
3. 明确区分“业务追问”和“留资/服务动作问句”，防止误判。

当前主规则：
1. 首轮用户发言禁止业务追问。
2. 第 2~5 个 user 轮次里，产品/价格咨询可以追问。
3. 只禁止相邻两轮连续业务追问；例如第 2 轮追问、第 3 轮转化、第 4 轮再追问是允许的。
"""

from dataclasses import dataclass
import re
from typing import Any, Dict, List


# 常见问句触发词。这里只判断“像不像在问问题”，不代表一定是业务追问。
_QUESTION_MARKERS = ("?", "？", "吗", "呢", "要不要", "可不可以", "是不是", "是否", "有没有", "会不会")

# 留资/转化问句排除词：这些词更多是私信、预约、发资料、领券、锁名额等服务动作。
# 即便句子带问号，也不应默认视为“业务追问”；与各行业转化强信号保持同向扩展。
_LEAD_CAPTURE_TERMS = (
    "小风车",
    "小黄车",
    "私信",
    "留资",
    "11位",
    "十一位",
    "阿拉伯数字",
    "11位阿拉伯数字",
    "十一位阿拉伯数字",
    "11位号码",
    "十一位号码",
    "11位手机号",
    "十一位手机号",
    "留电话",
    "留个电话",
    "留联系方式",
    "联系方式",
    "手机号",
    "手机号码",
    "联系电话",
    "电话号码",
    "微信",
    "微信号",
    "加微信",
    "加企微",
    "扫码",
    "关注主播",
    "点点关注",
    "点关注",
    "点击",
    "点击下方",
    "点击右下角",
    "点一下",
    "入口",
    "预约",
    "预约通道",
    "预约入口",
    "下单",
    "链接",
    "小房子",
    "发资料",
    "发明细",
    "发报价",
    "发底价",
    "发价格表",
    "发户型图",
    "报价明细",
    "价格资料",
    "领取福利",
    "领取优惠",
    "领取优惠券",
    "领券",
    "锁定名额",
    "锁定优惠",
    "预留名额",
    "顾问",
    "专人",
    "置业顾问",
)

# 这些词表示 assistant 正在补采用户的消费/决策信息。
# 命中后更有可能被识别为“业务追问”。
_FOLLOWUP_INFO_TERMS = (
    "预算",
    "偏好",
    "需求",
    "用途",
    "用车",
    "家用",
    "通勤",
    "高速",
    "长途",
    "几口人",
    "老人",
    "孩子",
    "首付",
    "月供",
    "分期",
    "全款",
    "置换",
    "配置",
    "续航",
    "空间",
    "动力",
    "油耗",
    "智驾",
    "座椅",
    "颜色",
    "内饰",
    "外观",
    "户型",
    "面积",
    "楼层",
    "朝向",
    "学校",
    "地铁",
    "商业",
    "医疗",
    "物业",
    "材质",
    "做工",
    "质量",
    "品牌",
    "售后",
    "规格",
    "服务",
    "效果",
    "适合",
    "适用",
    "哪款",
    "哪个",
    "哪种",
    "城市",
    "门店",
    "时间",
    "顾虑",
    "对象",
    "近期",
)

# 业务追问的强模式：
# 典型表现是追预算、需求、用途、偏好、配置等决策信息。
_BUSINESS_FOLLOWUP_PATTERNS = (
    re.compile(r"(更倾向|更看重|更在意|更想|主要关注|优先考虑).{0,24}(吗|呢|？|\?|还是|或者|或)?"),
    re.compile(r"(预算|首付|月供|分期|全款|置换|几口人|家里|通勤|高速|长途).{0,24}(吗|呢|？|\?|多少|怎么|哪|几)"),
    re.compile(r"(告诉我|说一下|说下|讲一下|讲下).{0,16}(预算|需求|用途|哪款|哪个|哪种|户型|面积|配置|偏好)"),
    re.compile(r"(您|你).{0,10}(想|需要|关注|关心|看重|在意|倾向).{0,24}(吗|呢|？|\?|还是|或者|或)"),
)
# 例如“更看重空间还是续航”这类二选一/多选一问法。
_ALTERNATIVE_QUESTION_PATTERN = re.compile(r"(更|比较|主要|优先).{0,24}(还是|或者|或)")
_GOODS_CHOICE_QUESTION_PATTERN = re.compile(
    r"((链接|券|商品).{0,16}(还是|或者)|(还是|或者).{0,16}(链接|券|商品))"
)

# 各行业用于识别“产品/价格咨询”的关键词池。
# 这里只决定是否属于可触发追问门控的业务问题，不直接决定最终意图分类。
_PRODUCT_KEYWORDS_BY_INDUSTRY = {
    "automotive": (
        "价格",
        "多少钱",
        "报价",
        "价目",
        "落地",
        "裸车",
        "指导价",
        "首付",
        "月供",
        "分期",
        "全款",
        "优惠",
        "补贴",
        "权益",
        "预算",
        "配置",
        "续航",
        "动力",
        "空间",
        "油耗",
        "智驾",
        "辅助驾驶",
        "车机",
        "座椅",
        "后备箱",
        "安全",
        "电池",
        "质保",
        "保养",
        "售后",
        "试驾",
        "置换",
        "车型",
        "几座",
        "颜色",
        "内饰",
        "外观",
        "参数",
        "资料",
        "配置表",
        "价格表",
        "位置",
        "地址",
        "门店",
        "在哪",
        "哪里",
    ),
    "real_estate": (
        "价格",
        "多少钱",
        "报价",
        "价目",
        "单价",
        "总价",
        "首付",
        "月供",
        "分期",
        "全款",
        "优惠",
        "折扣",
        "户型",
        "面积",
        "位置",
        "地址",
        "地段",
        "朝向",
        "楼层",
        "学校",
        "地铁",
        "商业",
        "医疗",
        "公园",
        "配套",
        "物业",
        "容积率",
        "精装",
        "交付",
        "看房",
        "到访",
        "资料",
        "户型图",
        "价格表",
        "在哪",
        "哪里",
    ),
    "general": (
        "价格",
        "多少钱",
        "报价",
        "价目",
        "费用",
        "收费",
        "套餐",
        "优惠",
        "折扣",
        "权益",
        "赠品",
        "资料",
        "详情",
        "介绍",
        "功能",
        "特点",
        "配置",
        "参数",
        "规格",
        "材质",
        "品质",
        "质量",
        "效果",
        "服务",
        "售后",
        "保障",
        "体验",
        "流程",
        "政策",
        "预约",
        "到店",
        "到访",
        "下单",
        "购买",
        "对比",
        "比较",
        "哪个好",
        "值不值得",
        "靠谱吗",
    ),
}

# 弱产品问法：用户没明确提价格/配置，但在让你展开讲产品特点。
_WEAK_PRODUCT_PATTERNS = (
    re.compile(r"(怎么样|咋样|如何|好不好|说说|介绍下|介绍一下|展开讲讲|聊聊)"),
    re.compile(r"(有什么|有啥).{0,8}(特点|亮点|优势|功能|区别|配置|参数|规格|权益|优惠)"),
    re.compile(r"(什么样|哪款|哪种|哪个).{0,10}(更|比较|合适|适合|好)"),
)

# 点位控制：让镜头/机器人切换到某个位置、空间、主体。
# 这类请求不应进入“产品咨询 -> 可追问”链路。
_POINT_CONTROL_PATTERNS = (
    re.compile(r"(带我|帮我|给我|麻烦|请|想)?(去看|带看|带我看|给我看|展示|展示一下|拍下|拍一下|拍一拍).{1,24}"),
    re.compile(r"(镜头|机器人|画面).{0,8}(切到|给到|移动到|转到).{1,24}"),
    re.compile(r"^(看一下|看下|看看|想看|切到|转到|移动到).{1,24}$"),
)

# 这些词容易和“看一下/介绍一下”混在一起出现。
# 一旦命中，更倾向于产品/价格咨询，而不是点位控制。
_POINT_CONTROL_FALSE_POSITIVE_TERMS = (
    "价格",
    "多少钱",
    "报价",
    "费用",
    "单价",
    "总价",
    "首付",
    "月供",
    "优惠",
    "政策",
    "贷款",
    "分期",
    "全款",
    "配置",
    "参数",
    "功能",
    "效果",
    "服务",
    "售后",
    "流程",
    "怎么样",
    "好不好",
    "能不能",
    "有没有",
    "是否",
    "吗",
)


@dataclass(frozen=True)
class FollowupWindowPolicy:
    """追问窗口判定结果。

    Attributes:
        followup_history:
            相邻上一轮 assistant 是否已经追问过。
            - "asked": 上一轮已经是业务追问，本轮不能连续追问
            - "not_asked": 上一轮没有业务追问，本轮可按意图判断
        followup_required_this_turn:
            本轮是否允许/要求追加 1 次业务追问。
        user_turn_count:
            当前累计 user 轮次数，用于定位是否处在第 2~5 轮窗口内。
        source:
            规则命中的来源，便于日志排查。
    """
    followup_history: str
    followup_required_this_turn: bool
    user_turn_count: int
    source: str


_FOLLOWUP_HARD_VETO_SOURCES = {
    "first_turn_lead_capture",
    "outside_turn_2_to_5",
    "previous_turn_followup_used",
}

_FOLLOWUP_HARD_PASS_SOURCES = {
    "product_consultation_in_turn_2_to_5",
}


def _norm_text(value: Any) -> str:
    """把任意输入安全转成去首尾空白后的字符串。"""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def normalize_dialogue_messages(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """标准化对话消息，只保留 role/content 合法且非空的 user/assistant 消息。"""
    normalized: List[Dict[str, str]] = []
    for item in messages or []:
        if not isinstance(item, dict):
            continue
        role = _norm_text(item.get("role")).lower()
        content = _norm_text(item.get("content"))
        if role in {"user", "assistant"} and content:
            normalized.append({"role": role, "content": content})
    return normalized


def _count_user_turns(messages: List[Dict[str, str]]) -> int:
    """统计 user 轮次数。这里按消息条数计，不做相邻 user 合并。"""
    return sum(1 for item in messages if item.get("role") == "user")


def _messages_for_last_user_turns(messages: List[Dict[str, str]], window_size: int = 5) -> List[Dict[str, str]]:
    """截取“最近 N 个 user 轮次”对应的整段消息窗口。

    注意：
    - 这里不是简单截最后 N 条消息；
    - 而是从后往前数到第 N 个 user，再把那一位之后的所有消息都保留下来。
    """
    user_seen = 0
    start_index = 0
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "user":
            user_seen += 1
            if user_seen == window_size:
                start_index = index
                break
    return messages[start_index:]


def latest_user_text(messages: List[Dict[str, str]]) -> str:
    """获取最后一条 user 消息文本。"""
    for item in reversed(messages or []):
        if item.get("role") == "user":
            return _norm_text(item.get("content"))
    return ""


def _has_question_signal(text: str) -> bool:
    """判断文本里是否有基础问句信号。"""
    return any(marker in text for marker in _QUESTION_MARKERS)


def is_business_followup_text(text: str) -> bool:
    """判断 assistant 的一句话是否属于“业务追问”。

    这里重点识别的是：
    - 预算、需求、用途、偏好、规格、配置等信息采集问题；
    - 而不是“点小风车”“留个电话”“发资料给你”这类留资动作问句。
    """
    content = _norm_text(text)
    if not content:
        return False

    has_lead_capture = any(term in content for term in _LEAD_CAPTURE_TERMS)
    has_info_term = any(term in content for term in _FOLLOWUP_INFO_TERMS)

    if _ALTERNATIVE_QUESTION_PATTERN.search(content) and has_info_term:
        return True
    if _GOODS_CHOICE_QUESTION_PATTERN.search(content) and _has_question_signal(content):
        return True
    if any(pattern.search(content) for pattern in _BUSINESS_FOLLOWUP_PATTERNS):
        if has_lead_capture and not has_info_term:
            return False
        return True
    if _has_question_signal(content) and has_info_term:
        if has_lead_capture and not _ALTERNATIVE_QUESTION_PATTERN.search(content):
            return False
        return True
    return False


def has_recent_business_followup(messages: List[Dict[str, str]], window_size: int = 5) -> bool:
    """判断最近 N 个 user 轮次窗口内，assistant 是否已经追问过一次业务信息。"""
    window = _messages_for_last_user_turns(normalize_dialogue_messages(messages), window_size=window_size)
    return any(
        item.get("role") == "assistant" and is_business_followup_text(item.get("content", ""))
        for item in window
    )


def _previous_assistant_text_before_latest_user(messages: List[Dict[str, str]]) -> str:
    """获取最新 user 发言之前最近一条 assistant 文本。"""
    latest_user_index = -1
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "user":
            latest_user_index = index
            break
    search_end = latest_user_index if latest_user_index >= 0 else len(messages)
    for index in range(search_end - 1, -1, -1):
        item = messages[index]
        if item.get("role") == "assistant":
            return _norm_text(item.get("content"))
    return ""


def previous_assistant_has_business_followup(messages: List[Dict[str, str]]) -> bool:
    """判断相邻上一轮 assistant 是否已经做了业务追问。"""
    previous_text = _previous_assistant_text_before_latest_user(normalize_dialogue_messages(messages))
    return is_business_followup_text(previous_text)


def is_product_or_price_consultation(text: str, industry: str) -> bool:
    """判断用户本轮是否属于产品/价格咨询。

    这是“本轮能否触发追问门控”的前置条件之一。
    点位控制请求会被优先排除，避免“带我看看厨房”被误当成产品咨询。
    """
    content = _norm_text(text)
    if not content:
        return False
    if is_point_control_request(content):
        return False
    normalized_industry = _norm_text(industry).lower() or "general"
    keywords = _PRODUCT_KEYWORDS_BY_INDUSTRY.get(normalized_industry) or _PRODUCT_KEYWORDS_BY_INDUSTRY["general"]
    if any(keyword in content for keyword in keywords):
        return True
    return any(pattern.search(content) for pattern in _WEAK_PRODUCT_PATTERNS)


def is_point_control_request(text: str) -> bool:
    """判断用户是否在发起镜头/点位/空间切换类请求。"""
    content = _norm_text(text)
    if not content:
        return False
    if any(term in content for term in _POINT_CONTROL_FALSE_POSITIVE_TERMS):
        return False
    return any(pattern.search(content) for pattern in _POINT_CONTROL_PATTERNS)


def infer_followup_window_policy(
    messages: List[Dict[str, str]],
    *,
    industry: str,
    window_size: int = 5,
) -> FollowupWindowPolicy:
    """根据多轮消息推断当前轮次的追问窗口策略。

    判定顺序：
    1. 首轮：禁止追问。
    2. 不在第 2~5 个 user 轮次：禁止追问。
    3. 上一轮 assistant 已经做过业务追问：禁止本轮连续追问。
    4. 第 2~5 轮内，当前 user 是产品/价格咨询：允许本轮追问。
    5. 其他情况交给小模型确认或正常不追问。
    """
    normalized = normalize_dialogue_messages(messages)
    user_turn_count = _count_user_turns(normalized)
    if user_turn_count <= 1:
        # 首轮优先让主回复回答/留资，不做业务补采。
        return FollowupWindowPolicy("not_asked", False, user_turn_count, "first_turn_lead_capture")

    if not (2 <= user_turn_count <= 5):
        # 当前策略只在第 2~5 个 user 轮次开放追问。
        return FollowupWindowPolicy("not_asked", False, user_turn_count, "outside_turn_2_to_5")

    if previous_assistant_has_business_followup(normalized):
        # 只限制相邻两轮连续追问；隔一轮转化/价值承接后，可以再次追问。
        return FollowupWindowPolicy("asked", False, user_turn_count, "previous_turn_followup_used")

    if is_product_or_price_consultation(latest_user_text(normalized), industry):
        # 第 2~5 轮内，只要上一轮不是业务追问，产品/价格咨询都可以触发追问。
        return FollowupWindowPolicy("not_asked", True, user_turn_count, "product_consultation_in_turn_2_to_5")

    # 不是产品/价格咨询，正常不追问。
    return FollowupWindowPolicy("not_asked", False, user_turn_count, "not_product_consultation")


def is_followup_window_hard_veto(policy: FollowupWindowPolicy) -> bool:
    """判断当前窗口结论是否属于“规则可直接一票否决”的场景。"""
    return policy.source in _FOLLOWUP_HARD_VETO_SOURCES


def is_followup_window_hard_pass(policy: FollowupWindowPolicy) -> bool:
    """判断当前窗口结论是否属于“规则可直接一票通过”的场景。"""
    return policy.source in _FOLLOWUP_HARD_PASS_SOURCES


def is_followup_window_ambiguous(policy: FollowupWindowPolicy) -> bool:
    """判断当前窗口是否属于应交给小模型确认的灰区场景。"""
    return not is_followup_window_hard_veto(policy) and not is_followup_window_hard_pass(policy)
