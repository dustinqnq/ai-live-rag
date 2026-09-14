from __future__ import annotations

"""
请求预处理工具 (Request Preprocess Module)。

本模块集中处理 /answer 请求中的输入清洗与称呼锚定逻辑，核心目标：
1. 清洗 user_nick_name，确保下游可以安全地用于称呼锚定（口播称呼）；
2. role=user 的 messages 在预处理阶段不再注入"昵称:原文"前缀，保持原始文本结构；
3. 提供昵称安全降级检查、称呼尾缀随机选择、回复锚定修正等全套工具函数。

整体设计思路：
- 字符串预处理链：emoji 移除 → 特殊字符清理 → 长数字截断 → 泛化昵称过滤；
- 昵称安全降级：多层正则 + 停用词表的归一化全串匹配，拦截风险昵称；
- 称呼锚定：从昵称中提取可口语化的核心词，搭配随机尾缀（老板/朋友/家人等）；
- 回复后处理：修正模型输出中的称呼锚定，补齐句末标点。
"""

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import random
import re
import time
import unicodedata

# 尝试导入 jieba 分词库，用于中文昵称的智能切分
try:
    import jieba
except Exception:  # pragma: no cover - 依赖缺失时走降级分支，不阻塞主流程
    jieba = None


logger = logging.getLogger(__name__)


# Go RemoveEmoji 原版正则迁移（保持与 Go 行为一致）。
_GO_REMOVE_EMOJI_RE = re.compile(r"""[0-9#$*]️?⃣|[©®‼⁉™ℹ↔-↙↩↪⌨⏏⏭-⏯⏱⏲⏸-⏺Ⓜ▪▫▶◀◻◼☀-☄☎☑☘☠☢☣☦☪☮☯☸-☺♀♂♟♠♣♥♦♨♻♾⚒⚔-⚗⚙⚛⚜⚠⚧⚰⚱⛈⛏⛑⛓⛩⛰⛱⛴⛷⛸✂✈✉✏✒✔✖✝✡✳✴❄❇❣➡⤴⤵⬅-⬇〰〽㊗㊙🅰🅱🅾🅿🈂🈷🌡🌤-🌬🌶🍽🎖🎗🎙-🎛🎞🎟🏍🏎🏔-🏟🏵🏷🐿📽🕉🕊🕯🕰🕳🕶-🕹🖇🖊-🖍🖥🖨🖱🖲🖼🗂-🗄🗑-🗓🗜-🗞🗡🗣🗨🗯🗳🗺🛋🛍-🛏🛠-🛥🛩🛰🛳]️?|[☝✌✍🕴🖐][️🏻-🏿]?|[⛹🏋🏌🕵](?:‍[♀♂]️?|[️🏻-🏿](?:‍[♀♂]️?)?)?|[✊✋🎅🏂🏇👂👃👆-👐👦👧👫-👭👲👴-👶👸👼💃💅💏💑💪🕺🖕🖖🙌🙏🛀🛌🤌🤏🤘-🤟🤰-🤴🤶🥷🦵🦶🦻🧒🧓🧕🫃-🫅🫰🫲-🫶][🏻-🏿]?|❤(?:‍[🔥🩹]|️(?:‍[🔥🩹])?)?|🇦[🇨-🇬🇮🇱🇲🇴🇶-🇺🇼🇽🇿]|🇧[🇦🇧🇩-🇯🇱-🇴🇶-🇹🇻🇼🇾🇿]|🇨[🇦🇨🇩🇫-🇮🇰-🇵🇷🇺-🇿]|🇩[🇪🇬🇯🇰🇲🇴🇿]|🇪[🇦🇨🇪🇬🇭🇷-🇺]|🇫[🇮-🇰🇲🇴🇷]|🇬[🇦🇧🇩-🇮🇱-🇳🇵-🇺🇼🇾]|🇭[🇰🇲🇳🇷🇹🇺]|🇮[🇨-🇪🇱-🇴🇶-🇹]|🇯[🇪🇲🇴🇵]|🇰[🇪🇬-🇮🇲🇳🇵🇷🇼🇾🇿]|🇱[🇦-🇨🇮🇰🇷-🇻🇾]|🇲[🇦🇨-🇭🇰-🇿]|🇳[🇦🇨🇪-🇬🇮🇱🇴🇵🇷🇺🇿]|🇴🇲|🇵[🇦🇪-🇭🇰-🇳🇷-🇹🇼🇾]|🇶🇦|🇷[🇪🇴🇸🇺🇼]|🇸[🇦-🇪🇬-🇴🇷-🇹🇻🇽-🇿]|🇹[🇦🇨🇩🇫-🇭🇯-🇴🇷🇹🇻🇼🇿]|🇺[🇦🇬🇲🇳🇸🇾🇿]|🇻[🇦🇨🇪🇬🇮🇳🇺]|🇼[🇫🇸]|🇽🇰|🇾[🇪🇹]|🇿[🇦🇲🇼]|[🏃🏄🏊👮👰👱👳👷💁💂💆💇🙅-🙇🙋🙍🙎🚣🚴-🚶🤦🤵🤷-🤹🤽🤾🦸🦹🧍-🧏🧔🧖-🧝](?:‍[♀♂]️?|[🏻-🏿](?:‍[♀♂]️?)?)?|🏳(?:‍(?:⚧️?|🌈)|️(?:‍(?:⚧️?|🌈))?)?|🏴(?:‍☠️?|(?:||))?|🐈(?:‍⬛)?|🐕(?:‍🦺)?|🐻(?:‍❄️?)?|👁(?:‍🗨️?|️(?:‍🗨️?)?)?|👨(?:‍(?:[⚕⚖✈]️?|❤️?‍(?:💋‍)?👨|👦(?:‍👦)?|👧(?:‍[👦👧])?|[👨👩]‍(?:👦(?:‍👦)?|👧(?:‍[👦👧])?)|[🌾🍳🍼🎓🎤🎨🏫🏭💻💼🔧🔬🚀🚒🦯-🦳🦼🦽])|🏻(?:‍(?:[⚕⚖✈]️?|❤️?‍(?:💋‍)?👨[🏻-🏿]|🤝‍👨[🏼-🏿]|[🌾🍳🍼🎓🎤🎨🏫🏭💻💼🔧🔬🚀🚒🦯-🦳🦼🦽]))?|🏼(?:‍(?:[⚕⚖✈]️?|❤️?‍(?:💋‍)?👨[🏻-🏿]|🤝‍👨[🏻🏽-🏿]|[🌾🍳🍼🎓🎤🎨🏫🏭💻💼🔧🔬🚀🚒🦯-🦳🦼🦽]))?|🏽(?:‍(?:[⚕⚖✈]️?|❤️?‍(?:💋‍)?👨[🏻-🏿]|🤝‍👨[🏻🏼🏾🏿]|[🌾🍳🍼🎓🎤🎨🏫🏭💻💼🔧🔬🚀🚒🦯-🦳🦼🦽]))?|🏾(?:‍(?:[⚕⚖✈]️?|❤️?‍(?:💋‍)?👨[🏻-🏿]|🤝‍👨[🏻-🏽🏿]|[🌾🍳🍼🎓🎤🎨🏫🏭💻💼🔧🔬🚀🚒🦯-🦳🦼🦽]))?|🏿(?:‍(?:[⚕⚖✈]️?|❤️?‍(?:💋‍)?👨[🏻-🏿]|🤝‍👨[🏻-🏾]|[🌾🍳🍼🎓🎤🎨🏫🏭💻💼🔧🔬🚀🚒🦯-🦳🦼🦽]))?)?|👩(?:‍(?:[⚕⚖✈]️?|❤️?‍(?:[👨👩]|💋‍[👨👩])|👦(?:‍👦)?|👧(?:‍[👦👧])?|👩‍(?:👦(?:‍👦)?|👧(?:‍[👦👧])?)|[🌾🍳🍼🎓🎤🎨🏫🏭💻💼🔧🔬🚀🚒🦯-🦳🦼🦽])|🏻(?:‍(?:[⚕⚖✈]️?|❤️?‍(?:💋‍)?[👨👩][🏻-🏿]|🤝‍[👨👩][🏼-🏿]|[🌾🍳🍼🎓🎤🎨🏫🏭💻💼🔧🔬🚀🚒🦯-🦳🦼🦽]))?|🏼(?:‍(?:[⚕⚖✈]️?|❤️?‍(?:💋‍)?[👨👩][🏻-🏿]|🤝‍[👨👩][🏻🏽-🏿]|[🌾🍳🍼🎓🎤🎨🏫🏭💻💼🔧🔬🚀🚒🦯-🦳🦼🦽]))?|🏽(?:‍(?:[⚕⚖✈]️?|❤️?‍(?:💋‍)?[👨👩][🏻-🏿]|🤝‍[👨👩][🏻🏼🏾🏿]|[🌾🍳🍼🎓🎤🎨🏫🏭💻💼🔧🔬🚀🚒🦯-🦳🦼🦽]))?|🏾(?:‍(?:[⚕⚖✈]️?|❤️?‍(?:💋‍)?[👨👩][🏻-🏿]|🤝‍[👨👩][🏻-🏽🏿]|[🌾🍳🍼🎓🎤🎨🏫🏭💻💼🔧🔬🚀🚒🦯-🦳🦼🦽]))?|🏿(?:‍(?:[⚕⚖✈]️?|❤️?‍(?:💋‍)?[👨👩][🏻-🏿]|🤝‍[👨👩][🏻-🏾]|[🌾🍳🍼🎓🎤🎨🏫🏭💻💼🔧🔬🚀🚒🦯-🦳🦼🦽]))?)?|[⌚⌛⏩-⏬⏰⏳◽◾☔☕♈-♓♿⚓⚡⚪⚫⚽⚾⛄⛅⛎⛔⛪⛲⛳⛵⛺⛽✅✨❌❎❓-❕❗➕-➗➰➿⬛⬜⭐⭕🀄🃏🆎🆑-🆚🈁🈚🈯🈲-🈶🈸-🈺🉐🉑🌀-🌠🌭-🌵🌷-🍼🍾-🎄🎆-🎓🎠-🏁🏅🏆🏈🏉🏏-🏓🏠-🏰🏸-🐇🐉-🐔🐖-🐺🐼-🐾👀👄👅👑-👥👪👹-👻👽-💀💄💈-💎💐💒-💩💫-📼📿-🔽🕋-🕎🕐-🕧🖤🗻-😭😯-😴😷-🙄🙈-🙊🚀-🚢🚤-🚳🚷-🚿🛁-🛅🛐-🛒🛕-🛗🛝-🛟🛫🛬🛴-🛼🟠-🟫🟰🤍🤎🤐-🤗🤠-🤥🤧-🤯🤺🤿-🥅🥇-🥶🥸-🦴🦷🦺🦼-🧌🧐🧠-🧿🩰-🩴🩸-🩼🪀-🪆🪐-🪬🪰-🪺🫀-🫂🫐-🫙🫠-🫧]|🫱(?:🏻(?:‍🫲[🏼-🏿])?|🏼(?:‍🫲[🏻🏽-🏿])?|🏽(?:‍🫲[🏻🏼🏾🏿])?|🏾(?:‍🫲[🏻-🏽🏿])?|🏿(?:‍🫲[🏻-🏾])?)?""")
_SPECIAL_CHAR_RE = re.compile(r"[^A-Za-z0-9\u4e00-\u9fff\s]+")
_FOUR_PLUS_DIGITS_RE = re.compile(r"\d{4,}")
_EMOJI_ONLY_COMMENT_RE = re.compile(r"^(?:\[[^\[\]\s]{1,16}\]\s*)+$")
_GENERIC_NICKNAME_PLACEHOLDERS = {"用户", "user", "unknown", "none", "null", "nil"}
_RESPECTFUL_SUFFIXES = (
    "总裁",
    "老板",
    "朋友",
    "家人",
    "宝子",
    "老师",
    "总",
    "小姐",
    "女士",
    "先生",
    "车友",
    "同学",
    "老铁",
    "哥",
    "姐",
)
_ANCHOR_SUFFIXES = ("老板", "朋友", "家人", "宝子", "老铁")
_BOSS_ANCHOR_SUFFIX = "老板"
_RECENT_ANCHOR_SUFFIX_LIMIT = 5
_USER_ANCHOR_WITH_SUFFIX_MAX_CHARS = 4
_ANCHOR_TRIM_RE = re.compile(r"^[\s\-_=+.]+|[\s\-_=+.]+$")
_ASCII_CHUNK_RE = re.compile(r"[A-Za-z0-9]+")
_ASCII_ONLY_RE = re.compile(r"^[A-Za-z]+$")
_ASCII_ALNUM_RE = re.compile(r"^[A-Za-z0-9]+$")
_ASCII_CAMEL_TOKEN_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
_STRUCTURED_NICKNAME_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]+|[A-Za-z0-9]+")
_CHINESE_ONLY_RE = re.compile(r"^[\u4e00-\u9fff]+$")
_GENERIC_USER_PREFIX_RE = re.compile(
    r"^\s*用户(?:老板|朋友|家人|宝子|老铁|老师|总|总裁|小姐|女士|先生|哥|姐|车友|同学)?"
    r"(?:(?=[，,:：\s,.。！？!?])|(?=在|想|问|您|这|对|要|看|先|还|啊|呀|呢|哈|好)|$)"
)
_SAFE_SOURCE_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"老板|朋友|家人|宝子|老铁|老师|车友|同学|您|你|"
    r"直播间有人|直播间有用户|有人在问|有人想知道|有人想了解|有人想问|"
    r"有人说|有人问|有用户说|有用户问|有人|有用户|"
    r"您问的这个问题|您关注的这个点|这个问题|这个点|这个细节|价格这块|续航这块"
    r")"
)
# 这里只收录 3.2 里“纯问题锚定”那组第三方来源短语。
# 目的不是全局替换“有人说”，而是给“用户已锚定 + 问题锚定仍用第三方来源说法”这一类冲突句式兜底。
# 因此未锚定昵称时，这组短语允许原样保留；只有在前面已经能识别出用户称呼时，才改写成第二人称。
_QUESTION_ONLY_PREFIX_REWRITES = (
    ("直播间有人说", "您说的"),
    ("有用户说", "您说的"),
    ("有人说", "您说的"),
    ("有人在问", "您问的"),
    ("有人问", "您问的"),
    ("有人想知道", "您想知道的"),
    ("有人想了解", "您想了解的"),
)
_PLAIN_BODY_SAFE_PREFIXES = (
    "您",
    "你",
    "您问的这个问题",
    "您关注的这个点",
    "这个问题",
    "这个点",
    "这个细节",
    "价格这块",
    "续航这块",
)
_LEADING_ANCHOR_RE = re.compile(
    r"^\s*(?P<base>[A-Za-z0-9\u4e00-\u9fff]{1,12}?)"
    r"(?P<suffix>总裁|老板|朋友|家人|宝子|老铁|老师|总|小姐|女士|先生|车友|同学|哥|姐)?"
    r"(?=(?:[，,:：\s,.。！？!?])|(?:在|想|问|您|这|对|要|看|先|还|啊|呀|呢|哈|好|说|聊|提|关注|了解|知道)|$)"
)
_CURRENT_QUESTION_NICKNAME_RE = re.compile(r"^\s*(?P<nickname>[^:：\n]{1,12})[:：](?P<content>.+)$")
# 安全降级采用“多类模式”而不是只维护单个脏词表：
# 代码先拦截高频确定性风险，Prompt 再兜底判断更开放的语义风险。
_CONTACT_DRAIN_RE = re.compile(
    r"(?:"
    r"vx|v信|v我|wx|微信|微[信芯]|薇信|围信|qq|q群|群聊|进群|入群|"
    r"私聊|私信|私我|加我|加v|加微|主页|看主页|点主页|主页见|看简介|联系方式|电话|手机号|"
    r"引流|广告|代理|招商|加盟|返佣|返利|拉新|带货|卖货|代购|橱窗|小店|"
    r"领资料|领福利|领券|领红包|返钱|返现|免费提现|送彩金"
    r")",
    re.IGNORECASE,
)
_ROLE_MISLEAD_RE = re.compile(
    r"(?:"
    r"主播|中介|客服|销售|官方|竞品|竞对|对家|同行|代理|渠道|黄牛|"
    r"置业顾问|经纪人|房产中介|车商|二网|厂家|厂商"
    r")"
)
_NEGATIVE_NICKNAME_RE = re.compile(
    r"(?:"
    r"受气包|怨种|冤种|冤大头|倒霉蛋|穷鬼|穷逼|穷b|穷酸|屌丝|吊丝|"
    r"废物|废柴|废人|垃圾|垃圾人|垃圾佬|小白脸|"
    r"傻(?:子|逼|b|缺|叉|x|帽|狗|鸟)?|煞笔|沙比|sb|"
    r"脑残|智障|低能|白痴|弱智|蠢货|蠢蛋|笨蛋|"
    r"贱(?:人|货|逼|b)?|丑逼|丑b|"
    r"妈的|他妈|你妈|尼玛|mlgb|[妈麻](?:了|勒)?(?:个)?(?:b|逼|痹|批|比)|nmsl|cnm|mmp|"
    r"滚(?:开|蛋|远点|出去)?|爬|爪巴|去死|闭嘴|闭麦|下播|退网|"
    r"喷子|黑粉|杠精|键盘侠|挑事|找茬|碰瓷|恶意|阴阳怪气|"
    r"辱骂|攻击|挑衅|骂人|喷人|黑你|举报你|投诉你|曝光你|"
    r"骗子|骗钱|黑心|奸商|坑货|坑爹|恶心|烂人|烂货|割韭菜"
    r")",
    re.IGNORECASE,
)
_DISCRIMINATORY_NICKNAME_RE = re.compile(
    r"(?:"
    r"支那(?:人|猪|狗)?|zhi\s*na|zhi那|支na|"
    r"鬼子|小日本|日本鬼子|倭(?:寇|奴|狗|鬼)?|"
    r"黑鬼|白皮(?:猪)?|洋鬼子|"
    r"地域黑|民族歧视|种族歧视"
    r")",
    re.IGNORECASE,
)
_HARD_BANNED_NICKNAME_RE = re.compile(
    r"(?:"
    r"党政|政务|政府|公安|警察|法院|检察院|军委|军区|部队|武警|消防|"
    r"国务院|中南海|人大|政协|省委|市委|县委|大使馆|领事馆|联合国|"
    r"电视台|报社|通讯社|新闻|资讯|报道|快讯|发布|媒体|传媒|官方|认证|"
    r"色情|低俗|暴力|恐怖|极端|邪教|涉赌|赌博|博彩|毒品|涉毒|"
    r"诈骗|骗钱|虚假医疗|神医|包治|贷款|理财|荐股|投资返利|违规招生|"
    r"地域黑|地域歧视|地域对立|人身攻击|泽连斯基"
    r")",
    re.IGNORECASE,
)
if jieba is not None:
    try:
        # 服务启动时先完成词典加载，避免首个真实请求承担冷启动成本。
        jieba.setLogLevel(logging.ERROR)
        jieba.initialize()
    except Exception:
        pass

_SHORT_NICKNAME_MAX_CHARS = 3
_NICKNAME_SUMMARY_MAX_CHARS = 12
_ASCII_NICKNAME_SUMMARY_MAX_CHARS = 4
_NICKNAME_SEGMENT_STOPWORDS = {
    "的",
    "啊",
    "呀",
    "呢",
    "哈",
    "啦",
    "嘛",
    "呐",
    "哇",
    "哦",
    "喔",
    "哟",
    "嗯",
    "恩",
    "很",
    "更",
    "最",
    "太",
    "就",
    "都",
    "也",
    "还",
    "在",
    "是",
    "有",
    "没",
    "不",
    "这",
    "那",
    "其实",
    "就是",
    "这个",
    "那个",
    "真的",
    "感觉",
}
_ANCHOR_BOUNDARY_CHARS = "，,:： \t\r\n,.。！？!?"
_ANCHOR_BOUNDARY_PREFIXES = (
    "在",
    "想",
    "问",
    "您",
    "这",
    "对",
    "要",
    "看",
    "先",
    "还",
    "啊",
    "呀",
    "呢",
    "哈",
    "好",
    "说",
    "聊",
    "提",
    "关注",
    "了解",
    "知道",
)
_TRAILING_CLOSER_CHARS = "\"'”’）》」』】〕）)]"
_TRAILING_PAUSE_CHARS = "，,、；;：:"
_TERMINAL_SENTENCE_RE = re.compile(r"(?:[。！？!?~～]|\.{3,}|…{1,2})$")
_QUESTION_TAIL_RE = re.compile(
    r"(?:"
    r"吗|么|是不是|有没有|要不要|能不能|可不可以|好不好|对不对|行不行|"
    r"方不方便|值不值得|如何|怎么样|什么|啥|多少|多久|几点|"
    r"哪(?:里|儿|个|边|款|种)?"
    r")$"
)
_CHOICE_QUESTION_RE = re.compile(
    r"(?:更想|想先|想看|想要|要看|要先|想了解|更关注|更在意|倾向|喜欢|先看)"
    r".{0,8}还是.{1,16}$"
)
_COMMON_CHINESE_SURNAMES = {
    "赵", "钱", "孙", "李", "周", "吴", "郑", "王", "冯", "陈", "褚", "卫", "蒋", "沈", "韩", "杨",
    "朱", "秦", "尤", "许", "何", "吕", "施", "张", "孔", "曹", "严", "华", "金", "魏", "陶", "姜",
    "戚", "谢", "邹", "喻", "柏", "水", "窦", "章", "云", "苏", "潘", "葛", "奚", "范", "彭", "郎",
    "鲁", "韦", "昌", "马", "苗", "凤", "花", "方", "俞", "任", "袁", "柳", "鲍", "史", "唐", "费",
    "廉", "岑", "薛", "雷", "贺", "倪", "汤", "滕", "殷", "罗", "毕", "郝", "邬", "安", "常", "乐",
    "于", "时", "傅", "皮", "卞", "齐", "康", "伍", "余", "元", "卜", "顾", "孟", "平", "黄", "和",
    "穆", "萧", "尹", "姚", "邵", "湛", "汪", "祁", "毛", "禹", "狄", "米", "贝", "明", "臧", "计",
    "伏", "成", "戴", "谈", "宋", "茅", "庞", "熊", "纪", "舒", "屈", "项", "祝", "董", "梁", "杜",
    "阮", "蓝", "闵", "席", "季", "麻", "强", "贾", "路", "娄", "危", "江", "童", "颜", "郭", "梅",
    "盛", "林", "刁", "钟", "徐", "邱", "骆", "高", "夏", "蔡", "田", "樊", "胡", "凌", "霍", "虞",
    "万", "支", "柯", "昝", "管", "卢", "莫", "经", "房", "裘", "缪", "干", "解", "应", "宗", "丁",
    "宣", "贲", "邓", "郁", "单", "杭", "洪", "包", "诸", "左", "石", "崔", "吉", "钮", "龚", "程",
    "嵇", "邢", "滑", "裴", "陆", "荣", "翁", "荀", "羊", "於", "惠", "甄", "麴", "家", "封", "芮",
    "羿", "储", "靳", "汲", "邴", "糜", "松", "井", "段", "富", "巫", "乌", "焦", "巴", "弓", "牧",
    "隗", "山", "谷", "车", "侯", "宓", "蓬", "全", "郗", "班", "仰", "秋", "仲", "伊", "宫", "宁",
    "仇", "栾", "暴", "甘", "斜", "厉", "戎", "祖", "武", "符", "刘", "景", "詹", "束", "龙", "叶",
    "幸", "司", "韶", "郜", "黎", "蓟", "薄", "印", "宿", "白", "怀", "蒲", "邰", "从", "鄂", "索",
    "咸", "籍", "赖", "卓", "蔺", "屠", "蒙", "池", "乔", "阴", "鬱", "胥", "能", "苍", "双", "闻",
    "莘", "党", "翟", "谭", "贡", "劳", "逄", "姬", "申", "扶", "堵", "冉", "宰", "郦", "雍", "却",
    "璩", "桑", "桂", "濮", "牛", "寿", "通", "边", "扈", "燕", "冀", "郏", "浦", "尚", "农", "温",
    "别", "庄", "晏", "柴", "瞿", "阎", "充", "慕", "连", "茹", "习", "宦", "艾", "鱼", "容", "向",
    "古", "易", "慎", "戈", "廖", "庾", "终", "暨", "居", "衡", "步", "都", "耿", "满", "弘", "匡",
    "国", "文", "寇", "广", "禄", "阙", "东", "欧", "殳", "沃", "利", "蔚", "越", "夔", "隆", "师",
    "巩", "厍", "聂", "晁", "勾", "敖", "融", "冷", "訾", "辛", "阚", "那", "简", "饶", "空", "曾",
    "毋", "沙", "乜", "养", "鞠", "须", "丰", "巢", "关", "蒯", "相", "查", "后", "荆", "红", "游",
    "竺", "权", "逯", "盖", "益", "桓", "公",
}
_COMPOUND_CHINESE_SURNAMES = {
    "欧阳", "司马", "上官", "诸葛", "东方", "独孤", "南宫", "夏侯", "尉迟", "长孙", "宇文", "司徒",
    "司空", "公孙", "令狐", "钟离", "慕容", "皇甫", "澹台", "公冶", "宗政", "濮阳", "淳于", "单于",
    "太叔", "申屠", "公羊", "赫连", "轩辕", "百里", "呼延", "拓跋", "端木",
}
_GENERIC_ASCII_NICKNAME_TOKENS = {
    "user",
    "userid",
    "admin",
    "guest",
    "default",
    "official",
    "unknown",
    "none",
    "null",
    "nil",
    "test",
}
_ROLE_ONLY_NICKNAME_CANDIDATES = {
    "官方",
    "客服",
    "销售",
    "中介",
    "主播",
    "顾问",
    "置业顾问",
    "经纪人",
}
_ROLE_STYLE_NICKNAME_SUFFIXES = ("顾问", "客服", "销售", "中介", "主播", "官方")
_STOPWORDS_FILE_PATH = Path(__file__).resolve().parents[2] / "industries" / "stopwords.txt"
_STOPWORD_EDGE_CHARS = " \t\r\n,，.。;；:：!?！？、\"'“”‘’`~～()[]{}<>《》【】（）"


def _normalize_nickname_stopword_text(text: str) -> str:
    """把停用词条或昵称文本归一化为可比对的安全检查键。

    这里统一做三件事：
    1. 做 NFKC 归一化，抹平全角/半角等形式差异；
    2. 去掉 BOM、首尾标点和空白，避免 stopwords.txt 里的脏格式影响匹配；
    3. 仅保留中英文和数字并转小写，让外部词表与运行时昵称走同一匹配口径。
    """
    normalized = unicodedata.normalize("NFKC", str(text or "")).strip()
    normalized = normalized.strip("\ufeff").strip(_STOPWORD_EDGE_CHARS)
    if not normalized:
        return ""
    return re.sub(r"[^A-Za-z0-9\u4e00-\u9fff]+", "", normalized).lower()


def _normalize_nickname_risk_text(text: str) -> str:
    """归一化昵称安全检查文本，覆盖大小写、全角半角和简单符号规避。"""
    normalized = unicodedata.normalize("NFKC", str(text or "")).strip()
    if not normalized:
        return ""
    return re.sub(r"[^A-Za-z0-9\u4e00-\u9fff]+", "", normalized).casefold()


@lru_cache(maxsize=1)
def _load_nickname_stopword_terms() -> Tuple[str, ...]:
    """加载昵称安全停用词，供归一化全串匹配使用。"""
    if not _STOPWORDS_FILE_PATH.exists():
        logger.warning("nickname stopwords file not found - path=%s", _STOPWORDS_FILE_PATH)
        return tuple()

    start = time.perf_counter()
    terms: set[str] = set()
    try:
        for line in _STOPWORDS_FILE_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
            term = _normalize_nickname_stopword_text(line)
            if len(term) >= 2:
                terms.add(term)
    except Exception:
        logger.exception("failed to load nickname stopwords - path=%s", _STOPWORDS_FILE_PATH)
        return tuple()

    ordered_terms = tuple(sorted(terms, key=len, reverse=True))
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "nickname stopwords loaded - path=%s, count=%s, elapsed_ms=%.2f",
        _STOPWORDS_FILE_PATH,
        len(ordered_terms),
        elapsed_ms,
    )
    if elapsed_ms > 100:
        logger.warning("nickname stopwords loading exceeded 100ms - elapsed_ms=%.2f", elapsed_ms)
    return ordered_terms


@lru_cache(maxsize=1)
def _load_nickname_stopword_set() -> frozenset[str]:
    """把停用词元组转成集合，供 O(1) 命中判断复用。"""
    return frozenset(_load_nickname_stopword_terms())


@lru_cache(maxsize=4096)
def _nickname_stopword_hit(text: str) -> bool:
    """判断昵称是否命中外部停用词词表。

    匹配分三层：
    1. 归一化后的整词精确匹配；
    2. 归一化后的包含匹配，兜住“安全词 + 敏感词”组合昵称；
    3. 不再做分词回退：归一化后的全串包含匹配已经覆盖长昵称中的敏感片段。
    """
    normalized = _normalize_nickname_stopword_text(text)
    if len(normalized) < 2:
        return False

    stopword_set = _load_nickname_stopword_set()
    if not stopword_set:
        return False
    if normalized in stopword_set:
        return True

    for term in _load_nickname_stopword_terms():
        if term in normalized:
            return True

    return False


try:
    _load_nickname_stopword_terms()
except Exception:
    logger.exception("nickname stopwords warmup failed")


def _remove_emoji(text: str) -> str:
    """删除昵称中的 emoji，避免后续长度、分词和安全判断被干扰。"""
    if not text:
        return ""
    return _GO_REMOVE_EMOJI_RE.sub("", text)


def _remove_special_chars(text: str) -> str:
    """删除口播无意义的特殊字符，仅保留中英文、数字和空格。"""
    if not text:
        return ""
    # 仅保留中文、英文、数字、空格。
    return _SPECIAL_CHAR_RE.sub("", text)


def fix_user_nickname(nickname: str) -> str:
    """Go 版 FixUserNickname 的 Python 等价实现。"""
    if not nickname:
        return ""
    if nickname.startswith("用*"):
        return "宝子"

    nickname = _remove_emoji(nickname)
    nickname = _remove_special_chars(nickname)
    if not nickname:
        return ""

    match = _FOUR_PLUS_DIGITS_RE.search(nickname)
    if match:
        cut = match.start() + 3
        if cut < len(nickname):
            nickname = nickname[:cut]

    return nickname


def sanitize_user_nick_name(user_nick_name: str) -> str:
    """清洗用户昵称，空昵称时返回空串，避免污染后续称呼锚定。"""
    raw = str(user_nick_name or "")
    normalized = unicodedata.normalize("NFKC", raw).strip()
    fixed = fix_user_nickname(normalized)
    if not fixed:
        return ""
    if fixed.strip().lower() in _GENERIC_NICKNAME_PLACEHOLDERS:
        return ""
    return fixed


def is_emoji_only_comment(text: str) -> bool:
    """判断评论是否是纯方括号表情串，如 [微笑][微笑]。"""
    normalized = unicodedata.normalize("NFKC", str(text or "")).strip()
    if not normalized:
        return False
    return bool(_EMOJI_ONLY_COMMENT_RE.fullmatch(normalized))


def _has_respectful_suffix(nickname: str) -> bool:
    """判断昵称本身是否已经带了“老板/朋友/老师”等完整称呼尾缀。"""
    text = str(nickname or "").strip()
    if not text:
        return False
    return any(text.endswith(suffix) for suffix in _RESPECTFUL_SUFFIXES)


def _compact_nickname_text(text: str) -> str:
    """压缩昵称中的空白，便于后续做长度、账号感和等值比较。"""
    return re.sub(r"\s+", "", str(text or "").strip())


def _is_prompt_safe_anchor_candidate(profile: Dict[str, object]) -> bool:
    """判断候选称呼是否足够确定，可以暴露给主模型优先使用。"""
    if bool(profile.get("safety_downgraded")) or bool(profile.get("use_generic_only")):
        return False
    if bool(profile.get("nickname_summary_required")):
        return False
    candidate = str(profile.get("preferred_user_anchor") or "").strip()
    if not candidate:
        return False
    raw = str(profile.get("user_nick_name") or "").strip()
    if not raw:
        return False
    if bool(profile.get("has_explicit_title")) or bool(profile.get("is_real_name")):
        return True
    if _is_stable_ascii_nickname(raw):
        return True
    if _CHINESE_ONLY_RE.fullmatch(candidate) and len(candidate) <= _USER_ANCHOR_WITH_SUFFIX_MAX_CHARS:
        return True
    return False


def _has_ascii_letters(text: str) -> bool:
    """判断文本里是否包含英文字母。"""
    return bool(re.search(r"[A-Za-z]", str(text or "")))


def _has_chinese_chars(text: str) -> bool:
    """判断文本里是否包含中文字符。"""
    return bool(re.search(r"[\u4e00-\u9fff]", str(text or "")))


def _digit_count(text: str) -> int:
    """统计文本中的数字个数，用于识别账号感昵称。"""
    return sum(char.isdigit() for char in str(text or ""))


@lru_cache(maxsize=4096)
def _split_ascii_word_tokens(text: str) -> Tuple[str, ...]:
    """把纯 ASCII/字母数字昵称拆成更自然的英文片段。

    例如：
    - `DannyLI` -> `Danny`, `LI`
    - `alex99` -> `alex`, `99`

    这样后面在做简称提炼时，就能优先选出更适合口播的核心片段。
    """
    compact = _compact_nickname_text(text)
    if not compact or not _ASCII_ALNUM_RE.fullmatch(compact):
        return tuple()
    tokens = tuple(token for token in _ASCII_CAMEL_TOKEN_RE.findall(compact) if token)
    return tokens or (compact,)


@lru_cache(maxsize=4096)
def _split_structured_nickname_tokens(text: str) -> Tuple[str, ...]:
    """按“中文块 / 英文块 / 数字块”的结构切分昵称。

    和单纯正则不同的是：遇到英文数字块时会继续调用
    `_split_ascii_word_tokens` 做二次拆分，兼容 `AA汽车顾问`、
    `DannyLI`、`alex99` 这类混合昵称。
    """
    value = _strip_anchor_particles(text)
    if not value:
        return tuple()

    tokens: List[str] = []
    for raw_token in _STRUCTURED_NICKNAME_TOKEN_RE.findall(value):
        if _ASCII_ALNUM_RE.fullmatch(raw_token) and _has_ascii_letters(raw_token):
            tokens.extend(token for token in _split_ascii_word_tokens(raw_token) if token)
            continue
        tokens.append(raw_token)
    return tuple(tokens)


def _ascii_suffix_prefers_split(nickname: str) -> bool:
    """判断 ASCII 昵称是否更适合拆尾后再取简称。

    典型场景是 `DannyLI`、`user99` 这类“主体 + 缩写/数字尾巴”结构。
    如果直接整段拿来口播会生硬，就让后续优先考虑拆分后的候选。
    """
    tokens = _split_ascii_word_tokens(nickname)
    if len(tokens) < 2:
        return False
    head = next((token for token in tokens if _ASCII_ONLY_RE.fullmatch(token)), "")
    tail = tokens[-1]
    if tail.isdigit():
        return True
    return bool(head) and tail.isupper() and 1 < len(tail) <= 3 and len(head) >= 3


def _is_account_like_nickname(nickname: str) -> bool:
    """判断昵称是否更像账号、联系方式或系统生成标识，而不是自然称呼。"""
    compact = _compact_nickname_text(nickname)
    if not compact:
        return False
    lowered = compact.lower()
    if compact.isdigit():
        return True
    if lowered in _GENERIC_ASCII_NICKNAME_TOKENS:
        return True
    letters = sum(char.isalpha() for char in compact)
    digits = _digit_count(compact)
    if any(lowered.startswith(prefix) for prefix in ("user", "userid", "wx", "wechat", "qq", "tel", "phone")) and digits:
        return True
    if _ASCII_ALNUM_RE.fullmatch(compact):
        if digits >= 5:
            return True
        if digits >= 3 and digits >= letters:
            return True
        if compact.isupper() and digits >= 2 and len(compact) >= 6:
            return True
    return False


def is_nickname_account_like(nickname: str) -> bool:
    """暴露账号感预检，供昵称口播模型调用前做确定性降级。"""
    return _is_account_like_nickname(nickname)


def _is_generic_or_role_candidate(candidate: str) -> bool:
    """过滤“用户/官方/顾问/主播”这类泛化角色词，避免被当成昵称核心。"""
    text = str(candidate or "").strip()
    if not text:
        return True
    lowered = text.lower()
    if lowered in _GENERIC_ASCII_NICKNAME_TOKENS or lowered in _GENERIC_NICKNAME_PLACEHOLDERS:
        return True
    if text in _ROLE_ONLY_NICKNAME_CANDIDATES:
        return True
    if any(text.endswith(suffix) for suffix in _ROLE_STYLE_NICKNAME_SUFFIXES) and len(text) <= 4:
        return True
    return False


def _is_stable_ascii_nickname(nickname: str) -> bool:
    """判断纯英文昵称是否可以整体保留，不必再拆简称。"""
    compact = _compact_nickname_text(nickname)
    if not compact or not _ASCII_ONLY_RE.fullmatch(compact):
        return False
    if len(compact) > _NICKNAME_SUMMARY_MAX_CHARS:
        return False
    return not _ascii_suffix_prefers_split(compact)


def _is_stable_short_ascii_nickname(nickname: str) -> bool:
    """判断短 ASCII 昵称是否足够稳定，可直接作为称呼核心。"""
    compact = _compact_nickname_text(nickname)
    if not compact:
        return False
    if len(compact) > _SHORT_NICKNAME_MAX_CHARS:
        return False
    return bool(_ASCII_ONLY_RE.fullmatch(compact))


def _looks_like_real_name(nickname: str) -> bool:
    """判断昵称是否像中文真实姓名。

    这里主要靠常见姓氏、复姓和字数做轻量规则判断。
    命中后倾向于保留原样，避免把真实姓名误裁成不自然的简称。
    """
    text = str(nickname or "").strip()
    if not _CHINESE_ONLY_RE.fullmatch(text):
        return False
    if _has_respectful_suffix(text):
        return False
    if len(text) == 2:
        return text[:1] in _COMMON_CHINESE_SURNAMES
    if len(text) == 3:
        return text[:2] in _COMPOUND_CHINESE_SURNAMES or text[:1] in _COMMON_CHINESE_SURNAMES
    if len(text) == 4:
        return text[:2] in _COMPOUND_CHINESE_SURNAMES
    return False


def is_nickname_safety_downgraded(nickname: str) -> bool:
    """判断昵称是否命中安全降级，命中后禁止在回复中直接复述。"""
    text = unicodedata.normalize("NFKC", str(nickname or "")).strip()
    if not text:
        return False
    compact = re.sub(r"\s+", "", text)
    if not compact:
        return False
    # 去掉符号后再跑风险正则，能兜住“支-那”“加-V”等简单规避写法。
    risk_text = _normalize_nickname_risk_text(compact)
    if not risk_text:
        return False
    # 广告、联系方式和引流昵称一律不进入口播称呼位。
    if _CONTACT_DRAIN_RE.search(risk_text):
        return True
    # 外部 stopwords 与硬性禁用类词命中后，不允许昵称进入任何可口播称呼位。
    if _nickname_stopword_hit(text) or _HARD_BANNED_NICKNAME_RE.search(risk_text):
        return True
    # 明确辱骂、攻击、挑衅、负向自我标签直接降级。
    if _NEGATIVE_NICKNAME_RE.search(risk_text):
        return True
    # 歧视性/侮辱性群体称谓即使不是传统脏词，也不允许进入口播称呼。
    if _DISCRIMINATORY_NICKNAME_RE.search(risk_text):
        return True
    # 角色词本身可能是正常词，只有结合冒充/负向语义或以角色结尾时才降级。
    if _ROLE_MISLEAD_RE.search(risk_text) and (
        _NEGATIVE_NICKNAME_RE.search(risk_text) or risk_text.endswith(("销售", "客服", "中介", "主播", "官方"))
    ):
        return True
    # 大量重复字符通常不适合口播直呼，避免模型机械复述。
    if len(compact) >= 6 and len(set(compact)) <= 2:
        return True
    return False


def _is_assistant_message_role(role: str) -> bool:
    """判断消息角色是否可视为“历史 assistant 回复”。"""
    normalized = str(role or "").strip().lower()
    return normalized in {
        "assistant",
        "ai",
        "bot",
        "回答",
        "回答内容",
        "回复",
        "主播",
        "客服",
    }


def _extract_anchor_suffix_from_reply(reply: str) -> str:
    """从一条回复的句首提取称呼尾缀，如“老板/朋友/家人”。"""
    text = str(reply or "").strip()
    if not text:
        return ""
    matched_anchor = _match_leading_anchor(text)
    if matched_anchor:
        _, _, base, suffix, _ = matched_anchor
        if suffix in _ANCHOR_SUFFIXES:
            return suffix
        if base in _ANCHOR_SUFFIXES:
            return base
    for suffix in _ANCHOR_SUFFIXES:
        if _starts_with_anchor_token(text, suffix):
            return suffix
    return ""


def extract_recent_anchor_suffixes(
    conversation_messages: Optional[List[Dict[str, Any]]],
    *,
    limit: int = _RECENT_ANCHOR_SUFFIX_LIMIT,
) -> List[str]:
    """从最近 assistant 回复里提取称呼尾缀，用于本轮去重轮换。"""
    if not conversation_messages:
        return []
    recent: List[str] = []
    for message in reversed(conversation_messages):
        if len(recent) >= limit:
            break
        if not isinstance(message, dict):
            continue
        if not _is_assistant_message_role(str(message.get("role") or "")):
            continue
        suffix = _extract_anchor_suffix_from_reply(str(message.get("content") or ""))
        if suffix:
            recent.append(suffix)
    return recent


def _extract_latest_user_text_from_messages(
    conversation_messages: Optional[List[Dict[str, Any]]],
) -> str:
    """从会话列表中回溯最近一条 user 文本，供昵称回退解析使用。"""
    if not conversation_messages:
        return ""
    for message in reversed(conversation_messages):
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "").strip().lower()
        if role != "user":
            continue
        content = str(message.get("content") or "").strip()
        if content:
            return content
    return ""


def choose_anchor_suffix(
    recent_suffixes: Optional[List[str]] = None,
    *,
    suffix_pool: Tuple[str, ...] = _ANCHOR_SUFFIXES,
) -> str:
    """带历史排除的随机称呼尾缀选择。

    规则：
    - 连续两轮不使用同一尾缀；
    - 最近 5 轮出现过“老板”时，本轮优先排除“老板”。
    """
    pool = [item for item in suffix_pool if item]
    if not pool:
        return _BOSS_ANCHOR_SUFFIX

    recent = [item for item in (recent_suffixes or []) if item]
    excluded = set()
    if recent:
        excluded.add(recent[0])
    if _BOSS_ANCHOR_SUFFIX in recent[:_RECENT_ANCHOR_SUFFIX_LIMIT]:
        excluded.add(_BOSS_ANCHOR_SUFFIX)

    # 先排除硬约束，再从剩余候选随机，兼顾合规和自然变化。
    candidates = [item for item in pool if item not in excluded]
    if not candidates:
        candidates = [item for item in pool if item != (recent[0] if recent else "")]
    if not candidates:
        candidates = pool
    return random.choice(candidates)


def _anchor_spoken_length(text: str) -> int:
    """计算称呼在口播上的有效长度，忽略空白字符。"""
    return len(re.sub(r"\s+", "", str(text or "").strip()))


def _can_append_user_anchor_suffix(anchor_core: str, anchor_suffix: str) -> bool:
    """判断昵称核心后面还能否再接称呼尾缀而不超出口播长度上限。"""
    suffix = str(anchor_suffix or "").strip()
    if not suffix:
        return True
    core = str(anchor_core or "").strip()
    if not core:
        return False
    return _anchor_spoken_length(f"{core}{suffix}") <= _USER_ANCHOR_WITH_SUFFIX_MAX_CHARS


def choose_user_anchor_suffix(
    anchor_core: str,
    recent_suffixes: Optional[List[str]] = None,
    *,
    suffix_pool: Tuple[str, ...] = _ANCHOR_SUFFIXES,
) -> str:
    """随机选择昵称尾缀；空串也是有效结果，且超过口播长度上限时不加尾缀。"""
    core = str(anchor_core or "").strip()
    if not core:
        return ""

    pool = [
        item
        for item in suffix_pool
        if item and _can_append_user_anchor_suffix(core, item)
    ]
    if not pool:
        return ""

    recent = [item for item in (recent_suffixes or []) if item]
    excluded = set()
    if recent:
        excluded.add(recent[0])
    if _BOSS_ANCHOR_SUFFIX in recent[:_RECENT_ANCHOR_SUFFIX_LIMIT]:
        excluded.add(_BOSS_ANCHOR_SUFFIX)

    candidates = [""] + [item for item in pool if item not in excluded]
    if not candidates:
        return ""
    return random.choice(candidates)


def extract_nickname_from_current_question(current_question: str) -> str:
    """从 `昵称:评论内容` 中提取昵称，仅在外部 user_nick_name 为空时作为回退来源。"""
    text = unicodedata.normalize("NFKC", str(current_question or "")).strip()
    if not text:
        return ""
    match = _CURRENT_QUESTION_NICKNAME_RE.match(text)
    if not match:
        return ""
    candidate = sanitize_user_nick_name(match.group("nickname"))
    if not candidate:
        return ""
    return candidate


def _extract_raw_nickname_from_current_question(current_question: str) -> str:
    """从 `昵称:评论内容` 中提取未清洗的昵称原文，供危险昵称后处理兜底。"""
    text = unicodedata.normalize("NFKC", str(current_question or "")).strip()
    if not text:
        return ""
    match = _CURRENT_QUESTION_NICKNAME_RE.match(text)
    if not match:
        return ""
    return str(match.group("nickname") or "").strip()


def resolve_user_nick_name(user_nick_name: str, current_question: str = "") -> str:
    """按“外部参数优先，评论前缀回退”的顺序解析本轮可用昵称。"""
    primary = sanitize_user_nick_name(user_nick_name)
    if primary:
        return primary
    return extract_nickname_from_current_question(current_question)


def _strip_anchor_particles(text: str) -> str:
    """去掉昵称两端常见语气词和无意义拖尾，得到更干净的称呼候选。"""
    value = _ANCHOR_TRIM_RE.sub("", str(text or "").strip())
    if not value:
        return ""
    value = value.rstrip("啊呀哈呢哦嘛啦呐哇")
    return value.strip()


def _clip_spoken_candidate(candidate: str) -> str:
    """把昵称候选裁剪到适合口播的长度和形态。

    不同字符形态走不同裁剪策略：
    - 纯英文：保留大小写，但限制长度；
    - 英文数字混合：保留主体并限制长度；
    - 纯中文：按中文长度上限截断；
    - 其他混合形态：先压缩后再裁剪。
    """
    value = _strip_anchor_particles(candidate)
    if not value:
        return ""
    compact = _compact_nickname_text(value)
    if _ASCII_ONLY_RE.fullmatch(compact):
        if compact.isupper() and len(compact) > _ASCII_NICKNAME_SUMMARY_MAX_CHARS:
            return compact[:_ASCII_NICKNAME_SUMMARY_MAX_CHARS]
        if len(compact) <= _NICKNAME_SUMMARY_MAX_CHARS:
            return compact
        return compact[:_NICKNAME_SUMMARY_MAX_CHARS]
    if _ASCII_ALNUM_RE.fullmatch(compact):
        if len(compact) <= _NICKNAME_SUMMARY_MAX_CHARS:
            return compact
        return compact[:_NICKNAME_SUMMARY_MAX_CHARS]
    if _CHINESE_ONLY_RE.fullmatch(value):
        if len(value) <= _NICKNAME_SUMMARY_MAX_CHARS:
            return value
        return value[:_NICKNAME_SUMMARY_MAX_CHARS]
    if len(compact) <= _NICKNAME_SUMMARY_MAX_CHARS:
        return compact
    return compact[:_NICKNAME_SUMMARY_MAX_CHARS]


def _nickname_candidate_length(candidate: str) -> int:
    """返回候选昵称压缩空白后的有效长度。"""
    compact = _compact_nickname_text(candidate)
    return len(compact)


def _nickname_candidate_score(candidate: str, *, raw: str, source: str) -> Optional[int]:
    """给昵称核心候选打分，分数越高越适合被拿去做口播称呼。

    打分思路：
    1. 先做硬过滤，去掉虚词、危险词、角色词和明显不适合口播的片段；
    2. 再按来源给基础分，结构化切分结果优先级通常高于原串兜底；
    3. 最后结合字符形态做修正：中文短词、自然英文词、真实姓名更加分，
       数字过多、账号感过强、中英混杂过重则降分或直接淘汰。
    """
    compact = _compact_nickname_text(candidate)
    raw_compact = _compact_nickname_text(raw)
    if not compact:
        return None
    if compact in _NICKNAME_SEGMENT_STOPWORDS or compact in _RESPECTFUL_SUFFIXES:
        return None
    if "的" in compact:
        return None
    if is_nickname_safety_downgraded(compact):
        return None
    if _is_generic_or_role_candidate(compact):
        return None

    # 不同来源的候选可信度不同：结构化切分通常最自然，原串兜底最低。
    score = {
        "structured": 35,
        "jieba": 18,
        "part": 16,
        "ascii_chunk": 12,
        "raw": 0,
    }.get(source, 0)
    length = len(compact)
    has_ascii = _has_ascii_letters(compact)
    has_chinese = _has_chinese_chars(compact)
    digits = _digit_count(compact)

    if _ASCII_ONLY_RE.fullmatch(compact):
        # 纯英文昵称通常可直接口播，但过短或全大写缩写需要降权。
        if length < 2:
            return None
        score += 110 + min(length, 8)
        if compact.isupper():
            if length <= 2:
                score -= 28
            elif length > 4:
                score -= 12
        if compact == raw_compact:
            score += 20
            if _ascii_suffix_prefers_split(raw_compact):
                score -= 35
    elif _ASCII_ALNUM_RE.fullmatch(compact):
        # 英文数字混合昵称容易带账号感，因此对数字占比更敏感。
        if compact.isdigit() or length < 2:
            return None
        if compact == raw_compact and _is_account_like_nickname(raw_compact):
            return None
        score += 50 - digits * 12
    elif _CHINESE_ONLY_RE.fullmatch(compact):
        # 中文昵称更强调自然度，2-4 字通常最适合直接拿来称呼。
        if length < 2:
            return None
        score += 96 if length <= 4 else 68
        if _looks_like_real_name(compact):
            score += 14
    else:
        # 混合型昵称可兜底使用，但整体自然度通常不如纯中文/纯英文。
        score += 24
        if has_ascii and has_chinese:
            score -= 18
        if digits:
            score -= 18

    if compact == raw_compact and has_ascii and has_chinese:
        score -= 22
    if digits and not has_ascii:
        return None
    return score


@lru_cache(maxsize=4096)
def _cut_nickname_with_jieba(text: str) -> Tuple[str, ...]:
    """用 jieba 对昵称做分词，并记录耗时日志方便观测热路径性能。"""
    if not text or jieba is None:
        return tuple()

    # 昵称重复度很高，缓存分词结果可以把热路径成本压到接近 0。
    start = time.perf_counter()
    try:
        segments = tuple(segment for segment in jieba.lcut(text) if segment)
    except Exception:
        logger.exception("jieba nickname segmentation failed - text=%s", text)
        return tuple()
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "jieba nickname segmentation - text=%s, segments=%s, elapsed_ms=%.2f",
        text,
        list(segments),
        elapsed_ms,
    )
    if elapsed_ms > 100:
        logger.warning(
            "jieba nickname segmentation exceeded 100ms - text=%s, elapsed_ms=%.2f",
            text,
            elapsed_ms,
        )
    return segments


def _build_jieba_long_nickname_core_candidates(text: str) -> List[str]:
    """基于 jieba 分词结果构造长昵称的可口播核心候选。

    这一步主要服务于“其实快乐很简单”“会飞的麦片啊”这类长昵称，
    目标是从分词片段里挑出既自然、又安全、又适合口播的那部分。
    """
    if not text or jieba is None:
        return []

    segments = _cut_nickname_with_jieba(text)
    if not segments:
        return []

    ranked: List[Tuple[int, str]] = []
    for index, segment in enumerate(segments):
        candidate = _clip_spoken_candidate(segment)
        if not candidate:
            continue
        # 过滤虚词、称谓尾缀和明显不适合口播的词，避免把“其实/的/老板”选成昵称核心。
        if candidate in _NICKNAME_SEGMENT_STOPWORDS or candidate in _RESPECTFUL_SUFFIXES:
            continue
        if "的" in candidate:
            continue
        if is_nickname_safety_downgraded(candidate):
            continue
        if _CHINESE_ONLY_RE.fullmatch(candidate) and len(candidate) < 2:
            continue
        if candidate == text and len(candidate) <= _SHORT_NICKNAME_MAX_CHARS:
            continue
        ranked.append((index, candidate))

    if not ranked:
        return []

    ordered: List[str] = []
    for _, candidate in sorted(
        ranked,
        key=lambda item: (_nickname_candidate_length(item[1]), item[0]),
        reverse=True,
    ):
        if candidate not in ordered:
            ordered.append(candidate)
    return ordered


def _build_long_nickname_core_candidates(nickname: str) -> List[str]:
    """为长昵称构建一组排序后的核心候选。

    候选来源会并行组合：
    - `的` 后半段；
    - 结构化切分片段；
    - jieba 分词片段；
    - 空白/连接符拆分片段；
    - ASCII 连续块；
    - 原始昵称兜底。

    最终统一打分、去重、排序，只保留前 3 个最适合口播的候选。
    """
    text = _strip_anchor_particles(nickname)
    if not text:
        return []

    ranked_candidates: Dict[str, Tuple[int, int]] = {}

    def _push(value: str, *, source: str, order: int) -> int:
        candidate = _clip_spoken_candidate(value)
        if not candidate:
            return order
        score = _nickname_candidate_score(candidate, raw=text, source=source)
        if score is None:
            return order
        previous = ranked_candidates.get(candidate)
        if previous is None or score > previous[0]:
            ranked_candidates[candidate] = (score, order)
        return order + 1

    order = 0

    # 先拿“XX的YY”里的后半段，很多用户昵称的核心信息会落在这里。
    if "的" in text:
        order = _push(text.rsplit("的", 1)[-1], source="part", order=order)

    # 结构化切分优先级最高，往往最贴近用户原始昵称的自然边界。
    for segment in _split_structured_nickname_tokens(text):
        order = _push(segment, source="structured", order=order)

    # jieba 是中文长昵称的重要补充来源，用来兜住结构化切分抓不到的自然词组。
    for segment in _build_jieba_long_nickname_core_candidates(text):
        order = _push(segment, source="jieba", order=order)

    # 再尝试从连接符、空格等明显分隔处抽取候选。
    parts = [part for part in re.split(r"[\s\-_+=/]+", text) if part]
    for part in reversed(parts):
        order = _push(part, source="part", order=order)

    # 最后补充 ASCII 连续块，兼容混合昵称里的英文主体。
    ascii_chunks = _ASCII_CHUNK_RE.findall(text)
    for chunk in reversed(ascii_chunks):
        order = _push(chunk, source="ascii_chunk", order=order)

    _push(text, source="raw", order=order)

    ordered_candidates = [
        candidate
        for candidate, _ in sorted(
            ranked_candidates.items(),
            key=lambda item: (item[1][0], -item[1][1], _nickname_candidate_length(item[0])),
            reverse=True,
        )
    ]
    return ordered_candidates[:3]


def _derive_anchor_core(nickname: str) -> str:
    """从原始昵称中提炼一个最适合作为称呼的核心片段。"""
    text = _strip_anchor_particles(nickname)
    if not text or _has_respectful_suffix(text):
        return text
    if _is_stable_ascii_nickname(text):
        return text
    if len(text) <= _SHORT_NICKNAME_MAX_CHARS and not _is_account_like_nickname(text):
        return text
    if _looks_like_real_name(text):
        return text

    # 对长昵称或不稳定昵称，优先尝试从候选池里挑一个自然核心。
    candidates = _build_long_nickname_core_candidates(text)
    if candidates:
        return candidates[0]

    if _is_account_like_nickname(text):
        return ""

    compact = _compact_nickname_text(text)
    return _clip_spoken_candidate(compact)


def _normalize_anchor_token(text: str) -> str:
    """把称呼或锚定片段压成统一比较键，便于做等值判断。"""
    return re.sub(r"\s+", "", str(text or "").strip()).lower()


def _build_summary_anchor(anchor_core: str, anchor_suffix: str) -> str:
    """根据昵称核心和尾缀，拼出一个适合展示/口播的完整称呼。"""
    core = str(anchor_core or "").strip()
    if not core:
        return anchor_suffix
    if _has_respectful_suffix(core):
        return core
    suffix = str(anchor_suffix or "").strip()
    if not _can_append_user_anchor_suffix(core, suffix):
        suffix = ""
    return f"{core}{suffix}"


def _build_summary_anchor_candidates(anchor_cores: List[str], anchor_suffix: str) -> List[str]:
    """把多个昵称核心批量转成完整称呼候选，并顺手去重。"""
    candidates: List[str] = []
    suffix = str(anchor_suffix or "").strip()
    for core in anchor_cores:
        anchor = _build_summary_anchor(core, suffix)
        if anchor and anchor not in candidates:
            candidates.append(anchor)
    return candidates


def _strip_anchor_suffix_from_candidate(anchor: str) -> str:
    """从完整称呼里剥掉尾缀，只保留核心部分。"""
    text = str(anchor or "").strip()
    for suffix in sorted(_ANCHOR_SUFFIXES, key=len, reverse=True):
        if text.endswith(suffix):
            core = text[: -len(suffix)].strip()
            if core:
                return core
    return text


def _pick_summary_anchor(
    *,
    candidates: List[str],
    preferred_suffix: str = "",
    fallback_anchor: str,
) -> str:
    """从候选称呼里挑一个最符合当前上下文的展示称呼。

    如果外层已经带入了偏好的尾缀，例如句首原本是“简单老板”，
    这里会优先挑出同尾缀候选，尽量保持回复语气的一致性。
    """
    suffix = str(preferred_suffix or "").strip()
    if suffix:
        for candidate in candidates:
            if candidate.endswith(suffix):
                return candidate
        for candidate in candidates:
            core = _strip_anchor_suffix_from_candidate(candidate)
            preferred = _build_summary_anchor(core, suffix)
            if preferred and preferred.endswith(suffix):
                return preferred
    if candidates:
        return candidates[0]
    return fallback_anchor


def _match_leading_anchor(text: str) -> Optional[Tuple[int, int, str, str, str]]:
    """尝试识别句首是否已经存在一个称呼锚定。

    返回值包含：
    - 命中的起止位置；
    - 基础核心 `base`；
    - 尾缀 `suffix`；
    - 原文里的完整称呼 `spoken_anchor`。

    这里会额外过滤掉太长、太短、明显不像称呼核心的片段，
    避免把普通正文误判成“用户锚定”。
    """
    match = _LEADING_ANCHOR_RE.match(text)
    if not match:
        return None
    base = str(match.group("base") or "")
    suffix = str(match.group("suffix") or "")
    if not suffix:
        if base in _ANCHOR_SUFFIXES:
            pass
        elif _ASCII_CHUNK_RE.fullmatch(base):
            pass
        elif len(base) > _SHORT_NICKNAME_MAX_CHARS:
            return None
        elif len(base) < 2:
            return None
    start = match.start("base")
    end = match.end("suffix") if suffix else match.end("base")
    spoken_anchor = text[start:end]
    return start, end, base, suffix, spoken_anchor


def _starts_with_anchor_token(text: str, token: str) -> bool:
    """判断文本是否以某个完整称呼起手，并校验后面是否接了合理边界。"""
    prefix = str(token or "").strip()
    if not prefix or not text.startswith(prefix):
        return False
    if len(text) == len(prefix):
        return True
    next_text = text[len(prefix):]
    if next_text[:1] in _ANCHOR_BOUNDARY_CHARS:
        return True
    return any(next_text.startswith(boundary) for boundary in _ANCHOR_BOUNDARY_PREFIXES)


def ensure_reply_terminal_punctuation(reply: str) -> str:
    """为回复补齐句末标点，避免话术收尾悬空。"""
    text = str(reply or "").strip()
    if not text:
        return ""

    core = text
    trailing_closers: List[str] = []
    while core and core[-1] in _TRAILING_CLOSER_CHARS:
        trailing_closers.append(core[-1])
        core = core[:-1].rstrip()

    if not core:
        return text

    while core and core[-1] in _TRAILING_PAUSE_CHARS:
        core = core[:-1].rstrip()

    if not core:
        return text

    if _TERMINAL_SENTENCE_RE.search(core):
        return core + "".join(reversed(trailing_closers))

    suffix = "".join(reversed(trailing_closers))
    if _QUESTION_TAIL_RE.search(core) or _CHOICE_QUESTION_RE.search(core):
        return f"{core}？{suffix}"
    return f"{core}。{suffix}"


def _empty_nickname_profile(
    *,
    generic_anchor: str,
    nickname_source: str,
    safety_downgraded: bool,
    recent_anchor_suffixes: Optional[List[str]] = None,
) -> Dict[str, object]:
    """构造一个“不可安全口播昵称”场景下的空画像。

    这类画像会强制把系统带回“只允许通用称呼/问题锚定”的安全分支，
    避免后续逻辑误把危险昵称再次放回 prompt 或回复里。
    """
    return {
        "user_nick_name": "",
        "anchor_core": "",
        "anchor_suffix": generic_anchor,
        "preferred_anchor": generic_anchor,
        "preferred_user_anchor": generic_anchor,
        "prompt_preferred_user_anchor_candidate": "",
        "respectful_full_anchor": generic_anchor,
        "summary_anchor": generic_anchor,
        "summary_anchor_candidates": [generic_anchor],
        "summary_core_candidates": [],
        "generic_anchor": generic_anchor,
        "has_explicit_title": False,
        "use_generic_only": True,
        "nickname_length": 0,
        "nickname_summary_required": False,
        "nickname_summary_max_chars": _NICKNAME_SUMMARY_MAX_CHARS,
        "nickname_source": nickname_source,
        "safety_downgraded": safety_downgraded,
        "is_real_name": False,
        "safe_to_speak_nickname": False,
        "must_use_user_anchor": False,
        "must_not_speak_raw_nickname": safety_downgraded,
        "recent_anchor_suffixes": recent_anchor_suffixes or [],
    }


def is_nickname_safety_control_downgraded(nickname_safety_control: Optional[Dict[str, Any]]) -> bool:
    """判断口播昵称控制结果是否要求退回通用称呼。"""
    if not isinstance(nickname_safety_control, dict):
        return False
    live_nickname = str(nickname_safety_control.get("live_nickname") or "").strip()
    return bool(nickname_safety_control.get("use_generic_only")) or live_nickname == _BOSS_ANCHOR_SUFFIX


def _nickname_safety_control_allows_anchor(nickname_safety_control: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(nickname_safety_control, dict):
        return False
    live_nickname = str(nickname_safety_control.get("live_nickname") or "").strip()
    return bool(live_nickname) and not bool(nickname_safety_control.get("use_generic_only"))


def apply_nickname_safety_control_to_profile(
    profile: Dict[str, object],
    nickname_safety_control: Optional[Dict[str, Any]],
) -> Dict[str, object]:
    """把已生成的直播称呼合并到画像中，供 prompt 和回复后处理共用。"""
    merged = dict(profile or {})
    if is_nickname_safety_control_downgraded(nickname_safety_control):
        generic_anchor = _BOSS_ANCHOR_SUFFIX
        merged.update(
            {
                "user_nick_name": "",
                "anchor_core": "",
                "anchor_suffix": generic_anchor,
                "preferred_anchor": generic_anchor,
                "preferred_user_anchor": generic_anchor,
                "prompt_preferred_user_anchor_candidate": "",
                "respectful_full_anchor": generic_anchor,
                "summary_anchor": generic_anchor,
                "summary_anchor_candidates": [generic_anchor],
                "summary_core_candidates": [],
                "generic_anchor": generic_anchor,
                "use_generic_only": True,
                "nickname_summary_required": False,
                "safety_downgraded": True,
                "safe_to_speak_nickname": False,
                "must_use_user_anchor": False,
                "must_not_speak_raw_nickname": True,
            }
        )
        return merged

    live_nickname = ""
    if isinstance(nickname_safety_control, dict):
        live_nickname = str(nickname_safety_control.get("live_nickname") or "").strip()
    if live_nickname and _nickname_safety_control_allows_anchor(nickname_safety_control):
        merged.update(
            {
                "anchor_core": live_nickname,
                "anchor_suffix": "",
                "preferred_anchor": live_nickname,
                "preferred_user_anchor": live_nickname,
                "prompt_preferred_user_anchor_candidate": live_nickname,
                "respectful_full_anchor": live_nickname,
                "summary_anchor": live_nickname,
                "summary_anchor_candidates": [live_nickname],
                "summary_core_candidates": [live_nickname],
                "use_generic_only": False,
                "safe_to_speak_nickname": True,
                "must_use_user_anchor": True,
                "must_not_speak_raw_nickname": False,
            }
        )
        return merged

    if nickname_safety_control is None and _is_prompt_safe_anchor_candidate(merged):
        merged["prompt_preferred_user_anchor_candidate"] = str(
            merged.get("preferred_user_anchor") or ""
        ).strip()
    else:
        merged["prompt_preferred_user_anchor_candidate"] = ""
    return merged


def _select_visible_anchor(profile: Dict[str, object], *, preferred_suffix: str = "") -> str:
    """从昵称画像里选出当前最适合展示给用户看的称呼。"""
    generic_anchor = str(profile.get("generic_anchor") or "老板")
    if bool(profile.get("use_generic_only")):
        return generic_anchor
    preferred_anchor = str(profile.get("preferred_anchor") or "").strip()
    if preferred_anchor:
        return preferred_anchor
    summary_anchor = str(profile.get("summary_anchor") or "").strip()
    summary_anchor_candidates = [
        str(item).strip()
        for item in profile.get("summary_anchor_candidates", [])
        if str(item).strip()
    ]
    return _pick_summary_anchor(
        candidates=summary_anchor_candidates,
        preferred_suffix=preferred_suffix,
        fallback_anchor=summary_anchor or generic_anchor,
    )


def _prefix_reply_with_anchor(reply: str, anchor: str) -> str:
    """给回复前面补一个称呼锚定，并处理逗号等边界细节。"""
    text = str(reply or "").strip()
    anchor_text = str(anchor or "").strip()
    if not text or not anchor_text:
        return text
    if _starts_with_anchor_token(text, anchor_text):
        return text
    if text[:1] in _ANCHOR_BOUNDARY_CHARS:
        return f"{anchor_text}{text}"
    return f"{anchor_text}，{text}"


def _unsafe_nickname_tokens(nickname: str) -> List[str]:
    """生成危险昵称的可见变体，用于兜底清理模型可能复述出的原文。"""
    raw = str(nickname or "").strip()
    compact = re.sub(r"\s+", "", raw)
    alnum = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff]+", "", raw)
    risk_text = _normalize_nickname_risk_text(raw)
    tokens: List[str] = []
    for token in (raw, compact, alnum, risk_text):
        if token and token not in tokens:
            tokens.append(token)
    return tokens


def _merge_anchor_tail_pause(pause: str, remaining: str) -> str:
    """把称呼后的停顿符和后半句重新拼接，避免出现重复逗号或缺逗号。"""
    if not pause:
        if remaining and remaining[:1] not in _ANCHOR_BOUNDARY_CHARS:
            return f"，{remaining}"
        return remaining
    if remaining and remaining[:1] in _ANCHOR_BOUNDARY_CHARS:
        return f"{pause}{remaining.lstrip(_ANCHOR_BOUNDARY_CHARS)}"
    return f"{pause}{remaining}"


def _rewrite_question_only_prefix_to_second_person(text: str) -> str:
    """把 3.2 的“纯问题锚定短语”改写成第二人称承接。

    注意这里只处理句首短语本身，不判断前面有没有用户锚定。
    “是否允许改写”交给外层函数做，避免把未锚定昵称时本来合法的“有人说/有人问”误伤。
    """
    raw = str(text or "")
    stripped = raw.lstrip()
    if not stripped:
        return raw
    leading_space_len = len(raw) - len(stripped)
    for prefix, replacement in _QUESTION_ONLY_PREFIX_REWRITES:
        if stripped.startswith(prefix):
            return f"{raw[:leading_space_len]}{replacement}{stripped[len(prefix):]}"
    return raw


def _starts_with_question_only_prefix(text: str) -> bool:
    """判断原文是否本来就是 3.2 的“纯问题锚定”开头。

    这一步专门用于区分两种情况：
    1. 模型已经输出了合法的纯问题锚定，例如“有人说价格这块……”
       这时即使我们手里拿到了 user_nick_name，也不应该强行再补一个用户称呼，
       否则会把本来合法的“纯问题锚定”改坏成“<用户称呼>，有人说……”。
    2. 模型已经明确写出了用户称呼，例如“funk朋友，有人想了解……”
       这种才应该继续走后面的冲突改写逻辑。
    """
    stripped = str(text or "").lstrip()
    if not stripped:
        return False
    return any(stripped.startswith(prefix) for prefix, _ in _QUESTION_ONLY_PREFIX_REWRITES)


def _starts_with_plain_body_safe_prefix(text: str) -> bool:
    """判断回复是否以允许直接进入正文的安全开头起手。

    这些前缀不是“用户锚定”，只是常见的正文承接方式，例如：
    - “您这个问题我给您展开说一下”
    - “这个问题我先给您解释一下”
    - “价格这块目前是有活动的”

    这类开头本身是合法的正文表达。既然产品侧已经明确允许“纯正文直出”，
    后处理就不应该再为了补昵称而把它们改成“<用户称呼>，这个问题……”。
    """
    stripped = str(text or "").lstrip()
    if not stripped:
        return False
    return any(stripped.startswith(prefix) for prefix in _PLAIN_BODY_SAFE_PREFIXES)


def _match_anchor_before_first_comma(
    text: str,
    anchor: str,
) -> Optional[Tuple[str, str, str]]:
    """尝试识别“<用户锚定>，<问题锚定>...”这种常见口播结构。

    模型很多时候会先完整叫一遍用户称呼，再用逗号起下一小句：
    例如“funk朋友，有人想了解楼层这块……”
    这类文本不一定满足“整个字符串直接以 preferred_visible_anchor 精确起手后立刻接边界”的理想路径，
    但逗号前半段依然已经具备明显的用户锚定含义。

    这里的做法是：
    1. 只看首个逗号之前的片段，避免误把后文普通名词当成称呼；
    2. 同时比较“完整称呼”和“去掉称呼尾缀后的核心”，提高对
       “小肉肉家人 / 小肉肉朋友 / 小肉肉”这类变体的容忍度；
    3. 只返回结构化切片，不在这里直接改文案，方便外层继续判断后半句是否真的是问题锚定短语。
    """
    raw = str(text or "")
    anchor_text = str(anchor or "").strip()
    if not raw or not anchor_text:
        return None

    comma_index = -1
    for idx, char in enumerate(raw):
        if char in "，,":
            comma_index = idx
            break
    if comma_index < 0:
        return None

    leading_segment = raw[:comma_index]
    pause_end = comma_index + 1
    while pause_end < len(raw) and raw[pause_end] in " \t":
        pause_end += 1
    pause = raw[comma_index:pause_end]
    rest = raw[pause_end:]

    segment_norm = _normalize_anchor_token(leading_segment)
    anchor_norm = _normalize_anchor_token(anchor_text)
    if not segment_norm or not anchor_norm:
        return None

    segment_core_norm = _normalize_anchor_token(_strip_anchor_suffix_from_candidate(leading_segment))
    anchor_core_norm = _normalize_anchor_token(_strip_anchor_suffix_from_candidate(anchor_text))
    related_norms = {anchor_norm, anchor_core_norm}
    if segment_norm in related_norms or segment_core_norm in related_norms:
        return leading_segment, pause, rest
    return None


def _rewrite_question_only_prefix_after_leading_anchor(text: str, leading_anchor: str) -> str:
    """在“已锚定用户”的前提下，把后面的第三方问题锚定改成第二人称承接。

    例如：
    - `小肉肉朋友，有人在问总价这块...`
      -> `小肉肉，您问的总价这块...`
    - `funk朋友，有人想了解楼层这块...`
      -> `funk，您想了解的楼层这块...`
    """
    anchor = str(leading_anchor or "").strip()
    if not anchor:
        return text

    if _starts_with_anchor_token(text, anchor):
        # 理想路径：回复首句直接以“用户锚定词”开头。
        # 例如“funk朋友有人想了解楼层...”或“funk朋友，有人想了解楼层...”
        # 这时沿用现有的前缀识别逻辑，切出后半句后再判断是否命中 3.2 的纯问题锚定短语。
        tail = text[len(anchor):]
        pause_len = 0
        while pause_len < len(tail) and tail[pause_len] in f"{_ANCHOR_BOUNDARY_CHARS}、；;":
            pause_len += 1
        pause = tail[:pause_len]
        rest = tail[pause_len:]
        rewritten_rest = _rewrite_question_only_prefix_to_second_person(rest)
        if rewritten_rest == rest:
            return text
        return f"{anchor}{_merge_anchor_tail_pause(pause, rewritten_rest)}"

    # 回退路径：有些回复会写成“<用户锚定>，<问题锚定>...”，
    # 这时逗号前半段已经足够说明“用户已锚定”，但不一定能被上面的直接前缀匹配完全覆盖。
    # 只有逗号前半段和本轮可用 anchor 足够接近时，才允许把逗号后面的“有人说/有人想了解...”改成第二人称。
    comma_matched = _match_anchor_before_first_comma(text, anchor)
    if not comma_matched:
        return text

    leading_segment, pause, rest = comma_matched
    rewritten_rest = _rewrite_question_only_prefix_to_second_person(rest)
    if rewritten_rest == rest:
        return text
    return f"{leading_segment}{_merge_anchor_tail_pause(pause, rewritten_rest)}"


def _strip_redundant_anchor_suffix_after_leading_anchor(text: str, leading_anchor: str) -> str:
    """清理“迷糊朋友，老铁，...”这类双称呼，把第二个通用称呼吞掉。"""
    anchor = str(leading_anchor or "").strip()
    if not anchor or not _starts_with_anchor_token(text, anchor):
        return text

    # 句首已经是完整称呼时，顺手吃掉后面紧跟的第二个通用称呼。
    tail = text[len(anchor):]
    pause_len = 0
    while pause_len < len(tail) and tail[pause_len] in f"{_ANCHOR_BOUNDARY_CHARS}、；;":
        pause_len += 1
    pause = tail[:pause_len]
    rest = tail[pause_len:]

    for suffix in sorted(_ANCHOR_SUFFIXES, key=len, reverse=True):
        if _starts_with_anchor_token(rest, suffix):
            return f"{anchor}{_merge_anchor_tail_pause(pause, rest[len(suffix):])}"
    return text


def _finalize_reply_user_anchor(reply: str, *leading_anchor_candidates: str) -> str:
    """对回复做最终的称呼收口处理。

    这里会统一执行三件事：
    1. 以候选称呼池为参照，去掉句首后面紧跟的重复通用称呼；
    2. 若已经识别出用户锚定，再把后面的“有人说/有人在问”改成第二人称；
    3. 最后补齐句末标点，保证输出是一个可直接展示的成品句子。
    """
    text = str(reply or "").strip()
    if not text:
        return ""

    # 候选按长度倒序处理，优先命中“迷糊朋友”而不是更短的“朋友”。
    normalized = text
    seen: set[str] = set()
    ordered_candidates = sorted(
        (str(candidate or "").strip() for candidate in leading_anchor_candidates if str(candidate or "").strip()),
        key=len,
        reverse=True,
    )
    for candidate in ordered_candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        normalized = _strip_redundant_anchor_suffix_after_leading_anchor(normalized, candidate)
        normalized = _rewrite_question_only_prefix_after_leading_anchor(normalized, candidate)
    return ensure_reply_terminal_punctuation(normalized)


def _strip_duplicate_anchor_after_unsafe_replacement(tail: str) -> str:
    """危险昵称被替换后，顺手去掉模型补上的第二个通用称呼。"""
    text = str(tail or "")
    pause_len = 0
    while pause_len < len(text) and text[pause_len] in f"{_ANCHOR_BOUNDARY_CHARS}、；;":
        pause_len += 1
    pause = text[:pause_len]
    rest = text[pause_len:]
    for anchor in _ANCHOR_SUFFIXES:
        if _starts_with_anchor_token(rest, anchor):
            return _merge_anchor_tail_pause(pause, rest[len(anchor):])
    return text


def _replace_unsafe_anchor_token(text: str, unsafe_token: str, generic_anchor: str) -> str:
    """把回复里的危险昵称片段整体替换成安全通用称呼。

    关键点是既要替换原词，也要尽量吞掉后面模型可能拼接的称呼尾缀，
    否则容易留下“朋友老板”“老板老板”这类脏结果。
    """
    replacement = str(generic_anchor or "老板").strip() or "老板"
    token = str(unsafe_token or "").strip()
    if not text or not token:
        return text

    # 先处理句首完整锚定，避免“危险昵称 + 老板”只被替换出“朋友老板”。
    for suffix in sorted(_RESPECTFUL_SUFFIXES, key=len, reverse=True):
        leading_token = f"{token}{suffix}"
        if _starts_with_anchor_token(text, leading_token):
            tail = _strip_duplicate_anchor_after_unsafe_replacement(text[len(leading_token):])
            return f"{replacement}{tail}"
    if _starts_with_anchor_token(text, token):
        tail = _strip_duplicate_anchor_after_unsafe_replacement(text[len(token):])
        return f"{replacement}{tail}"

    # 非句首复述也要清理，仍然优先吞掉尾缀，避免留下“朋友老板”。
    replaced = text
    for suffix in sorted(_RESPECTFUL_SUFFIXES, key=len, reverse=True):
        replaced = replaced.replace(f"{token}{suffix}", replacement)
    return replaced.replace(token, replacement)


def _replace_unsafe_nickname_anchor(text: str, unsafe_candidate: str, generic_anchor: str) -> str:
    """遍历危险昵称的多种可见变体，逐个清理回复中的不安全称呼。"""
    replaced = text
    for token in _unsafe_nickname_tokens(unsafe_candidate):
        replaced = _replace_unsafe_anchor_token(replaced, token, generic_anchor)
    return replaced


def _resolve_unsafe_nickname_candidates(
    user_nick_name: str,
    current_question: str = "",
    conversation_messages: Optional[List[Dict[str, Any]]] = None,
) -> List[str]:
    """收集危险昵称的原始写法和清洗写法，供回复后处理兜底替换。"""
    candidates: List[str] = []

    def _push(value: str) -> None:
        text = str(value or "").strip()
        if text and text not in candidates:
            candidates.append(text)

    _push(user_nick_name)
    _push(_extract_raw_nickname_from_current_question(current_question))
    _push(_extract_raw_nickname_from_current_question(_extract_latest_user_text_from_messages(conversation_messages)))
    _push(resolve_user_nick_name(user_nick_name, current_question))
    return candidates


def build_user_nickname_profile(
    user_nick_name: str,
    current_question: str = "",
    conversation_messages: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, object]:
    """生成称呼锚定画像，供 Prompt 注入和回复后处理共用。

    这个画像会回答几类关键问题：
    1. 原始昵称是否安全、是否允许直接口播；
    2. 该保留原昵称、还是提炼一个更自然的简称；
    3. 当前推荐的展示称呼是什么；
    4. 是否只能退回“老板”等通用称呼；
    5. 为了兼容历史轮次，最近已经用过哪些尾缀。

    下游 Prompt 和 `normalize_reply_user_anchor` 都依赖这份画像做统一判断，
    这样可以避免“模型规则”和“代码兜底”口径不一致。
    """
    raw_param = sanitize_user_nick_name(user_nick_name)
    nickname_source = "param" if raw_param else "current_question"
    recent_anchor_suffixes = extract_recent_anchor_suffixes(conversation_messages)
    # user_nick_name 优先；为空时才回退解析“昵称:评论内容”。
    fallback_question = current_question or _extract_latest_user_text_from_messages(conversation_messages)
    raw = raw_param or extract_nickname_from_current_question(fallback_question)
    generic_anchor = choose_anchor_suffix(recent_anchor_suffixes)
    if not raw:
        return _empty_nickname_profile(
            generic_anchor=generic_anchor,
            nickname_source="none",
            safety_downgraded=False,
            recent_anchor_suffixes=recent_anchor_suffixes,
        )

    if is_nickname_safety_downgraded(raw):
        # 命中安全降级时不把原昵称作为可口播字段暴露给模型。
        return _empty_nickname_profile(
            generic_anchor=_BOSS_ANCHOR_SUFFIX,
            nickname_source=nickname_source,
            safety_downgraded=True,
            recent_anchor_suffixes=recent_anchor_suffixes,
        )

    has_explicit_title = _has_respectful_suffix(raw)
    is_real_name = _looks_like_real_name(raw)
    stable_ascii_anchor = _is_stable_ascii_nickname(raw)
    keep_raw_anchor = has_explicit_title or is_real_name or stable_ascii_anchor
    nickname_length = len(raw)
    anchor_core = raw if keep_raw_anchor else _derive_anchor_core(raw)
    if not keep_raw_anchor and not anchor_core:
        return _empty_nickname_profile(
            generic_anchor=generic_anchor,
            nickname_source=nickname_source,
            safety_downgraded=False,
            recent_anchor_suffixes=recent_anchor_suffixes,
        )

    # 只有“长昵称”或“简称和原昵称明显不同”时，才需要把摘要候选池显式算出来。
    nickname_summary_required = (
        not keep_raw_anchor
        and (
            nickname_length > _SHORT_NICKNAME_MAX_CHARS
            or _compact_nickname_text(anchor_core) != _compact_nickname_text(raw)
        )
    )
    summary_core_candidates = (
        _build_long_nickname_core_candidates(raw)
        if nickname_summary_required
        else []
    )
    if nickname_summary_required and not summary_core_candidates and anchor_core:
        summary_core_candidates = [anchor_core]
    if nickname_summary_required and not summary_core_candidates:
        return _empty_nickname_profile(
            generic_anchor=generic_anchor,
            nickname_source=nickname_source,
            safety_downgraded=False,
            recent_anchor_suffixes=recent_anchor_suffixes,
        )

    # `summary_core` 是后续最常用的简称核心；如果没有候选池，就退回到 anchor_core / raw。
    summary_core = summary_core_candidates[0] if summary_core_candidates else (anchor_core or raw)
    user_anchor_suffix = ""
    if not (stable_ascii_anchor or has_explicit_title):
        user_anchor_suffix = choose_user_anchor_suffix(summary_core, recent_anchor_suffixes)

    if stable_ascii_anchor or has_explicit_title or is_real_name:
        respectful_full_anchor = raw
    else:
        respectful_full_anchor = _build_summary_anchor(raw, user_anchor_suffix)

    # 昵称核心稳定，尾缀可随机为空；长昵称使用已裁剪出的自然核心。
    preferred_anchor = "" if nickname_summary_required else respectful_full_anchor
    if keep_raw_anchor:
        preferred_anchor = raw

    # 对长昵称，`preferred_anchor` 最终落在“摘要称呼”而不是原串全称，
    # 这样 Prompt 与后处理都会优先使用更自然的口播版本。
    summary_anchor = _build_summary_anchor(summary_core, user_anchor_suffix)
    summary_anchor_candidates = (
        _build_summary_anchor_candidates(summary_core_candidates, user_anchor_suffix)
        if nickname_summary_required
        else [preferred_anchor or respectful_full_anchor or summary_anchor]
    )
    if nickname_summary_required:
        preferred_anchor = summary_anchor

    profile = {
        "user_nick_name": raw,
        "anchor_core": summary_core if nickname_summary_required else (anchor_core or raw),
        "anchor_suffix": user_anchor_suffix,
        "preferred_anchor": preferred_anchor,
        "preferred_user_anchor": preferred_anchor,
        "prompt_preferred_user_anchor_candidate": "",
        "respectful_full_anchor": respectful_full_anchor,
        "summary_anchor": summary_anchor,
        "summary_anchor_candidates": summary_anchor_candidates,
        "summary_core_candidates": summary_core_candidates,
        "generic_anchor": generic_anchor,
        "has_explicit_title": has_explicit_title,
        "use_generic_only": False,
        "nickname_length": nickname_length,
        "nickname_summary_required": nickname_summary_required,
        "nickname_summary_max_chars": _NICKNAME_SUMMARY_MAX_CHARS,
        "nickname_source": nickname_source,
        "safety_downgraded": False,
        "is_real_name": is_real_name,
        "safe_to_speak_nickname": True,
        "must_use_user_anchor": bool(preferred_anchor),
        "must_not_speak_raw_nickname": False,
        "recent_anchor_suffixes": recent_anchor_suffixes,
    }
    return apply_nickname_safety_control_to_profile(profile, None)


def normalize_reply_user_anchor(
    reply: str,
    user_nick_name: str,
    current_question: str = "",
    conversation_messages: Optional[List[Dict[str, Any]]] = None,
    nickname_safety_control: Optional[Dict[str, Any]] = None,
) -> str:
    """把模型原始回复修正成符合称呼规则的最终文案。

    这个函数是整条链路的最后一道口子，核心职责包括：
    1. 用昵称画像判断本轮到底能不能安全叫昵称；
    2. 修正“用户/用户老板”这类泛占位称呼；
    3. 修正危险昵称、错误昵称、过长昵称和双称呼；
    4. 只在“正文里已经显式锚定用户”时，把“有人说/有人在问”改成第二人称；
    5. 尊重当前产品规则，允许纯正文直出，不再强行补用户锚定；
    6. 最终补齐句末标点，输出可直接落库/展示的 reply。
    """
    text = str(reply or "").strip()
    if not text:
        return ""

    profile = build_user_nickname_profile(
        user_nick_name,
        current_question=current_question,
        conversation_messages=conversation_messages,
    )
    profile = apply_nickname_safety_control_to_profile(profile, nickname_safety_control)
    generic_anchor = str(profile.get("generic_anchor") or "老板")
    preferred_visible_anchor = _select_visible_anchor(profile)
    use_generic_only = bool(profile.get("use_generic_only"))
    if bool(profile.get("safety_downgraded")):
        # 后处理兜底：即使模型输出了危险昵称，也整体替换“危险昵称 + 称呼尾缀”。
        for unsafe_candidate in _resolve_unsafe_nickname_candidates(
            user_nick_name,
            current_question=current_question,
            conversation_messages=conversation_messages,
        ):
            text = _replace_unsafe_nickname_anchor(text, unsafe_candidate, generic_anchor)

    # 模型如果直接用了“用户/用户老板”这种占位称呼，优先替换成真实可用称呼。
    if _GENERIC_USER_PREFIX_RE.match(text):
        replacement_anchor = generic_anchor if use_generic_only else preferred_visible_anchor
        return _finalize_reply_user_anchor(
            _GENERIC_USER_PREFIX_RE.sub(replacement_anchor, text, count=1),
            replacement_anchor,
        )

    # 安全降级场景下，只要句首已经是问题锚定或通用称呼，就不再尝试恢复原昵称。
    if use_generic_only and _SAFE_SOURCE_PREFIX_RE.match(text):
        return _finalize_reply_user_anchor(text, generic_anchor)

    raw_nickname = str(profile.get("user_nick_name") or "")
    anchor_core = str(profile.get("anchor_core") or "")
    respectful_full_anchor = str(profile.get("respectful_full_anchor") or preferred_visible_anchor or generic_anchor)
    summary_anchor = str(profile.get("summary_anchor") or generic_anchor)
    summary_anchor_candidates = [
        str(item).strip()
        for item in profile.get("summary_anchor_candidates", [])
        if str(item).strip()
    ]
    has_explicit_title = bool(profile.get("has_explicit_title"))
    nickname_summary_required = bool(profile.get("nickname_summary_required"))
    summary_fallback_anchor = summary_anchor if summary_anchor else generic_anchor
    if not summary_anchor_candidates and summary_anchor:
        summary_anchor_candidates = [summary_anchor]

    # 把“当前轮可能合法出现的称呼形式”都收进候选池，供最终收口函数统一去重和改写。
    leading_anchor_candidates = (
        preferred_visible_anchor,
        respectful_full_anchor,
        summary_anchor,
        generic_anchor,
        raw_nickname,
        anchor_core,
        *summary_anchor_candidates,
    )

    if not use_generic_only and _starts_with_anchor_token(text, preferred_visible_anchor):
        return _finalize_reply_user_anchor(text, *leading_anchor_candidates)

    if not use_generic_only and _SAFE_SOURCE_PREFIX_RE.match(text):
        # 如果原文一开始就是“有人说/有人在问/有人想了解”这类纯问题锚定，
        # 说明模型本轮选择的是“只锚定问题”而不是“先锚定用户再锚定问题”。
        # 这类开头本身是允许的，不应因为我们手里有昵称元数据，就额外补一个用户称呼到最前面。
        # 否则会把合法句式改坏成“<用户称呼>，有人说……”，反而制造新的冲突。
        if _starts_with_question_only_prefix(text) or _starts_with_plain_body_safe_prefix(text):
            return _finalize_reply_user_anchor(text, *leading_anchor_candidates)
        # 像“老板/朋友/家人”这类显式称呼仍然继续往后走，
        # 交给后面的锚定替换逻辑判断是否需要纠正成当前轮更合适的称呼。

    matched_anchor = _match_leading_anchor(text)

    if use_generic_only:
        if not matched_anchor:
            # 允许正文直接起手；当句首并没有任何称呼锚定时，不再强行补“老板/朋友”。
            return _finalize_reply_user_anchor(text, generic_anchor)
        start, end, _, _, _ = matched_anchor
        return _finalize_reply_user_anchor(f"{text[:start]}{generic_anchor}{text[end:]}", generic_anchor)

    # 句首直接复述了原昵称时，优先替换成当前轮最自然的合法称呼版本。
    if raw_nickname and _starts_with_anchor_token(text, raw_nickname):
        if has_explicit_title:
            return _finalize_reply_user_anchor(text, *leading_anchor_candidates)
        replacement = (
            _pick_summary_anchor(
                candidates=summary_anchor_candidates,
                fallback_anchor=summary_fallback_anchor,
            )
            if nickname_summary_required
            else respectful_full_anchor
        )
        return _finalize_reply_user_anchor(
            f"{replacement}{text[len(raw_nickname):]}",
            replacement,
            *leading_anchor_candidates,
        )

    if anchor_core and anchor_core != raw_nickname and _starts_with_anchor_token(text, anchor_core):
        replacement = _pick_summary_anchor(
            candidates=summary_anchor_candidates,
            fallback_anchor=summary_fallback_anchor,
        )
        return _finalize_reply_user_anchor(
            f"{replacement}{text[len(anchor_core):]}",
            replacement,
            *leading_anchor_candidates,
        )

    if not matched_anchor:
        # 用户已经明确允许“纯正文直出”，所以当句首根本没有昵称锚定时，
        # 这里只补句末标点和必要的轻量修正，不再额外塞一个用户称呼到前面。
        return _finalize_reply_user_anchor(text, *leading_anchor_candidates)

    # 下面这段处理“句首确实有称呼，但它可能是错的、旧的、过长的、尾缀不自然的”情况。
    start, end, base, suffix, spoken_anchor = matched_anchor

    base_norm = _normalize_anchor_token(base)
    spoken_norm = _normalize_anchor_token(spoken_anchor)
    raw_norm = _normalize_anchor_token(raw_nickname)
    anchor_core_norm = _normalize_anchor_token(anchor_core)
    respectful_full_norm = _normalize_anchor_token(respectful_full_anchor)
    summary_anchor_norms = {
        _normalize_anchor_token(candidate)
        for candidate in summary_anchor_candidates
        if candidate
    }
    if summary_anchor:
        summary_anchor_norms.add(_normalize_anchor_token(summary_anchor))

    if spoken_norm in {respectful_full_norm, *summary_anchor_norms}:
        return _finalize_reply_user_anchor(text, spoken_anchor, *leading_anchor_candidates)

    # 原文句首如果和原昵称/简称核心一致，就重写成当前轮更合适的展示版本。
    if raw_norm and base_norm == raw_norm:
        replacement = (
            _pick_summary_anchor(
                candidates=summary_anchor_candidates,
                preferred_suffix=suffix,
                fallback_anchor=summary_fallback_anchor,
            )
            if nickname_summary_required
            else respectful_full_anchor
        )
        return _finalize_reply_user_anchor(
            f"{text[:start]}{replacement}{text[end:]}",
            replacement,
            *leading_anchor_candidates,
        )

    if anchor_core_norm and base_norm == anchor_core_norm:
        replacement = _pick_summary_anchor(
            candidates=summary_anchor_candidates,
            preferred_suffix=suffix,
            fallback_anchor=summary_fallback_anchor,
        )
        return _finalize_reply_user_anchor(
            f"{text[:start]}{replacement}{text[end:]}",
            replacement,
            *leading_anchor_candidates,
        )

    replacement = raw_nickname if has_explicit_title else respectful_full_anchor
    if nickname_summary_required:
        replacement = _pick_summary_anchor(
            candidates=summary_anchor_candidates,
            preferred_suffix=suffix,
            fallback_anchor=summary_fallback_anchor,
        )
    return _finalize_reply_user_anchor(
        f"{text[:start]}{replacement}{text[end:]}",
        replacement,
        *leading_anchor_candidates,
    )


def normalize_reply_live_nickname(
    reply: str,
    user_nick_name: str,
    current_question: str = "",
    conversation_messages: Optional[List[Dict[str, Any]]] = None,
    nickname_safety_control: Optional[Dict[str, Any]] = None,
) -> str:
    """按已生成的直播称呼收口回复，不再生成或读取昵称画像候选。"""
    text = str(reply or "").strip()
    if not text:
        return ""

    control = nickname_safety_control if isinstance(nickname_safety_control, dict) else {}
    live_nickname = str(control.get("live_nickname") or "").strip()
    if not live_nickname:
        return ensure_reply_terminal_punctuation(text)

    generic_anchor = _BOSS_ANCHOR_SUFFIX
    use_generic_only = bool(control.get("use_generic_only")) or live_nickname == generic_anchor
    raw_nickname = resolve_user_nick_name(user_nick_name, current_question)
    if is_nickname_safety_downgraded(raw_nickname):
        for unsafe_candidate in _resolve_unsafe_nickname_candidates(
            user_nick_name,
            current_question=current_question,
            conversation_messages=conversation_messages,
        ):
            text = _replace_unsafe_nickname_anchor(text, unsafe_candidate, generic_anchor)

    target_anchor = generic_anchor if use_generic_only else live_nickname
    if not bool(control.get("inject_to_main_model")):
        suffix_pattern = "|".join(re.escape(suffix) for suffix in sorted(_RESPECTFUL_SUFFIXES, key=len, reverse=True))
        candidates = [target_anchor, raw_nickname, generic_anchor]
        for candidate in sorted({candidate for candidate in candidates if candidate}, key=len, reverse=True):
            leading_candidate_pattern = re.compile(
                rf"^\s*{re.escape(candidate)}(?:{suffix_pattern})?[，,:：\s]*"
            )
            if leading_candidate_pattern.match(text):
                text = leading_candidate_pattern.sub("", text, count=1)
                break
        return ensure_reply_terminal_punctuation(text)

    if _GENERIC_USER_PREFIX_RE.match(text):
        return _finalize_reply_user_anchor(
            _GENERIC_USER_PREFIX_RE.sub(target_anchor, text, count=1),
            target_anchor,
        )

    if raw_nickname and text.lstrip().startswith(raw_nickname):
        suffix_pattern = "|".join(re.escape(suffix) for suffix in sorted(_RESPECTFUL_SUFFIXES, key=len, reverse=True))
        leading_raw_pattern = re.compile(
            rf"^(?P<prefix>\s*){re.escape(raw_nickname)}(?:{suffix_pattern})?"
            rf"(?=(?:[，,:：\s,.。！？!?])|(?:在|想|问|您|这|对|要|看|先|还|啊|呀|呢|哈|好|说|聊|提|关注|了解|知道)|$)"
        )
        text = leading_raw_pattern.sub(rf"\g<prefix>{target_anchor}", text, count=1)

    if use_generic_only:
        matched_anchor = _match_leading_anchor(text)
        if matched_anchor:
            start, end, _, _, _ = matched_anchor
            text = f"{text[:start]}{generic_anchor}{text[end:]}"
        elif not _starts_with_anchor_token(text, generic_anchor):
            text = f"{generic_anchor}，{text.lstrip('，,:： ')}"
        return _finalize_reply_user_anchor(text, generic_anchor)

    for generic_candidate in _ANCHOR_SUFFIXES:
        if _starts_with_anchor_token(text, generic_candidate):
            text = f"{target_anchor}{text[len(generic_candidate):]}"
            break
    if not _starts_with_anchor_token(text, target_anchor):
        matched_anchor = _match_leading_anchor(text)
        if matched_anchor and matched_anchor[3]:
            start, end, _, _, _ = matched_anchor
            text = f"{text[:start]}{target_anchor}{text[end:]}"
        else:
            text = f"{target_anchor}，{text.lstrip('，,:： ')}"
    return _finalize_reply_user_anchor(text, target_anchor)


def apply_nick_name_to_user_messages(
    messages: List[Dict[str, str]],
    user_nick_name: str,
) -> List[Dict[str, str]]:
    """标准化消息结构（不注入昵称前缀）。

    说明：
    - 保留原始 user 文本，不再构造 `"{user_nick_name}:{content}"`；
    - 仅做 role/content 的基础字符串标准化，保持与历史调用点兼容。
    """
    if not messages:
        return messages

    # 保留参数以兼容既有调用签名；当前逻辑不再使用昵称拼接文本。
    _ = str(user_nick_name or "").strip()
    rewritten: List[Dict[str, str]] = []
    for item in messages:
        role = str(item.get("role") or "").strip().lower()
        content = str(item.get("content") or "").strip()
        rewritten.append({"role": role, "content": content})
    return rewritten


__all__ = [
    "fix_user_nickname",
    "sanitize_user_nick_name",
    "is_emoji_only_comment",
    "is_nickname_safety_downgraded",
    "is_nickname_account_like",
    "extract_nickname_from_current_question",
    "extract_recent_anchor_suffixes",
    "choose_anchor_suffix",
    "resolve_user_nick_name",
    "build_user_nickname_profile",
    "apply_nickname_safety_control_to_profile",
    "is_nickname_safety_control_downgraded",
    "ensure_reply_terminal_punctuation",
    "normalize_reply_user_anchor",
    "normalize_reply_live_nickname",
    "apply_nick_name_to_user_messages",
]
