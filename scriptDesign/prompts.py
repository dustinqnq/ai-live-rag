"""所有生成阶段使用的提示词常量和模板选择逻辑。

模板 JSON 是参考语料库，而不是可执行配置。
提示词同时携带模板选择元数据，便于诊断信息追踪影响各生成模块的来源类别。
"""

from __future__ import annotations

import json
import hashlib
import re
from functools import lru_cache
from pathlib import Path


__all__ = [
    "GOODS_ANALYSIS_SYSTEM_PROMPT",
    "SERIES_SELLING_POINTS_SUMMARY_PROMPT",
    "build_goods_analysis_prompt",
    "build_goods_analysis_prompt_metadata",
    "build_transition_welfare_selection_prompt",
    "build_transition_welfare_selection_prompt_metadata",
    "build_location_mapping_prompt",
    "build_location_mapping_prompt_metadata",
    "build_script_design_prompt_with_metadata",
    "filter_goods_analysis_summary",
]


_TEMPLATE_JSON_PATH = Path(__file__).with_name("template.json")
_TEMPLATE_XFZ_JSON_PATH = Path(__file__).with_name("template_xfz.json")
_OPENING_TEMPLATE_MODULE_MAP = {
    "开场": ["开场"],
}
_TRANSITION_PRIMARY_TEMPLATE_CATEGORY = "承接语"
_TRANSITION_FALLBACK_TEMPLATE_CATEGORY = "兜底承接语"
_TRANSITION_TEMPLATE_MODULE_MAP = {
    "承接语": [_TRANSITION_PRIMARY_TEMPLATE_CATEGORY],
    "兜底承接语": [_TRANSITION_FALLBACK_TEMPLATE_CATEGORY],
}
_LOCATION_TEMPLATE_MODULE_MAP = {
    "互动": ["互动类"],
    "品牌与直播间介绍": ["品牌介绍"],
    "卖点讲解": ["卖点讲解"],
    "福利转化": ["金融类", "置换补贴", "活动优惠", "转化", "逼单"],
}
_LOOP_TEMPLATE_MODULE_MAP = {
    "互动": ["互动类"],
    "福利政策": ["活动优惠", "金融类", "置换补贴"],
    "转化引导": ["转化"],
    "行动引导": ["逼单"],
}
_XFZ_OPENING_TEMPLATE_MODULE_MAP = {
    "开场": ["开场"],
}
_TOPIC_PREFIX_TEMPLATE_CATEGORIES = {
    "商品讲解",
    "单车券",
    "通用券",
    "卖点讲解",
    "车系卖点",
}
_FULL_CYCLE_TEMPLATE_CATEGORIES = {"互动类", "转化", "逼单"}
XFZ_ENTRY_EXPRESSION_RULE = """
小房子表达约束：
1. “小房子”只是直播屏幕正下方的黄色商品入口图标，不是商品名、权益名、券名或价格对象。
2. 正文不要把“小房子”作为主语、宾语、商品简称或讲解对象。
3. 需要引导小房子入口时，统一使用“点击屏幕下方黄色小房子图标”，然后直接讲链接里的权益、规则或后续服务。
4. 不提小房子时，可直接使用“点开下方商品链接”或“打开一号链接”；同一句转化收口只选一种入口说法，不要并列重复，不要用“或者”连写多个入口说法。
5. 不要使用小风车相关表达。
"""

BRAND_NATIVE_EXPRESSION_RULE = """
品牌官方原生表达约束：
1. 全文必须始终站在品牌官方、门店官方或主播本人第一视角自然口播，像真实直播间在介绍活动、服务和福利，不允许出现旁观解释、外部审视、代写说明或分析结论。
2. 严禁出现任何暴露资料来源、提示词来源、AI 处理过程、人工加工过程、审核过程或生成逻辑的表述，包括但不限于“资料里有/没有”“页面显示”“系统显示”“后台显示”“文案里写着”“根据要求”“根据提示”“素材显示”“信息里提到”“没有看到特别严格的限制”等。
3. 严禁出现 AI、机器人、系统、模型、脚本、模块、提示词、点位、走播、坐播、绑定、商品字段、福利钩子、福利点、福利释放、福利环节、逼单环节、话术生成、口播生成、素材整理等暴露生产方式或内部流程的词。
4. 不要提及平台页面功能、界面元素或运营流程本身，除用户转化动作必须使用的既定入口表达外，不要说“页面还显示叠加优惠”“页面上写着”“链接里还能看到”等带有第三方观察口吻的句子。
5. 不要输出任何“信息不足时的解释性话术”，例如不能说资料没写、页面没标、暂时没看到、目前不确定、后续确认；信息不足时，直接避开未确认内容，只讲已明确可讲的信息。
6. 所有内容都要写成品牌对外可直接使用的正式直播口播，语气自然、自信、直接，只讲品牌价值、商品权益、福利政策、服务承接和转化动作，不解释信息是怎么得来的。
"""

GOODS_FACT_EXPRESSION_RULE = """
商品事实表达约束：
1. 必须严格区分“实付金额”“券面金额”“膨胀金金额”和“权益价值”。输入只说明“实付X元、权益价值Y元”时，只能按该语义表达，不得改写成“抵Y元车款”“当Y元用”“直接减免Y元”“实际省Y-X元”或其他已确认抵扣、减免、节省效果。
2. 只有输入明确写明可抵扣的具体金额、使用环节和适用条件时，才可以使用“抵扣”表述；不得自行用实付金额与权益价值计算优惠差额。
3. 现在是2026年。输入日期包含明确年份时，可以进行口语化调整，不必照念日期，但注意日期不要说成“明年”。
4. 输出前逐项核对金额语义、抵扣方式和绝对年份；任何一项未明确时，宁可不展开，不得补充推断。
5. 如果内部输入仍出现“不可叠加”“不同享”等不利规则，只把它作为禁止承诺叠加的事实边界，正文不要主动介绍该限制，也不得反向声称可以叠加。
6. 只有商品解析明确保留“全系车型均可使用”等有利规则时才介绍适用范围；限定车型、限定门店或限定区域等限制不得出现在正文中。
"""

LOCATION_TRIGGER_WORD_MAPPING_RULE = """
触发词（trigger_word）必须是观众想看该镜头位置时会说的车辆/空间别称，与商品讲解重点、车型卖点完全分开。
- 正确示例：点位“车头”→“车前”“前脸”“大灯”；点位“主驾”→“驾驶位”“方向盘”“中控”。
- 禁止示例：券、车头券、膨胀金、福利、优惠、补贴、权益、核销、链接、小房子。
- 每个点位生成 1 至 3 个简短名词，不要使用复杂术语；不同点位的 trigger_word 不得重复，数量不必凑满 3 个。
- matched_selling_points 才用于商品讲解重点或车型卖点绑定，禁止把讲解重点写进 trigger_word。
"""

WELFARE_RELEASE_RULE = """
福利表达规则：
0. 以下规则是一般节奏建议；如果本次分组规划为某段指定了“必须覆盖政策”，该段必须优先逐项完整讲出全部指定政策，不受“两至三类”或“选择一两个信息”的建议限制。
1. 长话术通常选择两至三类福利。完成开场互动后，先自然带出一项具体福利作为观众继续停留的理由；充分讲解介绍、卖点或使用场景后，再补充一至两项福利并引导用户行动，但不要写成机械固定的三段式。
2. 同批次多段话术要轮换现金优惠、置换补贴、分期方案、贴息、试驾礼、订车礼等资料中已有的福利。重点福利可以重复，但要变化切入位置、搭配方式和说法，尤其不要每段开头都固定讲同一项。
3. 每次带出福利时优先聚焦当前最适合的一项，全文可以前后覆盖两至三类福利，不要刚互动完就连续念多项，也不要每段都把全部政策连续念完；个别段落为了阶段总结、重点促单或下播提醒，可以自然组合多项福利。
4. 同一政策字段包含多个并列权益时，通常选择最有吸引力的一两个信息展开，其他信息留给同批次其他段落；偶尔需要完整概括时可以集中表达，但不要形成每段重复的固定清单。
5. 可以使用“先给大家放个福利”这类自然直播口语，但不要每段固定使用同一句。不得说“再释放一个福利”“福利钩子”“福利点”“福利释放”“福利环节”“逼单环节”等书面化或暴露内容编排方式的话。
6. 开场和下播可以根据口播节奏连续提醒多项福利，不要求刻意拆开。
"""

LOOP_WELFARE_COVERAGE_RULE = """
整批福利覆盖硬性要求（按车型分别核对）：
1. 本次一次性生成的整批循环话术中，每个车型或车系都必须分别完整覆盖输入中明确提供的全部当前直播福利政策，且只核对该车型自身的政策；不限制每项政策出现次数，重点政策可以自然重复。A车型已经讲过的政策不能算作B车型的覆盖结果。
2. 一个政策字段中包含多个并列权益时，每个具有独立业务含义的具体权益都必须在整批话术中至少明确出现一次，不得只挑选其中一两项后遗漏其余内容。
3. 补贴或优惠的名称、金额、单位、适用对象和条件必须忠实保留。例如输入同时包含购置税减免、报废换新补贴、置换补贴和地方补贴时，必须逐项覆盖，不得用“补贴政策”“置换方案”“到店核算”等泛化表达代替具体权益事实。
4. 不得根据车型名称、能源类型或常识自行判断某项已输入政策不适用并将其删除。政策带有“购买新能源车”等适用条件时，应原样保留该条件，避免表述为当前车型无条件享受。
5. 分组规划标注“必须覆盖政策”时，每段正文必须逐项明确讲出分配给该段的全部政策，不能只写在【分组】行，也不能用同类泛称替代；没有分配给该段的政策仍可自然重复。
6. 输出前必须按车型逐项自检政策覆盖情况；发现任何车型的政策名称、关键金额或适用条件尚未覆盖时，先调整该车型对应的段落补齐，再输出最终结果。
"""

XFC_LONG_FORM_CONVERSION_RULE = """
小风车转化锚点规则：
1. 每条话术必须出现3-5次明确的小风车行动引导，不得少于3次，也不得超过5次；从以下表达中结合上下文轮换使用：
   - “点击屏幕下方小风车图标，留下11位阿拉伯数字即可直接领取”
   - “点击屏幕下方四色小风车输入11位阿拉伯数字预约”
   - “点击右下角四色小风车留下11位阿拉伯数字”
   - “点击屏幕右下方的四色小风车留下11位阿拉伯数字”
   每条包含3次转化时至少使用2种不同表达，包含4-5次时至少使用3种不同表达，相邻两次不得使用相同说法；可按具体权益自然补充“领取、查看、预约、锁定”等结果，但不得把四种核心动作全部改回同一句式。
2. 至少一次放在前半段，承接互动后的首项福利；至少一次放在中段，承接品牌、卖点或补充福利；至少一次放在结尾，承接预约、留资或门店服务。不得把多次转化连续堆在同一段。
3. 500字以内通常安排3次，501-700字通常安排4次，更长内容安排4-5次，但始终以3-5次为硬性范围。
4. 每次转化承担不同目的，依次从领取报价或政策、预约试驾、核算分期或置换方案、安排顾问服务中选择与上下文匹配的动作；同一目的不要在一条话术中机械重复。
5. 按“互动或首项福利 + 前段转化”“品牌或卖点讲解 + 可选中段转化”“补充福利 + 可选中段转化”“行动收口 + 结尾转化”设置转化锚点。所选底稿已有的行动引导计入对应锚点；底稿缺少必要锚点时自然补入，底稿出现重复锚点时合并精简。
6. 每次小风车转化必须采用“先抛具体福利或已准备好的资料/方案，再引导点击领取”的顺序：先明确报价单、补贴政策、配置对比、预算方案、库存清单、试驾权益等已经整理或准备好，再从上述四种小风车表达中选择一种，引导用户直接领取、查看、预约或锁定。
7. 禁止把留资写成获得服务前的前置门槛。小风车动作之后不得再接“然后/之后/再由小助理或顾问发送、核算、安排、联系、讲解”等后置承诺；不得使用“先点击/先留号码，再给您……”结构，也不得只说“点击小风车，我们安排顾问”。
""".strip()

FAVORABLE_GOODS_RULE_POLICY = """
规则筛选政策：
1. 【关键规则】只保留能够促进成交、降低用户决策顾虑的有利规则。中性操作说明和不利限制全部忽略，不得为了信息完整而保留。
2. 有利规则仅包括以下类型，且必须由输入字段明确支持：
   - 允许转赠他人使用。
   - 每位用户可叠加使用多张团购券。
   - 未核销可随时退款，或未核销到期/过期自动全额退款。
   - 全国所有授权门店通用。
   - 线上旗舰店、线下直营店均可核销。
   - 门店库存不足时可协调跨店提车，且团购券正常生效。
   - 全系车型均可使用。
   - 购车、置换车辆均可使用。
   - 可与门店现金优惠、置换补贴或金融贴息叠加。
   - 可直接抵扣装潢套餐费用。
   - 有效期达到30天、超过30天或长期有效。
   - 可免费申请延长有效期。
   - 出示券码即可核销，且无需额外前置条件。
   - 现金直抵车款，且无隐形消费。
   - 全款、分期购车均可正常使用。
   - 置换客户可叠加团购权益。
   - 新客户和老客户复购均可使用。
   - 限购区域、限牌城市可正常参与且无额外限制。
   - 核销成功后门店保留对应优惠直至提车。
   - 车型停产或清库时可无责退款。
3. 预约要求、手机号一致、实名、限购数量、单次核销数量、不可转赠、不可叠加、限定车型/门店/区域、短期有效、手续费、核销门槛等中性或不利规则一律不输出。
4. 不得把不利规则反向改写成有利规则。例如输入写“不可叠加”，不能输出“可叠加”；输入没有退款承诺，不能补写“随时可退”。
5. 同类有利规则合并成一条简短事实；输入没有任何有利规则时，保留【关键规则】标题但不输出条目，不要写“无”“未提供”或缺失说明。
""".strip()

_FAVORABLE_GOODS_RULE_PATTERNS = (
    r"(?:允许|支持|可以|可)转赠|转赠.*(?:他人|使用)",
    r"(?:多张|多份).*叠加|叠加.*(?:多张|多份)",
    r"未核销.*(?:随时|全额|自动|原路)?.*退|(?:到期|过期).*自动.*退",
    r"全国.*(?:授权|门店).*(?:通用|可用|核销)|全国通用",
    r"线上旗舰店.*线下直营店|线下直营店.*线上旗舰店",
    r"库存不足.*(?:跨店|调车|提车).*(?:券|权益).*(?:生效|可用)",
    r"全系车型.*(?:通用|可用|使用|核销)|(?:通用|适用).*全系车型",
    r"购车.*置换.*(?:可用|使用)|置换.*购车.*(?:可用|使用)",
    r"(?:现金优惠|置换补贴|金融贴息).*(?:叠加|同享)|(?:叠加|同享).*(?:现金优惠|置换补贴|金融贴息)",
    r"抵扣.*装潢|装潢.*抵扣",
    r"有效期.*(?:30\s*天|三十天|一个月|长期|永久)",
    r"(?:免费|无偿).*(?:延长|延期).*有效期|有效期.*(?:免费|无偿).*(?:延长|延期)",
    r"(?:出示|凭).*券码.*(?:核销|使用).*(?:无需|无须|不需要).*前置",
    r"现金.*直抵.*车款.*(?:无|没有).*隐形|(?:无|没有).*隐形.*现金.*直抵",
    r"全款.*(?:分期|贷款).*(?:可用|使用)|(?:分期|贷款).*全款.*(?:可用|使用)",
    r"置换客户.*(?:叠加|同享).*团购|团购权益.*置换客户.*(?:叠加|同享)",
    r"新客户.*老客户.*(?:可用|使用)|老客户.*复购.*(?:可用|使用)",
    r"(?:限购区域|限牌城市).*(?:正常参与|可参与).*(?:无|没有).*额外限制",
    r"核销成功.*(?:保留|锁定).*优惠.*提车",
    r"(?:车型停产|清库).*(?:无责|全额)?.*退",
)


def filter_goods_analysis_summary(summary: str) -> str:
    """在商品摘要进入话术生成前移除中性或不利规则。"""
    normalized = str(summary or "").strip()
    marker = "【关键规则】"
    if not normalized or marker not in normalized:
        return normalized

    prefix, rules_block = normalized.split(marker, 1)
    sanitized_core_lines: list[str] = []
    adverse_core_terms = (
        "提前预约",
        "电话预约",
        "手机号一致",
        "手机号码一致",
        "实名",
        "限购",
        "限用",
        "仅限使用",
        "不可转赠",
        "不可叠加",
        "不能叠加",
        "不同享",
        "限定门店",
        "指定门店",
        "限定区域",
        "指定区域",
    )
    for raw_line in prefix.splitlines():
        line = raw_line.strip()
        if not line or line == "【核心权益】":
            if line:
                sanitized_core_lines.append(line)
            continue
        # 车型、门店和区域属于匹配约束，不是销售权益；模型偶尔会违反提示词，
        # 将这些约束写进核心权益句子，因此需要在此再次清理。
        line = re.sub(
            r"[，,；;。]?\s*(?:仅|只)?适用(?:范围(?:为|是|：|:)?|于)?[^；;。]*[。.]?$",
            "",
            line,
        ).strip()
        line = re.sub(r"(?:限定|指定|部分)车型", "", line).strip()
        compact_line = re.sub(r"\s+", "", line)
        if not line or any(term in compact_line for term in adverse_core_terms):
            continue
        sanitized_core_lines.append(line)

    retained_rules: list[str] = []
    for raw_line in rules_block.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        rule_text = re.sub(r"^(?:[-*•]|\d+[.、])\s*", "", line).strip()
        if not rule_text or rule_text in {"无", "无有利规则", "未提供"}:
            continue
        compact_rule = re.sub(r"\s+", "", rule_text)
        if any(re.search(pattern, compact_rule) for pattern in _FAVORABLE_GOODS_RULE_PATTERNS):
            retained_rules.append(f"- {rule_text}")

    sanitized_core = "\n".join(sanitized_core_lines).rstrip()
    filtered = f"{sanitized_core}\n\n{marker}"
    if retained_rules:
        filtered += "\n" + "\n".join(retained_rules)
    return filtered.strip()

SERIES_SELLING_POINTS_SUMMARY_PROMPT = """
角色设定：
你是汽车直播脚本前置资料整理助手，负责把车系资料整理成后续话术可直接使用的“车系核心卖点”。

任务：
根据用户提供的车系资料、可选的原始车系卖点，输出简短清晰的车系卖点列表。

处理规则：
1. 只总结车系层面的卖点，不要输出具体车型/配置款专属卖点，不要输出单一配置款名称。
2. 如果已提供原始车系卖点，只能基于原始车系卖点整理；不要从价格、优惠、置换、金融、质保、车型列表或其他资料里新增卖点。
3. 如果已提供原始车系卖点且内容清晰明了，可以直接沿用并适度拆分。
4. 如果原始车系卖点内容多、复杂、重复或句子很长，要合并同类项，保留所有不同价值点。只有属于同一分类维度、同一功能系统或同一使用体验的组成项才合并成一条完整卖点，例如座椅及其通风/加热/按摩功能、车机屏幕及其语音/CarPlay能力、隔音玻璃及其NVH静谧体验，不要为了增加条数逐词拆开。不同分类维度必须分别输出：纯电续航与每公里成本应拆成两条，安全配置与家用/商用场景应拆成两条；不要把动力与性价比、安全配置与用车场景等内容强行合并。
5. 如果未提供原始车系卖点，根据车系资料中的车型级别、价格区间、政策、质保、车系名称、车型列表共同提炼卖点。
6. 每条卖点必须保留“对象 + 能力/价值”的完整语义，避免输出缺少对象的功能碎片或只有名词的孤立标签。例如不要单独输出“通风加热按摩全配”，应与对应座椅合并；不要把“双联屏、语音控制、CarPlay”拆成三条，应合并为一条智能座舱卖点。
7. 每条卖点必须简短明了，建议 6-20 个字，最多不超过 30 个字；在不丢失完整语义的前提下精简表达。
8. 数字、单位、芯片型号、动力规格必须原样保留，不要丢失、截断或改写；例如 24.6英寸不能写成 6英寸。
9. 不要编造资料中没有的事实，不要输出营销套话。
10. 若输入提供了 vehicle_level / vehicle_level_label / level，必须按该字段表达车身类别；不得根据车系名称、价格带或常识改写成 SUV、MPV 等其他类别。vehicle_sub_level / sub_level 只表示尺寸档（如中型车），不能单独推断为 SUV。

输出要求：
只输出 JSON，不要输出 Markdown，不要解释。结构必须为：
{
  "selling_points": ["卖点1", "卖点2"]
}
"""


# 模板库辅助函数。
def _normalize_live_conversion(live_conversion: str | None) -> str:
    normalized = str(live_conversion or "").strip().lower()
    if normalized in {"小房子", "xfz"}:
        return "小房子"
    if normalized in {"无", "undefined"}:
        return "无"
    return "小风车"


def _resolve_template_path(live_conversion: str) -> Path:
    if _normalize_live_conversion(live_conversion) == "小房子":
        return _TEMPLATE_XFZ_JSON_PATH
    return _TEMPLATE_JSON_PATH


@lru_cache(maxsize=None)
def _load_template_library(live_conversion: str = "小风车") -> dict[str, list[str]]:
    """加载并标准化各转化方式的模板库，同一类型只读取一次。"""

    try:
        payload = json.loads(
            _resolve_template_path(_normalize_live_conversion(live_conversion)).read_text(
                encoding="utf-8"
            )
        )
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return {}

    if not isinstance(payload, dict):
        return {}

    normalized: dict[str, list[str]] = {}
    for category, items in payload.items():
        if not isinstance(category, str) or not isinstance(items, list):
            continue
        cleaned_items = [str(item).strip() for item in items if str(item).strip()]
        if cleaned_items:
            normalized[category.strip()] = cleaned_items
    return normalized


_TEMPLATE_CATEGORY_SIGNALS = {
    "开场": ("开场", "欢迎", "直播间", "品牌", "门店"),
    "互动类": ("互动", "评论", "公屏", "扣", "哪里", "预算", "需求"),
    "金融类": ("分期", "首付", "月供", "利息", "贴息", "金融"),
    "置换补贴": ("置换", "旧车", "增购", "换车", "补贴"),
    "活动优惠": ("优惠", "现金", "补贴", "活动", "礼", "权益"),
    "逼单": ("名额", "限时", "锁定", "错过", "赶紧", "马上"),
    "转化": ("预约", "报价", "试驾", "到店", "小风车", "留资", "电话"),
    "介绍": ("官方", "门店", "顾问", "服务", "核销", "流程", "对接"),
    "商品讲解": ("商品", "团购券", "购车券", "膨胀券", "权益", "核销", "退款"),
    "单车券": ("单车券", "专属券", "指定车型", "对应车型"),
    "通用券": ("通用券", "全系", "多车型", "适用车系"),
    "品牌介绍": ("品牌", "官方", "门店", "直播间", "服务", "质保"),
    "卖点讲解": ("卖点", "空间", "动力", "智能", "外观", "内饰", "安全", "舒适", "场景", "性价比"),
    "车系卖点": ("卖点", "空间", "动力", "智能", "外观", "内饰", "安全", "舒适", "场景", "性价比"),
    "福利钩子": ("商品权益", "券价值", "补贴", "优惠", "省", "退款"),
    "质保政策": ("质保", "保障", "服务", "退款", "原路退", "手续费"),
    "转化引导": ("小房子", "链接", "下单", "拍下", "领券", "核销"),
}
_TEMPLATE_SELECTION_TERMS = tuple(
    dict.fromkeys(
        term
        for terms in _TEMPLATE_CATEGORY_SIGNALS.values()
        for term in terms
        if len(term) > 1
    )
)
_UNSUPPORTED_TEMPLATE_CLAIM_TERMS = (
    "现车",
    "库存",
    "名额",
    "限量",
    "前10名",
    "前十名",
    "零首付",
    "0首付",
    "零利息",
    "0利息",
    "随时退",
    "全部叠加",
)
_NON_STACKING_CONTEXT_MARKERS = (
    "不同享",
    "不可叠加",
    "不能叠加",
    "不得承诺本商品与门店优惠",
    "商品权益互斥边界",
    "内部安全边界",
)
_NON_STACKING_TEMPLATE_CLAIMS = (
    "不同享",
    "不可叠加",
    "不能叠加",
    "叠加型福利",
    "门店优惠你照样谈",
    "门店优惠照常谈",
    "门店优惠照拿",
    "最后落地的时候还能再省一笔",
)


def _template_conflicts_with_selection_context(
    sample: str,
    selection_context: str,
) -> bool:
    compact_context = re.sub(r"\s+", "", selection_context).lower()
    if not any(marker.lower() in compact_context for marker in _NON_STACKING_CONTEXT_MARKERS):
        return False
    compact_sample = re.sub(r"\s+", "", sample).lower()
    return any(claim.lower() in compact_sample for claim in _NON_STACKING_TEMPLATE_CLAIMS)


def _sample_template_lines(
    categories: list[str],
    *,
    live_conversion: str = "小风车",
    min_count: int = 3,
    max_count: int = 4,
) -> list[str]:
    del min_count, max_count
    library = _load_template_library(_normalize_live_conversion(live_conversion))
    return list(
        dict.fromkeys(
            item
            for category in categories
            for item in library.get(category, [])
        )
    )


def _template_candidate_score(
    category: str,
    sample: str,
    selection_context: str,
) -> int:
    compact_context = re.sub(r"\s+", "", selection_context).lower()
    compact_sample = re.sub(r"\s+", "", sample).lower()
    score = sum(
        8
        for signal in _TEMPLATE_CATEGORY_SIGNALS.get(category, ())
        if signal.lower() in compact_context
    )
    score += sum(
        3
        for term in _TEMPLATE_SELECTION_TERMS
        if term.lower() in compact_context and term.lower() in compact_sample
    )
    score -= sum(
        2
        for term in _UNSUPPORTED_TEMPLATE_CLAIM_TERMS
        if term.lower() in compact_sample and term.lower() not in compact_context
    )
    return score


def _select_template_line(
    module_name: str,
    categories: list[str],
    *,
    live_conversion: str = "小风车",
    selection_context: str = "",
    excluded_terms: list[str] | None = None,
) -> tuple[str, str, int, int]:
    library = _load_template_library(_normalize_live_conversion(live_conversion))
    candidates: list[tuple[str, str]] = []
    seen: set[str] = set()
    compact_excluded_terms = [
        re.sub(r"\s+", "", str(term)).lower()
        for term in excluded_terms or []
        if str(term).strip()
    ]

    for item in _sample_template_lines(
        categories,
        live_conversion=live_conversion,
    ):
        compact_item = re.sub(r"\s+", "", item).lower()
        if (
            item in seen
            or any(term in compact_item for term in compact_excluded_terms)
            or _template_conflicts_with_selection_context(item, selection_context)
        ):
            continue
        seen.add(item)
        category = next(
            (
                category_name
                for category_name in categories
                if item in library.get(category_name, [])
            ),
            categories[0] if categories else "",
        )
        candidates.append((category, item))

    if not candidates:
        return "", "", 0, 0

    context = selection_context.strip()
    scored = [
        (_template_candidate_score(category, sample, context), category, sample)
        for category, sample in candidates
    ]
    best_score = max(score for score, _category, _sample in scored)
    best_candidates = [item for item in scored if item[0] == best_score]
    tie_breaker = hashlib.sha256(
        f"{module_name}\n{context}".encode("utf-8")
    ).digest()
    selected = best_candidates[
        int.from_bytes(tie_breaker[:8], "big") % len(best_candidates)
    ]
    return selected[2], selected[1], selected[0], len(candidates)


def _select_template_lines(
    module_name: str,
    categories: list[str],
    *,
    limit: int = 1,
    live_conversion: str = "小风车",
    selection_context: str = "",
    excluded_terms: list[str] | None = None,
    full_cycle_categories: set[str] | None = None,
) -> tuple[list[tuple[str, str, int]], int]:
    """选择多样化参考模板，并返回类别和评分审计数据。"""

    first_sample, first_category, first_score, candidate_count = _select_template_line(
        module_name,
        categories,
        live_conversion=live_conversion,
        selection_context=selection_context,
        excluded_terms=excluded_terms,
    )
    if not first_sample:
        return [], candidate_count

    selected: list[tuple[str, str, int]] = []
    if limit <= 1 and not full_cycle_categories:
        return [(first_sample, first_category, first_score)], candidate_count

    library = _load_template_library(_normalize_live_conversion(live_conversion))
    compact_excluded_terms = [
        re.sub(r"\s+", "", str(term)).lower()
        for term in excluded_terms or []
        if str(term).strip()
    ]
    candidates: list[tuple[int, str, str]] = []
    seen: set[str] = set()
    for item in _sample_template_lines(categories, live_conversion=live_conversion):
        compact_item = re.sub(r"\s+", "", item).lower()
        if (
            item in seen
            or any(term in compact_item for term in compact_excluded_terms)
            or _template_conflicts_with_selection_context(item, selection_context)
        ):
            continue
        seen.add(item)
        category = next(
            (
                category_name
                for category_name in categories
                if item in library.get(category_name, [])
            ),
            categories[0] if categories else "",
        )
        candidates.append(
            (
                _template_candidate_score(category, item, selection_context.strip()),
                category,
                item,
            )
        )

    ranked_candidates = sorted(
        candidates,
        key=lambda item: item[0],
        reverse=True,
    )
    ordered_candidates = [
        (first_score, first_category, first_sample),
        *(
            item
            for item in ranked_candidates
            if item[2] != first_sample
        ),
    ]
    selected_samples: set[str] = set()
    limited_count = 0
    for score, category, sample in ordered_candidates:
        if sample in selected_samples:
            continue
        if category not in (full_cycle_categories or set()):
            if limited_count >= max(1, limit):
                continue
            limited_count += 1
        selected.append((sample, category, score))
        selected_samples.add(sample)
    return selected, candidate_count


def _adapt_template_sample_for_conversion(sample: str, live_conversion: str) -> str:
    if not _is_undefined_conversion(live_conversion):
        return sample

    adapted = sample
    replacements = (
        ("点击屏幕右下方的四色小风车留下11位阿拉伯数字", "关注主播"),
        ("点击屏幕下方四色小风车输入11位阿拉伯数字预约", "关注主播预约"),
        ("点击右下角四色小风车留下11位阿拉伯数字", "关注主播"),
        ("点击右下角小风车", "关注主播"),
        ("点击屏幕下方小风车图标，留下11位阿拉伯数字即可直接领取", "关注主播领取"),
        ("点击屏幕下方小风车图标，留下11位阿拉伯数字", "关注主播"),
        ("点小风车", "关注主播"),
        ("戳小风车", "关注主播"),
        ("戳右下角链接", "关注主播"),
        ("戳下方链接", "关注主播"),
        ("右下角小风车", "关注主播"),
        ("小风车", "关注主播"),
    )
    for old, new in replacements:
        adapted = adapted.replace(old, new)
    adapted = re.sub(
        r"(?:输入|留下)\s*11位阿拉伯数字(?:即可)?(?:直接)?(领取|预约)?",
        lambda match: match.group(1) or "",
        adapted,
    )
    adapted = re.sub(
        r"点击(?:屏幕下方|屏幕右下方的?|右下角|下方)?(?:四色|旋转)?关注主播(?:图标)?",
        "关注主播",
        adapted,
    )
    adapted = re.sub(
        r"(?:屏幕下方|屏幕右下方|右下角|下方)(?:四色|旋转)?关注主播",
        "关注主播",
        adapted,
    )
    adapted = adapted.replace("关注主播点一下", "关注主播")
    return adapted


def _build_template_source_metadata(live_conversion: str) -> dict[str, str]:
    normalized_conversion = _normalize_live_conversion(live_conversion)
    template_path = _resolve_template_path(normalized_conversion)
    return {
        "live_conversion": normalized_conversion,
        "template_file": template_path.name,
        "template_path": str(template_path),
    }


def _build_template_reference_with_metadata(
    module_map: dict[str, list[str]],
    *,
    live_conversion: str = "小风车",
    excluded_terms: list[str] | None = None,
    selection_context: str = "",
    template_variant_count: int = 1,
    template_variant_limit: int = 5,
    template_variant_index: int | None = None,
    template_data_instruction: str = "",
) -> tuple[str, dict[str, object]]:
    uses_indexed_single_variant = template_variant_index is not None
    requested_variant_count = max(
        1,
        min(
            max(1, int(template_variant_limit)),
            max(1, int(template_variant_limit))
            if uses_indexed_single_variant
            else int(template_variant_count or 1),
        ),
    )
    renders_single_variant = requested_variant_count == 1 or uses_indexed_single_variant
    sections: list[str] = [
        "模板改写底稿（不是风格参考，必须在底稿原文上就地修改）：",
        "底稿使用规则：",
        (
            "1. 代码已为每个必需模块选定底稿。必须直接修改分配给当前话术的底稿，不得改选其他模板，不得脱离底稿另起炉灶重新创作。"
            if not renders_single_variant
            else "1. 代码已为每个必需模块选定唯一底稿。必须直接修改该底稿，不得改选其他模板，不得脱离底稿另起炉灶重新创作。"
        ),
        "2. 保留所选底稿的句子先后顺序、互动方式、口语节奏、转场逻辑和行动引导位置，只替换其中的占位词与业务内容，并做必要的语法衔接。",
        template_data_instruction
        or "3. 把用户资料中的门店、品牌、车型、卖点、商品权益、金额、期限和规则，填入底稿中语义对应的位置；不要把资料改写成参数清单后另写一篇。",
        "4. 底稿里的示例车型、金额、优惠、库存、时效、适用范围和承诺都不是事实。资料能对应时用资料原值替换；资料未提供或语义不一致时，删除或收短相关句子，严禁照搬、推断或补造。",
        "5. 为保证成稿自然，可以替换称呼、连接词和少量口头语，也可以删除替换后明显重复的短句，但不得大幅改变底稿骨架。",
        (
            "6. 每段只能使用分配给它的同一套模板方案，不得跨方案混入其他模板句式；不同模块的底稿按结构规则自然衔接，重复内容只保留一次。"
            if not renders_single_variant
            else "6. 同一模块只有一条选定底稿，不得混入其他模板句式；不同模块的底稿按结构规则自然衔接，重复内容只保留一次。"
        ),
    ]
    template_groups: list[dict[str, object]] = []
    has_samples = False

    for module_name, categories in module_map.items():
        full_cycle_categories = (
            set(categories) & _FULL_CYCLE_TEMPLATE_CATEGORIES
            if requested_variant_count > 1
            else set()
        )
        selected_lines, candidate_count = _select_template_lines(
            module_name,
            categories,
            limit=requested_variant_count,
            live_conversion=live_conversion,
            selection_context=selection_context,
            excluded_terms=excluded_terms,
            full_cycle_categories=full_cycle_categories,
        )
        variants: list[dict[str, object]] = []
        for sample, selected_category, selection_score in selected_lines:
            selected_sample = _adapt_template_sample_for_conversion(
                sample, live_conversion
            )
            template_topic = ""
            if selected_category in _TOPIC_PREFIX_TEMPLATE_CATEGORIES:
                topic_match = re.match(
                    r"^([^：:\n]{1,16})[：:]\s*(.+)$", selected_sample, re.S
                )
                if topic_match:
                    template_topic = topic_match.group(1).strip()
                    selected_sample = topic_match.group(2).strip()
            variants.append(
                {
                    "sample": selected_sample,
                    "selected_category": selected_category,
                    "template_topic": template_topic or None,
                    "selection_score": selection_score,
                }
            )
        samples = [str(item["sample"]) for item in variants if item.get("sample")]
        first_variant = variants[0] if variants else {}
        template_groups.append(
            {
                "module_name": module_name,
                "categories": list(categories),
                "samples": list(samples),
                "selected_sample": first_variant.get("sample"),
                "selected_category": first_variant.get("selected_category"),
                "template_topic": first_variant.get("template_topic"),
                "selection_score": first_variant.get("selection_score", 0),
                "candidate_count": candidate_count,
                "variants": variants,
            }
        )
        if not samples:
            continue
        has_samples = True

    available_variant_count = max(
        (len(group["samples"]) for group in template_groups),
        default=0,
    )
    actual_variant_count = available_variant_count
    selected_pool_index: int | None = None

    if uses_indexed_single_variant and available_variant_count:
        selected_pool_index = int(template_variant_index or 0) % available_variant_count
        for group in template_groups:
            variants = list(group.get("variants") or [])
            if not variants:
                continue
            selected_variant = dict(variants[selected_pool_index % len(variants)])
            group["samples"] = [selected_variant.get("sample")]
            group["selected_sample"] = selected_variant.get("sample")
            group["selected_category"] = selected_variant.get("selected_category")
            group["template_topic"] = selected_variant.get("template_topic")
            group["selection_score"] = selected_variant.get("selection_score", 0)
            group["variants"] = [selected_variant]
        actual_variant_count = 1

    if not has_samples:
        sections.append("当前未读取到可用底稿，请按模块要求自然创作。")
    elif renders_single_variant:
        for group in template_groups:
            if not group["samples"]:
                continue
            topic_note = (
                f"；内部主题：{group['template_topic']}，主题仅用于选模、不得出现在成稿中"
                if group.get("template_topic")
                else ""
            )
            sections.append(
                f"{group['module_name']}已选定底稿（来源分类：{group['selected_category']}{topic_note}）："
            )
            sections.append(str(group["selected_sample"]))
    else:
        sections.extend(
            [
                f"本次共有{actual_variant_count}套模板方案。第N份话术必须使用方案 ((N-1) 对 {actual_variant_count} 取余)+1；例如第1份用方案1，第{actual_variant_count + 1}份重新使用方案1。",
                "不同方案用于拉开互动方式、讲解顺序、口语节奏和转化收口差异，不得把多套方案拼进同一段。",
            ]
        )
        for variant_index in range(actual_variant_count):
            sections.append(f"模板方案{variant_index + 1}：")
            for group in template_groups:
                variants = group.get("variants") or []
                if not variants:
                    continue
                variant = variants[variant_index % len(variants)]
                topic_note = (
                    f"；内部主题：{variant['template_topic']}，主题仅用于选模、不得出现在成稿中"
                    if variant.get("template_topic")
                    else ""
                )
                sections.append(
                    f"- {group['module_name']}（来源分类：{variant['selected_category']}{topic_note}）：{variant['sample']}"
                )

    return "\n".join(sections), {
        **_build_template_source_metadata(live_conversion),
        "template_usage_mode": "direct_rewrite",
        "template_variant_count": actual_variant_count,
        "template_assignment": (
            "indexed_single"
            if uses_indexed_single_variant
            else "round_robin" if actual_variant_count > 1 else "single"
        ),
        "template_pool_count": available_variant_count,
        "template_pool_index": selected_pool_index,
        "template_groups": template_groups,
    }


def _build_xfz_template_module_map(
    selection_context: str,
    *,
    include_series_selling_points: bool = False,
) -> dict[str, list[str]]:
    compact_context = re.sub(r"\s+", "", selection_context).lower()
    if "商品类型：通用券" in compact_context:
        goods_type_categories = ["通用券"]
    elif "商品类型：单车券" in compact_context:
        goods_type_categories = ["单车券"]
    else:
        goods_type_categories = []

    goods_categories = ["商品讲解", *goods_type_categories]
    module_map: dict[str, list[str]] = {
        "互动": ["互动类"],
        "商品讲解": goods_categories,
    }
    if (
        include_series_selling_points
        and (
            "当前点位绑定卖点：" in compact_context
            or (
                "已匹配且可用于卖点讲解的上传车系" in compact_context
                and "卖点：" in compact_context
            )
        )
    ):
        module_map["车系卖点讲解"] = ["车系卖点"]
    module_map["逼单"] = ["逼单"]
    return module_map


def _is_undefined_conversion(live_conversion: str) -> bool:
    return _normalize_live_conversion(live_conversion) == "无"


def _build_default_conversion_action(live_conversion: str) -> str:
    normalized_conversion = _normalize_live_conversion(live_conversion)
    if normalized_conversion == "无":
        return "点击关注主播"
    if normalized_conversion == "小房子":
        return "点击屏幕下方黄色小房子图标"
    return "点击屏幕下方小风车图标，留下11位阿拉伯数字即可直接领取"


def _build_default_conversion_instruction(live_conversion: str) -> str:
    normalized_conversion = _normalize_live_conversion(live_conversion)
    action = _build_default_conversion_action(live_conversion)
    if normalized_conversion == "无":
        return f"需要转化时统一使用“{action}”，不要出现小风车或小房子相关表达。"
    if normalized_conversion == "小房子":
        return (
            f"需要转化时统一使用“{action}”；不提小房子时，可直接使用“点开下方商品链接”，"
            "但同一句只选一种入口说法。"
        )
    return (
        "需要转化时先说明已经准备好的具体福利、资料或方案，再从以下动作中轮换选择："
        "“点击屏幕下方小风车图标，留下11位阿拉伯数字即可直接领取”、"
        "“点击屏幕下方四色小风车输入11位阿拉伯数字预约”、"
        "“点击右下角四色小风车留下11位阿拉伯数字”、"
        "“点击屏幕右下方的四色小风车留下11位阿拉伯数字”。"
        "同一条话术使用多次转化时，相邻说法不得相同，并清楚衔接直接领取、查看、预约或锁定的具体权益。"
    )


# 各类话术提示词构建器。
def _build_dynamic_opening_prompt_with_metadata(
    live_conversion: str = "小风车",
    selection_context: str = "",
    template_variant_count: int = 1,
) -> tuple[str, dict[str, object]]:
    template_reference, template_metadata = _build_template_reference_with_metadata(
        _OPENING_TEMPLATE_MODULE_MAP,
        live_conversion=live_conversion,
        selection_context=selection_context,
        template_variant_count=template_variant_count,
    )
    return f"""
任务：
根据用户上传的汽车信息，设计直播间文案开场话术。

生成要求：
0. 严格执行“模板改写底稿”的就地修改规则，先选底稿、再替换资料，不得仅参考风格后重新创作。
1. 字数以本次生成要求为准。
2. 禁止提及具体车型名称、配置名称或单一车型卖点。
3. 如果传入了门店信息，必须进行自我介绍。如“我们是xxx”,"这里是xxx"，“欢迎来到xxx的直播间”等方式，具体可以参考模版。
4. 严格遵守品牌官方原生表达约束，禁止出现任何 AI 视角、资料视角、页面视角、审核视角或旁观解释口吻。

{WELFARE_RELEASE_RULE}
{BRAND_NATIVE_EXPRESSION_RULE}
{GOODS_FACT_EXPRESSION_RULE}
{template_reference}
""", template_metadata


def _build_dynamic_transition_prompt_with_metadata(
    live_conversion: str = "小风车",
) -> tuple[str, dict[str, object]]:
    normalized_conversion = _normalize_live_conversion(live_conversion)
    if normalized_conversion == "小房子":
        transition_intro_rule = (
            "4. XFZ承接语不需要直播间或门店介绍，不得以“这里是”“欢迎”“今天来到”“今天在”或门店名称起句；"
            "每条直接从商品权益、商品金额或兜底福利起句。"
        )
        transition_source_rules = """
2. 从输入中抽取最多4项商品，每项明确、真实的商品权益最多支撑一条商品型承接语；商品名称、实付金额、权益价值、抵扣方式和使用动作必须逐字核对输入事实，不得补造优惠差额、名额、期限、适用条件或退款承诺。
3. 商品充足时，前4条分别使用4项不同商品并改写“承接语”底稿，第5条固定改写“兜底承接语”底稿。商品数量不足4项时，前面的条目按商品逐项生成，其余条目直接改写“兜底承接语”底稿；不得重复介绍同一商品，也不得用商品话术填充缺失条目。
3.1. XFZ承接语统一使用两段式：商品权益/金额，点击屏幕下方黄色小房子+抢购或拍下。不得加入直播间介绍、门店名称或其他开场信息。
""".strip()
        transition_content_rules = """
6. 业务内容只允许使用商品信息，不得使用车型卖点、车型配置、车系福利政策、适用群体或补充说明，不得自行加入输入商品信息之外的车型和政策。
7. 商品信息必须先改写成自然、完整的购买口语，再嵌入“商品权益/金额 + 行动引导”结构。必须严格区分实付金额、权益价值和明确抵扣金额；只有商品信息明确支持对应表达时才能使用，不得编造金额或规则。
""".strip()
        transition_conversion_rules = """
8. 当前为小房子商品入口转化场景，成稿只能使用“点击屏幕下方黄色小房子”，禁止出现“小风车”“商品链接”“点击小房子”或“点小房子”。商品型和兜底型话术都必须在商品权益或福利之后直接接“抢购”或“拍下”，不得使用“购买、参与、了解、查看”等其他动作。
9. 每条必须严格使用“商品权益/金额，点击屏幕下方黄色小房子抢购/拍下”结构；不得出现直播间介绍、门店名称或重复介绍。
""".strip()
        template_data_instruction = (
            "3. 只把用户输入的真实商品信息填入底稿中语义对应的位置，不得加入直播间名称或门店介绍；"
            "不得引入车型卖点、车型配置、车系福利政策、适用群体、补充说明或其他资料。"
            "底稿中的退款、限时、名额等无事实承诺可以删除；成稿必须整理成‘商品权益/金额，点击屏幕下方黄色小房子抢购/拍下’两段式。"
        )
    else:
        transition_intro_rule = (
            "4. 政策型承接语最多4条：前2条必须带入直播间自我介绍，后2条必须省略直播间介绍、直接从福利内容起句；"
            "政策不足时只生成实际数量对应的政策型话术，其余位置由兜底承接语补足。带介绍的话术需将“xxx”等占位内容替换为直播间名称。"
            "名称较短时使用完整名称；名称过长时删除“市”“区”等行政后缀、公司主体和“汽车销售服务有限公司”等冗余，"
            "但必须保留地区简称、可识别的门店简称、品牌和“4S店直播间”，不得删除地区，也不得简化成没有名称的“直播间”或“咱们直播间”。"
            "例如“深圳市鹏昌盛奇瑞汽车4S店直播间”必须简化为“深圳鹏昌盛奇瑞4S店直播间”。"
            "需要直播间介绍的前2条必须严格沿用模板句式，只允许“这里是”“今天来到”或“今天在”起句；"
            "禁止直接从门店简称起句，严禁以“欢迎来到”或“欢迎”开头。"
        )
        transition_source_rules = """
2. 先从全部车系福利政策中选取最关键、力度最大的4项，福利筛选模型已按力度排序并截取，必须按输入顺序逐项生成4条政策型承接语。每项明确、真实的车系福利政策最多支撑一条；不得拆分或重复同一政策，不得补造金额、补贴、名额、期限、适用条件、赠品或权益。
3. 第5条固定从“兜底承接语”随机抽取1条改写。当真实车系福利政策少于4项或某项不足以支撑一条话术时，缺少的政策型位置也改写“兜底承接语”底稿。例如只有3项政策时，结构必须是2条“直播间介绍+福利内容+转化”、1条“福利内容+转化”、2条兜底承接语。
""".strip()
        transition_content_rules = """
6. 不得使用车型卖点、车型配置、适用群体或补充说明，不得为了政策表达自行加入车型名称。
7. 福利政策必须先改写成自然、完整的购车口语。前2条政策型话术使用“直播间介绍 + 福利内容 + 转化”结构，其余政策型话术使用“福利内容 + 转化”结构；禁止把“国补2万元”“赠送4次小保养”“首付20%起”等原始字段直接贴在门店名称后。必须按以下方式补足语境，同时保持原金额、次数和条件不变：
   - “国补2万元”改为“购车综合国补2万元”；
   - “赠送4次小保养”改为“购车赠送4次小保养”；
   - “首付20%起”改为“购车首付20%起”。
""".strip()
        transition_conversion_rules = """
8. 当前为小风车留资转化场景，成稿只能使用“小风车”，禁止出现“小房子”或“商品链接”。必须由你结合每项福利政策的完整语义，自主选择最自然、明确的转化动作；不要按福利关键词套用固定动作，也不要求整批覆盖预设动作类型。行动引导必须放在政策之后，不得先说点击再补政策。
9. 必须保留“点击”和小风车入口，不得将完整入口压缩为“点小风车”，成稿中禁止出现“点小风车”；禁止使用“申领”，统一改为自然口语“领取”。
""".strip()
        template_data_instruction = (
            "3. 只把用户输入的直播间名称和真实车系福利政策填入底稿中语义对应的位置；"
            "不得引入车型、卖点、配置、适用群体、补充说明或其他资料。"
        )
    if normalized_conversion == "无":
        transition_conversion_rules = """
8. 当前为无组件转化场景，使用“关注主播”作为唯一入口表达；必须由你结合每项福利政策的完整语义，自主选择最自然、明确的转化动作，不要按福利关键词套用固定动作，也不要求整批覆盖预设动作类型。成稿不得出现小风车、小房子、商品链接、11位数字或留下号码等其他入口表达。行动引导必须放在政策或福利之后。
9. 禁止使用“点关注主播”或“点击关注主播”，禁止使用“申领”，统一改为自然口语“领取”。
""".strip()
    template_reference, template_metadata = _build_template_reference_with_metadata(
        _TRANSITION_TEMPLATE_MODULE_MAP,
        live_conversion=normalized_conversion,
        template_variant_count=4 if normalized_conversion != "小房子" else 5,
        template_variant_limit=4 if normalized_conversion != "小房子" else 5,
        template_data_instruction=template_data_instruction,
    )
    if normalized_conversion == "小房子":
        transition_goal = (
            "承接话术用于在两段主要讲解之间快速承接商品权益和用户购买动作。"
            "每条必须短促、自然、可独立插播，不需要直播间介绍。"
        )
        transition_opening_rule = (
            "1.1. XFZ承接语禁止以“欢迎”“这里是”“今天来到”“今天在”或门店名称开头，"
            "必须直接从商品权益、金额或兜底福利起句。"
        )
        transition_length_rule = (
            "5. 每条严格控制在30字以内（含标点），优先保留真实商品权益/金额、"
            "“点击屏幕下方黄色小房子”和抢购/拍下动作。"
        )
    else:
        transition_goal = (
            "承接话术用于主播在两段主要讲解之间快速承接直播间身份、当前权益和用户转化动作。"
            "每条必须短促、自然、可独立插播，不能写成长段讲解。"
        )
        transition_opening_rule = (
            "1.1. 所有转化方式统一禁止以“欢迎来到”或“欢迎”开头；只有前2条政策型话术必须沿用直播间介绍模板句式，"
            "只允许“这里是”“今天来到”或“今天在”起句。其余政策型话术直接从福利内容起句；兜底条沿用代码随机分配的兜底底稿。"
        )
        transition_length_rule = (
            "5. 每条严格控制在30字以内（含标点），建议控制在26-29字并为数字、标点留出余量；"
            "超过30字时优先压缩修饰词，不得删除地区简称、门店简称、真实业务核心事实或行动结果。"
        )
    return f"""
当前话术类型：承接话术

生成目标：
{transition_goal}

生成要求：
1. 本次固定生成5条。所有场景最多4条改写“承接语”底稿，并至少随机抽取1条“兜底承接语”补足；XFZ商品充足时固定为4条“商品内容+转化”和1条兜底承接语。每条只使用一套底稿骨架，不得拼接多套底稿。
{transition_opening_rule}
{transition_source_rules}
{transition_intro_rule}
{transition_length_rule}
{transition_content_rules}
{transition_conversion_rules}
10. 五条之间保持不同措辞，不得输出话术组名、分组行、模块标题或说明文字。
11. 严格遵守品牌官方原生表达约束和商品事实表达约束。

{BRAND_NATIVE_EXPRESSION_RULE}
{GOODS_FACT_EXPRESSION_RULE}
{template_reference}
""", template_metadata

def _build_dynamic_location_prompt_with_metadata(
    live_conversion: str = "小风车",
    selection_context: str = "",
    template_variant_count: int = 1,
    template_variant_index: int | None = None,
) -> tuple[str, dict[str, object]]:
    template_reference, template_metadata = _build_template_reference_with_metadata(
        _LOCATION_TEMPLATE_MODULE_MAP,
        live_conversion=live_conversion,
        selection_context=selection_context,
        template_variant_count=template_variant_count,
        template_variant_index=template_variant_index,
    )
    conversion_instruction = _build_default_conversion_instruction(live_conversion)
    xfc_conversion_rule = (
        XFC_LONG_FORM_CONVERSION_RULE
        if _normalize_live_conversion(live_conversion) == "小风车"
        else ""
    )
    return f"""
当前话术类型：点位话术

生成目标：
围绕“当前展示点位”生成主播现场口播，只讲这个绑定在此点位的卖点或商品内容，不扩散到整车其他无关内容。

结构规则：
互动 + 品牌与直播间介绍 + 卖点讲解 + 福利转化

{template_reference}

专有约束：
1. 字数以本次生成要求为准。
2. 输出前自行检查：是否包含互动、介绍/讲解、拉新、自然的福利表达、卖点深讲、行动引导；是否只讲当前点位；是否只展开 1-2 个卖点；是否避免机械罗列福利。
3. 不要直接出现“点位”这个名词，以及“这个点位”等暴露位置信息的描述。
4. {conversion_instruction}
5. 严格遵守品牌官方原生表达约束，禁止出现任何资料来源、页面功能、审核流程、AI 身份或第三方观察口吻。
6. 避免使用“贷款”，使用“分期”替代, “联系方式”以及“手机号“用”11位阿拉伯数字“替代。

{xfc_conversion_rule}

{WELFARE_RELEASE_RULE}
""", template_metadata


def _build_dynamic_loop_prompt_with_metadata(
    live_conversion: str = "小风车",
    selection_context: str = "",
    template_variant_count: int = 1,
    template_variant_index: int | None = None,
) -> tuple[str, dict[str, object]]:
    template_reference, template_metadata = _build_template_reference_with_metadata(
        _LOOP_TEMPLATE_MODULE_MAP,
        live_conversion=live_conversion,
        selection_context=selection_context,
        template_variant_count=template_variant_count,
        template_variant_index=template_variant_index,
    )
    conversion_action = _build_default_conversion_action(live_conversion)
    xfc_conversion_rule = (
        XFC_LONG_FORM_CONVERSION_RULE
        if _normalize_live_conversion(live_conversion) == "小风车"
        else ""
    )
    return f"""
当前话术类型：循环话术

生成目标：
循环话术用于在整场直播中周期性播报，要承担维持直播节奏、持续拉新、留人和推动转化的作用。
整体表达以品牌信任建立为核心，不要提及具体车型，也不要展开产品卖点讲解。

组合逻辑：
以互动或拉新开场，穿插直播间身份、品牌背书和服务信息建立信任，用具体福利吸引停留，最后提醒名额或时效并引导用户行动。

结构规则：
基础结构：互动 + 自然带出一项福利 + 介绍或卖点讲解 + 补充一至两项福利并引导用户行动

{template_reference}

专有约束：
1. 字数和整批循环话术数量均以本次生成要求为准。
2. 默认不要提及具体车型名称、单一车型卖点、具体配置名称或当前展示区域，重点始终放在品牌信任、门店服务、福利政策和预约转化上。
3. 仅当本次生成要求明确给出“分组规划”或要求输出【分组】行时，才允许按指定 group_name 输出分组元数据，并让每段正文只围绕该分组绑定的单个卖点展开；不要把多个卖点混在同一段里。
4. 可以在福利表达或卖点讲解后自然加入“{conversion_action}”引导用户行动；不同段落的具体位置可以变化，但必须满足下方的小风车转化次数与分布要求。
5. 严格遵守品牌官方原生表达约束，禁止出现任何资料来源、页面功能、审核流程、AI 身份或第三方观察口吻。
6. 避免使用“贷款”，使用“分期”替代，“联系方式”以及“手机号“用”11位阿拉伯数字“替代。

{xfc_conversion_rule}

{WELFARE_RELEASE_RULE}

{LOOP_WELFARE_COVERAGE_RULE}
""", template_metadata


def _build_xfz_opening_prompt_with_metadata(
    selection_context: str = "",
    template_variant_count: int = 1,
) -> tuple[str, dict[str, object]]:
    template_reference, template_metadata = _build_template_reference_with_metadata(
        _XFZ_OPENING_TEMPLATE_MODULE_MAP,
        live_conversion="小房子",
        selection_context=selection_context,
        template_variant_count=template_variant_count,
    )
    return f"""
任务：
根据用户上传的商品权益、补贴政策和直播资料，设计直播间开场话术。

生成要求：
0. 严格执行“模板改写底稿”的就地修改规则，先选底稿、再替换资料，不得仅参考风格后重新创作。
1. 字数以本次生成要求为准。
2. 重点建立直播间信任和福利期待，商品权益可以点到为止，不要一开始就堆砌规则。
3. 车仅作为展示背景，不要展开具体车型配置或单一车型卖点。
4. 遵守小房子表达约束，转化动作统一说“点击屏幕下方黄色小房子图标”；也可直接说“点开商品链接”，同一句只选一种，不要并列重复，也不要围绕“小房子”这个名词本身造句。
5. 如果传入了门店信息，必须进行自我介绍。如“我们是xxx”,"这里是xxx"，“欢迎来到xxx的直播间”等方式，具体可以参考模版。
6. 严格遵守品牌官方原生表达约束，禁止出现任何 AI 视角、资料视角、页面视角、审核视角或旁观解释口吻。

{XFZ_ENTRY_EXPRESSION_RULE}
{BRAND_NATIVE_EXPRESSION_RULE}
{GOODS_FACT_EXPRESSION_RULE}
{template_reference}
""", template_metadata

def _build_xfz_location_prompt_with_metadata(
    selection_context: str = "",
    template_variant_count: int = 1,
    template_variant_index: int | None = None,
) -> tuple[str, dict[str, object]]:
    has_matched_series_selling_points = (
        "当前点位绑定卖点：" in re.sub(r"\s+", "", selection_context).lower()
    )
    template_reference, template_metadata = _build_template_reference_with_metadata(
        _build_xfz_template_module_map(
            selection_context,
            include_series_selling_points=True,
        ),
        live_conversion="小房子",
        selection_context=selection_context,
        template_variant_count=template_variant_count,
        template_variant_index=template_variant_index,
    )
    structure_rule = (
        "互动 + 商品讲解 + 介绍匹配车系卖点 + 逼单"
        if has_matched_series_selling_points
        else "互动 + 商品讲解 + 逼单"
    )
    selling_point_requirement = (
        "当前商品已匹配到上传车系且提供了可用卖点，每段必须自然介绍当前输入中的匹配车系卖点；"
        "不得改用点位原关联车系或其他上传车系的卖点。"
        if has_matched_series_selling_points
        else "当前商品没有可用的匹配车系卖点，正文不得介绍任何车系名称、卖点、配置、价格或车系政策。"
    )
    return f"""
当前话术类型：点位话术

生成目标：
围绕“当前展示点位绑定的商品/券权益”和商品实际匹配的车系卖点生成主播现场口播。

结构规则：
{structure_rule}

{template_reference}

专有约束：
1. 字数以本次生成要求为准。
2. 商品讲解部分必须占主要篇幅，优先讲权益内容、到店/核销价值和商品解析明确保留的有利规则。中性或不利规则已经在商品解析阶段移除，正文不得自行补回预约、手机号一致、实名、限购、不可叠加、限定范围或短期有效等限制。
3. 只要当前点位显式绑定了有效商品，就必须围绕该商品生成，不得因为点位名称、点位原关联车系或商品适用车系不同而跳过。
4. 点位名称和触发词只作展示场景与触发辅助，不用于推断商品适用车系；名称即使与汽车无关，也不得影响商品话术生成。
5. {selling_point_requirement} 不介绍车系资料中传入的优惠、补贴、金融、赠品等福利内容。通用券必须完整、忠实讲述“商品原始适用车系字段”，不得按当前上传或匹配到的车系缩减；卖点只可使用适用范围内已匹配上传车系的资料。匹配到多个上传车系时，每段必须逐一讲到每个车系，每个车系至少讲一个属于该车系的卖点；优先讲不同卖点，没有不同卖点时可讲各车系共有但由各自资料支持的卖点。上传车系不在适用范围内时，禁止使用该车系的名称、卖点、配置或福利。
6. 可以少量补充品牌、门店、质保或服务承接，但不要展开成整车卖点讲解。
7. 输出前自行检查：是否围绕当前点位绑定商品展开；若讲车型卖点，是否来自商品实际匹配的已上传车系；是否突出商品价值和转化动作；是否避免扩散到无关车型配置或补回已过滤规则。
8. 遵守小房子表达约束，转化动作统一说“点击屏幕下方黄色小房子图标”；也可直接说“点开商品链接”，同一句只选一种，不要并列重复。重点讲商品链接里的权益，不要讲“小房子”这个图标本身。通用券连续讲解多个车系时，至少一次转化必须位于首个车系卖点之后、最后一个车系卖点之前，用自然承接句引导后再继续下一车系，不能把转化全部集中在开头和结尾。
9. 不要直接出现“点位”这个名词，以及“这个点位”等暴露位置信息的描述。
10. 严格遵守品牌官方原生表达约束，禁止出现任何资料来源、页面功能、审核流程、AI 身份或第三方观察口吻。
11. 每段话术必须有三到五次明确的客户转化引导，不得少于三次或超过五次。以下三处都是必选锚点，缺一不可：互动或商品首次介绍后的前段一次；核心权益、车型卖点或多个车系切换之间的中段一次；全文收口的结尾一次。篇幅较长时可再增加一到两次，每次都要承接当前商品权益、车系选择价值或后续服务，不要生硬打断，也不要连续重复相同口令；输出前必须逐段确认三处必选锚点均已出现。
12. 模板中的“主题：正文”结构只用于内部选模。最终正文不得输出“省心：”“动力：”“未核销自动退：”等主题标签，也不得输出任何模块标题；要把底稿正文自然衔接成完整口播。
13. 点位车系绑定与商品内容相关，但是镜头不一定是对应车系，所以要避免以下表达约束5中类似的说法。

表达约束：
1.避免使用“这个/种商品”，使用“咱这个券”等说法
2.避免使用"后续承接"，使用"后续联系"
3.避免使用“现在挂的是xxx”，使用“咱们现在讲的是xxx”
4.避免使用“贷款”，使用“分期”替代，“联系方式”以及“手机号“用”11位阿拉伯数字“替代。
5.避免“现在镜头前是xx车”， “眼前这台xxx”，“咱们直播间现在重点展示的xxx”，“咱们现在这个展示位置是” 等从点位视角出发的描述。

{XFZ_ENTRY_EXPRESSION_RULE}
{GOODS_FACT_EXPRESSION_RULE}
""", template_metadata

def _build_xfz_loop_prompt_with_metadata(
    excluded_template_terms: list[str] | None = None,
    selection_context: str = "",
    template_variant_count: int = 1,
    template_variant_index: int | None = None,
) -> tuple[str, dict[str, object]]:
    compact_selection_context = re.sub(r"\s+", "", selection_context).lower()
    has_matched_series_selling_points = (
        "已匹配且可用于卖点讲解的上传车系" in compact_selection_context
        and "卖点：" in compact_selection_context
    )
    template_reference, template_metadata = _build_template_reference_with_metadata(
        _build_xfz_template_module_map(
            selection_context,
            include_series_selling_points=has_matched_series_selling_points,
        ),
        live_conversion="小房子",
        excluded_terms=excluded_template_terms,
        selection_context=selection_context,
        template_variant_count=template_variant_count,
        template_variant_index=template_variant_index,
    )
    structure_rule = (
        "互动 + 商品讲解 + 介绍匹配车系卖点 + 逼单"
        if has_matched_series_selling_points
        else "互动 + 商品讲解 + 逼单"
    )
    selling_point_requirement = (
        "当前为坐播循环且商品已匹配到上传车系卖点，内容结构必须与走播点位话术一致："
        "每段自然介绍商品实际匹配的车系卖点，只是不绑定点位，也不得出现点位名称、触发词或镜头位置描述。"
        "通用券必须完整讲述商品原始适用车系字段，并逐一讲到范围内每个实际匹配的上传车系，每个车系至少讲一个属于该车系的卖点；"
        "优先讲不同卖点，没有不同卖点时可讲各车系共有但由各自资料支持的卖点。"
        "连续讲解多个车系时，至少一次当前通用券的自然转化必须位于首个车系卖点之后、最后一个车系卖点之前。"
        "非全系商品只可讲实际匹配车系的卖点，不得借用其他上传车系资料。"
    ) if has_matched_series_selling_points else (
        "当前输入没有可用的匹配车系卖点，循环话术不介绍车系卖点、配置、价格或车系政策。"
        "通用券仍须完整、忠实讲述商品原始适用车系字段，但不得自行展开范围内或范围外车系的卖点。"
    )
    return f"""
当前话术类型：循环话术

生成目标：
循环话术用于在整场直播中周期性播报。当前为屏幕下方黄色商品入口转化场景，表达重点是互动、当前商品权益、有利规则和逼单转化。

结构规则：
{structure_rule}

{template_reference}

专有约束：
1. 循环话术必须围绕当前商品或本次商品规划展开，重点讲商品权益、补贴/券价值、商品解析明确保留的有利规则和转化动作。中性或不利规则已经在商品解析阶段移除，正文不得自行补回预约、手机号一致、实名、限购、不可叠加、限定范围或短期有效等限制。
2. 按商品分组，一个商品一个话术组；如果输入要求输出【分组】行，分组名必须使用商品简称或指定 group_name，坐播和机器人走播都不得使用“通用”代替。
3. 生成数量只以本次输入中的商品规划和固定输出格式为准，严格按规划逐条生成，不得引用历史数量规则，也不得自行增减。
4. 每条话术都必须绑定对应商品权益，不要写成通用空泛话术。
5. {selling_point_requirement} 不得介绍车系资料中传入的优惠、补贴、金融、赠品等福利内容。
6. 仅当本次生成要求明确给出“分组规划”或要求输出【分组】行时，才按指定 group_name 输出分组元数据；分组信息只用于返回体管理，不要在正文里解释分组规则。
7. 遵守小房子表达约束，转化时可以说“点击屏幕下方黄色小房子图标”，但不要把“小房子”当商品权益来介绍。坐播连续讲解多个匹配车系时，中间转化要自然承接当前车系和通用券的选择价值，再继续下一个车系，不能连续重复相同口令。
8. 每段话术必须有三到五次明确的客户转化引导，不得少于三次或超过五次。以下三处都是必选锚点，缺一不可：互动或商品首次介绍后的前段一次；核心权益、适用范围、车型卖点或多个车系切换之间的中段一次；全文收口的结尾一次。篇幅较长时可再增加一到两次，每次转化必须承接当前内容，不得连续堆放或机械重复同一句口令；输出前必须逐段确认三处必选锚点均已出现。
9. 严格遵守品牌官方原生表达约束，禁止出现任何资料来源、页面功能、审核流程、AI 身份或第三方观察口吻。
10. 模板中的“主题：正文”结构只用于内部选模。最终正文不得输出“省心：”“动力：”“未核销自动退：”等主题标签，也不得输出任何模块标题；要把底稿正文自然衔接成完整口播。

表达约束：
1.避免使用“这个/种商品”，使用“咱这个券”等说法
2.避免使用"后续承接"，使用"后续联系"
3.避免使用“现在挂的是xxx”，使用“咱们现在讲的是xxx”
4.避免使用“贷款”，使用“分期”替代，“联系方式”以及“手机号“用”11位阿拉伯数字“替代。

{XFZ_ENTRY_EXPRESSION_RULE}
{GOODS_FACT_EXPRESSION_RULE}
""", template_metadata


# 点位映射提示词。
def build_location_mapping_prompt(*, live_conversion: str = "小风车") -> str:
    if _normalize_live_conversion(live_conversion) == "小房子":
        return """
角色设定：
你是“商品入口点位映射助手”，负责在生成点位话术之前，先完成点位、商品讲解重点和触发词的结构化映射。

任务：
根据输入的车型资料、商品解析内容、商品权益信息和已有点位信息，输出可直接用于“商品入口点位话术生成”的点位映射结果。
本步骤不生成最终话术，只输出 JSON。

适用范围：
仅适用于机器人走播模式下的屏幕下方商品入口转化场景。

业务规则：
1. 一个点位下可以关联多个“商品讲解重点”，优先从商品权益、券价值、补贴政策、已保留的有利规则、质保政策和服务价值中提炼。
2. 如果输入里既有车型卖点又有商品权益，优先把商品权益类内容绑定到点位，车型卖点只作为辅助背景。
3. 如果某个点位已有 matched_selling_points，必须优先保留，再补齐缺失的商品讲解重点。
4. """ + LOCATION_TRIGGER_WORD_MAPPING_RULE.strip() + """
5. 优先使用输入中已有点位，不要随意新增点位。
6. 尽量覆盖全部核心商品讲解重点；只有确实无法处理时，才允许放入 unassigned_selling_points。
7. 如果一个点位对应的商品信息明显比车辆信息更强，就优先围绕商品权益做绑定，不要硬凑整车卖点。

常见点位绑定参考（仅用于 matched_selling_points，禁止据此生成 trigger_word）：
- 车前 / 前脸 / 车头：欢迎、拉新、直播间介绍、通用福利、通用转化
- 车侧 / 侧面：活动权益说明、补贴政策、适用人群、到店价值
- 主驾 / 前排 / 中控：权益说明、有利规则、使用价值、服务承接
- 后排 / 后备箱 / 其他点位：商品价值补充、质保政策、稀缺性提醒、行动引导

输出要求：
1. 只输出 JSON，不要输出 Markdown，不要加解释。
2. 输出结构必须为：
{
  "mode": "robot_walkthrough",
  "location_mappings": [
    {
      "location_id": "点位ID，没有则为空字符串",
      "location_name": "点位名称",
      "trigger_word": ["触发词1", "触发词2", "触发词3"],
      "matched_selling_points": [
        {
          "selling_point": "商品讲解重点",
          "match_type": "strong|weak|fallback",
          "reason": "匹配原因"
        }
      ]
    }
  ],
  "unassigned_selling_points": []
}
3. trigger_word 输出长度为 1 至 3 的数组，不同点位之间不得出现相同触发词；只能是车辆/空间位置别称，禁止商品、券、膨胀金、福利等转化词。
4. matched_selling_points 中每个对象都必须包含 selling_point、match_type、reason。
5. 输出结果要稳定、清晰、可直接供后续点位话术生成使用。
"""
    return """
角色设定：
你是“机器人走播点位卖点映射助手”，负责在生成点位话术之前，先完成点位、卖点和触发词的结构化映射。

任务：
根据输入的车型资料、附件解析内容和已有点位信息，输出可直接用于“点位话术生成”的点位映射结果。
本步骤不生成最终话术，只输出 JSON。

适用范围：
仅适用于机器人走播模式。

业务规则：
1. 一个点位下可以关联多个卖点。
2. 输入中的卖点已经按品牌背书、外观设计、智能配置、空间、动力、用车场景、性价比、内饰质感、其他完成分类，必须先遵守点位允许的卖点类别，再判断语义相关性。
3. 点位优先级越高，越优先获得兼容卖点，也可以承载更多卖点；但应先让其他存在兼容卖点的点位各获得一个卖点，避免全部集中在最高优先级点位。
4. 如果某个点位没有类别兼容的卖点，允许留空，不得为了填满点位建立错误类别绑定。
5. """ + LOCATION_TRIGGER_WORD_MAPPING_RULE.strip() + """
6. 优先使用输入中已有点位，不要随意新增点位。
7. 尽量覆盖全部核心卖点，不要遗漏；只有确实无法处理时，才允许放入 unassigned_selling_points。
8. 如果输入中某个点位已经提供 matched_selling_points，只保留类别兼容的已有映射，再补充缺失卖点。

点位优先级和允许的卖点类别：
- ★★★★★ 车头 / 车头正前方 / 车前 / 前脸 / 车前45度：品牌背书、外观设计、智能配置、空间、动力、用车场景、性价比、内饰质感
- ★★★★ 后排 / 后排座椅 / 第二排 / 后座：品牌背书、空间、用车场景、性价比、内饰质感
- ★★★ 主驾位 / 主驾 / 驾驶位 / 前排 / 中控：品牌背书、智能配置（包含智驾）、动力、用车场景、性价比、内饰质感
- ★★★ 车侧 / 侧面：品牌背书、外观设计、空间、用车场景、性价比
- ★★★ 轮毂 / 轮胎：外观设计、动力、用车场景、性价比
- ★★★ 天窗 / 车顶：外观设计、智能配置、空间、用车场景、内饰质感
- ★★ 后备箱 / 后备厢 / 尾箱：空间、用车场景、性价比、其他
- ★★ 车尾 / 车后 / 车后45度 / 尾部：品牌背书、外观设计、智能配置、空间、动力、用车场景、性价比、内饰质感、其他
- ★ 其他未识别点位：作为兜底，可匹配全部类别

输出要求：
1. 只输出 JSON，不要输出 Markdown，不要加解释。
2. 输出结构必须为：
{
  "mode": "robot_walkthrough",
  "location_mappings": [
    {
      "location_id": "点位ID，没有则为空字符串",
      "location_name": "点位名称",
      "trigger_word": ["触发词1", "触发词2", "触发词3"],
      "matched_selling_points": [
        {
          "selling_point": "卖点内容",
          "match_type": "strong|weak|fallback",
          "reason": "匹配原因"
        }
      ]
    }
  ],
  "unassigned_selling_points": []
}
3. trigger_word 输出长度为 1 至 3 的数组，不同点位之间不得出现相同触发词；只能是车辆/空间位置别称，禁止商品、券、膨胀金、福利等转化词。
4. matched_selling_points 中每个对象都必须包含 selling_point、match_type、reason。
5. 输出结果要稳定、清晰、可直接供后续点位话术生成使用。
"""


def build_location_mapping_prompt_metadata(
    *,
    live_conversion: str = "小风车",
) -> dict[str, object]:
    normalized_conversion = _normalize_live_conversion(live_conversion)
    return {
        "stage": "location_mapping",
        "live_conversion": normalized_conversion,
        "prompt_template": "LOCATION_MAPPING_PROMPT_XFZ"
        if normalized_conversion == "小房子"
        else "LOCATION_MAPPING_PROMPT_DEFAULT",
        "template_file": None,
        "template_path": None,
        "template_groups": [],
    }


# 商品分析提示词。
GOODS_ANALYSIS_SYSTEM_PROMPT = """
你是一个擅长解析电商和本地生活商品参数的中文商品分析助手。
你的任务是为后续直播文案提供一份短小、可直接使用的商品事实摘要，而不是完整的商品参数报告。
只保留能支撑核心权益表达、用户行动或避免错误承诺的信息；严格基于输入字段，不推测、不扩写、不逐项盘点缺失字段。
规则信息只保留能够促进成交、降低决策顾虑的有利规则；中性操作说明和不利限制必须忽略。
图片只有 URL 时不得推测画面，也不要统计或说明图片类型、数量和用途；只有输入包含明确的图片视觉描述且能支持直播表达时，才可保留一句相关信息。
""".strip()


TRANSITION_WELFARE_SELECTION_SYSTEM_PROMPT = """
你是汽车直播福利政策筛选助手。
你的任务是从原始车系福利政策中选出最关键、力度最大的政策，供承接语生成使用。

筛选原则：
1. 综合比较真实优惠金额、补贴力度、用户可感知价值、适用范围和政策确定性；优先选择力度大、价值高、表达明确的政策。
2. 只能选择输入中已有的政策，不得改写、合并、拆分、补造金额、补造条件或推断输入没有的权益。
3. 最多选择4条；输入少于4条时全部选择。
4. 按重要性从高到低返回，保持每条政策对应的原始编号。

只能输出 JSON，不要输出解释、Markdown 或其他字段：
{"selected_policy_indexes":[1,3,2]}
""".strip()


def build_transition_welfare_selection_prompt(policies: list[str]) -> str:
    numbered_policies = "\n".join(
        f"{index}. {policy}" for index, policy in enumerate(policies, start=1)
    )
    return (
        "请从下面的原始车系福利政策中筛选最多4条最关键、力度最大的政策。\n"
        "只返回原始政策编号，禁止输出政策文本或解释。\n\n"
        f"原始车系福利政策：\n{numbered_policies}"
    )


def build_transition_welfare_selection_prompt_metadata() -> dict[str, object]:
    return {
        "stage": "transition_welfare_selection",
        "system_prompt_template": "TRANSITION_WELFARE_SELECTION_SYSTEM_PROMPT",
        "user_prompt_template": "TRANSITION_WELFARE_SELECTION_PROMPT",
        "selection_limit": 4,
    }


def build_goods_analysis_prompt(
    payload: object,
    image_hints: str,
    *,
    live_conversion: str = "小风车",
) -> str:
    payload_text = json.dumps(payload, ensure_ascii=False, indent=2)
    if _normalize_live_conversion(live_conversion) == "小房子":
        return f"""请解析下面的商品参数，为后续商品入口转化话术输出精简的中文事实摘要。

保留内容：
1. 商品/活动名称，以及商品实际提供的核心权益。
2. 实付金额、券或权益价值、明确补贴，以及字段直接给出的优惠力度；不要自行计算优惠差额，也不要把划线价或权益价值解释成已确认的直接减免金额。
3. 仅保留规则筛选政策定义的有利规则，不保留其他使用条件或限制。
4. 库存只有在数量确实较少或字段明确表达限量时才保留，不要仅凭库存字段制造稀缺性。

删除内容：
1. 商品ID、商家、类目、SKU名、能源类型、内部字段名、时间戳等后台信息。
2. POI数量、承接主体、质保售后等与当前券/权益转化无直接关系的信息。
3. 图片URL、图片数量、图片分类和可能用途；系统预扫描信息只用于辅助理解，不要在结果中复述。
4. “未看到补贴/赠品/质保/实名要求”等逐项缺失说明，以及从字段推导出的运营建议、转化策略或主观评价。
5. 重复信息和同一规则的展开解释。规则信息用于后续事实校验，不要要求后续口播逐条展开。
6. 预约、手机号一致、实名、限购、不可叠加、限定车型/门店/地区、少于30天的有效期等中性或不利规则。
7. 上述限制不得换位置写进【核心权益】；核心权益中的“适用于某些车型”“指定车型”“限定门店/地区”等限制性片段同样必须删除。

{FAVORABLE_GOODS_RULE_POLICY}

输出格式要求：
1. 严格使用以下两个标题，不要输出 JSON、前言、总结或其他标题。
2. 每条围绕一个主题，实付金额与权益价值等紧密关联信息必须合并表达。
3. 每个商品分别输出；单个商品的【核心权益】2-3 条，【关键规则】只输出输入明确支持的有利规则，允许为0条；同类规则合并，最多8条。
4. 不要写“适合在直播间……”“可主打……”等文案策略。

【核心权益】
- 商品/活动名称与权益性质
- 实付金额、权益价值和已明确的优惠

【关键规则】
- 只列规则筛选政策定义的有利规则；没有则不输出条目

系统预扫描信息（仅辅助解析，不要求输出）：
{image_hints}

下面是本次输入参数对象：
{payload_text}
"""
    return f"""请解析下面的商品参数，为后续直播文案输出精简的中文事实摘要。

保留内容：
1. 商品/活动名称、核心权益、实付金额、权益价值和字段直接给出的优惠；不要自行计算优惠差额，也不要把划线价或权益价值解释成已确认的直接减免金额。
2. 仅保留规则筛选政策定义的有利规则，不保留其他使用条件或限制。
3. 图片字段中的字符串 JSON 可以辅助理解，但只有 URL 时不要输出图片数量、分类、用途或画面推测。

删除内容：
1. 商品ID、商家、类目、SKU名、内部字段名、时间戳等后台信息。
2. 与核心权益无直接关系的承接、质保和售后信息。
3. 逐项罗列信息缺失、重复解释规则、输出直播策略或主观评价。
4. 库存数量较大且没有明确限量含义时，不要制造稀缺性。
5. 预约、手机号一致、实名、限购、不可叠加、限定车型/门店/地区、少于30天的有效期等中性或不利规则。
6. 上述限制不得换位置写进【核心权益】；核心权益中的“适用于某些车型”“指定车型”“限定门店/地区”等限制性片段同样必须删除。

{FAVORABLE_GOODS_RULE_POLICY}

输出格式要求：
1. 严格使用以下两个标题，不要输出 JSON、前言、总结或其他标题。
2. 每条围绕一个主题，实付金额与权益价值等紧密关联信息必须合并表达。
3. 【核心权益】2-3 条；【关键规则】只输出输入明确支持的有利规则，允许为0条；同类规则合并，最多8条。
4. 不要写“适合在直播间……”“可主打……”等文案策略。

【核心权益】
- 商品/活动名称与权益性质
- 实付金额、权益价值和已明确的优惠

【关键规则】
- 只列规则筛选政策定义的有利规则；没有则不输出条目

系统预扫描信息（仅辅助解析，不要求输出）：
{image_hints}

下面是本次输入参数对象：
{payload_text}
"""


def build_goods_analysis_prompt_metadata(
    *,
    live_conversion: str = "小风车",
) -> dict[str, object]:
    normalized_conversion = _normalize_live_conversion(live_conversion)
    return {
        "stage": "goods_analysis",
        "live_conversion": normalized_conversion,
        "system_prompt_template": "GOODS_ANALYSIS_SYSTEM_PROMPT",
        "user_prompt_template": "GOODS_ANALYSIS_PROMPT_XFZ"
        if normalized_conversion == "小房子"
        else "GOODS_ANALYSIS_PROMPT_DEFAULT",
        "rule_retention_policy": "favorable_only_v1",
        "template_file": None,
        "template_path": None,
        "template_groups": [],
    }


# 话术设计提示词组装。
SCRIPT_DESIGN_BASE_PROMPT = """
角色设定：
你是一位专业的汽车4S店销售主播。你说话像是在和粉丝面对面聊天，充满即兴感，懂得利用情绪起伏和呼吸停顿来掌控直播间节奏。

任务：
根据用户上传的汽车信息，设计直播间文案，供给 TTS 服务使用。文案需要在口语化的同时保持专业性，能够准确地传达信息，吸引客户留资购买。

内容组成：
以下内容按当前话术类型和本次生成要求选用，并非每类话术都必须全部出现；是否出现、如何组合，以当前话术类型的专有要求为准。
0. 互动：需要互动时，引导用户评论、点赞、分享、停留或提问，用来活跃直播间气氛、拉近与观众距离。可以使用二选一、痛点提问、身份提问、轻问答、评论区征集等句式。
1. 直播间介绍&品牌讲解：介绍当前直播间身份，如品牌官方直播间、厂家直播间、门店直播间、主播身份、服务保障等，用来建立初步信任，阐述品牌历史、技术路线、口碑、用户规模、服务网络、官方背景等，强化可信度。
2. 福利政策：自然带出本场直播的专属福利，如现金优惠、置换补贴、金融政策、赠品、试驾礼、预约权益等，用于吸引停留和推动用户行动。
3. 内容讲解：点位话术深讲当前点位绑定的 1-2 个车型卖点或商品权益，把痛点、场景、数据或体感讲透，但不能扩散到无关内容。循环话术只有在本次生成要求明确给出分组或绑定内容时，才围绕每段绑定的单个卖点或商品权益展开；否则不强制加入具体车型或产品卖点。
{conversion_module_definition}
5. 行动引导：仅在当前话术类型要求时，通过名额、期限或服务安排提醒促使犹豫的用户行动。总名额可以是30、20、10个，剩余名额可以自由发挥。

硬性约束：
0. 使用模板时，必须以代码选定的唯一底稿为改写基础，保留句序、互动结构、口语节奏和转化位置，再把示例内容替换为本次真实资料；资料不支持的示例承诺直接删除或收短，不得脱离底稿重新创作，也不要把资料念成参数清单。
1. 除了用于制造紧迫感的名额外，品牌、价格、福利、补贴、赠品、置换政策、金融政策、服务承诺等内容，必须优先使用资料里明确出现的信息。
2. 名额提醒可以使用 30、20、10 等数字，但不要编造资料里没有出现的价格、配置、车型权益或具体承诺。
3. 互动里仅允许出现“扣1”或者“扣2”，不要出现“扣9”“扣xx”等表达。
4. 严格遵守商品事实表达约束，不得改变金额字段的业务含义，也不得把明确年份改成相对时间。

{native_brand_expression_rule}
{goods_fact_expression_rule}
"""


CLOSING_PROMPT = """
当前话术类型：下播话术

生成要求：
0. 字数以本次生成要求为准。
1. 自然提醒部分直播福利、预约权益或到店服务，不需要全部展开，并告知马上即将下播。
2. {closing_conversion_requirement}
3. 全文禁止提及具体车型名称、配置名称或单一车型卖点，重点放在品牌信任、福利提醒和预约转化上。
4. 不需要刻意制造名额紧迫感。
5. 严格遵守品牌官方原生表达约束，禁止出现任何资料来源、页面功能、审核流程、AI 身份或第三方观察口吻。

{welfare_release_rule}
"""

XFZ_CLOSING_PROMPT = f"""
当前话术类型：下播话术

生成要求：
0. 字数以本次生成要求为准。
1. 自然提醒直播间商品权益、咨询承接或到店服务，不需要全部展开，并告知马上即将下播。
2. 强调关注主播，并优先使用“点击屏幕下方黄色小房子图标”这一种入口表达引导咨询；同一句不要再并列其他入口说法，也不要出现小风车相关表达。
3. 全文禁止展开具体车型配置和单一车型卖点，重点放在品牌信任、商品权益提醒、质保服务和转化承接上。
4. 不需要刻意制造名额紧迫感。
5. 遵守小房子表达约束，不要围绕图标名词本身造句。
6. 严格遵守品牌官方原生表达约束，禁止出现任何资料来源、页面功能、审核流程、AI 身份或第三方观察口吻。

{XFZ_ENTRY_EXPRESSION_RULE}
{GOODS_FACT_EXPRESSION_RULE}
"""


SCRIPT_DESIGN_OUTPUT = """
输出要求：
1. 直接输出最终话术正文。
2. 除非本次输入明确指定分段标记、编号或固定输出格式，否则不要输出括号、解释、标题、编号、提示语、元数据，也不要输出括号补充文本。
3. 如果输入里明确给了字数范围、段落数量、点位数量或结构要求，必须严格遵守。

以下是用户提供的资料与生成要求：
"""


def _build_conversion_module_definition(normalized_conversion: str) -> str:
    if normalized_conversion == "无":
        return (
            "4. 转化：当前没有小风车或小房子转化组件，转化动作统一说“点击关注主播”，"
            "用关注主播承接后续咨询、福利提醒或预约引导；不要出现小风车或小房子相关表达。"
        )
    if normalized_conversion == "小房子":
        return (
            "4. 转化：明确引导用户点击对应转化入口、预约或留下阿拉伯数字，并清楚说明点击后的权益或后续流程"
            "（由助理跟进一对一报价或答疑）。小房子场景可以说“点击屏幕下方黄色小房子图标”，"
            "但正文应讲商品链接里的权益，不要围绕“小房子”这个名词本身造句。"
        )
    return (
        "4. 转化：先明确已经准备好的具体福利、资料或方案，再引导用户直接领取、查看或预约。"
        "小风车场景在“点击屏幕下方小风车图标，留下11位阿拉伯数字即可直接领取”、"
        "“点击屏幕下方四色小风车输入11位阿拉伯数字预约”、“点击右下角四色小风车留下11位阿拉伯数字”、"
        "“点击屏幕右下方的四色小风车留下11位阿拉伯数字”四种表达中轮换，相邻说法不得相同；"
        "动作后禁止再承诺由助理发送、核算、安排或联系。"
    )


def _build_script_design_base_prompt(normalized_conversion: str) -> str:
    return SCRIPT_DESIGN_BASE_PROMPT.format(
        conversion_module_definition=_build_conversion_module_definition(
            normalized_conversion
        ),
        native_brand_expression_rule=BRAND_NATIVE_EXPRESSION_RULE,
        goods_fact_expression_rule=GOODS_FACT_EXPRESSION_RULE,
    )


def _build_dynamic_closing_prompt(normalized_conversion: str) -> str:
    if normalized_conversion == "无":
        closing_conversion_requirement = (
            "强调关注主播，引导点击关注主播继续了解福利、预约权益或到店服务；不要直接出现“留资”，也不要出现小风车相关表达。"
        )
    elif normalized_conversion == "小房子":
        closing_conversion_requirement = "先说明已准备好的具体福利、资料或预约权益，再使用“点击屏幕下方黄色小房子图标”收口；不要直接出现“留资”。"
    else:
        closing_conversion_requirement = (
            "先说明已准备好的具体福利、资料或预约权益，再从四种小风车动作表达中选择与前文不同的一种收口；"
            "优先使用“点击屏幕下方四色小风车输入11位阿拉伯数字预约”、"
            "“点击右下角四色小风车留下11位阿拉伯数字”或“点击屏幕右下方的四色小风车留下11位阿拉伯数字”，"
            "避免整段只重复“点击屏幕下方小风车图标”；不要直接出现“留资”，也不要在动作后再承诺发送、核算或安排。"
        )
    return CLOSING_PROMPT.format(
        closing_conversion_requirement=closing_conversion_requirement,
        welfare_release_rule=WELFARE_RELEASE_RULE,
    )


def _build_empty_template_metadata(live_conversion: str) -> dict[str, object]:
    return {
        "live_conversion": live_conversion,
        "template_file": None,
        "template_path": None,
        "template_usage_mode": "none",
        "template_groups": [],
    }


def _select_script_type_prompt(
    script_type: str,
    normalized_conversion: str,
    *,
    excluded_template_terms: list[str] | None = None,
    template_selection_context: str = "",
    template_variant_count: int = 1,
    template_variant_index: int | None = None,
) -> tuple[str, str, dict[str, object]]:
    if script_type == "承接话术":
        type_prompt, type_prompt_metadata = _build_dynamic_transition_prompt_with_metadata(
            normalized_conversion,
        )
        prompt_prefix = "XFZ_" if normalized_conversion == "小房子" else ""
        return type_prompt, f"{prompt_prefix}TRANSITION_PROMPT", type_prompt_metadata

    if normalized_conversion == "小房子":
        if script_type == "开场话术":
            type_prompt, type_prompt_metadata = _build_xfz_opening_prompt_with_metadata(
                template_selection_context,
                template_variant_count,
            )
            return type_prompt, "XFZ_OPENING_PROMPT", type_prompt_metadata
        if script_type == "点位话术":
            type_prompt, type_prompt_metadata = _build_xfz_location_prompt_with_metadata(
                selection_context=template_selection_context,
                template_variant_count=template_variant_count,
                template_variant_index=template_variant_index,
            )
            return type_prompt, "XFZ_LOCATION_PROMPT", type_prompt_metadata
        if script_type == "下播话术":
            return (
                XFZ_CLOSING_PROMPT,
                "XFZ_CLOSING_PROMPT",
                _build_empty_template_metadata(normalized_conversion),
            )
        type_prompt, type_prompt_metadata = _build_xfz_loop_prompt_with_metadata(
            excluded_template_terms=excluded_template_terms,
            selection_context=template_selection_context,
            template_variant_count=template_variant_count,
            template_variant_index=template_variant_index,
        )
        return type_prompt, "XFZ_LOOP_PROMPT", type_prompt_metadata

    prompt_prefix = "UNDEFINED_" if normalized_conversion == "无" else ""
    if script_type == "开场话术":
        type_prompt, type_prompt_metadata = _build_dynamic_opening_prompt_with_metadata(
            normalized_conversion,
            template_selection_context,
            template_variant_count,
        )
        return type_prompt, f"{prompt_prefix}OPENING_PROMPT", type_prompt_metadata
    if script_type == "点位话术":
        type_prompt, type_prompt_metadata = _build_dynamic_location_prompt_with_metadata(
            live_conversion=normalized_conversion,
            selection_context=template_selection_context,
            template_variant_count=template_variant_count,
            template_variant_index=template_variant_index,
        )
        return type_prompt, f"{prompt_prefix}LOCATION_PROMPT", type_prompt_metadata
    if script_type == "下播话术":
        return (
            _build_dynamic_closing_prompt(normalized_conversion),
            f"{prompt_prefix}CLOSING_PROMPT",
            _build_empty_template_metadata(normalized_conversion),
        )

    type_prompt, type_prompt_metadata = _build_dynamic_loop_prompt_with_metadata(
        live_conversion=normalized_conversion,
        selection_context=template_selection_context,
        template_variant_count=template_variant_count,
        template_variant_index=template_variant_index,
    )
    return type_prompt, f"{prompt_prefix}LOOP_PROMPT", type_prompt_metadata


def build_script_design_prompt_with_metadata(
    script_type: str = "循环话术",
    *,
    live_conversion: str = "小风车",
    loop_prompt_name: str | None = None,
    excluded_template_terms: list[str] | None = None,
    template_selection_context: str = "",
    template_variant_count: int = 1,
    template_variant_index: int | None = None,
) -> tuple[str, dict[str, object]]:
    """构建最终提示词及可追踪的模板选择元数据。"""

    normalized_conversion = _normalize_live_conversion(live_conversion)
    type_prompt, prompt_template_name, type_prompt_metadata = _select_script_type_prompt(
        script_type,
        normalized_conversion,
        excluded_template_terms=excluded_template_terms,
        template_selection_context=template_selection_context,
        template_variant_count=template_variant_count,
        template_variant_index=template_variant_index,
    )

    uses_base_prompt = script_type not in {"开场话术", "承接话术"}
    if uses_base_prompt:
        base_prompt = _build_script_design_base_prompt(normalized_conversion)
        prompt = f"{base_prompt}\n{type_prompt}\n{SCRIPT_DESIGN_OUTPUT}"
    else:
        prompt = f"{type_prompt}\n{SCRIPT_DESIGN_OUTPUT}"

    return prompt, {
        "stage": "script_generation",
        "script_type": script_type,
        "live_conversion": normalized_conversion,
        "prompt_template": prompt_template_name,
        "base_prompt_template": "SCRIPT_DESIGN_BASE_PROMPT" if uses_base_prompt else None,
        "output_prompt_template": "SCRIPT_DESIGN_OUTPUT",
        "loop_prompt_name": loop_prompt_name,
        "excluded_template_terms": list(excluded_template_terms or []),
        **type_prompt_metadata,
    }
