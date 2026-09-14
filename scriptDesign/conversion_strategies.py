"""不同转化组件对应的措辞、长度和话术数量策略。

策略对象将小风车、小房子和无组件场景的规则与编排流水线隔离开来。
它们只返回约束，不调用模型，也不修改请求数据。
"""

from __future__ import annotations

from typing import Any, Dict, List

from .pipeline_helpers import merge_unique_items, normalize_text


LOCATION_COPY_COUNT = 2


def is_xfz_conversion(form_data: Dict[str, Any]) -> bool:
    return normalize_text(form_data.get("live_conversion")) == "小房子"


def is_robot_walkthrough_mode(form_data: Dict[str, Any]) -> bool:
    return form_data.get("live_mode") in (2, "2") or normalize_text(form_data.get("mode")) == "机器人走播"


def is_sit_live_mode(form_data: Dict[str, Any]) -> bool:
    return form_data.get("live_mode") in (1, "1") or normalize_text(form_data.get("mode")) == "坐播"


class ConversionStrategy:
    """所有转化组件共用的基础约束策略。"""

    name = "default"

    def is_xfz(self) -> bool:
        return False

    def primary_talking_points(
        self,
        form_data: Dict[str, Any],
        model_item: Dict[str, Any],
    ) -> List[str]:
        return merge_unique_items(model_item.get("selling_points") or [])

    def conversion_requirement(
        self,
        form_data: Dict[str, Any],
        *,
        script_type: str,
    ) -> str:
        return ""

    def script_length_requirement(
        self,
        form_data: Dict[str, Any],
        *,
        script_type: str,
    ) -> str:
        requirements = {
            "开场话术": "字数要求：控制在100字左右。",
            "点位话术": "字数要求：每条控制在350-600字。",
            "循环话术": "字数要求：每条控制在250-450字。",
            "下播话术": "字数要求：控制在100字左右。",
        }
        return requirements.get(script_type, "")

    def location_copy_count(self, form_data: Dict[str, Any]) -> int:
        return LOCATION_COPY_COUNT


class XfcStrategy(ConversionStrategy):
    """小风车留资组件的转化规则。"""

    name = "xfc"

    def conversion_requirement(
        self,
        form_data: Dict[str, Any],
        *,
        script_type: str,
    ) -> str:
        if script_type not in {"点位话术", "循环话术"}:
            return ""
        return (
            "每条话术必须包含3-5次明确的小风车行动引导，不得少于3次或超过5次。"
            "在“点击屏幕下方小风车图标，留下11位阿拉伯数字即可直接领取”、"
            "“点击屏幕下方四色小风车输入11位阿拉伯数字预约”、"
            "“点击右下角四色小风车留下您的11位阿拉伯数字”、"
            "“点击屏幕右下方的四色小风车留下11位阿拉伯数字”四种表达中轮换："
            "3次转化至少使用2种表达，4-5次至少使用3种表达，相邻两次不得相同。"
            "至少一次位于前半段并承接首项福利，至少一次位于中段并承接品牌、卖点或补充福利，"
            "至少一次位于结尾并承接预约、留资或门店服务；不得把多次转化连续堆放。"
            "每次点击要承接不同目的，从领取报价或政策、预约试驾、核算分期或置换方案、安排顾问服务中选择与上下文匹配的动作。"
            "每次都必须先说清已经准备好的具体福利、资料或方案，再用小风车动作引导直接领取、查看或预约。"
            "禁止先要求点击或留下号码，再说由小助理、顾问发送、核算、安排、联系或讲解。"
            "所选模板已有的点击动作计入对应转化位置，缺少必要位置时自然补入。"
        )


class UndefinedStrategy(ConversionStrategy):
    """直播间没有转化组件时的兜底规则。"""

    name = "undefined"

    def conversion_requirement(
        self,
        form_data: Dict[str, Any],
        *,
        script_type: str,
    ) -> str:
        return (
            "当前没有小风车或小房子转化组件。需要转化、预约或承接咨询时，统一说“点击关注主播”，"
            "用关注主播承接后续福利提醒、预约权益或到店咨询；不要出现小风车或小房子相关表达。"
        )


class XfzStrategy(ConversionStrategy):
    """黄色小房子商品入口的购买转化规则。"""

    name = "xfz"

    def is_xfz(self) -> bool:
        return True

    def primary_talking_points(
        self,
        form_data: Dict[str, Any],
        model_item: Dict[str, Any],
    ) -> List[str]:
        return merge_unique_items(model_item.get("selling_points") or [])

    def conversion_requirement(
        self,
        form_data: Dict[str, Any],
        *,
        script_type: str,
    ) -> str:
        if script_type == "开场话术":
            return (
                "当前为屏幕下方黄色商品入口转化场景，开场重点是建立直播间信任和福利期待，"
                "车仅作为展示背景，不要展开具体车型配置。转化动作统一说“点击屏幕下方黄色小房子图标”；"
                "也可直接说“点开商品链接”，但同一句只选一种，不要并列重复；也不要把“小房子”作为商品名、权益名或讲解对象。"
            )
        if script_type == "下播话术":
            return (
                "当前为屏幕下方黄色商品入口转化场景，下播提醒重点强调商品权益咨询、门店服务承接和入口点击咨询，"
                "转化动作统一说“点击屏幕下方黄色小房子图标”；也可直接说“点开商品链接”，同一句只选一种，不要并列重复。"
                "不要使用小风车相关表达，也不要围绕“小房子”这个图标名词本身造句。"
            )
        if script_type == "点位话术":
            return (
                "当前为屏幕下方黄色商品入口转化场景，点位话术要围绕当前点位绑定的商品/券权益展开，"
                "重点讲券价值、商品解析明确保留的有利规则、商品实际匹配的车系卖点和转化动作。"
                "通用券先说明实际匹配的适用车系范围，再从范围内选择车系卖点；范围外车系不得进入话术。"
                "不得自行补充预约、手机号一致、实名、限购、不可叠加、限定范围或短期有效等中性或不利规则。"
                "需要转化时统一说“点击屏幕下方黄色小房子图标”；也可直接说“点开商品链接”，但同一句只选一种，不要用“或者”连写多个入口说法。"
                "不要把“小房子”和价格、权益、规则、值不值等内容组合成口播句。"
                "每条必须包含3-5次明确转化，不得少于3次或超过5次；前段、中段、结尾各一次是缺一不可的必选锚点，"
                "每次承接当前商品权益、车型卖点或后续服务，不得连续堆放或机械重复，输出前逐段确认三处均已出现。"
            )
        if script_type == "循环话术":
            if is_robot_walkthrough_mode(form_data):
                return (
                    "当前为屏幕下方黄色商品入口转化的走播循环话术，整体要围绕当前商品权益、商品解析明确保留的有利规则和转化动作展开，"
                    "不要写成车型卖点讲解；通用券只说明适用车系范围，不展开车系卖点。"
                    "不得自行补充预约、手机号一致、实名、限购、不可叠加、限定范围或短期有效等中性或不利规则。"
                    "转化动作统一说“点击屏幕下方黄色小房子图标”；也可直接说“点开商品链接”，同一句只选一种，不要并列重复。"
                    "不要把“小房子”作为商品名、权益名、句子主语或讲解对象。"
                    "每条必须包含3-5次明确转化，不得少于3次或超过5次；前段、中段、结尾各一次是缺一不可的必选锚点，"
                    "每次承接当前商品权益或后续服务，不得连续堆放或机械重复，输出前逐段确认三处均已出现。"
                )
            return (
                "当前为屏幕下方黄色商品入口转化的坐播循环话术，内容结构与走播点位话术一致，"
                "按照互动、商品讲解、商品实际匹配的车系卖点和逼单转化自然展开，但不绑定或描述任何点位。"
                "通用券先完整说明原始适用车系范围，再逐一讲解范围内实际匹配上传车系的卖点；非全系商品只讲实际匹配车系的卖点。"
                "没有匹配车系或可用卖点时只讲商品，不得借用其他车系资料。转化动作统一说“点击屏幕下方黄色小房子图标”；"
                "不得自行补充预约、手机号一致、实名、限购、不可叠加、限定范围或短期有效等中性或不利规则。"
                "也可直接说“点开商品链接”，但同一句只选一种，不要并列重复；正文讲商品链接里的权益，"
                "不要围绕“小房子”这个图标名词本身造句。"
                "每条必须包含3-5次明确转化，不得少于3次或超过5次；前段、中段、结尾各一次是缺一不可的必选锚点，"
                "每次承接当前商品权益、车型卖点或后续服务，不得连续堆放或机械重复，输出前逐段确认三处均已出现。"
            )
        return ""

    def script_length_requirement(
        self,
        form_data: Dict[str, Any],
        *,
        script_type: str,
    ) -> str:
        if script_type == "循环话术":
            if is_robot_walkthrough_mode(form_data):
                return "字数要求：每条控制在300-400字。"
            return (
                "字数要求：每条通常以600-1000字为目标；商品和车型信息较多时，"
                "允许自然扩展至1200字左右，内容完整、表达自然优先。"
            )
        requirements = {
            "开场话术": "字数要求：控制在100-150字。",
            "点位话术": (
                "字数要求：每条通常以600-1000字为目标；商品和车型信息较多时，"
                "允许自然扩展至1200字左右，内容完整、表达自然优先。"
            ),
            "下播话术": "字数要求：控制在100-150字。",
        }
        return requirements.get(script_type, "")

    def location_copy_count(self, form_data: Dict[str, Any]) -> int:
        return 3


def get_conversion_strategy(form_data: Dict[str, Any]) -> ConversionStrategy:
    """返回与标准化转化方式匹配的策略。"""

    live_conversion = normalize_text(form_data.get("live_conversion"))
    if live_conversion == "小房子":
        return XfzStrategy()
    if live_conversion == "小风车":
        return XfcStrategy()
    return UndefinedStrategy()
