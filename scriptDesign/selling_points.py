"""对卖点进行分类、汇总，并关联到车型卡片。"""

from __future__ import annotations

import json
import re
from typing import Any, Awaitable, Callable, Dict, List

from .pipeline_helpers import (
    _build_model_title,
    format_vehicle_level_label,
    merge_unique_items,
    normalize_text,
)
from .prompts import SERIES_SELLING_POINTS_SUMMARY_PROMPT


SELLING_POINT_CATEGORIES = (
    "品牌背书",
    "外观设计",
    "智能配置",
    "空间",
    "动力",
    "用车场景",
    "性价比",
    "内饰质感",
    "其他",
)

_SELLING_POINT_CATEGORY_KEYWORDS = {
    "品牌背书": (
        "品牌", "口碑", "销量", "销冠", "冠军", "保值", "历史", "技术积淀",
        "全球", "品质", "可靠", "安全认证", "权威", "获奖",
    ),
    "外观设计": (
        "外观", "造型", "设计", "前脸", "格栅", "灯组", "大灯", "尾灯", "车身线条",
        "腰线", "轮廓", "姿态", "颜值", "辨识度", "运动感", "轮毂", "车漆",
    ),
    "智能配置": (
        "智能", "智驾", "辅助驾驶", "自动驾驶", "车机", "芯片", "座舱", "语音",
        "屏", "双联屏", "互联", "CarPlay", "导航", "泊车", "雷达", "影像", "OTA", "L2", "8155",
    ),
    "空间": (
        "空间", "轴距", "宽敞", "后排", "腿部", "头部", "后备箱", "后备厢", "尾箱",
        "储物", "装载", "容积", "车长", "车宽", "车高", "车身尺寸", "大车身",
        "座椅布局", "灵活布局", "大五座", "六座", "七座", "八座", "九座",
    ),
    "动力": (
        "动力", "发动机", "电机", "马力", "扭矩", "零百", "加速", "变速箱", "续航",
        "油耗", "能耗", "操控", "底盘", "悬架", "四驱", "两驱", "驾驶感",
    ),
    "用车场景": (
        "家用", "家庭", "通勤", "代步", "自驾", "出游", "露营", "长途", "越野",
        "城市", "接娃", "返乡", "商务", "多人出行", "全家", "场景",
    ),
    "性价比": (
        "性价比", "价格", "售价", "预算", "十万级", "入门", "高配低价", "物超所值",
        "超值", "同级", "低成本", "用车成本", "每公里", "不到1毛", "一毛", "省钱",
        "经济", "实惠", "金融", "低首付", "分期", "贴息",
    ),
    "内饰质感": (
        "内饰", "质感", "用料", "做工", "软包", "皮质", "座椅", "氛围灯", "舒适",
        "通风", "加热", "按摩", "NVH", "静谧", "隔音", "豪华", "精致", "触感", "中控台",
    ),
}

_SELLING_POINT_CATEGORY_PRIORITY_PATTERNS = (
    ("内饰质感", re.compile(r"(?:NVH|静谧|隔音|通风|加热|按摩)", re.I)),
    (
        "空间",
        re.compile(
            r"(?:车长|车宽|车高|轴距|车身尺寸|大车身|\d+(?:\s*[/、和]\s*\d+)*\s*座|灵活布局)",
            re.I,
        ),
    ),
    ("性价比", re.compile(r"(?:每公里|用车成本|不到\s*1\s*毛|低成本)", re.I)),
    ("智能配置", re.compile(r"(?:CarPlay|双联屏|语音控制|车机互联)", re.I)),
)


def classify_selling_point(value: Any) -> str:
    text = normalize_text(value)
    if not text:
        return "其他"
    for category, pattern in _SELLING_POINT_CATEGORY_PRIORITY_PATTERNS:
        if pattern.search(text):
            return category
    scored_categories: list[tuple[int, int, str]] = []
    for order, category in enumerate(SELLING_POINT_CATEGORIES[:-1]):
        matched_keywords = [
            keyword
            for keyword in _SELLING_POINT_CATEGORY_KEYWORDS[category]
            if keyword.lower() in text.lower()
        ]
        if matched_keywords:
            scored_categories.append(
                (sum(len(keyword) for keyword in matched_keywords), -order, category)
            )
    if not scored_categories:
        return "其他"
    return max(scored_categories)[2]


def classify_selling_points(points: List[str]) -> Dict[str, str]:
    return {
        point: classify_selling_point(point)
        for point in merge_unique_items(points or [])
    }


class SeriesSellingPointsPreparer:
    """为每个车系准备一组去重后的卖点。

    明确提供的源数据优先；模型摘要用于归并冗长资料，失败时回退到确定性的本地提取。
    """

    def __init__(
        self,
        *,
        run_stage: Callable[..., Awaitable[str]],
        default_model: str,
    ) -> None:
        self._run_stage = run_stage
        self.default_model = default_model

    def normalize_label(self, value: Any) -> str:
        text = re.sub(
            r"^\s*(?:[-*•]+|\d+[、)]|\d+\.(?!\d)|[（(]?\d+[）)])\s*",
            "",
            normalize_text(value),
        )
        return text.strip("，,。.；;、")

    def split_points(self, values: Any) -> List[str]:
        raw_values = values if isinstance(values, list) else [values]
        points: List[str] = []
        for value in raw_values:
            text = normalize_text(value)
            if not text:
                continue
            if isinstance(values, list):
                label = self.normalize_label(text)
                if label:
                    points.append(label)
                continue
            for segment in re.split(r"[；;。，,\n\r]+", text):
                label = self.normalize_label(segment)
                if label:
                    points.append(label)
        return merge_unique_items(points)

    def compact_labels(self, points: List[str]) -> List[str]:
        labels: List[str] = []
        for point in points:
            label = self.normalize_label(point)
            if not label:
                continue
            if len(label) > 30:
                label = label[:30].rstrip()
            if label:
                labels.append(label)
        return merge_unique_items(labels)

    def needs_llm(self, points: List[str], model_item: Dict[str, Any]) -> bool:
        if not points:
            return True
        if len(points) > 8:
            return True
        if any(len(point) > 24 for point in points):
            return True
        if len(points) != len(merge_unique_items(self.compact_labels(points))):
            return True
        series_source = model_item.get("series_source")
        return not isinstance(series_source, dict)

    def build_summary_input(self, model_item: Dict[str, Any]) -> str:
        existing_series_selling_points = model_item.get("selling_points") or []
        source = model_item.get("series_source")
        if not isinstance(source, dict):
            source = {}
        compact_source = {}
        if not existing_series_selling_points:
            compact_source = {
                key: value
                for key, value in source.items()
                if key != "car_specs" and value not in (None, "", [], {})
            }
        car_specs = source.get("car_specs")
        specs_preview: List[Dict[str, Any]] = []
        if not existing_series_selling_points and isinstance(car_specs, list):
            for spec in car_specs[:8]:
                if not isinstance(spec, dict):
                    continue
                specs_preview.append(
                    {
                        "spec_name": spec.get("spec_name"),
                        "factory_guide_price": spec.get("factory_guide_price"),
                        "sale_status": spec.get("sale_status"),
                        **(
                            {"level": spec.get("level")}
                            if normalize_text(spec.get("level"))
                            else {}
                        ),
                        **(
                            {"sub_level": spec.get("sub_level")}
                            if normalize_text(spec.get("sub_level"))
                            else {}
                        ),
                    }
                )
        payload = {
            "model_name": model_item.get("model_name"),
            "model_variant": model_item.get("model_variant"),
            "source_scope": "only_existing_series_selling_points"
            if existing_series_selling_points
            else "series_info_and_specs",
            "existing_series_selling_points": existing_series_selling_points,
            "series_info": compact_source,
            "car_specs_preview": specs_preview,
        }
        vehicle_level = normalize_text(
            model_item.get("vehicle_level") or source.get("vehicle_level")
        )
        vehicle_sub_level = normalize_text(
            model_item.get("vehicle_sub_level") or source.get("vehicle_sub_level")
        )
        vehicle_level_label = format_vehicle_level_label(model_item) or format_vehicle_level_label(
            {"vehicle_level": vehicle_level, "vehicle_sub_level": vehicle_sub_level}
        )
        if vehicle_level:
            payload["vehicle_level"] = vehicle_level
        if vehicle_sub_level:
            payload["vehicle_sub_level"] = vehicle_sub_level
        if vehicle_level_label:
            payload["vehicle_level_label"] = vehicle_level_label
        return json.dumps(payload, ensure_ascii=False, indent=2)

    async def summarize(
        self,
        model_item: Dict[str, Any],
        *,
        model: str,
        extract_json_object: Callable[[str], Dict[str, Any]],
    ) -> List[str]:
        raw_content = await self._run_stage(
            system_prompt=SERIES_SELLING_POINTS_SUMMARY_PROMPT,
            user_text=self.build_summary_input(model_item),
            model=model,
            temperature=0.0,
        )
        parsed = extract_json_object(raw_content)
        return self.compact_labels(self.split_points(parsed.get("selling_points") or []))

    def raw_points(self, model_item: Dict[str, Any]) -> List[str]:
        source = model_item.get("series_source")
        if isinstance(source, dict):
            raw_value = source.get("selling_points") or source.get("sellingPoints")
            raw_text = normalize_text(raw_value)
            if raw_text:
                return [raw_text]
        return merge_unique_items(model_item.get("selling_points") or [])

    async def prepare(
        self,
        request_context: Dict[str, Any],
        *,
        extract_json_object: Callable[[str], Dict[str, Any]],
    ) -> None:
        form_data = request_context.get("form_data") or {}
        model = normalize_text(form_data.get("design_model")) or self.default_model
        trace = request_context.setdefault("template_trace", {}).setdefault(
            "series_selling_points", []
        )
        for model_item in form_data.get("models_data") or []:
            raw_selling_points = self.raw_points(model_item)
            existing_points = self.split_points(model_item.get("selling_points") or [])
            if self.needs_llm(existing_points, model_item):
                try:
                    summarized_points = await self.summarize(
                        {**model_item, "selling_points": existing_points},
                        model=model,
                        extract_json_object=extract_json_object,
                    )
                except Exception:
                    summarized_points = self.compact_labels(existing_points)
                source = "llm" if summarized_points else "local_fallback"
            else:
                summarized_points = self.compact_labels(existing_points)
                source = "direct"

            input_provided = bool(existing_points)
            model_item["raw_selling_points"] = raw_selling_points
            model_item["selling_points_input_provided"] = input_provided
            model_item["selling_points"] = summarized_points
            selling_point_categories = classify_selling_points(summarized_points)
            model_item["selling_point_categories"] = selling_point_categories
            trace.append(
                {
                    "stage": "series_selling_points",
                    "prompt_template": "SERIES_SELLING_POINTS_SUMMARY_PROMPT"
                    if source == "llm"
                    else None,
                    "model": model if source == "llm" else None,
                    "source": source,
                    "model_title": _build_model_title(model_item),
                    "input_provided": input_provided,
                    "raw_selling_points": list(raw_selling_points),
                    "selling_points": list(summarized_points),
                    "selling_point_categories": dict(selling_point_categories),
                    "vehicle_level": normalize_text(model_item.get("vehicle_level")),
                    "vehicle_sub_level": normalize_text(
                        model_item.get("vehicle_sub_level")
                    ),
                }
            )
