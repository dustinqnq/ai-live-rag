"""规划符合车辆空间关系的点位与卖点映射。

本模块只生成供流水线使用的规划字典，不直接生成话术。
分配话术数量以及处理同等适配点位时会有意保留少量随机性。
"""

from __future__ import annotations

import random
from typing import Any, Callable, Dict, List

from .pipeline_helpers import (
    _build_model_title,
    _normalize_location_trigger_words,
    build_location_card,
    detect_location_category,
    format_vehicle_level_label,
    generate_default_trigger_words,
    merge_unique_items,
    normalize_text,
    split_semantic_terms,
)
from .selling_points import classify_selling_point


_ALL_STANDARD_SELLING_POINT_CATEGORIES = {
    "品牌背书",
    "外观设计",
    "智能配置",
    "空间",
    "动力",
    "用车场景",
    "性价比",
    "内饰质感",
}

_XFC_LOCATION_CATEGORY_PROFILES = {
    "front": (5, _ALL_STANDARD_SELLING_POINT_CATEGORIES),
    "rear_seat": (
        4,
        {"品牌背书", "空间", "用车场景", "性价比", "内饰质感"},
    ),
    "driver": (
        3,
        {"品牌背书", "智能配置", "动力", "用车场景", "性价比", "内饰质感"},
    ),
    "side": (
        3,
        {"品牌背书", "外观设计", "空间", "用车场景", "性价比"},
    ),
    "wheel": (3, {"外观设计", "动力", "用车场景", "性价比"}),
    "roof": (3, {"外观设计", "智能配置", "空间", "用车场景", "内饰质感"}),
    "trunk": (2, {"空间", "用车场景", "性价比", "其他"}),
    "rear": (2, _ALL_STANDARD_SELLING_POINT_CATEGORIES | {"其他"}),
    "general": (1, _ALL_STANDARD_SELLING_POINT_CATEGORIES | {"其他"}),
}


class LocationPlanner:
    """在遵守卖点类别约束的前提下构建点位规划。"""

    def __init__(
        self,
        *,
        get_primary_talking_points: Callable[[Dict[str, Any], Dict[str, Any]], List[str]],
        is_xfz_conversion: Callable[[Dict[str, Any]], bool],
    ) -> None:
        self._get_primary_talking_points = get_primary_talking_points
        self._is_xfz_conversion = is_xfz_conversion

    def detect_category(self, point_name: str) -> str:
        return detect_location_category(point_name)

    def preferred_categories(self, selling_point: str) -> List[str]:
        selling_point_category = classify_selling_point(selling_point)
        return [
            location_category
            for location_category, (_priority, allowed_categories) in sorted(
                _XFC_LOCATION_CATEGORY_PROFILES.items(),
                key=lambda item: item[1][0],
                reverse=True,
            )
            if selling_point_category in allowed_categories
        ] or ["general"]

    def legacy_preferred_categories(self, selling_point: str) -> List[str]:
        text = normalize_text(selling_point)
        if not text:
            return ["general"]
        category_rules = [
            ("front", ["动力", "性能", "操控", "加速", "底盘", "驾驶", "前脸", "灯组", "辨识度"]),
            ("side", ["线条", "侧面", "姿态", "尺寸", "轮廓", "修长", "通过性"]),
            ("wheel", ["轮毂", "轮胎", "抓地", "稳定性"]),
            ("rear", ["车尾", "尾部", "尾灯", "后尾", "尾门"]),
            ("driver", ["座舱", "中控", "屏", "车机", "语音", "交互", "视野", "主驾", "驾驶位"]),
            ("rear_seat", ["后排", "腿部", "头部", "乘坐", "家庭", "舒适"]),
            ("trunk", ["后备箱", "装载", "储物", "露营", "收纳", "行李"]),
            ("roof", ["天窗", "采光", "通透", "氛围"]),
        ]
        matched = [
            category
            for category, keywords in category_rules
            if any(keyword in text for keyword in keywords)
        ]
        return matched or ["general"]

    def default_trigger_words(self, point_name: str) -> List[str]:
        return generate_default_trigger_words(point_name)

    def is_priority_copy_location(self, point_name: str) -> bool:
        text = normalize_text(point_name)
        if not text:
            return False
        return any(keyword in text for keyword in ("车头", "车前", "前脸", "前排", "主驾"))

    def resolve_copy_count(
        self,
        *,
        default_count: int,
        point_name: str,
        matched_selling_points: List[str],
    ) -> int:
        matched_count = len(merge_unique_items(matched_selling_points or []))
        if matched_count <= 0 or not self.is_priority_copy_location(point_name):
            return default_count

        max_count = min(6, max(3, matched_count + 2))
        return random.randint(3, max_count)

    def allocate_copy_counts(
        self,
        items: List[Dict[str, Any]],
        *,
        minimum_total: int = 20,
    ) -> List[int]:
        """在保留各点位最低数量的前提下分配整批点位话术。"""
        if not items:
            return []

        base_counts = [max(1, int(item.get("base_count") or 1)) for item in items]
        if sum(base_counts) >= max(0, minimum_total):
            return base_counts

        front_indexes = [
            index
            for index, item in enumerate(items)
            if self.detect_category(normalize_text(item.get("point_name"))) == "front"
        ]
        other_indexes = [index for index in range(len(items)) if index not in front_indexes]

        def distribute(indexes: List[int], target_total: int, counts: List[int]) -> None:
            while sum(counts[index] for index in indexes) < target_total:
                index = min(indexes, key=lambda current: (counts[current], current))
                counts[index] += 1

        counts = list(base_counts)
        if front_indexes and other_indexes:
            front_target = max(0, minimum_total) // 2
            other_target = max(0, minimum_total) - front_target
            distribute(
                front_indexes,
                max(front_target, sum(counts[index] for index in front_indexes)),
                counts,
            )
            distribute(
                other_indexes,
                max(other_target, sum(counts[index] for index in other_indexes)),
                counts,
            )
            return counts

        indexes = front_indexes or other_indexes
        distribute(indexes, max(max(0, minimum_total), sum(counts)), counts)
        return counts

    def location_priority(self, point_name: str) -> int:
        category = self.detect_category(point_name)
        return _XFC_LOCATION_CATEGORY_PROFILES.get(category, (1, set()))[0]

    def location_accepts_selling_point(self, point_name: str, selling_point: str) -> bool:
        location_category = self.detect_category(point_name)
        selling_point_category = classify_selling_point(selling_point)
        allowed_categories = _XFC_LOCATION_CATEGORY_PROFILES.get(
            location_category,
            _XFC_LOCATION_CATEGORY_PROFILES["general"],
        )[1]
        return selling_point_category in allowed_categories

    def score(self, point_name: str, selling_point: str) -> int:
        category = self.detect_category(point_name)
        preferred_categories = self.preferred_categories(selling_point)
        score = 0
        if category in preferred_categories:
            score += 100
            score += self.location_priority(point_name) * 10
        tokens = split_semantic_terms([selling_point, point_name])
        for token in tokens:
            if token and token in selling_point and token in point_name:
                score += 1
        return score

    def legacy_score(self, point_name: str, selling_point: str) -> int:
        category = self.detect_category(point_name)
        preferred_categories = self.legacy_preferred_categories(selling_point)
        score = 0
        if category in preferred_categories:
            score += 10
        if category == "front" and "front" in preferred_categories:
            score += 3
        tokens = split_semantic_terms([selling_point, point_name])
        for token in tokens:
            if token and token in selling_point and token in point_name:
                score += 1
        return score

    def is_low_priority_location(self, point_name: str) -> bool:
        text = normalize_text(point_name)
        if not text:
            return True
        if self.detect_category(text) != "general":
            return False
        low_priority_keywords = (
            "店门口",
            "门口",
            "门店",
            "展厅",
            "入口",
            "外场",
            "背景",
        )
        return any(keyword in text for keyword in low_priority_keywords)

    def rebalance_selling_points(
        self,
        model_item: Dict[str, Any],
        locations: List[Dict[str, Any]],
        *,
        use_category_mapping: bool = True,
    ) -> List[Dict[str, Any]]:
        if not use_category_mapping:
            return self._rebalance_legacy_selling_points(model_item, locations)

        selling_points = merge_unique_items(model_item.get("selling_points") or [])
        named_locations = [
            build_location_card(
                name=point.get("name"),
                trigger_word=point.get("trigger_word") or [],
                matched_selling_points=point.get("matched_selling_points") or [],
                script_count=point.get("script_count"),
            )
            for point in locations
            if normalize_text(point.get("name"))
        ]
        if not selling_points or not named_locations:
            return locations

        category_by_point = {
            point: normalize_text(
                (model_item.get("selling_point_categories") or {}).get(point)
            )
            or classify_selling_point(point)
            for point in selling_points
        }

        def accepts(location_index: int, selling_point: str) -> bool:
            location_category = self.detect_category(
                named_locations[location_index].get("name", "")
            )
            allowed_categories = _XFC_LOCATION_CATEGORY_PROFILES.get(
                location_category,
                _XFC_LOCATION_CATEGORY_PROFILES["general"],
            )[1]
            return category_by_point[selling_point] in allowed_categories

        assigned_points: set[str] = set()
        for index, location in enumerate(named_locations):
            retained: List[str] = []
            for selling_point in location.get("matched_selling_points") or []:
                if (
                    selling_point in selling_points
                    and selling_point not in assigned_points
                    and accepts(index, selling_point)
                    and not retained
                ):
                    retained.append(selling_point)
                    assigned_points.add(selling_point)
            location["matched_selling_points"] = retained

        location_order = sorted(
            range(len(named_locations)),
            key=lambda index: (
                -self.location_priority(named_locations[index].get("name", "")),
                index,
            ),
        )

        # 加权扩展前，先为每个兼容点位分配一个不同的卖点。
        for location_index in location_order:
            if named_locations[location_index].get("matched_selling_points"):
                continue
            candidates = [
                point
                for point in selling_points
                if point not in assigned_points and accepts(location_index, point)
            ]
            if not candidates:
                continue
            point_name = named_locations[location_index].get("name", "")
            selling_point = max(
                candidates,
                key=lambda point: (self.score(point_name, point), -selling_points.index(point)),
            )
            named_locations[location_index]["matched_selling_points"] = [selling_point]
            assigned_points.add(selling_point)

        for selling_point in selling_points:
            if selling_point in assigned_points:
                continue
            candidates = [
                index
                for index in range(len(named_locations))
                if accepts(index, selling_point)
            ]
            if not candidates:
                continue
            target_index = min(
                candidates,
                key=lambda index: (
                    len(named_locations[index].get("matched_selling_points") or [])
                    / max(self.location_priority(named_locations[index].get("name", "")), 1),
                    -self.score(named_locations[index].get("name", ""), selling_point),
                    index,
                ),
            )
            named_locations[target_index]["matched_selling_points"] = merge_unique_items(
                list(named_locations[target_index].get("matched_selling_points") or [])
                + [selling_point]
            )
            assigned_points.add(selling_point)

        # 只有兼容点位数多于不同卖点数时才允许复用卖点。
        usage_counts = {
            point: sum(
                point in (location.get("matched_selling_points") or [])
                for location in named_locations
            )
            for point in selling_points
        }
        for location_index in location_order:
            if named_locations[location_index].get("matched_selling_points"):
                continue
            candidates = [
                point for point in selling_points if accepts(location_index, point)
            ]
            if not candidates:
                continue
            point_name = named_locations[location_index].get("name", "")
            selling_point = min(
                candidates,
                key=lambda point: (
                    usage_counts[point],
                    -self.score(point_name, point),
                    selling_points.index(point),
                ),
            )
            named_locations[location_index]["matched_selling_points"] = [selling_point]
            usage_counts[selling_point] += 1

        return named_locations

    def _rebalance_legacy_selling_points(
        self,
        model_item: Dict[str, Any],
        locations: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        selling_points = merge_unique_items(model_item.get("selling_points") or [])
        named_locations = [
            build_location_card(
                name=point.get("name"),
                trigger_word=point.get("trigger_word") or [],
                matched_selling_points=point.get("matched_selling_points") or [],
                script_count=point.get("script_count"),
            )
            for point in locations
            if normalize_text(point.get("name"))
        ]
        if not selling_points or not named_locations:
            return locations

        primary_categories = {"front", "driver"}
        allowed_points = set(selling_points)
        for point in named_locations:
            point_name = point.get("name", "")
            category = self.detect_category(point_name)
            retained: List[str] = []
            for selling_point in point.get("matched_selling_points") or []:
                if selling_point not in allowed_points:
                    continue
                preferred = self.legacy_preferred_categories(selling_point)
                if category in primary_categories:
                    retained.append(selling_point)
                    continue
                if category in preferred and "general" not in preferred:
                    retained.append(selling_point)
            point["matched_selling_points"] = merge_unique_items(retained)

        def choose_target_index(selling_point: str) -> int:
            preferred = self.legacy_preferred_categories(selling_point)
            candidates: List[tuple[int, int, int, int]] = []
            for index, point in enumerate(named_locations):
                current_points = point.get("matched_selling_points") or []
                point_name = point.get("name", "")
                category = self.detect_category(point_name)
                preferred_rank = 0
                if category in preferred and "general" not in preferred:
                    preferred_rank = 3
                elif category in primary_categories:
                    preferred_rank = 2
                elif not self.is_low_priority_location(point_name):
                    preferred_rank = 1
                low_priority_penalty = 1 if self.is_low_priority_location(point_name) else 0
                candidates.append(
                    (
                        -preferred_rank,
                        low_priority_penalty,
                        len(current_points),
                        -self.legacy_score(point_name, selling_point),
                        index,
                    )
                )
            if not candidates:
                return -1
            candidates.sort()
            return candidates[0][4]

        # 每个卖点先保留一个已有点位绑定；在允许卖点重复前，优先用未使用的卖点填充空点位。
        assigned_points: set[str] = set()
        for point in named_locations:
            unique_points: List[str] = []
            for selling_point in point.get("matched_selling_points") or []:
                if selling_point in assigned_points:
                    continue
                unique_points.append(selling_point)
                assigned_points.add(selling_point)
            point["matched_selling_points"] = unique_points

        def empty_location_indexes() -> List[int]:
            return [
                index
                for index, point in enumerate(named_locations)
                if not point.get("matched_selling_points")
            ]

        unassigned_points = [
            selling_point for selling_point in selling_points if selling_point not in assigned_points
        ]
        for target_index in empty_location_indexes():
            if not unassigned_points:
                break
            point_name = named_locations[target_index].get("name", "")
            selling_point = max(
                unassigned_points,
                key=lambda item: self.legacy_score(point_name, item),
            )
            named_locations[target_index]["matched_selling_points"] = [selling_point]
            assigned_points.add(selling_point)
            unassigned_points.remove(selling_point)

        # 不同卖点数量充足但集中在少数点位时，移动已有点位的额外卖点，不创建重复项。
        for target_index in empty_location_indexes():
            donor_candidates = [
                (len(point.get("matched_selling_points") or []), index)
                for index, point in enumerate(named_locations)
                if len(point.get("matched_selling_points") or []) > 1
            ]
            if not donor_candidates:
                break
            _, donor_index = max(donor_candidates)
            donor_points = named_locations[donor_index].get("matched_selling_points") or []
            point_name = named_locations[target_index].get("name", "")
            selling_point = max(
                donor_points,
                key=lambda item: self.legacy_score(point_name, item),
            )
            named_locations[donor_index]["matched_selling_points"] = [
                item for item in donor_points if item != selling_point
            ]
            named_locations[target_index]["matched_selling_points"] = [selling_point]

        # 仅当点位数多于不同卖点数时才需要复用卖点。
        if len(named_locations) > len(selling_points):
            usage_counts = {
                selling_point: sum(
                    selling_point in (point.get("matched_selling_points") or [])
                    for point in named_locations
                )
                for selling_point in selling_points
            }
            for target_index in empty_location_indexes():
                point_name = named_locations[target_index].get("name", "")
                selling_point = min(
                    selling_points,
                    key=lambda item: (usage_counts[item], -self.legacy_score(point_name, item)),
                )
                named_locations[target_index]["matched_selling_points"] = [selling_point]
                usage_counts[selling_point] += 1

        for selling_point in selling_points:
            if selling_point in assigned_points:
                continue
            target_index = choose_target_index(selling_point)
            if target_index < 0:
                continue
            named_locations[target_index]["matched_selling_points"] = merge_unique_items(
                list(named_locations[target_index].get("matched_selling_points") or [])
                + [selling_point]
            )
            assigned_points.add(selling_point)

        return named_locations

    def build_mapping_input(
        self,
        form_data: Dict[str, Any],
        model_item: Dict[str, Any],
        *,
        goods_context: str = "",
    ) -> str:
        is_xfz = self._is_xfz_conversion(form_data)
        primary_talking_points = self._get_primary_talking_points(form_data, model_item)
        sections = [
            f"直播模式：{form_data.get('mode', '')}",
            f"直播平台：{form_data.get('platform', '')}",
            f"直播品类：{form_data.get('category', '')}",
            f"{'当前商品分组' if is_xfz else '当前车型'}：{_build_model_title(model_item)}",
        ]
        vehicle_level_label = format_vehicle_level_label(model_item)
        if vehicle_level_label:
            sections.append(
                f"当前车型级别：{vehicle_level_label}。"
                "必须按该级别表述车身类别，不得根据车名、价格或常识改称为 SUV、MPV 等其他类型。"
            )
        if form_data.get("live_store"):
            sections.append(f"直播门店：{form_data.get('live_store', '')}")
        if form_data.get("live_conversion"):
            sections.append(f"转化方式：{form_data.get('live_conversion', '')}")
        if primary_talking_points:
            if is_xfz:
                sections.append("当前商品讲解重点：" + "；".join(primary_talking_points))
            else:
                category_by_point = model_item.get("selling_point_categories") or {}
                sections.append(
                    "当前车型核心卖点（已分类）：\n"
                    + "\n".join(
                        f"- [{normalize_text(category_by_point.get(point)) or classify_selling_point(point)}] {point}"
                        for point in primary_talking_points
                    )
                )
        has_explicit_selling_points = bool(
            primary_talking_points and model_item.get("selling_points_input_provided")
        )
        if model_item.get("notes") and not (is_xfz and has_explicit_selling_points):
            sections.append(
                ("当前商品规则/补充说明：" if is_xfz else "当前车型补充说明：")
                + "；".join(model_item.get("notes") or [])
            )
        if (
            not is_xfz
            and model_item.get("welfare_policies")
            and not has_explicit_selling_points
        ):
            sections.append(
                "当前车型福利政策：" + "；".join(model_item.get("welfare_policies") or [])
            )
        if goods_context:
            sections.append(
                ("当前商品解析内容：\n" if is_xfz else "当前关联商品信息：\n")
                + goods_context
            )

        point_lines: List[str] = []
        for index, point in enumerate(model_item.get("locations") or [], start=1):
            point_name = normalize_text(point.get("name"))
            if not point_name:
                continue
            trigger_words = _normalize_location_trigger_words(
                point.get("trigger_word") or point.get("trigger_words") or []
            )
            point_lines.append(
                f"{index}. 点位名称={point_name}"
                + (f"；已有触发词={'；'.join(trigger_words)}" if trigger_words else "")
            )
        if point_lines:
            sections.append("已有点位信息：\n" + "\n".join(point_lines))
        return "\n\n".join(section for section in sections if normalize_text(section))
