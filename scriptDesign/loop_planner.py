"""构建坐播和走播循环话术的生成规划。

每个规划项都将一条待生成话术绑定到对应车型、卖点、政策和可选商品上下文，
避免提示词生成阶段混用不同车型或商品的事实。
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List

from .script_counts import (
    DEFAULT_SIT_LOOP_SCRIPT_COUNT,
    allocate_round_robin_counts,
)

from .conversion_strategies import is_robot_walkthrough_mode, is_sit_live_mode, is_xfz_conversion
from .pipeline_helpers import (
    WALKTHROUGH_LOOP_GROUP_NAME,
    _build_model_title,
    extract_goods_ids,
    find_subject_binding,
    merge_unique_items,
    normalize_goods_items,
    normalize_products,
    normalize_text,
)


class LoopPlanner:
    """分配循环话术分组及对应的车型和商品上下文。"""

    def __init__(
        self,
        *,
        resolve_goods_context: Callable[..., str],
    ) -> None:
        self._resolve_goods_context = resolve_goods_context

    def build_model_title(self, model_item: Dict[str, Any]) -> str:
        model_name = normalize_text(model_item.get("model_name"))
        if model_name:
            return model_name

        title = _build_model_title(model_item)
        compact = re.split(
            r"\s+(?=\d{4}款\b|\d{4}\b|[.\d]+[TtLl]\b|AT\b|MT\b|CVT\b|DCT\b|两驱\b|四驱\b)",
            title,
            maxsplit=1,
        )[0]
        return normalize_text(compact) or title

    def group_name(
        self,
        form_data: Dict[str, Any],
        model_item: Dict[str, Any],
        *,
        selling_point: str = "",
    ) -> str:
        if is_robot_walkthrough_mode(form_data):
            return WALKTHROUGH_LOOP_GROUP_NAME

        model_title = self.build_model_title(model_item)
        if is_sit_live_mode(form_data):
            normalized_selling_point = normalize_text(selling_point)
            if not normalized_selling_point:
                return WALKTHROUGH_LOOP_GROUP_NAME
            return f"{model_title} {normalized_selling_point}".strip()
        return model_title

    def normalize_selling_point_label(self, value: str) -> str:
        text = re.sub(
            r"^\s*(?:[-*•]+|\d+[、)]|\d+\.(?!\d)|[（(]?\d+[）)])\s*",
            "",
            normalize_text(value),
        )
        if not text:
            return ""

        for separator in ("：", ":"):
            if separator in text:
                label, _detail = text.split(separator, 1)
                label = normalize_text(label)
                if 2 <= len(label) <= 24:
                    return label

        for separator in ("；", ";", "。", "，", ","):
            if separator in text:
                label = normalize_text(text.split(separator, 1)[0])
                if 2 <= len(label) <= 32:
                    return label

        return text if len(text) <= 32 else text[:32].rstrip()

    def normalize_selling_point_labels(self, values: List[str]) -> List[str]:
        labels: List[str] = []
        for value in values:
            text = normalize_text(value)
            if not text:
                continue
            segments = re.split(r"[；;。]", text)
            if len(segments) <= 1:
                segments = [text]
            for segment in segments:
                label = self.normalize_selling_point_label(segment)
                if label:
                    labels.append(label)
        return merge_unique_items(labels)

    def extract_selling_points_from_goods_context(self, goods_context: str) -> List[str]:
        text = normalize_text(goods_context)
        if not text:
            return []

        points: List[str] = []
        in_selling_point_section = False
        for raw_line in text.splitlines():
            line = normalize_text(raw_line)
            if not line:
                continue
            heading_match = re.match(r"^【(.+?)】$", line)
            if heading_match:
                heading = heading_match.group(1)
                in_selling_point_section = "卖点" in heading
                continue
            if not in_selling_point_section:
                continue
            if "提炼直播间可以直接使用" in line or "优先保留明确" in line:
                continue
            label = self.normalize_selling_point_label(line)
            if label:
                points.append(label)
        return merge_unique_items(points)

    def infer_selling_points_from_policies(
        self,
        model_item: Dict[str, Any],
    ) -> List[str]:
        policy_texts = merge_unique_items(
            list(model_item.get("welfare_policies") or [])
            + list(model_item.get("notes") or [])
        )
        if not policy_texts:
            return []

        label_rules = [
            ("综合优惠", ("优惠", "让利", "议价", "降价")),
            ("置换补贴", ("置换", "增换购", "旧车")),
            ("低首付金融", ("首付", "分期", "低息", "免息", "金融", "贷款")),
            ("质保服务", ("质保", "保养", "售后", "维保")),
            ("试驾权益", ("试驾",)),
            ("上牌服务", ("上牌",)),
            ("精品礼包", ("礼包", "精品")),
            ("保险补贴", ("保险",)),
            ("地方补贴", ("补贴", "消费券")),
        ]
        inferred: List[str] = []
        for text in policy_texts:
            normalized_text = normalize_text(text)
            if not normalized_text:
                continue
            for label, keywords in label_rules:
                if any(keyword in normalized_text for keyword in keywords):
                    inferred.append(label)
                    break
        return merge_unique_items(inferred)

    def resolve_selling_points(
        self,
        model_item: Dict[str, Any],
        *,
        goods_context: str = "",
    ) -> List[str]:
        explicit_points = self.normalize_selling_point_labels(
            merge_unique_items(model_item.get("selling_points") or [])
        )
        summary_points = self.extract_selling_points_from_goods_context(goods_context)
        selling_points = merge_unique_items(explicit_points + summary_points)
        if selling_points:
            return selling_points
        return self.infer_selling_points_from_policies(model_item)

    def build_group_plan(
        self,
        form_data: Dict[str, Any],
        model_item: Dict[str, Any],
        copy_total: int,
        *,
        goods_context: str = "",
    ) -> List[Dict[str, Any]]:
        """构建单车型规划，每条待生成话术对应一个规划项。"""

        if is_xfz_conversion(form_data):
            selling_points = merge_unique_items(
                self.normalize_selling_point_labels(
                    merge_unique_items(model_item.get("selling_points") or [])
                )
                + self.extract_selling_points_from_goods_context(goods_context)
            )
        else:
            selling_points = self.resolve_selling_points(
                model_item,
                goods_context=goods_context,
            )
        group_plan: List[Dict[str, Any]] = [
            {
                "group_name": self.group_name(
                    form_data,
                    model_item,
                    selling_point=selling_points[index % len(selling_points)]
                    if is_sit_live_mode(form_data) and selling_points
                    else "",
                ),
                "selling_point": selling_points[index % len(selling_points)]
                if is_sit_live_mode(form_data) and selling_points
                else "",
                "required_policies": [],
            }
            for index in range(copy_total)
        ]
        if is_sit_live_mode(form_data) and not is_xfz_conversion(form_data):
            self.assign_required_policies(
                group_plan,
                merge_unique_items(model_item.get("welfare_policies") or []),
            )
        return group_plan

    @staticmethod
    def assign_required_policies(
        group_plan: List[Dict[str, Any]],
        policy_items: List[str],
        *,
        matching_indexes: List[int] | None = None,
    ) -> None:
        indexes = (
            matching_indexes
            if matching_indexes is not None
            else list(range(len(group_plan)))
        )
        if not indexes:
            return
        for index in indexes:
            group_plan[index].setdefault("required_policies", [])
        for policy_index, policy in enumerate(merge_unique_items(policy_items)):
            target_index = indexes[policy_index % len(indexes)]
            group_plan[target_index]["required_policies"].append(policy)

    def build_multi_model_group_plan(
        self,
        request_context: Dict[str, Any],
        form_data: Dict[str, Any],
        model_items: List[Dict[str, Any]],
        *,
        copy_total: int,
    ) -> tuple[List[Dict[str, Any]], str]:
        """按车型和卖点轮询分配坐播话术。"""

        if (
            is_xfz_conversion(form_data)
            or not is_sit_live_mode(form_data)
            or len(model_items) <= 1
        ):
            return [], ""

        model_slots: List[Dict[str, Any]] = []
        for model_item in model_items:
            model_title = self.build_model_title(model_item)
            binding = find_subject_binding(
                _build_model_title(model_item),
                request_context.get("subject_bindings") or [],
            )
            goods_context = self._resolve_goods_context(request_context, model_item)
            selling_points = self.resolve_selling_points(
                model_item,
                goods_context=goods_context,
            )
            if not selling_points:
                continue
            model_slots.append(
                {
                    "model_item": model_item,
                    "model_title": model_title,
                    "selling_points": selling_points,
                    "goods_context": goods_context,
                    "subject_ids": list(binding.get("subject_ids") or []),
                    "goods_ids": list(binding.get("goods_ids") or []),
                }
            )

        if len(model_slots) <= 1:
            return [], ""

        point_indexes = [0 for _ in model_slots]
        model_plan_indexes: List[List[int]] = [[] for _ in model_slots]
        group_plan: List[Dict[str, Any]] = []
        for index in range(copy_total):
            slot_index = index % len(model_slots)
            slot = model_slots[slot_index]
            selling_points = slot["selling_points"]
            selling_point = selling_points[point_indexes[slot_index] % len(selling_points)]
            point_indexes[slot_index] += 1
            model_plan_indexes[slot_index].append(index)
            group_plan.append(
                {
                    "group_name": self.group_name(
                        form_data,
                        slot["model_item"],
                        selling_point=selling_point,
                    ),
                    "selling_point": selling_point,
                    "model_title": slot["model_title"],
                    "subject_ids": list(slot["subject_ids"]),
                    "goods_ids": list(slot["goods_ids"]),
                    "goods_context": slot["goods_context"],
                    "required_policies": [],
                }
            )

        for slot_index, slot in enumerate(model_slots):
            self.assign_required_policies(
                group_plan,
                merge_unique_items(slot["model_item"].get("welfare_policies") or []),
                matching_indexes=model_plan_indexes[slot_index],
            )

        context_sections = [
            "当前批次循环话术涉及多个车型。请严格按分组规划绑定对应车型与卖点，不要串用车型，不要把一个车型的卖点写到另一个车型上。"
        ]
        for slot in model_slots:
            section_lines = [
                f"当前车型：{slot['model_title']}",
                "该车型可用卖点：" + "；".join(slot["selling_points"]),
            ]
            welfare_policies = merge_unique_items(
                slot["model_item"].get("welfare_policies") or []
            )
            if welfare_policies:
                section_lines.append("该车型福利政策：" + "；".join(welfare_policies))
            audience_groups = merge_unique_items(
                slot["model_item"].get("audience_groups") or []
            )
            if audience_groups:
                section_lines.append("该车型适用人群：" + "、".join(audience_groups))
            notes = merge_unique_items(slot["model_item"].get("notes") or [])
            if notes:
                section_lines.append("该车型补充说明：" + "；".join(notes))
            if normalize_text(slot["goods_context"]):
                section_lines.append(f"该车型关联商品信息：\n{slot['goods_context']}")
            context_sections.append("\n".join(section_lines))
        return group_plan, "\n\n".join(context_sections)

    def build_goods_group_name(
        self,
        *,
        goods_name: str,
        sku_name: str = "",
        goods_ids: List[str] | None = None,
        index: int = 1,
    ) -> str:
        name = normalize_text(goods_name) or normalize_text(sku_name)
        if not name:
            goods_id = normalize_text((goods_ids or [""])[0] if goods_ids else "")
            name = f"商品{index}" + (f"-{goods_id}" if goods_id else "")

        cleanup_terms = (
            "奇瑞汽车",
            "汽车",
            "超级618",
            "限时",
            "官方",
        )
        short_name = re.sub(r"【[^】]*】|\[[^\]]*\]", "", name)
        for term in cleanup_terms:
            short_name = short_name.replace(term, "")
        short_name = normalize_text(short_name).strip("-_｜|，,。 ")
        if not short_name:
            short_name = name
        return short_name if len(short_name) <= 24 else short_name[:24].rstrip()

    def extract_goods_loop_items_from_payload(
        self,
        payload: Dict[str, Any],
        *,
        summary: str = "",
        index_offset: int = 0,
    ) -> List[Dict[str, Any]]:
        products = normalize_products(payload)
        fallback_goods_ids = extract_goods_ids([payload])
        normalized_goods = normalize_goods_items([payload])
        fallback_goods_name = normalize_text(
            (normalized_goods[0].get("goods_name") if normalized_goods else "")
        )
        if not products:
            group_name = self.build_goods_group_name(
                goods_name=fallback_goods_name,
                goods_ids=fallback_goods_ids,
                index=index_offset + 1,
            )
            return [
                {
                    "group_name": group_name,
                    "goods_name": fallback_goods_name or group_name,
                    "goods_ids": fallback_goods_ids,
                    "goods_context": normalize_text(summary),
                }
            ]

        items: List[Dict[str, Any]] = []
        for item_index, item in enumerate(products, start=index_offset + 1):
            product = item.get("product") or {}
            sku = item.get("sku") or {}
            goods_ids = extract_goods_ids([item]) or fallback_goods_ids
            goods_name = normalize_text(product.get("product_name"))
            sku_name = normalize_text(sku.get("sku_name"))
            items.append(
                {
                    "group_name": self.build_goods_group_name(
                        goods_name=goods_name,
                        sku_name=sku_name,
                        goods_ids=goods_ids,
                        index=item_index,
                    ),
                    "goods_name": goods_name or sku_name,
                    "sku_name": sku_name,
                    "goods_ids": goods_ids,
                    "goods_context": normalize_text(summary),
                }
            )
        return items

    def dedupe_goods_items(
        self,
        items: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        deduped: List[Dict[str, Any]] = []
        seen_keys: set[str] = set()
        group_name_counts: Dict[str, int] = {}
        for item in items:
            goods_ids = merge_unique_items(item.get("goods_ids") or [])
            key = "|".join(goods_ids) or normalize_text(item.get("goods_name")) or normalize_text(
                item.get("group_name")
            )
            if key in seen_keys:
                continue
            seen_keys.add(key)

            group_name = normalize_text(item.get("group_name")) or f"商品{len(deduped) + 1}"
            group_name_counts[group_name] = group_name_counts.get(group_name, 0) + 1
            if group_name_counts[group_name] > 1:
                group_name = f"{group_name}{group_name_counts[group_name]}"
            deduped.append(
                {
                    **item,
                    "group_name": group_name,
                    "goods_ids": goods_ids,
                }
            )
        return deduped

    def build_xfz_group_plan(
        self,
        request_context: Dict[str, Any],
        form_data: Dict[str, Any],
        *,
        copy_total: int | None = None,
    ) -> List[Dict[str, Any]]:
        """在不同商品之间分配小房子话术。

        走播模式保证更大的最小批量，并交错排列不同商品；
        坐播模式按请求总数轮询分配。
        """

        goods_items = self.dedupe_goods_items(
            list(request_context.get("loop_goods_items") or [])
        )
        if not goods_items:
            return []

        walkthrough = is_robot_walkthrough_mode(form_data)
        if walkthrough:
            base_copies_per_goods = 4 if len(goods_items) == 1 else 2
            minimum_total = 10
            goods_counts = [base_copies_per_goods] * len(goods_items)
            target_total = max(minimum_total, sum(goods_counts))
            next_goods_index = 0
            while sum(goods_counts) < target_total:
                goods_counts[next_goods_index % len(goods_items)] += 1
                next_goods_index += 1
        else:
            goods_counts = allocate_round_robin_counts(
                int(copy_total or DEFAULT_SIT_LOOP_SCRIPT_COUNT),
                len(goods_items),
            )

        if walkthrough:
            plan: List[Dict[str, Any]] = []
            goods_copy_counts: Dict[str, int] = {}
            for copy_round in range(max(goods_counts)):
                for index, goods_item in enumerate(goods_items):
                    if copy_round >= goods_counts[index]:
                        continue
                    goods_key = "|".join(goods_item.get("goods_ids") or []) or normalize_text(
                        goods_item.get("group_name")
                    )
                    goods_copy_counts[goods_key] = goods_copy_counts.get(goods_key, 0) + 1
                    plan.append(
                        {
                            "group_name": normalize_text(goods_item.get("group_name")),
                            "goods_name": normalize_text(goods_item.get("goods_name")),
                            "sku_name": normalize_text(goods_item.get("sku_name")),
                            "goods_ids": list(goods_item.get("goods_ids") or []),
                            "goods_context": normalize_text(goods_item.get("goods_context")),
                            "copy_index": goods_copy_counts[goods_key],
                            "copies_per_goods": 0,
                            "_goods_plan_key": goods_key,
                        }
                    )
            group_totals: Dict[str, int] = {}
            for item in plan:
                goods_key = normalize_text(item.get("_goods_plan_key"))
                group_totals[goods_key] = group_totals.get(goods_key, 0) + 1
            for item in plan:
                item["copies_per_goods"] = group_totals.get(
                    normalize_text(item.get("_goods_plan_key")),
                    1,
                )
            return plan

        plan: List[Dict[str, Any]] = []
        for goods_item, copies_per_goods in zip(goods_items, goods_counts):
            goods_key = "|".join(goods_item.get("goods_ids") or []) or normalize_text(
                goods_item.get("group_name")
            )
            for copy_index in range(1, copies_per_goods + 1):
                plan.append(
                    {
                        "group_name": normalize_text(goods_item.get("group_name")),
                        "goods_name": normalize_text(goods_item.get("goods_name")),
                        "sku_name": normalize_text(goods_item.get("sku_name")),
                        "goods_ids": list(goods_item.get("goods_ids") or []),
                        "goods_context": normalize_text(goods_item.get("goods_context")),
                        "copy_index": copy_index,
                        "copies_per_goods": copies_per_goods,
                        "_goods_plan_key": goods_key,
                    }
                )
        return plan
