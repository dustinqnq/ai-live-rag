"""
增量营销资产更新器

当 construct_cache 输入发生变更时，只更新受影响的卖点和留资钩子，
而不是重新生成完整的 sell_point.json 和 capital_retention_hook.json。

核心逻辑：
1. 对比新旧输入，识别变更的 Sections（新增/删除/修改）
2. 使用 LLM 批量判断每个 Section 是否包含卖点/钩子
3. 基于判断结果，精准更新 JSON 文件（增删改条目级别）
4. 未受影响的条目完全保留
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from common.llm_gateway.memory_manager import MemoryManager
from common.utils.unified_reply_common import build_json_object_response_format


class SectionClassification:
    """Section 分类结果"""

    def __init__(
        self,
        section_key: str,
        has_sell_point: bool,
        has_capital_retention_hook: bool,
        reason: str = "",
    ):
        self.section_key = section_key
        self.has_sell_point = has_sell_point
        self.has_capital_retention_hook = has_capital_retention_hook
        self.reason = reason

    def to_dict(self) -> Dict[str, Any]:
        return {
            "section_key": self.section_key,
            "has_sell_point": self.has_sell_point,
            "has_capital_retention_hook": self.has_capital_retention_hook,
            "reason": self.reason,
        }


class ChangeImpact:
    """变更影响判断结果"""

    def __init__(
        self,
        old_key: str,
        new_key: str,
        sell_point_changed: bool,
        hook_changed: bool,
        reason: str = "",
    ):
        self.old_key = old_key
        self.new_key = new_key
        self.sell_point_changed = sell_point_changed
        self.hook_changed = hook_changed
        self.reason = reason


class IncrementalMarketingUpdater:
    """
    增量营销资产更新器

    使用 LLM 判断内容变更对卖点和留资钩子的影响，实现精准增量更新。

    优化策略：
    1. 直接通过对比 trace key 识别变更，避免构建所有 sections
    2. 只处理变更的文本块，大幅减少 LLM 调用次数
    3. 批量处理所有判断，提高效率
    """

    # 批量分类的最大 section 数量
    BATCH_CLASSIFY_SIZE = 10

    def __init__(self, client: Any, model: str = "Doubao-seed-1.8"):
        """
        初始化

        Args:
            client: LLM 客户端
            model: 使用的模型名称
        """
        self._client = client
        self.model = model

    @staticmethod
    def _extract_trace_keys(trace: Optional[Dict[str, Any]]) -> Dict[str, str]:
        """
        从 trace 中提取所有 key -> content 的映射

        Returns:
            {key: content, ...}
        """
        if not isinstance(trace, dict):
            return {}

        keys_to_content: Dict[str, str] = {}

        # start_dialogue
        start = trace.get("start_dialogue")
        if isinstance(start, dict):
            key = str(start.get("key") or "").strip()
            content = str(start.get("content") or "").strip()
            if key and content:
                keys_to_content[key] = content

        # fallback_answers
        fallback_answers = trace.get("fallback_answers")
        if isinstance(fallback_answers, list):
            for item in fallback_answers:
                if isinstance(item, dict):
                    key = str(item.get("key") or "").strip()
                    content = str(item.get("content") or "").strip()
                    if key and content:
                        keys_to_content[key] = content

        # locations (包括嵌套的 dialogues)
        locations = trace.get("locations")
        if isinstance(locations, list):
            for loc in locations:
                if not isinstance(loc, dict):
                    continue
                loc_key = str(loc.get("key") or "").strip()
                # location 本身的 key 可能也需要
                loc_dialogues = loc.get("dialogues")
                if isinstance(loc_dialogues, list):
                    for dialogue in loc_dialogues:
                        if isinstance(dialogue, dict):
                            key = str(dialogue.get("key") or "").strip()
                            content = str(dialogue.get("content") or "").strip()
                            if key and content:
                                keys_to_content[key] = content

        # dialogues_flattened
        dialogues_flattened = trace.get("dialogues_flattened")
        if isinstance(dialogues_flattened, list):
            for item in dialogues_flattened:
                if isinstance(item, dict):
                    key = str(item.get("key") or "").strip()
                    content = str(item.get("content") or "").strip()
                    if key and content:
                        keys_to_content[key] = content

        # qa
        qa = trace.get("qa")
        if isinstance(qa, list):
            for item in qa:
                if isinstance(item, dict):
                    key = str(item.get("key") or "").strip()
                    question = str(item.get("question") or "").strip()
                    answer = str(item.get("answer") or "").strip()
                    if key and question:
                        content = f"Q: {question}"
                        if answer:
                            content += f"\nA: {answer}"
                        keys_to_content[key] = content

        # qa_groups (新增支持)
        qa_groups = trace.get("qa_groups")
        if isinstance(qa_groups, list):
            for group in qa_groups:
                if not isinstance(group, dict):
                    continue
                group_key = str(group.get("key") or "").strip()
                dialogues = group.get("dialogues")
                if isinstance(dialogues, list):
                    for dialogue in dialogues:
                        if isinstance(dialogue, dict):
                            key = str(dialogue.get("key") or "").strip()
                            question = str(dialogue.get("question") or "").strip()
                            answer = str(dialogue.get("answer") or "").strip()
                            if key and question:
                                content = f"Q: {question}"
                                if answer:
                                    content += f"\nA: {answer}"
                                keys_to_content[key] = content

        return keys_to_content

    @staticmethod
    def compute_content_hash(content: str) -> str:
        """计算内容哈希，用于快速比对"""
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _strip_code_fences(text: str) -> str:
        """去除代码块标记"""
        if not isinstance(text, str):
            return ""
        stripped = text.strip()
        if stripped.startswith("```"):
            lines = stripped.splitlines()
            if len(lines) >= 2 and lines[0].startswith("```"):
                end = len(lines)
                if lines[-1].startswith("```"):
                    end -= 1
                return "\n".join(lines[1:end]).strip()
        return stripped

    @staticmethod
    def _parse_json_object(text: str) -> Any:
        """解析 JSON（对象或数组）"""
        if not isinstance(text, str):
            return {}
        content = IncrementalMarketingUpdater._strip_code_fences(text)
        if not content:
            return {}
        try:
            return json.loads(content)
        except (json.JSONDecodeError, TypeError, ValueError):
            start = content.find("{")
            end = content.rfind("}")
            if start >= 0 and end > start:
                snippet = content[start : end + 1]
                try:
                    return json.loads(snippet)
                except (json.JSONDecodeError, TypeError, ValueError):
                    return {}
        return {}

    async def _batch_classify_sections(
        self, sections: List[Tuple[str, str]]
    ) -> List[SectionClassification]:
        """
        批量分类多个 Section

        Args:
            sections: [(section_key, section_content), ...]

        Returns:
            分类结果列表
        """
        if not sections:
            return []

        # 构建批量分类的 prompt
        sections_json = []
        for idx, (key, content) in enumerate(sections):
            sections_json.append({
                "index": idx,
                "key": key,
                "content": content[:500] if len(content) > 500 else content,  # 限制长度
            })

        prompt = """你是房地产直播脚本分析专家。

请分析以下各段内容，判断每段是否包含：
1. 核心卖点：产品/项目的差异化优势、价值点（如地段、户型、价格、品牌、配套等）
2. 留资钩子：引导用户留联系方式的权益/优惠/福利（如到访礼、折扣、资料包、优先选房等）

输出严格 JSON 数组，每项格式：
{
  "index": 0,
  "has_sell_point": true/false,
  "has_capital_retention_hook": true/false,
  "reason": "判断理由（20字内）"
}

注意：
- 只基于文本内容判断，不要过度推断
- 如果不确定，倾向返回 true
- 必须返回完整数组，包含所有 index

待分析内容：
"""

        prompt += json.dumps(sections_json, ensure_ascii=False, indent=2)

        memory = MemoryManager(system_prompt=prompt, stateful=False)
        response_format = build_json_object_response_format(self.model)
        response = await self._client.send_prompt(
            memory_manager=memory,
            user_prompt="请分析以上内容，返回 JSON 数组。",
            model=self.model,
            temperature=0.0,
            top_p=0.2,
            max_tokens=2048,
            response_format=response_format,
        )

        try:
            message = (response.get("choices") or [{}])[0].get("message") or {}
            content = (message.get("content") or "").strip()
        except (KeyError, IndexError, AttributeError, TypeError):
            content = ""

        parsed = self._parse_json_object(content)
        results = []

        if isinstance(parsed, list):
            for item in parsed:
                if not isinstance(item, dict):
                    continue
                idx = item.get("index", 0)
                if idx < 0 or idx >= len(sections):
                    continue
                key, _ = sections[idx]
                results.append(
                    SectionClassification(
                        section_key=key,
                        has_sell_point=bool(item.get("has_sell_point", True)),
                        has_capital_retention_hook=bool(
                            item.get("has_capital_retention_hook", True)
                        ),
                        reason=str(item.get("reason", "")),
                    )
                )

        # 补充缺失的结果（默认保守策略）
        found_keys = {r.section_key for r in results}
        for key, _ in sections:
            if key not in found_keys:
                results.append(
                    SectionClassification(
                        section_key=key,
                        has_sell_point=True,
                        has_capital_retention_hook=True,
                        reason="解析失败，默认处理",
                    )
                )

        return results

    async def _batch_classify_change_impact(
        self,
        changes: List[Tuple[str, str, str, str]]
    ) -> List[ChangeImpact]:
        """
        批量判断文本变更是否影响卖点/钩子提取结果

        Args:
            changes: [(old_key, new_key, old_text, new_text), ...]

        Returns:
            变更影响判断结果列表
        """
        if not changes:
            return []

        # 构建批量变更分析的 prompt
        changes_json = []
        for idx, (old_key, new_key, old_text, new_text) in enumerate(changes):
            changes_json.append({
                "index": idx,
                "key": old_key,
                "old_text": old_text[:400] if len(old_text) > 400 else old_text,
                "new_text": new_text[:400] if len(new_text) > 400 else new_text,
            })

        prompt = """你是营销内容变更分析专家。

请分析以下各组旧文本与新文本的变化，判断每组变化是否会影响：
1) 核心卖点提取结果（产品优势、价值点等）
2) 留资钩子提取结果（优惠、权益、福利等）

如果不确定，倾向返回 true（表示需要更新）。

输出严格 JSON 数组，每项格式：
{
  "index": 0,
  "sell_point_changed": true/false,
  "hook_changed": true/false,
  "reason": "判断理由（20字内）"
}

注意：
- 必须返回完整数组，包含所有 index
- 如果文本内容实质相同（只是格式微调），返回 false

待分析变更：
"""
        prompt += json.dumps(changes_json, ensure_ascii=False, indent=2)

        memory = MemoryManager(system_prompt=prompt, stateful=False)
        response_format = build_json_object_response_format(self.model)
        response = await self._client.send_prompt(
            memory_manager=memory,
            user_prompt="请分析以上变更，返回 JSON 数组。",
            model=self.model,
            temperature=0.0,
            top_p=0.2,
            max_tokens=2048,
            response_format=response_format,
        )

        try:
            message = (response.get("choices") or [{}])[0].get("message") or {}
            content = (message.get("content") or "").strip()
        except (KeyError, IndexError, AttributeError, TypeError):
            content = ""

        parsed = self._parse_json_object(content)
        results = []

        if isinstance(parsed, list):
            for item in parsed:
                if not isinstance(item, dict):
                    continue
                idx = item.get("index", 0)
                if idx < 0 or idx >= len(changes):
                    continue
                old_key, new_key, _, _ = changes[idx]
                results.append(
                    ChangeImpact(
                        old_key=old_key,
                        new_key=new_key,
                        sell_point_changed=bool(item.get("sell_point_changed", True)),
                        hook_changed=bool(item.get("hook_changed", True)),
                        reason=str(item.get("reason", "")),
                    )
                )

        # 补充缺失的结果（默认保守策略）
        found_keys = {r.old_key for r in results}
        for old_key, new_key, _, _ in changes:
            if old_key not in found_keys:
                results.append(
                    ChangeImpact(
                        old_key=old_key,
                        new_key=new_key,
                        sell_point_changed=True,
                        hook_changed=True,
                        reason="解析失败，默认需要更新",
                    )
                )

        return results

    def _build_sections_with_hash(
        self, payload: Dict[str, Any], trace: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Dict[str, Any]]:
        """
        构建带哈希的 sections 映射

        Returns:
            {section_key: {"content": str, "hash": str}, ...}
        """
        sections: Dict[str, Dict[str, Any]] = {}

        # live_subjects
        live_subjects = payload.get("live_subjects")
        if isinstance(live_subjects, str) and live_subjects.strip():
            content = f"【直播主体】{live_subjects.strip()}"
            key = "live_subjects"
            if isinstance(trace, dict):
                trace_start = trace.get("start_dialogue")
                if isinstance(trace_start, dict):
                    trace_key = str(trace_start.get("key") or "").strip()
                    if trace_key:
                        key = trace_key
            sections[key] = {
                "content": content,
                "hash": self.compute_content_hash(content),
            }

        # start_dialogue
        start_dialogue = payload.get("start_dialogue")
        if isinstance(start_dialogue, str) and start_dialogue.strip():
            content = f"【开场话术】\n{start_dialogue.strip()}"
            key = "start_dialogue"
            if isinstance(trace, dict):
                trace_start = trace.get("start_dialogue")
                if isinstance(trace_start, dict):
                    trace_key = str(trace_start.get("key") or "").strip()
                    if trace_key:
                        key = trace_key
            sections[key] = {
                "content": content,
                "hash": self.compute_content_hash(content),
            }

        # fallback_answers
        fallback_answers = payload.get("fallback_answers") or []
        if isinstance(fallback_answers, list):
            trace_fb = trace.get("fallback_answers") if isinstance(trace, dict) else []
            for idx, item in enumerate(fallback_answers):
                content = item.get("content") if isinstance(item, dict) else item
                if isinstance(content, str) and content.strip():
                    text = content.strip()
                    full_content = "【互动兜底】\n" + text
                    key = f"fallback_answers:{idx}"
                    if isinstance(trace_fb, list) and idx < len(trace_fb) and isinstance(trace_fb[idx], dict):
                        trace_key = str(trace_fb[idx].get("key") or "").strip()
                        if trace_key:
                            key = trace_key
                    sections[key] = {
                        "content": full_content,
                        "hash": self.compute_content_hash(full_content),
                    }

        # locations
        locations = payload.get("locations") or []
        if isinstance(locations, list):
            trace_locs = trace.get("locations") if isinstance(trace, dict) else []
            for idx, loc in enumerate(locations):
                if not isinstance(loc, dict):
                    continue
                name = loc.get("name")
                dialogues = loc.get("dialogues") or []
                if not isinstance(dialogues, list):
                    continue
                texts = [d.strip() for d in dialogues if isinstance(d, str) and d.strip()]
                if not texts:
                    continue
                title = f"【点位】{name}".strip() if isinstance(name, str) and name.strip() else "【点位】"
                content = title + "\n" + "\n".join(texts)
                key = f"locations:{idx}"
                if isinstance(trace_locs, list) and idx < len(trace_locs) and isinstance(trace_locs[idx], dict):
                    trace_key = str(trace_locs[idx].get("key") or "").strip()
                    if trace_key:
                        key = trace_key
                sections[key] = {
                    "content": content,
                    "hash": self.compute_content_hash(content),
                }

        # dialogues_flattened
        flattened = payload.get("dialogues_flattened") or []
        if isinstance(flattened, list):
            trace_df = trace.get("dialogues_flattened") if isinstance(trace, dict) else []
            for idx, text in enumerate(flattened):
                if isinstance(text, str) and text.strip():
                    content = "【循环话术】\n" + text.strip()
                    key = f"dialogues_flattened:{idx}"
                    if isinstance(trace_df, list) and idx < len(trace_df) and isinstance(trace_df[idx], dict):
                        trace_key = str(trace_df[idx].get("key") or "").strip()
                        if trace_key:
                            key = trace_key
                    sections[key] = {
                        "content": content,
                        "hash": self.compute_content_hash(content),
                    }

        # qa
        qa_list = payload.get("qa") or []
        if isinstance(qa_list, list):
            trace_qa = trace.get("qa") if isinstance(trace, dict) else []
            for idx, qa in enumerate(qa_list):
                if not isinstance(qa, dict):
                    continue
                question = qa.get("question")
                answer = qa.get("answer")
                if isinstance(question, str) and question.strip():
                    lines = [f"Q: {question.strip()}"]
                    if isinstance(answer, str) and answer.strip():
                        lines.append(f"A: {answer.strip()}")
                    content = "【QA】\n" + "\n".join(lines)
                    key = f"qa:{idx}"
                    if isinstance(trace_qa, list) and idx < len(trace_qa) and isinstance(trace_qa[idx], dict):
                        trace_key = str(trace_qa[idx].get("key") or "").strip()
                        if trace_key:
                            key = trace_key
                    sections[key] = {
                        "content": content,
                        "hash": self.compute_content_hash(content),
                    }

        return sections

    async def compute_update_plan_v2(
        self,
        existing_trace: Optional[Dict[str, Any]],
        next_trace: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        计算更新计划 V2 - 直接通过 trace key 对比识别变更

        这个版本直接对比新旧 trace 的 key，避免构建所有 sections，
        大幅减少处理时间和 LLM 调用次数。

        Returns:
            {
                "sell_point": {
                    "add": [section_key, ...],
                    "remove": [section_key, ...],
                    "retag": {old_key: new_key, ...},
                    "keep": [section_key, ...],
                },
                "capital_retention_hook": {
                    "add": [section_key, ...],
                    "remove": [section_key, ...],
                    "retag": {old_key: new_key, ...},
                    "keep": [section_key, ...],
                },
                "sections": {section_key: {"content": str, "hash": str}, ...},
                "classifications": {section_key: SectionClassification, ...},
            }
        """
        # 从 trace 中提取所有 key -> content
        old_keys_content = self._extract_trace_keys(existing_trace) if existing_trace else {}
        new_keys_content = self._extract_trace_keys(next_trace)

        # 识别变更
        old_keys = set(old_keys_content.keys())
        new_keys = set(new_keys_content.keys())

        added_keys = new_keys - old_keys
        removed_keys = old_keys - new_keys
        common_keys = old_keys & new_keys

        # 在 common_keys 中找出内容变化的
        changed_keys = []
        unchanged_keys = []
        for key in common_keys:
            old_content = old_keys_content[key]
            new_content = new_keys_content[key]
            old_hash = self.compute_content_hash(old_content)
            new_hash = self.compute_content_hash(new_content)
            if old_hash != new_hash:
                changed_keys.append(key)
            else:
                unchanged_keys.append(key)

        # 构建 sections 映射（只包含变更的和新增的）
        sections: Dict[str, Dict[str, Any]] = {}
        for key in new_keys:
            content = new_keys_content[key]
            sections[key] = {
                "content": content,
                "hash": self.compute_content_hash(content),
            }

        # 如果没有变更，直接返回空计划
        if not added_keys and not removed_keys and not changed_keys:
            return {
                "sell_point": {"add": [], "remove": [], "retag": {}, "keep": list(new_keys)},
                "capital_retention_hook": {"add": [], "remove": [], "retag": {}, "keep": list(new_keys)},
                "sections": sections,
                "classifications": {},
            }

        # 批量分类所有需要处理的 section（新增的和修改的）
        keys_to_classify = list(added_keys) + changed_keys
        classify_inputs = [
            (key, new_keys_content[key]) for key in keys_to_classify
        ]

        # 分批处理分类
        classifications: Dict[str, SectionClassification] = {}
        for i in range(0, len(classify_inputs), self.BATCH_CLASSIFY_SIZE):
            batch = classify_inputs[i : i + self.BATCH_CLASSIFY_SIZE]
            batch_results = await self._batch_classify_sections(batch)
            for result in batch_results:
                classifications[result.section_key] = result

        # 批量处理修改的 section：判断变更是否影响提取结果
        change_impacts: Dict[str, ChangeImpact] = {}
        if changed_keys:
            # 构建批量变更分析输入
            change_inputs = [
                (key, key, old_keys_content[key], new_keys_content[key])
                for key in changed_keys
            ]
            # 批量处理（每批最多 5 个，避免 prompt 过长）
            BATCH_IMPACT_SIZE = 5
            for i in range(0, len(change_inputs), BATCH_IMPACT_SIZE):
                batch = change_inputs[i:i + BATCH_IMPACT_SIZE]
                batch_results = await self._batch_classify_change_impact(batch)
                for impact in batch_results:
                    change_impacts[impact.old_key] = impact

        # 构建更新计划
        sell_point_plan = {
            "add": [],
            "remove": [],
            "retag": {},
            "keep": [],
        }
        hook_plan = {
            "add": [],
            "remove": [],
            "retag": {},
            "keep": [],
        }

        # 处理新增
        for key in added_keys:
            cls = classifications.get(key)
            if cls:
                if cls.has_sell_point:
                    sell_point_plan["add"].append(key)
                if cls.has_capital_retention_hook:
                    hook_plan["add"].append(key)

        # 处理删除
        for key in removed_keys:
            sell_point_plan["remove"].append(key)
            hook_plan["remove"].append(key)

        # 处理修改
        for key in changed_keys:
            impact = change_impacts.get(key)
            cls = classifications.get(key)
            if not impact or not cls:
                # 保守策略：如果判断失败，认为需要更新
                sell_point_plan["add"].append(key)
                sell_point_plan["remove"].append(key)
                hook_plan["add"].append(key)
                hook_plan["remove"].append(key)
                continue

            if impact.sell_point_changed:
                if cls.has_sell_point:
                    sell_point_plan["add"].append(key)
                sell_point_plan["remove"].append(key)
            else:
                sell_point_plan["keep"].append(key)

            if impact.hook_changed:
                if cls.has_capital_retention_hook:
                    hook_plan["add"].append(key)
                hook_plan["remove"].append(key)
            else:
                hook_plan["keep"].append(key)

        # 未变更的完全保留
        for key in unchanged_keys:
            sell_point_plan["keep"].append(key)
            hook_plan["keep"].append(key)

        return {
            "sell_point": sell_point_plan,
            "capital_retention_hook": hook_plan,
            "sections": sections,
            "classifications": classifications,
        }

    async def compute_update_plan(
        self,
        existing_payload: Optional[Dict[str, Any]],
        next_payload: Dict[str, Any],
        existing_trace: Optional[Dict[str, Any]],
        next_trace: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        计算更新计划

        Returns:
            {
                "sell_point": {
                    "add": [section_key, ...],
                    "remove": [section_key, ...],
                    "retag": {old_key: new_key, ...},
                    "keep": [section_key, ...],
                },
                "capital_retention_hook": {
                    "add": [section_key, ...],
                    "remove": [section_key, ...],
                    "retag": {old_key: new_key, ...},
                    "keep": [section_key, ...],
                },
                "classifications": {section_key: SectionClassification, ...},
            }
        """
        # 构建 sections
        old_sections = (
            self._build_sections_with_hash(existing_payload, existing_trace)
            if existing_payload
            else {}
        )
        new_sections = self._build_sections_with_hash(next_payload, next_trace)

        # 识别变更
        old_keys = set(old_sections.keys())
        new_keys = set(new_sections.keys())

        added_keys = new_keys - old_keys
        removed_keys = old_keys - new_keys
        common_keys = old_keys & new_keys

        # 在 common_keys 中找出内容变化的
        changed_keys = []
        unchanged_keys = []
        for key in common_keys:
            old_hash = old_sections[key]["hash"]
            new_hash = new_sections[key]["hash"]
            if old_hash != new_hash:
                changed_keys.append(key)
            else:
                unchanged_keys.append(key)

        # 批量分类所有需要处理的 section
        # 包括：新增的、修改的
        keys_to_classify = list(added_keys) + changed_keys
        classify_inputs = [
            (key, new_sections[key]["content"]) for key in keys_to_classify
        ]

        # 分批处理
        classifications: Dict[str, SectionClassification] = {}
        for i in range(0, len(classify_inputs), self.BATCH_CLASSIFY_SIZE):
            batch = classify_inputs[i : i + self.BATCH_CLASSIFY_SIZE]
            batch_results = await self._batch_classify_sections(batch)
            for result in batch_results:
                classifications[result.section_key] = result

        # 批量处理修改的 section：判断变更是否影响提取结果
        change_impacts: Dict[str, ChangeImpact] = {}
        if changed_keys:
            # 构建批量变更分析输入
            change_inputs = [
                (key, key, old_sections[key]["content"], new_sections[key]["content"])
                for key in changed_keys
            ]
            # 批量处理（每批最多 5 个，避免 prompt 过长）
            BATCH_IMPACT_SIZE = 5
            for i in range(0, len(change_inputs), BATCH_IMPACT_SIZE):
                batch = change_inputs[i:i + BATCH_IMPACT_SIZE]
                batch_results = await self._batch_classify_change_impact(batch)
                for impact in batch_results:
                    change_impacts[impact.old_key] = impact

        # 构建更新计划
        sell_point_plan = {
            "add": [],
            "remove": [],
            "retag": {},
            "keep": [],
        }
        hook_plan = {
            "add": [],
            "remove": [],
            "retag": {},
            "keep": [],
        }

        # 处理新增
        for key in added_keys:
            cls = classifications.get(key)
            if cls:
                if cls.has_sell_point:
                    sell_point_plan["add"].append(key)
                if cls.has_capital_retention_hook:
                    hook_plan["add"].append(key)

        # 处理删除
        for key in removed_keys:
            # 保守策略：删除的 section 都移除关联条目
            sell_point_plan["remove"].append(key)
            hook_plan["remove"].append(key)

        # 处理修改
        for key in changed_keys:
            impact = change_impacts.get(key)
            cls = classifications.get(key)
            if not impact or not cls:
                continue

            if impact.sell_point_changed:
                if cls.has_sell_point:
                    sell_point_plan["add"].append(key)
                # 移除旧的
                sell_point_plan["remove"].append(key)
            else:
                # 内容变了但不影响卖点，只更新 source_key 映射
                sell_point_plan["retag"][key] = key
                sell_point_plan["keep"].append(key)

            if impact.hook_changed:
                if cls.has_capital_retention_hook:
                    hook_plan["add"].append(key)
                # 移除旧的
                hook_plan["remove"].append(key)
            else:
                hook_plan["retag"][key] = key
                hook_plan["keep"].append(key)

        # 未变更的完全保留
        for key in unchanged_keys:
            sell_point_plan["keep"].append(key)
            hook_plan["keep"].append(key)

        return {
            "sell_point": sell_point_plan,
            "capital_retention_hook": hook_plan,
            "classifications": classifications,
            "sections": new_sections,
        }

    @staticmethod
    def _get_item_source_keys(item: Dict[str, Any]) -> Set[str]:
        """
        获取条目关联的所有 source_key

        支持两种格式：
        1. 单个 source_key: "key:value"
        2. 多个 source_keys: ["key1:value", "key2:value", ...]

        Returns:
            所有关联的 source_key 集合
        """
        # 优先检查 source_keys 列表
        source_keys = item.get("source_keys")
        if isinstance(source_keys, list):
            return set(str(k) for k in source_keys if k)

        # 向后兼容：检查单个 source_key
        source_key = item.get("source_key")
        if isinstance(source_key, str) and source_key:
            return {source_key}

        return set()

    @staticmethod
    def _set_item_source_keys(item: Dict[str, Any], source_keys: Set[str]) -> None:
        """
        设置条目的 source_keys

        如果只有一个 source_key，使用 source_key 字段（向后兼容）
        如果有多个 source_keys，使用 source_keys 列表
        """
        source_keys_list = sorted(source_keys)
        if len(source_keys_list) == 1:
            item["source_key"] = source_keys_list[0]
            # 如果有旧的 source_keys 列表，删除它
            if "source_keys" in item:
                del item["source_keys"]
        elif len(source_keys_list) > 1:
            item["source_keys"] = source_keys_list
            # 如果有旧的单个 source_key，删除它
            if "source_key" in item:
                del item["source_key"]
        else:
            # 没有 source_key 时，清理两个字段
            if "source_key" in item:
                del item["source_key"]
            if "source_keys" in item:
                del item["source_keys"]

    @staticmethod
    def _normalize_source_keys_in_item(item: Dict[str, Any]) -> Dict[str, Any]:
        normalized = dict(item)
        keys = IncrementalMarketingUpdater._get_item_source_keys(normalized)
        IncrementalMarketingUpdater._set_item_source_keys(normalized, keys)
        return normalized

    @staticmethod
    def _point_identity(item: Dict[str, Any]) -> str:
        """
        卖点身份键（用于多源聚合去重）
        """
        point = str(item.get("point") or "").strip()
        if point:
            return point
        category = str(item.get("category") or "").strip()
        return f"{category}||"

    @staticmethod
    def _hook_identity(item: Dict[str, Any]) -> str:
        """
        留资钩子身份键（用于多源聚合去重）
        """
        hook = str(item.get("hook") or "").strip()
        category = str(item.get("category") or "").strip()
        return f"{hook}||{category}"

    def _merge_items_by_identity(
        self,
        existing_items: List[Dict[str, Any]],
        new_items: List[Dict[str, Any]],
        *,
        identity_func,
    ) -> List[Dict[str, Any]]:
        """
        合并条目：
        - 同 identity 的条目聚合 source_keys（支持多对一）
        - 新条目补充现有条目内容（仅在现有字段为空时）
        """
        merged: List[Dict[str, Any]] = []
        index: Dict[str, int] = {}

        def _upsert(item: Dict[str, Any]) -> None:
            if not isinstance(item, dict):
                return
            normalized = self._normalize_source_keys_in_item(item)
            identity = identity_func(normalized)
            if not identity.strip("|"):
                return
            pos = index.get(identity)
            if pos is None:
                index[identity] = len(merged)
                merged.append(normalized)
                return

            # 合并 source_keys
            existing = merged[pos]
            union_keys = self._get_item_source_keys(existing) | self._get_item_source_keys(normalized)
            self._set_item_source_keys(existing, union_keys)

            # 仅在原字段缺失时补充信息，避免覆盖已有排序/评分稳定性
            for k, v in normalized.items():
                if k in ("source_key", "source_keys"):
                    continue
                if (k not in existing) or existing.get(k) in ("", None, [], {}):
                    existing[k] = v

        for item in existing_items:
            _upsert(item)
        for item in new_items:
            _upsert(item)

        return merged

    def apply_updates(
        self,
        existing_sell_point: Optional[Dict[str, Any]],
        existing_hooks: Optional[Dict[str, Any]],
        update_plan: Dict[str, Any],
        new_points: List[Dict[str, Any]],
        new_hooks: List[Dict[str, Any]],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        应用更新到现有数据

        支持多对一的 source_key 关联关系：
        - 一个卖点/钩子可以关联多个 source_key（多段文本共同生成）
        - 一个 source_key 可以生成多个卖点/钩子（一对多）

        Args:
            existing_sell_point: 现有的卖点数据
            existing_hooks: 现有的钩子数据
            update_plan: 更新计划
            new_points: 从新增/修改 section 提取的新卖点
            new_hooks: 从新增/修改 section 提取的新钩子

        Returns:
            (updated_sell_point, updated_hooks)
        """
        sp_plan = update_plan.get("sell_point", {})
        hook_plan = update_plan.get("capital_retention_hook", {})

        # 处理卖点
        if isinstance(existing_sell_point, dict) and existing_sell_point.get("points"):
            working_points = [
                dict(item) for item in existing_sell_point["points"]
                if isinstance(item, dict)
            ]
        else:
            working_points = []

        # 移除：删除 source 关联边；仅当条目无剩余 source 时才删除（支持多对一）
        remove_keys = set(sp_plan.get("remove", []))
        pruned_points: List[Dict[str, Any]] = []
        for point in working_points:
            src_keys = self._get_item_source_keys(point)
            if not src_keys:
                # 无来源的历史脏数据，保留
                pruned_points.append(point)
                continue
            remain_keys = src_keys - remove_keys
            if remain_keys:
                updated = dict(point)
                self._set_item_source_keys(updated, remain_keys)
                pruned_points.append(updated)
        working_points = pruned_points

        # 添加/合并新条目（支持一对多、多对一）
        working_points = self._merge_items_by_identity(
            working_points,
            new_points,
            identity_func=self._point_identity,
        )

        # 处理钩子
        if isinstance(existing_hooks, dict) and existing_hooks.get("hooks"):
            working_hooks = [
                dict(item) for item in existing_hooks["hooks"]
                if isinstance(item, dict)
            ]
        else:
            working_hooks = []

        # 移除：删除 source 关联边；仅当条目无剩余 source 时才删除（支持多对一）
        remove_keys = set(hook_plan.get("remove", []))
        pruned_hooks: List[Dict[str, Any]] = []
        for hook in working_hooks:
            src_keys = self._get_item_source_keys(hook)
            if not src_keys:
                pruned_hooks.append(hook)
                continue
            remain_keys = src_keys - remove_keys
            if remain_keys:
                updated = dict(hook)
                self._set_item_source_keys(updated, remain_keys)
                pruned_hooks.append(updated)
        working_hooks = pruned_hooks

        # 添加/合并新条目（支持一对多、多对一）
        working_hooks = self._merge_items_by_identity(
            working_hooks,
            new_hooks,
            identity_func=self._hook_identity,
        )

        return (
            {"version": 1, "ok": True, "points": working_points},
            {"version": 1, "ok": True, "hooks": working_hooks},
        )


__all__ = ["IncrementalMarketingUpdater", "SectionClassification", "ChangeImpact"]
