from __future__ import annotations

from typing import Any, Dict, List, Optional

from .utils import CompressionAgent as CompressionAgentUtils


class CompressionAgent(CompressionAgentUtils):
    """跨行业压缩代理的追踪与校验方法集合。"""

    def _norm_source_dialogues(
            self,
            dialogues: Any,
            *,
            default_need_rewrite: int = 1,
    ) -> List[Dict[str, Any]]:
        """
        将新协议中的 dialogues 统一标准化为带 need_rewrite 的结构，便于追踪开关位改动。

        需求来源：
        - 增量更新需要覆盖“文本不变，仅 need_rewrite 开关变化”的场景。
        - 因此 source_objects 必须保留每条 dialogue 的 need_rewrite，不能只保留 content。
        """
        if not isinstance(dialogues, list):
            return []
        normalized: List[Dict[str, Any]] = []
        for item in dialogues:
            if isinstance(item, dict):
                content = self._norm_text(item.get("content"))
                nr = self._norm_need_rewrite(item.get("need_rewrite"), default=default_need_rewrite)
            else:
                content = self._norm_text(item)
                nr = default_need_rewrite
            if not content:
                continue
            normalized.append({"content": content, "need_rewrite": nr})
        return normalized

    def _format_dialogue_source_item(self, item: Any) -> str:
        if isinstance(item, dict):
            return (
                f"content={self._preview_text(item.get('content'))}, "
                f"need_rewrite={self._norm_need_rewrite(item.get('need_rewrite'), default=1)}"
            )
        return f"content={self._preview_text(item)}, need_rewrite=1"

    def _extract_source_objects(self, source_payload: Dict[str, Any]) -> Dict[str, Any]:
        src: Dict[str, Any] = {
            "live_subjects": self._norm_text(source_payload.get("live_subjects")),
            "base_dialogue": [],
            "round_groups": [],
            "locations": [],
            "qa_groups": [],
        }

        base_dialogue = source_payload.get("base_dialogue") or []
        if isinstance(base_dialogue, list):
            for item in base_dialogue:
                if not isinstance(item, dict):
                    continue
                src["base_dialogue"].append(
                    {
                        "type": item.get("type"),
                        "content": self._norm_text(item.get("content")),
                        "need_rewrite": self._norm_need_rewrite(item.get("need_rewrite"), default=1),
                    }
                )

        round_groups = source_payload.get("round_groups") or []
        if isinstance(round_groups, list):
            for group in round_groups:
                if not isinstance(group, dict):
                    continue
                dialogues_norm = self._norm_source_dialogues(group.get("dialogues"), default_need_rewrite=1)
                src["round_groups"].append(
                    {
                        "name": self._norm_text(group.get("name")),
                        "dialogues": dialogues_norm,
                    }
                )

        locations = source_payload.get("locations") or []
        if isinstance(locations, list):
            for loc in locations:
                if not isinstance(loc, dict):
                    continue
                dialogues_norm = self._norm_source_dialogues(loc.get("dialogues"), default_need_rewrite=1)
                src["locations"].append(
                    {
                        "name": self._norm_text(loc.get("name")),
                        "trigger_words": self._norm_trigger_words(loc.get("trigger_words")),
                        "dialogues": dialogues_norm,
                    }
                )

        qa_groups = source_payload.get("qa_groups") or []
        if isinstance(qa_groups, list):
            for group in qa_groups:
                if not isinstance(group, dict):
                    continue
                qa_norm: List[Dict[str, Any]] = []
                dialogues = group.get("dialogues") or []
                if isinstance(dialogues, list):
                    for qa in dialogues:
                        if not isinstance(qa, dict):
                            continue
                        qa_norm.append(
                            {
                                "question": self._norm_text(qa.get("question")),
                                "answer": self._norm_text(qa.get("answer")),
                                "need_rewrite": self._norm_need_rewrite(qa.get("need_rewrite"), default=1),
                            }
                        )
                src["qa_groups"].append(
                    {
                        "name": self._norm_text(group.get("name")),
                        "dialogues": qa_norm,
                    }
                )

        return src

    def _extract_source_objects_from_legacy(self, legacy_payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        从旧版载荷中提取标准化对象

        Args:
            legacy_payload: 旧版载荷字典

        Returns:
            提取的标准化对象字典
        """
        src: Dict[str, Any] = {
            "live_subjects": self._norm_text(legacy_payload.get("live_subjects")),
            "base_dialogue": [],
            "round_groups": [],
            "locations": [],
            "qa_groups": [],
        }

        start_dialogue = self._norm_text(legacy_payload.get("start_dialogue"))
        if start_dialogue:
            src["base_dialogue"].append(
                {"type": 1, "content": start_dialogue, "need_rewrite": 1}
            )
        for item in legacy_payload.get("fallback_answers") or []:
            if isinstance(item, dict):
                src["base_dialogue"].append(
                    {
                        "type": 6,
                        "content": self._norm_text(item.get("content")),
                        "need_rewrite": self._norm_need_rewrite(item.get("need_rewrite"), default=2),
                    }
                )
            else:
                src["base_dialogue"].append(
                    {"type": 6, "content": self._norm_text(item), "need_rewrite": 2}
                )

        for text in legacy_payload.get("dialogues_flattened") or []:
            src["round_groups"].append(
                {
                    "name": "",
                    "dialogues": [
                        {
                            "content": self._norm_text(text),
                            "need_rewrite": 1,
                        }
                    ],
                }
            )

        for loc in legacy_payload.get("locations") or []:
            if not isinstance(loc, dict):
                continue
            dialogues_norm = self._norm_source_dialogues(loc.get("dialogues"), default_need_rewrite=1)
            src["locations"].append(
                {
                    "name": self._norm_text(loc.get("name")),
                    "trigger_words": self._norm_trigger_words(loc.get("trigger_words")),
                    "dialogues": dialogues_norm,
                }
            )

        qa_items: List[Dict[str, Any]] = []
        for qa in legacy_payload.get("qa") or []:
            if not isinstance(qa, dict):
                continue
            qa_items.append(
                {
                    "question": self._norm_text(qa.get("question")),
                    "answer": self._norm_text(qa.get("answer")),
                    "need_rewrite": self._norm_need_rewrite(qa.get("need_rewrite"), default=1),
                }
            )
        src["qa_groups"].append({"name": "", "dialogues": qa_items})
        return src

    def _summarize_change_lines(
            self,
            existing_raw: Optional[Dict[str, Any]],
            next_raw: Dict[str, Any],
            existing_trace: Optional[Dict[str, Any]],
            next_trace: Dict[str, Any],
    ) -> List[str]:
        """
        汇总变更行

        Args:
            existing_raw: 现有原始数据
            next_raw: 新的原始数据
            existing_trace: 现有追踪数据
            next_trace: 新的追踪数据

        Returns:
            变更描述列表
        """
        if not isinstance(existing_raw, dict):
            return ["首次构建：无历史缓存可对比。"]

        if isinstance(existing_trace, dict):
            old_src = existing_trace.get("source_objects")
        else:
            old_src = None
        new_src = next_trace.get("source_objects")
        if isinstance(old_src, dict) and isinstance(new_src, dict):
            src_lines: List[str] = []

            if self._norm_text(old_src.get("live_subjects")) != self._norm_text(new_src.get("live_subjects")):
                src_lines.append(
                    "live_subjects 修改: "
                    f"{self._preview_text(old_src.get('live_subjects'))} -> "
                    f"{self._preview_text(new_src.get('live_subjects'))}"
                )

            src_lines.extend(
                self._diff_indexed(
                    "base_dialogue",
                    old_src.get("base_dialogue") if isinstance(old_src.get("base_dialogue"), list) else [],
                    new_src.get("base_dialogue") if isinstance(new_src.get("base_dialogue"), list) else [],
                    lambda x: (
                        f"type={(x or {}).get('type') if isinstance(x, dict) else ''}, "
                        f"content={self._preview_text((x or {}).get('content') if isinstance(x, dict) else '')}, "
                        f"need_rewrite={(x or {}).get('need_rewrite') if isinstance(x, dict) else ''}"
                    ),
                )
            )

            src_lines.extend(
                self._diff_indexed(
                    "round_groups",
                    old_src.get("round_groups") if isinstance(old_src.get("round_groups"), list) else [],
                    new_src.get("round_groups") if isinstance(new_src.get("round_groups"), list) else [],
                    lambda x: (
                        f"name={self._preview_text((x or {}).get('name') if isinstance(x, dict) else '')}, "
                        f"dialogues={len((x or {}).get('dialogues') if isinstance(x, dict) and isinstance((x or {}).get('dialogues'), list) else [])}"
                    ),
                )
            )
            old_round_groups = old_src.get("round_groups") if isinstance(old_src.get("round_groups"), list) else []
            new_round_groups = new_src.get("round_groups") if isinstance(new_src.get("round_groups"), list) else []
            shared_round = min(len(old_round_groups), len(new_round_groups))
            for idx in range(shared_round):
                old_group = old_round_groups[idx] if isinstance(old_round_groups[idx], dict) else {}
                new_group = new_round_groups[idx] if isinstance(new_round_groups[idx], dict) else {}
                old_dialogues = old_group.get("dialogues") if isinstance(old_group.get("dialogues"), list) else []
                new_dialogues = new_group.get("dialogues") if isinstance(new_group.get("dialogues"), list) else []
                src_lines.extend(
                    self._diff_indexed(
                        f"round_groups[{idx}].dialogues",
                        old_dialogues,
                        new_dialogues,
                        self._format_dialogue_source_item,
                    )
                )

            src_lines.extend(
                self._diff_indexed(
                    "locations",
                    old_src.get("locations") if isinstance(old_src.get("locations"), list) else [],
                    new_src.get("locations") if isinstance(new_src.get("locations"), list) else [],
                    lambda x: (
                        f"name={self._preview_text((x or {}).get('name') if isinstance(x, dict) else '')}, "
                        f"trigger_words={self._preview_text((x or {}).get('trigger_words') if isinstance(x, dict) else '')}, "
                        f"dialogues={len((x or {}).get('dialogues') if isinstance(x, dict) and isinstance((x or {}).get('dialogues'), list) else [])}"
                    ),
                )
            )
            old_locations = old_src.get("locations") if isinstance(old_src.get("locations"), list) else []
            new_locations = new_src.get("locations") if isinstance(new_src.get("locations"), list) else []
            shared_locations = min(len(old_locations), len(new_locations))
            for idx in range(shared_locations):
                old_loc = old_locations[idx] if isinstance(old_locations[idx], dict) else {}
                new_loc = new_locations[idx] if isinstance(new_locations[idx], dict) else {}
                old_dialogues = old_loc.get("dialogues") if isinstance(old_loc.get("dialogues"), list) else []
                new_dialogues = new_loc.get("dialogues") if isinstance(new_loc.get("dialogues"), list) else []
                src_lines.extend(
                    self._diff_indexed(
                        f"locations[{idx}].dialogues",
                        old_dialogues,
                        new_dialogues,
                        self._format_dialogue_source_item,
                    )
                )

            src_lines.extend(
                self._diff_indexed(
                    "qa_groups",
                    old_src.get("qa_groups") if isinstance(old_src.get("qa_groups"), list) else [],
                    new_src.get("qa_groups") if isinstance(new_src.get("qa_groups"), list) else [],
                    lambda x: (
                        f"name={self._preview_text((x or {}).get('name') if isinstance(x, dict) else '')}, "
                        f"dialogues={len((x or {}).get('dialogues') if isinstance(x, dict) and isinstance((x or {}).get('dialogues'), list) else [])}"
                    ),
                )
            )
            old_qa_groups = old_src.get("qa_groups") if isinstance(old_src.get("qa_groups"), list) else []
            new_qa_groups = new_src.get("qa_groups") if isinstance(new_src.get("qa_groups"), list) else []
            shared_qa_groups = min(len(old_qa_groups), len(new_qa_groups))
            for idx in range(shared_qa_groups):
                old_group = old_qa_groups[idx] if isinstance(old_qa_groups[idx], dict) else {}
                new_group = new_qa_groups[idx] if isinstance(new_qa_groups[idx], dict) else {}
                old_dialogues = old_group.get("dialogues") if isinstance(old_group.get("dialogues"), list) else []
                new_dialogues = new_group.get("dialogues") if isinstance(new_group.get("dialogues"), list) else []
                src_lines.extend(
                    self._diff_indexed(
                        f"qa_groups[{idx}].dialogues",
                        old_dialogues,
                        new_dialogues,
                        lambda x: (
                            f"Q={self._preview_text((x or {}).get('question') if isinstance(x, dict) else '')}, "
                            f"A={self._preview_text((x or {}).get('answer') if isinstance(x, dict) else '')}, "
                            f"need_rewrite={(x or {}).get('need_rewrite') if isinstance(x, dict) else ''}"
                        ),
                    )
                )

            if src_lines:
                return src_lines

        lines: List[str] = []

        if self._norm_text(existing_raw.get("start_dialogue")) != self._norm_text(next_raw.get("start_dialogue")):
            lines.append("start_dialogue 修改")

        old_fb = []
        for item in existing_raw.get("fallback_answers") or []:
            if isinstance(item, dict):
                old_fb.append(
                    (
                        self._norm_text(item.get("content")),
                        self._norm_need_rewrite(item.get("need_rewrite"), default=2),
                    )
                )
            else:
                old_fb.append((self._norm_text(item), 2))
        new_fb = []
        for item in next_raw.get("fallback_answers") or []:
            if isinstance(item, dict):
                new_fb.append(
                    (
                        self._norm_text(item.get("content")),
                        self._norm_need_rewrite(item.get("need_rewrite"), default=2),
                    )
                )
            else:
                new_fb.append((self._norm_text(item), 2))
        lines.extend(
            self._diff_indexed(
                "fallback_answers",
                old_fb,
                new_fb,
                lambda x: f"content={self._preview_text(x[0])}, need_rewrite={x[1]}",
            )
        )

        old_qa = []
        for item in existing_raw.get("qa") or []:
            if not isinstance(item, dict):
                continue
            old_qa.append(
                (
                    self._norm_text(item.get("question")),
                    self._norm_text(item.get("answer")),
                    self._norm_need_rewrite(item.get("need_rewrite"), default=1),
                )
            )
        new_qa = []
        for item in next_raw.get("qa") or []:
            if not isinstance(item, dict):
                continue
            new_qa.append(
                (
                    self._norm_text(item.get("question")),
                    self._norm_text(item.get("answer")),
                    self._norm_need_rewrite(item.get("need_rewrite"), default=1),
                )
            )
        lines.extend(
            self._diff_indexed(
                "qa",
                old_qa,
                new_qa,
                lambda x: f"Q={self._preview_text(x[0])}, A={self._preview_text(x[1])}, need_rewrite={x[2]}",
            )
        )

        old_locs = []
        if isinstance(existing_trace, dict):
            old_locs = existing_trace.get("locations") or []
        new_locs = next_trace.get("locations") or []
        lines.extend(
            self._diff_indexed(
                "locations",
                old_locs if isinstance(old_locs, list) else [],
                new_locs if isinstance(new_locs, list) else [],
                lambda x: (
                    f"name={self._preview_text((x or {}).get('name') if isinstance(x, dict) else '')}, "
                    f"key={self._preview_text((x or {}).get('key') if isinstance(x, dict) else '', 24)}"
                ),
            )
        )

        old_flat = []
        if isinstance(existing_trace, dict):
            old_flat = existing_trace.get("dialogues_flattened") or []
        new_flat = next_trace.get("dialogues_flattened") or []
        lines.extend(
            self._diff_indexed(
                "dialogues_flattened",
                old_flat if isinstance(old_flat, list) else [],
                new_flat if isinstance(new_flat, list) else [],
                lambda x: (
                    f"key={self._preview_text((x or {}).get('key') if isinstance(x, dict) else '', 24)}, "
                    f"content={self._preview_text((x or {}).get('content') if isinstance(x, dict) else '')}"
                ),
            )
        )

        if not lines:
            lines.append("未检测到业务字段变更。")
        return lines

    def _build_incremental_trace_from_legacy(self, legacy_payload: Dict[str, Any]) -> Dict[str, Any]:
        trace: Dict[str, Any] = {
            "version": self._TRACE_VERSION,
            "start_dialogue": {"key": "", "content": self._norm_text(legacy_payload.get("start_dialogue"))},
            "fallback_answers": [],
            "locations": [],
            "dialogues_flattened": [],
            "qa": [],
            "source_objects": self._extract_source_objects_from_legacy(legacy_payload),
        }

        start_content = trace["start_dialogue"]["content"]
        if start_content:
            trace["start_dialogue"]["key"] = self._build_entity_key(
                prefix="start_dialogue",
                explicit_id=None,
                signature=start_content,
                seen={},
            )

        fb_seen: Dict[str, int] = {}
        fallback_answers = legacy_payload.get("fallback_answers") or []
        if isinstance(fallback_answers, list):
            for item in fallback_answers:
                if isinstance(item, dict):
                    content = self._norm_text(item.get("content"))
                    nr = self._norm_need_rewrite(item.get("need_rewrite"), default=2)
                else:
                    content = self._norm_text(item)
                    nr = 2
                if not content:
                    continue
                key = self._build_entity_key(
                    prefix="fallback",
                    explicit_id=None,
                    signature=f"{content}|{nr}",
                    seen=fb_seen,
                )
                trace["fallback_answers"].append(
                    {"key": key, "content": content, "need_rewrite": nr}
                )

        loc_seen: Dict[str, int] = {}
        locations = legacy_payload.get("locations") or []
        if isinstance(locations, list):
            for loc in locations:
                if not isinstance(loc, dict):
                    continue
                name = self._norm_text(loc.get("name"))
                trigger_words_raw = loc.get("trigger_words")
                if isinstance(trigger_words_raw, list):
                    trigger_words = ",".join(
                        self._norm_text(x) for x in trigger_words_raw if self._norm_text(x)
                    )
                else:
                    trigger_words = self._norm_text(trigger_words_raw)

                d_seen: Dict[str, int] = {}
                d_entries: List[Dict[str, Any]] = []
                d_contents: List[str] = []
                dialogues = loc.get("dialogues") or []
                if isinstance(dialogues, list):
                    for d in dialogues:
                        content = self._norm_text(d)
                        if not content:
                            continue
                        nr = 1
                        d_key = self._build_entity_key(
                            prefix="loc_dialogue",
                            explicit_id=None,
                            signature=f"{content}|{nr}",
                            seen=d_seen,
                        )
                        d_entries.append({"key": d_key, "content": content, "need_rewrite": nr})
                        d_contents.append(f"{content}|{nr}")

                loc_key = self._build_entity_key(
                    prefix="location",
                    explicit_id=None,
                    signature=f"{name}|{trigger_words}|{'||'.join(d_contents)}",
                    seen=loc_seen,
                )
                trace["locations"].append(
                    {
                        "key": loc_key,
                        "name": name,
                        "trigger_words": trigger_words,
                        "dialogues": d_entries,
                    }
                )

        round_seen: Dict[str, int] = {}
        flattened = legacy_payload.get("dialogues_flattened") or []
        if isinstance(flattened, list):
            for text in flattened:
                content = self._norm_text(text)
                nr = 1
                key = self._build_entity_key(
                    prefix="round_group",
                    explicit_id=None,
                    signature=f"{content}|{nr}",
                    seen=round_seen,
                )
                trace["dialogues_flattened"].append({"key": key, "content": content, "need_rewrite": nr})

        qa_seen: Dict[str, int] = {}
        qa_list = legacy_payload.get("qa") or []
        if isinstance(qa_list, list):
            for qa in qa_list:
                if not isinstance(qa, dict):
                    continue
                q = self._norm_text(qa.get("question"))
                a = self._norm_text(qa.get("answer"))
                nr = self._norm_need_rewrite(qa.get("need_rewrite"), default=1)
                key = self._build_entity_key(
                    prefix="qa",
                    explicit_id=None,
                    signature=f"{q}|{a}|{nr}",
                    seen=qa_seen,
                )
                trace["qa"].append(
                    {
                        "key": key,
                        "question": q,
                        "answer": a,
                        "need_rewrite": nr,
                    }
                )

        return trace

    def _trace_matches_legacy(self, trace: Dict[str, Any], legacy_payload: Dict[str, Any]) -> bool:
        """
        检查追踪是否匹配旧版载荷

        Args:
            trace: 追踪数据
            legacy_payload: 旧版载荷

        Returns:
            是否匹配
        """
        if not isinstance(trace, dict):
            return False
        trace_start = trace.get("start_dialogue")
        if not isinstance(trace_start, dict):
            return False
        if self._norm_text(trace_start.get("content")) != self._norm_text(legacy_payload.get("start_dialogue")):
            return False

        legacy_fb = legacy_payload.get("fallback_answers") or []
        trace_fb = trace.get("fallback_answers") or []
        if not isinstance(legacy_fb, list) or not isinstance(trace_fb, list):
            return False
        normalized_legacy_fb: List[Dict[str, Any]] = []
        for item in legacy_fb:
            if isinstance(item, dict):
                content = self._norm_text(item.get("content"))
                nr = self._norm_need_rewrite(item.get("need_rewrite"), default=2)
            else:
                content = self._norm_text(item)
                nr = 2
            if content:
                normalized_legacy_fb.append({"content": content, "need_rewrite": nr})
        normalized_trace_fb = [
            {
                "content": self._norm_text(x.get("content")) if isinstance(x, dict) else "",
                "need_rewrite": self._norm_need_rewrite(x.get("need_rewrite"), default=2) if isinstance(x, dict) else 2,
            }
            for x in trace_fb
            if isinstance(x, dict) and self._norm_text(x.get("content"))
        ]
        if normalized_legacy_fb != normalized_trace_fb:
            return False

        legacy_locs = legacy_payload.get("locations") or []
        trace_locs = trace.get("locations") or []
        if not isinstance(legacy_locs, list) or not isinstance(trace_locs, list):
            return False
        if len(legacy_locs) != len(trace_locs):
            return False
        for legacy_loc, trace_loc in zip(legacy_locs, trace_locs):
            if not isinstance(legacy_loc, dict) or not isinstance(trace_loc, dict):
                return False
            if self._norm_text(legacy_loc.get("name")) != self._norm_text(trace_loc.get("name")):
                return False
            legacy_tw = legacy_loc.get("trigger_words")
            if isinstance(legacy_tw, list):
                legacy_tw_norm = ",".join(self._norm_text(x) for x in legacy_tw if self._norm_text(x))
            else:
                legacy_tw_norm = self._norm_text(legacy_tw)
            if legacy_tw_norm != self._norm_text(trace_loc.get("trigger_words")):
                return False

            legacy_dialogues = legacy_loc.get("dialogues") or []
            if not isinstance(legacy_dialogues, list):
                return False
            normalized_legacy_dialogues = [self._norm_text(d) for d in legacy_dialogues if self._norm_text(d)]
            trace_dialogues = trace_loc.get("dialogues") or []
            if not isinstance(trace_dialogues, list):
                return False
            normalized_trace_dialogues = [
                self._norm_text(d.get("content"))
                for d in trace_dialogues
                if isinstance(d, dict) and self._norm_text(d.get("content"))
            ]
            if normalized_legacy_dialogues != normalized_trace_dialogues:
                return False

        legacy_df = legacy_payload.get("dialogues_flattened") or []
        trace_df = trace.get("dialogues_flattened") or []
        if not isinstance(legacy_df, list) or not isinstance(trace_df, list):
            return False
        normalized_legacy_df = [self._norm_text(x) for x in legacy_df if self._norm_text(x)]
        normalized_trace_df = [
            self._norm_text(x.get("content"))
            for x in trace_df
            if isinstance(x, dict) and self._norm_text(x.get("content"))
        ]
        if normalized_legacy_df != normalized_trace_df:
            return False

        legacy_qa = legacy_payload.get("qa") or []
        trace_qa = trace.get("qa") or []
        if not isinstance(legacy_qa, list) or not isinstance(trace_qa, list):
            return False
        if len(legacy_qa) != len(trace_qa):
            return False
        for legacy_item, trace_item in zip(legacy_qa, trace_qa):
            if not isinstance(legacy_item, dict) or not isinstance(trace_item, dict):
                return False
            if self._norm_text(legacy_item.get("question")) != self._norm_text(trace_item.get("question")):
                return False
            if self._norm_text(legacy_item.get("answer")) != self._norm_text(trace_item.get("answer")):
                return False
            if self._norm_need_rewrite(legacy_item.get("need_rewrite"), default=1) != self._norm_need_rewrite(
                    trace_item.get("need_rewrite"), default=1
            ):
                return False

        return True

    def _build_incremental_trace_from_new(self, source_payload: Dict[str, Any], legacy_payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        从新版载荷构建增量追踪

        Args:
            source_payload: 源载荷
            legacy_payload: 旧版载荷

        Returns:
            增量追踪数据
        """
        trace: Dict[str, Any] = {
            "version": self._TRACE_VERSION,
            "start_dialogue": {"key": "", "content": self._norm_text(legacy_payload.get("start_dialogue"))},
            "fallback_answers": [],
            "locations": [],
            "dialogues_flattened": [],
            "qa": [],
            "source_objects": self._extract_source_objects(source_payload),
        }

        base_dialogue = source_payload.get("base_dialogue") or []
        if isinstance(base_dialogue, list):
            start_seen: Dict[str, int] = {}
            start_content = self._norm_text(legacy_payload.get("start_dialogue"))
            for item in base_dialogue:
                if not isinstance(item, dict):
                    continue
                if item.get("type") != 1:
                    continue
                content = self._norm_text(item.get("content"))
                if content != start_content:
                    continue
                trace["start_dialogue"]["key"] = self._build_entity_key(
                    prefix="start_dialogue",
                    explicit_id=item.get("id"),
                    signature=content,
                    seen=start_seen,
                )
                break
            if not trace["start_dialogue"]["key"] and start_content:
                trace["start_dialogue"]["key"] = self._build_entity_key(
                    prefix="start_dialogue",
                    explicit_id=None,
                    signature=start_content,
                    seen=start_seen,
                )

            fb_seen: Dict[str, int] = {}
            for item in base_dialogue:
                if not isinstance(item, dict):
                    continue
                if item.get("type") != 6:
                    continue
                content = self._norm_text(item.get("content"))
                if not content:
                    continue
                nr = self._norm_need_rewrite(item.get("need_rewrite"), default=2)
                key = self._build_entity_key(
                    prefix="fallback",
                    explicit_id=item.get("id"),
                    signature=f"{content}|{nr}",
                    seen=fb_seen,
                )
                trace["fallback_answers"].append(
                    {"key": key, "content": content, "need_rewrite": nr}
                )

        loc_seen: Dict[str, int] = {}
        locations = source_payload.get("locations") or []
        if isinstance(locations, list):
            for loc in locations:
                if not isinstance(loc, dict):
                    continue
                name = self._norm_text(loc.get("name"))
                trigger_words = self._norm_trigger_words(loc.get("trigger_words"))
                dialogues_raw = loc.get("dialogues") or []
                d_seen: Dict[str, int] = {}
                d_entries: List[Dict[str, Any]] = []
                d_contents: List[str] = []
                if isinstance(dialogues_raw, list):
                    for d in dialogues_raw:
                        content = self._norm_dialogue_content(d)
                        if not content:
                            continue
                        # 需求来源：用户要求“仅切换 need_rewrite 也要命中增量更新”，
                        # 因此 loc_dialogue 的签名必须包含 need_rewrite。
                        nr = self._norm_need_rewrite(d.get("need_rewrite"), default=1) if isinstance(d, dict) else 1
                        d_key = self._build_entity_key(
                            prefix="loc_dialogue",
                            explicit_id=d.get("id") if isinstance(d, dict) else None,
                            signature=f"{content}|{nr}",
                            seen=d_seen,
                        )
                        d_entries.append({"key": d_key, "content": content, "need_rewrite": nr})
                        d_contents.append(f"{content}|{nr}")

                loc_key = self._build_entity_key(
                    prefix="location",
                    explicit_id=loc.get("id"),
                    signature=f"{name}|{trigger_words}|{'||'.join(d_contents)}",
                    seen=loc_seen,
                )
                trace["locations"].append(
                    {
                        "key": loc_key,
                        "name": name,
                        "trigger_words": trigger_words,
                        "dialogues": d_entries,
                    }
                )

        group_seen: Dict[str, int] = {}
        round_groups = source_payload.get("round_groups") or []
        if isinstance(round_groups, list):
            for group in round_groups:
                if not isinstance(group, dict):
                    continue
                group_name = self._norm_text(group.get("name"))
                contents: List[str] = []
                signatures: List[str] = []
                dialogues = group.get("dialogues") or []
                if isinstance(dialogues, list):
                    for d in dialogues:
                        content = self._norm_dialogue_content(d)
                        if content:
                            contents.append(content)
                            # 需求来源同上：round_group 的签名也纳入 need_rewrite，
                            # 避免“文案没变但开关变了”被误判为无差异。
                            nr = self._norm_need_rewrite(d.get("need_rewrite"), default=1) if isinstance(d, dict) else 1
                            signatures.append(f"{content}|{nr}")
                if not contents:
                    continue
                merged = " ".join(contents)
                key = self._build_entity_key(
                    prefix="round_group",
                    explicit_id=group.get("id"),
                    signature=f"{group_name}|{'||'.join(signatures)}",
                    seen=group_seen,
                )
                trace["dialogues_flattened"].append({"key": key, "content": merged})

        qa_seen: Dict[str, int] = {}
        qa_groups = source_payload.get("qa_groups") or []
        if isinstance(qa_groups, list):
            for qa_group in qa_groups:
                if not isinstance(qa_group, dict):
                    continue
                dialogues = qa_group.get("dialogues") or []
                if not isinstance(dialogues, list):
                    continue
                for qa in dialogues:
                    if not isinstance(qa, dict):
                        continue
                    q = self._norm_text(qa.get("question"))
                    a = self._norm_text(qa.get("answer"))
                    nr = self._norm_need_rewrite(qa.get("need_rewrite"), default=1)
                    key = self._build_entity_key(
                        prefix="qa",
                        explicit_id=qa.get("id"),
                        signature=f"{q}|{a}|{nr}",
                        seen=qa_seen,
                    )
                    trace["qa"].append(
                        {
                            "key": key,
                            "question": q,
                            "answer": a,
                            "need_rewrite": nr,
                        }
                    )

        if not self._trace_matches_legacy(trace, legacy_payload):
            fallback_trace = self._build_incremental_trace_from_legacy(legacy_payload)
            fallback_trace["source_objects"] = self._extract_source_objects(source_payload)
            return fallback_trace
        return trace

    def _build_incremental_trace(self, payload: Dict[str, Any], legacy_payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        构建增量追踪

        Args:
            payload: 载荷
            legacy_payload: 旧版载荷

        Returns:
            增量追踪数据
        """
        source_payload = self._unwrap_payload(payload if isinstance(payload, dict) else {})
        is_new_style = isinstance(source_payload, dict) and (
                "base_dialogue" in source_payload
                or "round_groups" in source_payload
                or "qa_groups" in source_payload
        )
        if is_new_style:
            return self._build_incremental_trace_from_new(source_payload, legacy_payload)
        return self._build_incremental_trace_from_legacy(legacy_payload)

    def _trace_requires_rebuild(
            self,
            existing_trace: Optional[Dict[str, Any]],
            next_trace: Dict[str, Any],
    ) -> bool:
        """
        在 legacy raw 不变时，判断 trace 变更是否影响缓存内容重建。

        需求来源：
        - to_legacy_construct_payload 会丢弃 round_groups/locations.dialogues 的 need_rewrite，
          导致 raw.json 可能看起来“没变化”。
        - 为满足“仅 need_rewrite 变化也要更新缓存”的需求，这里基于 trace 再做一次重建判定。
        """
        if not isinstance(existing_trace, dict):
            return True
        for key in ("start_dialogue", "fallback_answers", "locations", "dialogues_flattened", "qa"):
            if existing_trace.get(key) != next_trace.get(key):
                return True
        return False

    def _can_do_incremental_update(
            self,
            existing_trace: Optional[Dict[str, Any]],
            existing_compressed: Optional[Dict[str, Any]],
    ) -> bool:
        if not isinstance(existing_trace, dict) or not isinstance(existing_compressed, dict):
            return False
        if existing_trace.get("version") != self._TRACE_VERSION:
            return False
        raw_locs = existing_trace.get("locations")
        compressed_locs = existing_compressed.get("locations")
        if not isinstance(raw_locs, list) or not isinstance(compressed_locs, list):
            return False
        if len(raw_locs) != len(compressed_locs):
            return False
        raw_df = existing_trace.get("dialogues_flattened")
        compressed_df = existing_compressed.get("dialogues_flattened")
        if not isinstance(raw_df, list) or not isinstance(compressed_df, list):
            return False
        return len(raw_df) == len(compressed_df)

    def _build_selling_points_source(self, payload: Dict[str, Any]) -> str:
        """
        构建卖点源文本

        Args:
            payload: 载荷

        Returns:
            卖点源文本
        """
        parts: List[str] = []
        live_subjects = payload.get("live_subjects")
        if isinstance(live_subjects, str) and live_subjects.strip():
            parts.append(f"【直播主体】{live_subjects.strip()}")

        start_dialogue = payload.get("start_dialogue")
        if isinstance(start_dialogue, str) and start_dialogue.strip():
            parts.append(f"【开场话术】\n{start_dialogue.strip()}")

        fallback_answers = payload.get("fallback_answers") or []
        if isinstance(fallback_answers, list):
            fb_texts = []
            for item in fallback_answers:
                if isinstance(item, dict):
                    content = item.get("content")
                else:
                    content = item
                if isinstance(content, str) and content.strip():
                    fb_texts.append(content.strip())
            if fb_texts:
                parts.append("【互动兜底】\n" + "\n".join(fb_texts))

        locations = payload.get("locations") or []
        if isinstance(locations, list):
            for loc in locations:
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
                parts.append(title + "\n" + "\n".join(texts))

        flattened = payload.get("dialogues_flattened") or []
        if isinstance(flattened, list):
            texts = [d.strip() for d in flattened if isinstance(d, str) and d.strip()]
            if texts:
                parts.append("【循环话术】\n" + "\n".join(texts))

        qa_list = payload.get("qa") or []
        if isinstance(qa_list, list):
            qa_texts = []
            for qa in qa_list:
                if not isinstance(qa, dict):
                    continue
                q = qa.get("question")
                a = qa.get("answer")
                if isinstance(q, str) and q.strip():
                    qa_texts.append(f"Q: {q.strip()}")
                    if isinstance(a, str) and a.strip():
                        qa_texts.append(f"A: {a.strip()}")
            if qa_texts:
                parts.append("【QA】\n" + "\n".join(qa_texts))

        return "\n\n".join(parts).strip()

    @staticmethod
    def _build_strict_qa_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        根据输入的payload构建strict_qa.json的载荷格式：
        {"version": 1, "items": [{"id": "q1", "question": "...", "answer": "..."}, ...]}

        处理规则：
        - 仅包含need_rewrite == 2（表示2=false：不需要二次创作）的QA项目
        - 忽略所有空问题（问题字段为空或只包含空白字符）
        - 忽略重复的问题（保留第一次出现的问题），保证提示词中"首次匹配ID"的一致性
        - 为每个有效的QA对分配唯一的ID（如q1, q2...）

        Args:
            payload: 包含QA数据的原始载荷字典

        Returns:
            符合strict_qa格式的字典，包含版本号和处理后的QA项列表
        """
        qa = payload.get("qa") or []
        items: List[Dict[str, str]] = []
        if not isinstance(qa, list):
            return {"version": 1, "items": []}

        # 用于跟踪已见过的问题，避免重复
        seen_q: set[str] = set()
        idx = 0
        for item in qa:
            if not isinstance(item, dict):
                continue
            # 只处理need_rewrite值为2的项（表示不需要二次创作）
            if item.get("need_rewrite") != 2:
                continue
            q = item.get("question")
            a = item.get("answer")
            if not isinstance(q, str):
                continue
            q = q.strip()
            if not q:
                continue
            # 检查是否已经见过此问题
            if q in seen_q:
                continue
            seen_q.add(q)
            if not isinstance(a, str):
                a = "" if a is None else str(a)

            idx += 1
            # 添加带唯一ID的问题答案对
            items.append({"id": f"q{idx}", "question": q, "answer": a})

        return {"version": 1, "items": items}

    def verify_input(self, payload: Dict[str, Any]) -> None:
        """
        验证输入载荷的结构和类型是否符合预期的schema。
        这是一个严格的验证函数，确保后续处理的数据格式正确。

        Raises:
            ValueError: 如果载荷结构或类型不符合预期，则抛出此异常
        """
        if not isinstance(payload, dict):
            raise ValueError("CompressionAgent expects `payload` to be a dict.")

        # 定义必需的顶级键，这些键在载荷中必须存在
        required_keys = [
            "id",  # 数据ID
            "live_subjects",  # 直播主体
            "start_dialogue",  # 开关播话术
            "fallback_answers",  # 后备答案列表
            "locations",  # 点位列表
            "dialogues_flattened",  # 循环话术-扁平化的对话列表
            "qa",  # 问题-答案对列表
        ]
        for key in required_keys:
            if key not in payload:
                raise ValueError(f"缺少必需的字段 '{key}' 在载荷中。")

        if not isinstance(payload["id"], str):
            raise ValueError("字段 'id' 必须是字符串。")
        if not isinstance(payload["live_subjects"], str):
            raise ValueError("字段 'live_subjects' 必须是字符串。")
        if not isinstance(payload["start_dialogue"], str):
            raise ValueError("字段 'start_dialogue' 必须是字符串。")

        # 验证fallback_answers字段
        # 兼容两种格式：
        # - 旧版: 简单字符串列表 List[str]
        # - 新版: 包含content和need_rewrite的对象列表 List[{"content": str, "need_rewrite":1|2}]
        fallback_answers = payload["fallback_answers"]
        if not isinstance(fallback_answers, list):
            raise ValueError("字段 'fallback_answers' 必须是列表。")
        for idx, x in enumerate(fallback_answers):
            if isinstance(x, str):
                continue
            if isinstance(x, dict):
                content = x.get("content")
                nr = x.get("need_rewrite")
                if not isinstance(content, str):
                    raise ValueError(
                        f"fallback_answers[{idx}].content 必须是字符串。"
                    )
                if not isinstance(nr, int) or nr not in (1, 2):
                    raise ValueError(
                        f"fallback_answers[{idx}].need_rewrite 必须是 1 或 2。"
                    )
                continue
            raise ValueError(
                f"fallback_answers[{idx}] 必须是字符串或包含 content/need_rewrite 的对象。"
            )

        # 验证locations字段: List[dict]，每个字典包含 name:str, trigger_words, dialogues:List[str]
        locations = payload["locations"]
        if not isinstance(locations, list):
            raise ValueError("字段 'locations' 必须是列表。")
        for idx, loc in enumerate(locations):
            if not isinstance(loc, dict):
                raise ValueError(f"locations[{idx}] 必须是字典。")
            if "name" not in loc or not isinstance(loc["name"], str):
                raise ValueError(f"locations[{idx}].name 必须是字符串。")
            # trigger_words可以是字符串或字符串列表
            if "trigger_words" in loc:
                tw = loc["trigger_words"]
                if isinstance(tw, list):
                    if any(not isinstance(t, str) for t in tw):
                        raise ValueError(
                            f"locations[{idx}].trigger_words 列表必须只包含字符串。"
                        )
                elif not isinstance(tw, str):
                    raise ValueError(
                        f"locations[{idx}].trigger_words 必须是字符串或字符串列表。"
                    )
            # dialogues是字符串列表（可以为空）
            if "dialogues" in loc:
                dlg = loc["dialogues"]
                if not isinstance(dlg, list) or any(
                        not isinstance(d, str) for d in dlg
                ):
                    raise ValueError(
                        f"locations[{idx}].dialogues 必须是字符串列表。"
                    )

        # 验证dialogues_flattened字段: List[str]
        df = payload["dialogues_flattened"]
        if not isinstance(df, list) or any(not isinstance(x, str) for x in df):
            raise ValueError(
                "字段 'dialogues_flattened' 必须是字符串列表。"
            )

        # 验证qa字段: List[dict]，每个字典包含 question:str, answer:str, need_rewrite:int/bool
        qa_list = payload["qa"]
        if not isinstance(qa_list, list):
            raise ValueError("字段 'qa' 必须是列表。")
        for idx, qa in enumerate(qa_list):
            if not isinstance(qa, dict):
                raise ValueError(f"qa[{idx}] 必须是字典。")
            if "question" in qa and not isinstance(qa["question"], str):
                raise ValueError(f"qa[{idx}].question 必须是字符串。")
            if "answer" in qa and not isinstance(qa["answer"], str):
                raise ValueError(f"qa[{idx}].answer 必须是字符串。")
            if "need_rewrite" in qa and not isinstance(
                    qa["need_rewrite"], (int, bool)
            ):
                raise ValueError(
                    f"qa[{idx}].need_rewrite 必须是整数或布尔值。"
                )
