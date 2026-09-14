from __future__ import annotations

import asyncio
from copy import deepcopy
import json
import logging
import time
from typing import Any, Dict, List, Optional

from common.llm_gateway.memory_manager import MemoryManager
from common.utils.cache_integrity import verify_cache_integrity
from common.utils.cache_metadata import (
    extract_industry_from_payload,
    load_cache_industry_doc,
    sync_cache_metadata,
)
from common.utils.compression_chunking import (
    DEFAULT_COMPRESSION_CHUNK_CHARS,
    build_medium_text_chunks,
)
from common.utils.data_transform import to_legacy_construct_payload
from common.utils.compression_fidelity import (
    build_degree_fidelity_retry_prompt,
    find_missing_degree_phrases,
)

from .trace import CompressionAgent as CompressionAgentTrace


logger = logging.getLogger(__name__)


class CompressionAgent(CompressionAgentTrace):
    """跨行业压缩代理的运行时压缩方法集合。"""

    _COMPRESSION_CHUNK_TARGET_CHARS = DEFAULT_COMPRESSION_CHUNK_CHARS
    _COMPRESSION_PARALLEL_LIMIT = 6

    async def construct_cache(self, payload: Dict[str, Any], *, force_full_rebuild: bool = False) -> None:
        """转换、校验、压缩并落盘缓存。

        这是跨行业公共构建流程。行业侧通过覆写 prompt/卖点标准化方法，
        决定营销资产的抽取方式和落盘结构。
        """
        total_start = time.perf_counter()
        transform_start = time.perf_counter()
        legacy_payload = to_legacy_construct_payload(payload)
        self.verify_input(legacy_payload)
        transform_elapsed = time.perf_counter() - transform_start

        next_trace = self._build_incremental_trace(payload, legacy_payload)
        next_raw = deepcopy(legacy_payload)

        data_id = str(next_raw["id"])
        self._log_construct_cache(data_id, "开始构建缓存。")
        self._log_construct_cache(
            data_id,
            f"载荷转换与校验耗时 {transform_elapsed:.3f}s。",
        )
        base_dir = self._cache_root / data_id
        base_dir.mkdir(parents=True, exist_ok=True)

        raw_path = base_dir / "raw.json"
        compressed_path = base_dir / "compressed.json"
        strict_qa_path = base_dir / "strict_qa.json"
        trace_path = base_dir / "trace.json"
        marketing_index_path = base_dir / "marketing_index.json"
        section_extract_cache_path = base_dir / "section_extract_cache.json"
        sell_point_path = base_dir / "sell_point.json"
        capital_retention_hook_path = base_dir / "capital_retention_hook.json"
        lead_capture_channel_path = base_dir / "lead_capture_channel.json"

        read_start = time.perf_counter()
        existing_raw = self._read_json(raw_path)
        existing_compressed = self._read_json(compressed_path)
        existing_trace = self._read_json(trace_path)
        existing_industry_doc = load_cache_industry_doc(base_dir)
        section_extract_cache_raw = self._read_json(section_extract_cache_path)
        if (
            isinstance(section_extract_cache_raw, dict)
            and isinstance(section_extract_cache_raw.get("entries"), dict)
            and isinstance(section_extract_cache_raw.get("section_index"), dict)
        ):
            section_extract_cache = section_extract_cache_raw.get("entries") or {}
            section_cache_index = section_extract_cache_raw.get("section_index") or {}
        elif isinstance(section_extract_cache_raw, dict):
            section_extract_cache = section_extract_cache_raw
            section_cache_index = {}
        else:
            section_extract_cache = {}
            section_cache_index = {}
        self._log_construct_cache(
            data_id,
            f"读取缓存耗时 {(time.perf_counter() - read_start):.3f}s。",
        )

        incoming_industry = extract_industry_from_payload(payload)
        existing_industry = ""
        if isinstance(existing_industry_doc, dict):
            existing_industry = str(existing_industry_doc.get("industry") or "").strip()
        if not existing_industry and isinstance(existing_raw, dict):
            existing_industry = str(existing_raw.get("industry") or "").strip()
        if not existing_industry and isinstance(existing_compressed, dict):
            existing_industry = str(existing_compressed.get("industry") or "").strip()
        industry_changed = bool(
            incoming_industry and existing_industry and incoming_industry != existing_industry
        )
        if industry_changed:
            self._log_construct_cache(
                data_id,
                f"检测到行业变更：{existing_industry} -> {incoming_industry}，继续执行重建。",
            )
        if force_full_rebuild:
            self._log_construct_cache(data_id, "强制执行全量重建。")

        diff_start = time.perf_counter()
        change_lines = self._summarize_change_lines(
            existing_raw=existing_raw,
            next_raw=next_raw,
            existing_trace=existing_trace,
            next_trace=next_trace,
        )
        self._log_construct_cache(
            data_id,
            f"变更对比耗时 {(time.perf_counter() - diff_start):.3f}s。",
        )
        for line in change_lines[:40]:
            self._log_construct_cache(data_id, f"变更点: {line}")
        if len(change_lines) > 40:
            self._log_construct_cache(data_id, f"变更点: ... 其余 {len(change_lines) - 40} 条省略")

        existing_sell_point = self._read_json(sell_point_path)
        existing_capital_retention_hook = self._read_json(capital_retention_hook_path)
        existing_lead_capture_channel = self._read_json(lead_capture_channel_path)
        should_refresh = self._should_refresh_marketing_assets(
            existing_trace=existing_trace,
            next_trace=next_trace,
            sell_point_path=sell_point_path,
            capital_retention_hook_path=capital_retention_hook_path,
            lead_capture_channel_path=lead_capture_channel_path,
        )
        if force_full_rebuild:
            should_refresh = True

        if existing_raw is not None and existing_raw == next_raw:
            ok, _details = verify_cache_integrity(self._cache_root, data_id)
            if ok and not should_refresh and not industry_changed and not force_full_rebuild:
                if existing_trace != next_trace:
                    self._write_json_atomic(trace_path, next_trace)
                sync_cache_metadata(
                    base_dir,
                    scope_id=data_id,
                    payload=payload,
                    preserve_existing_original_params=True,
                    existing_raw=existing_raw,
                    existing_compressed=existing_compressed,
                )
                self._log_construct_cache(
                    data_id,
                    f"完成（无业务变更，跳过重建），总耗时 {(time.perf_counter() - total_start):.3f}s。",
                )
                return
            if ok and should_refresh:
                self._log_construct_cache(
                    data_id,
                    "无业务变更，但检测到营销资产缺失/失效，继续执行自愈重建。",
                )

        strict_qa = self._build_strict_qa_payload(next_raw)
        use_incremental = (
            False
            if force_full_rebuild
            else self._can_do_incremental_update(existing_trace, existing_compressed)
        )

        async def _run_compress() -> tuple[Dict[str, Any], str, float]:
            mode = "incremental" if use_incremental else "full"
            compress_start = time.perf_counter()
            if use_incremental:
                try:
                    self._log_construct_cache(data_id, "【压缩】进入增量压缩流程。")
                    compressed = await self._build_incremental_compressed(
                        existing_trace=existing_trace,  # type: ignore[arg-type]
                        next_trace=next_trace,
                        existing_compressed=existing_compressed,  # type: ignore[arg-type]
                        next_raw=next_raw,
                    )
                except (TypeError, ValueError) as exc:
                    mode = "full_fallback"
                    self._log_construct_cache(
                        data_id,
                        f"【压缩】增量压缩不可用，回退全量压缩。原因: {str(exc)}",
                    )
                    compressed = await self.compress(next_raw)
            else:
                self._log_construct_cache(data_id, "【压缩】进入全量压缩流程。")
                compressed = await self.compress(next_raw)
            compress_elapsed = time.perf_counter() - compress_start
            self._log_construct_cache(data_id, f"【压缩】完成，耗时 {compress_elapsed:.3f}s。")
            return compressed, mode, compress_elapsed

        async def _run_marketing() -> tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], str, float, Dict[str, float]]:
            self._log_construct_cache(data_id, "【营销资产】开始提取流程...")
            marketing_start = time.perf_counter()
            sell_point_data, capital_retention_hook_data, lead_capture_channel_data, extract_mode, asset_timing = await self._extract_marketing_assets_with_delta(
                existing_raw=existing_raw,
                next_raw=next_raw,
                existing_trace=existing_trace,
                next_trace=next_trace,
                existing_sell_point=existing_sell_point,
                existing_capital_retention_hook=existing_capital_retention_hook,
                existing_lead_capture_channel=existing_lead_capture_channel,
                section_extract_cache=section_extract_cache,
                section_cache_index=section_cache_index,
                return_timing=True,
                force_rebuild=force_full_rebuild,
                scope_id=data_id,
            )
            marketing_elapsed = time.perf_counter() - marketing_start
            self._log_construct_cache(data_id, f"【营销资产】提取完成，模式={extract_mode}，耗时 {marketing_elapsed:.3f}s。")
            return sell_point_data, capital_retention_hook_data, lead_capture_channel_data, extract_mode, marketing_elapsed, asset_timing

        self._log_construct_cache(data_id, "【流程】启动并行任务：压缩 + 营销资产提取")
        compress_task = asyncio.create_task(_run_compress())
        if should_refresh:
            marketing_task = asyncio.create_task(_run_marketing())
            (compressed, mode, compress_elapsed), (
                sell_point_data,
                capital_retention_hook_data,
                lead_capture_channel_data,
                extract_mode,
                marketing_elapsed,
                asset_timing,
            ) = await asyncio.gather(compress_task, marketing_task)
            self._log_construct_cache(
                data_id,
                f"营销资产提取完成（mode={extract_mode}），耗时 {marketing_elapsed:.3f}s。",
            )
            self._log_construct_cache(
                data_id,
                f"sell_point.json 生成耗时（模型墙钟） {asset_timing.get('sell_point_elapsed', 0.0):.3f}s。",
            )
            self._log_construct_cache(
                data_id,
                f"capital_retention_hook.json 生成耗时（模型墙钟） {asset_timing.get('capital_retention_hook_elapsed', 0.0):.3f}s。",
            )
            self._log_construct_cache(
                data_id,
                f"lead_capture_channel.json 生成耗时（模型墙钟） {asset_timing.get('lead_capture_channel_elapsed', 0.0):.3f}s。",
            )
        else:
            compressed, mode, compress_elapsed = await compress_task
            sell_point_data = existing_sell_point
            capital_retention_hook_data = existing_capital_retention_hook
            lead_capture_channel_data = existing_lead_capture_channel
            self._log_construct_cache(data_id, "营销资产无变更，跳过提取。")

        write_start = time.perf_counter()
        self._write_json_atomic(raw_path, next_raw)
        self._write_json_atomic(strict_qa_path, strict_qa)
        self._write_json_atomic(compressed_path, compressed)
        self._write_json_atomic(trace_path, next_trace)

        sell_point_for_index: Optional[Dict[str, Any]] = None
        if sell_point_data:
            sell_point_for_storage = self._sanitize_sell_point_for_storage(sell_point_data)
            self._write_json_atomic(sell_point_path, sell_point_for_storage)
            sell_point_for_index = self._normalize_selling_points(sell_point_data)
            try:
                sell_point_preview = json.dumps(sell_point_for_storage, ensure_ascii=False, sort_keys=True)
            except (TypeError, ValueError):
                sell_point_preview = str(sell_point_for_storage)
            self._log_construct_cache(
                data_id,
                f"sell_point.json 已写入，point_count={len(self._selling_point_texts(sell_point_for_storage))}, preview={sell_point_preview[:12000]}",
            )
        else:
            self._log_construct_cache(data_id, "sell_point.json 写入前数据为空，跳过写入。")

        if capital_retention_hook_data:
            self._write_json_atomic(capital_retention_hook_path, capital_retention_hook_data)
        if lead_capture_channel_data:
            self._write_json_atomic(lead_capture_channel_path, lead_capture_channel_data)
        if not self._lead_capture_channel_cache_ok(lead_capture_channel_path):
            self._log_construct_cache(
                data_id,
                "lead_capture_channel.json 缺失/失效，开始自愈生成。",
            )
            lead_capture_source = self._build_selling_points_source(next_raw)
            repaired_lead_capture_channel = await self._extract_lead_capture_channels_from_text(
                lead_capture_source,
                scope_id=data_id,
            )
            if not isinstance(repaired_lead_capture_channel, dict):
                repaired_lead_capture_channel = self._empty_lead_capture_channel_doc(
                    fallback_reason="invalid_repair_payload",
                    extractor="empty_v1",
                )
            self._write_json_atomic(lead_capture_channel_path, repaired_lead_capture_channel)
        if sell_point_for_index and capital_retention_hook_data:
            marketing_index = self._build_marketing_index(
                sell_point_data=sell_point_for_index,
                hook_data=capital_retention_hook_data,
                trace=next_trace,
            )
            self._write_json_atomic(marketing_index_path, marketing_index)

        if section_extract_cache or section_cache_index:
            entries_trimmed = (
                dict(list(section_extract_cache.items())[-2000:])
                if len(section_extract_cache) > 2000
                else section_extract_cache
            )
            clean_index: Dict[str, Any] = {}
            for sec_key, meta in section_cache_index.items():
                if not isinstance(meta, dict):
                    continue
                pk = str(meta.get("points_key") or "").strip()
                hk = str(meta.get("hooks_key") or "").strip()
                if pk and pk not in entries_trimmed:
                    pk = ""
                if hk and hk not in entries_trimmed:
                    hk = ""
                clean_index[str(sec_key)] = {
                    "content_hash": str(meta.get("content_hash") or ""),
                    "points_key": pk,
                    "hooks_key": hk,
                }
            self._write_json_atomic(
                section_extract_cache_path,
                {
                    "version": 2,
                    "entries": entries_trimmed,
                    "section_index": clean_index,
                },
            )

        sync_cache_metadata(
            base_dir,
            scope_id=data_id,
            payload=payload,
            preserve_existing_original_params=True,
            existing_raw=next_raw,
            existing_compressed=compressed,
        )
        write_elapsed = time.perf_counter() - write_start
        total_elapsed = time.perf_counter() - total_start
        self._log_construct_cache(
            data_id,
            (
                f"完成（mode={mode}），"
                f"压缩耗时 {compress_elapsed:.3f}s，"
                f"写文件耗时 {write_elapsed:.3f}s，"
                f"总耗时 {total_elapsed:.3f}s。"
            ),
        )

    def _compression_chunk_target_chars(self) -> int:
        value = getattr(self, "_COMPRESSION_CHUNK_TARGET_CHARS", DEFAULT_COMPRESSION_CHUNK_CHARS)
        try:
            return max(int(value), 1)
        except (TypeError, ValueError):
            return DEFAULT_COMPRESSION_CHUNK_CHARS

    def _compression_parallel_limit(self) -> int:
        value = getattr(self, "_COMPRESSION_PARALLEL_LIMIT", 6)
        try:
            return max(int(value), 1)
        except (TypeError, ValueError):
            return 6

    def _get_compression_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        state = getattr(self, "_compression_semaphore_state", None)
        if (
            not isinstance(state, tuple)
            or len(state) != 2
            or state[0] is not loop
        ):
            state = (loop, asyncio.Semaphore(self._compression_parallel_limit()))
            setattr(self, "_compression_semaphore_state", state)
        return state[1]

    def _build_text_chunks_for_compression(self, text: str) -> List[str]:
        return build_medium_text_chunks(
            text,
            target_chars=self._compression_chunk_target_chars(),
        )

    async def _compress_text_safely(self, text: str) -> str:
        if not self._norm_text(text):
            return ""
        semaphore = self._get_compression_semaphore()
        async with semaphore:
            try:
                return await self._compress_text(text)
            except Exception:
                logger.warning("compression chunk failed; returning source chunk", exc_info=True)
                return text

    async def _compress_text_by_chunks(self, text: str, *, compress_short: bool = True) -> str:
        original = text if isinstance(text, str) else self._norm_text(text)
        normalized = self._norm_text(text)
        if not normalized:
            return ""
        chunks = self._build_text_chunks_for_compression(normalized)
        if len(chunks) <= 1:
            if not compress_short and len(normalized) <= self._compression_chunk_target_chars():
                return original
            return await self._compress_text_safely(normalized)
        compressed = await asyncio.gather(
            *[self._compress_text_safely(chunk) for chunk in chunks]
        )
        return "\n\n".join(self._norm_text(chunk) for chunk in compressed if self._norm_text(chunk))

    async def _compress_location_dialogues(self, name: str, dialogues: List[str]) -> List[str]:
        source_text = "\n".join(self._norm_text(item) for item in dialogues if self._norm_text(item))
        if not source_text:
            return []
        chunks = self._build_text_chunks_for_compression(source_text)
        if not chunks:
            return []
        prompts = [self._build_location_chunk(name, [chunk]) for chunk in chunks]
        compressed_chunks = await asyncio.gather(
            *[self._compress_text_safely(prompt) for prompt in prompts]
        )
        dialogues_out: List[str] = []
        for compressed_text in compressed_chunks:
            dialogues_out.extend(self._split_loc_dialogues(compressed_text))
        return dialogues_out

    async def _compress_fallback_answers(self, fallback_answers: List[Any]) -> List[Any]:
        normalized_items: List[Any] = []
        task_indexes: List[int] = []
        task_inputs: List[str] = []

        for item in fallback_answers:
            if isinstance(item, dict):
                copied = deepcopy(item)
                content = self._norm_text(copied.get("content"))
                normalized_items.append(copied)
                if len(content) > self._compression_chunk_target_chars():
                    task_indexes.append(len(normalized_items) - 1)
                    task_inputs.append(content)
            elif isinstance(item, str):
                text = self._norm_text(item)
                normalized_items.append(item)
                if len(text) > self._compression_chunk_target_chars():
                    task_indexes.append(len(normalized_items) - 1)
                    task_inputs.append(text)
            else:
                normalized_items.append(item)

        if task_inputs:
            compressed = await asyncio.gather(
                *[self._compress_text_by_chunks(text, compress_short=False) for text in task_inputs]
            )
            for idx, text in zip(task_indexes, compressed):
                item = normalized_items[idx]
                if isinstance(item, dict):
                    item["content"] = text
                else:
                    normalized_items[idx] = text
        return normalized_items

    async def _compress_location_item(self, location: Dict[str, Any]) -> Dict[str, Any]:
        name = self._norm_text(location.get("name"))
        trigger_words = location.get("trigger_words")
        if isinstance(trigger_words, list):
            normalized_tw = [self._norm_text(x) for x in trigger_words if self._norm_text(x)]
        elif isinstance(trigger_words, str):
            normalized_tw = trigger_words
        else:
            normalized_tw = self._norm_text(trigger_words)

        dialogues = location.get("dialogues") or []
        normalized_dialogues = [self._norm_text(d) for d in dialogues if self._norm_text(d)]
        if normalized_dialogues:
            dialogues_out = await self._compress_location_dialogues(name, normalized_dialogues)
        else:
            dialogues_out = []

        return {
            "name": name,
            "trigger_words": normalized_tw,
            "dialogues": dialogues_out,
        }

    async def _compress_flattened_items(self, items: List[str]) -> List[str]:
        normalized = [self._norm_text(x) for x in items]
        if not normalized:
            return []
        compressed = await asyncio.gather(*[self._compress_text_by_chunks(x) for x in normalized])
        return [x if isinstance(x, str) else "" for x in compressed]

    async def _build_incremental_compressed(
            self,
            *,
            existing_trace: Dict[str, Any],
            next_trace: Dict[str, Any],
            existing_compressed: Dict[str, Any],
            next_raw: Dict[str, Any],
    ) -> Dict[str, Any]:
        old_locs_trace = existing_trace.get("locations") or []
        new_locs_trace = next_trace.get("locations") or []
        old_comp_locs = existing_compressed.get("locations") or []
        new_raw_locs = next_raw.get("locations") or []
        if len(old_locs_trace) != len(old_comp_locs) or len(new_locs_trace) != len(new_raw_locs):
            raise ValueError("locations shape mismatch for incremental update")

        old_df_trace = existing_trace.get("dialogues_flattened") or []
        new_df_trace = next_trace.get("dialogues_flattened") or []
        old_comp_df = existing_compressed.get("dialogues_flattened") or []
        new_raw_df = next_raw.get("dialogues_flattened") or []
        if len(old_df_trace) != len(old_comp_df) or len(new_df_trace) != len(new_raw_df):
            raise ValueError("dialogues_flattened shape mismatch for incremental update")

        old_loc_entry_map = {
            item.get("key"): item for item in old_locs_trace if isinstance(item, dict)
        }
        old_loc_comp_map = {}
        for idx, item in enumerate(old_locs_trace):
            if not isinstance(item, dict):
                continue
            key = item.get("key")
            if isinstance(key, str):
                old_loc_comp_map[key] = deepcopy(old_comp_locs[idx])

        updated_locations: List[Optional[Dict[str, Any]]] = [None] * len(new_locs_trace)
        location_tasks: List[tuple[int, asyncio.Task]] = []
        for idx, new_entry in enumerate(new_locs_trace):
            if not isinstance(new_entry, dict):
                location_tasks.append((idx, asyncio.create_task(self._compress_location_item(new_raw_locs[idx]))))
                continue
            key = new_entry.get("key")
            old_entry = old_loc_entry_map.get(key)
            if (
                    isinstance(key, str)
                    and isinstance(old_entry, dict)
                    and old_entry == new_entry
                    and key in old_loc_comp_map
            ):
                updated_locations[idx] = old_loc_comp_map[key]
                continue
            location_tasks.append((idx, asyncio.create_task(self._compress_location_item(new_raw_locs[idx]))))

        if location_tasks:
            loc_results = await asyncio.gather(
                *[task for _, task in location_tasks],
                return_exceptions=True,
            )
            for (idx, _task), result in zip(location_tasks, loc_results):
                if isinstance(result, Exception):
                    raise result
                updated_locations[idx] = result

        if any(loc is None for loc in updated_locations):
            raise ValueError("incremental location update produced invalid result")

        old_df_entry_map = {
            item.get("key"): item for item in old_df_trace if isinstance(item, dict)
        }
        old_df_comp_map = {}
        for idx, item in enumerate(old_df_trace):
            if not isinstance(item, dict):
                continue
            key = item.get("key")
            if isinstance(key, str):
                old_df_comp_map[key] = old_comp_df[idx]

        updated_df: List[Optional[str]] = [None] * len(new_df_trace)
        df_task_indexes: List[int] = []
        df_task_inputs: List[str] = []
        for idx, new_entry in enumerate(new_df_trace):
            if not isinstance(new_entry, dict):
                df_task_indexes.append(idx)
                df_task_inputs.append(self._norm_text(new_raw_df[idx]))
                continue
            key = new_entry.get("key")
            old_entry = old_df_entry_map.get(key)
            if (
                    isinstance(key, str)
                    and isinstance(old_entry, dict)
                    and old_entry == new_entry
                    and key in old_df_comp_map
            ):
                updated_df[idx] = self._norm_text(old_df_comp_map[key])
                continue
            df_task_indexes.append(idx)
            df_task_inputs.append(self._norm_text(new_raw_df[idx]))

        if df_task_inputs:
            compressed_changed_df = await self._compress_flattened_items(df_task_inputs)
            if len(compressed_changed_df) != len(df_task_inputs):
                raise ValueError("incremental flattened update produced invalid result")
            for idx, compressed_text in zip(df_task_indexes, compressed_changed_df):
                updated_df[idx] = compressed_text

        if any(item is None for item in updated_df):
            raise ValueError("incremental dialogues_flattened update produced invalid result")

        next_compressed = deepcopy(existing_compressed)
        next_compressed["id"] = next_raw.get("id", "")
        next_compressed["live_subjects"] = next_raw.get("live_subjects", "")
        next_compressed["start_dialogue"] = await self._compress_text_by_chunks(
            next_raw.get("start_dialogue", ""),
            compress_short=False,
        )
        next_compressed["fallback_answers"] = await self._compress_fallback_answers(
            next_raw.get("fallback_answers") or []
        )
        next_compressed["locations"] = [loc for loc in updated_locations if isinstance(loc, dict)]
        next_compressed["dialogues_flattened"] = [x for x in updated_df if isinstance(x, str)]
        next_compressed["qa"] = deepcopy(next_raw.get("qa") or [])
        return next_compressed

    async def compress(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        压缩`locations.dialogues`和`dialogues_flattened`字段，
        并返回具有相同整体结构的新字典。

        此方法不会修改原始数据，而是返回一个深拷贝的压缩版本。

        Args:
            payload: 需要压缩的载荷字典

        Returns:
            压缩后的新字典，保持原有的整体结构
        """
        # 在执行任何操作前验证输入结构
        self.verify_input(payload)
        data = deepcopy(payload)  # 不要修改调用方的数据

        # 1) 并行压缩locations.[*].dialogues
        locations = data.get("locations") or []
        start_task = asyncio.create_task(
            self._compress_text_by_chunks(
                data.get("start_dialogue", ""),
                compress_short=False,
            )
        )
        fallback_task = asyncio.create_task(
            self._compress_fallback_answers(data.get("fallback_answers") or [])
        )
        flattened = data.get("dialogues_flattened") or []
        flattened = [d for d in flattened if isinstance(d, str)]
        flattened_task = (
            asyncio.create_task(self._compress_flattened_items(flattened))
            if flattened
            else None
        )

        async def _compress_loc(loc: Dict[str, Any]) -> None:
            """
            压缩单个地点的对话
            
            Args:
                loc: 单个地点字典
            """
            if not isinstance(loc, dict):
                return
            name = loc.get("name", "")
            dialogues = loc.get("dialogues") or []
            # 过滤掉非字符串类型的对话
            dialogues = [d for d in dialogues if isinstance(d, str)]
            if not dialogues:
                return
            loc["dialogues"] = await self._compress_location_dialogues(name, dialogues)

        if locations:
            # 并行处理所有地点的对话压缩
            await asyncio.gather(*[_compress_loc(loc) for loc in locations])
        data["locations"] = locations

        # 2) 按条目并行压缩dialogues_flattened，保持一一对应，便于增量更新
        data["start_dialogue"], data["fallback_answers"] = await asyncio.gather(
            start_task,
            fallback_task,
        )

        if flattened_task is not None:
            data["dialogues_flattened"] = await flattened_task

        return data

    async def _compress_text(self, text: str) -> str:
        """
        使用底层LLM和压缩提示词作为系统指令调用，并返回压缩后的文本。

        此方法负责与语言模型通信，发送待压缩的文本并获取压缩结果。

        Args:
            text: 需要压缩的文本

        Returns:
            压缩后的文本，如果压缩失败则返回原始文本
        """
        if not text.strip():
            return text

        async def _request(user_prompt: str) -> str:
            memory = MemoryManager(system_prompt=self._get_compression_prompt(), stateful=False)
            response = await self._client.send_prompt(
                memory_manager=memory,
                user_prompt=user_prompt,
                model=self.model,
                temperature=0.1,
            )
            try:
                message = (response.get("choices") or [{}])[0].get("message") or {}
                return (message.get("content") or "").strip()
            except (KeyError, IndexError, AttributeError, TypeError):
                return ""

        candidate = await _request(text)
        if not candidate:
            return text

        missing_phrases = find_missing_degree_phrases(text, candidate)
        if not missing_phrases:
            return candidate

        logger.warning(
            "compression weakened degree information; retrying with protected phrases: %s",
            missing_phrases,
        )
        try:
            retry_candidate = await _request(
                build_degree_fidelity_retry_prompt(text, missing_phrases)
            )
        except Exception:
            logger.warning(
                "degree-fidelity compression retry failed; returning source text",
                exc_info=True,
            )
            return text

        retry_missing = find_missing_degree_phrases(text, retry_candidate)
        if not retry_candidate or retry_missing:
            logger.warning(
                "degree-fidelity retry still missing phrases; returning source text: %s",
                retry_missing,
            )
            return text
        return retry_candidate
