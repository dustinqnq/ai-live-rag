"""直播话术生成的端到端编排流水线。

流水线负责标准化请求数据、准备商品和车型上下文、构建各模块生成规划、
调用大模型并执行校验与重试，最后将内部文本转换为公共响应结构。
诊断信息限定在单次请求内，避免并发生成共享可变的追踪状态。
"""

from __future__ import annotations

import asyncio
import json
import random
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional

from langfuse import observe

from common.llm_gateway.memory_manager import MemoryManager
from common.llm_gateway.unified_client import MODEL_VENDOR_MAP, UnifiedClient
from .script_counts import (
    allocate_round_robin_counts,
    normalize_location_script_count,
    normalize_sit_loop_script_count,
)

from .pipeline_helpers import (
    LEGACY_MODULE_ALIASES,
    SUPPORTED_MODULE_KEYS,
    WALKTHROUGH_LOOP_GROUP_NAME,
    _build_model_title,
    _normalize_location_trigger_words,
    build_image_hints,
    build_location_card,
    build_models_data,
    collect_request_goods,
    expand_subject_inputs,
    extract_goods_ids,
    extract_goods_payloads,
    goods_from_ids,
    merge_unique_goods,
    merge_unique_items,
    normalize_mapping_selling_points,
    normalize_model_card,
    normalize_goods_items,
    normalize_relationships,
    normalize_locations,
    normalize_text,
    unique_location_trigger_words,
    resolve_category,
    resolve_live_conversion,
    resolve_live_mode,
    resolve_module_keys,
    resolve_platform,
    format_vehicle_level_label,
    validate_form_data,
)
from .result_formatters import format_module_result
from .conversion_strategies import (
    get_conversion_strategy,
    is_robot_walkthrough_mode,
    is_sit_live_mode,
    is_xfz_conversion,
)
from .location_planner import LocationPlanner
from .loop_planner import LoopPlanner
from .prompts import (
    GOODS_ANALYSIS_SYSTEM_PROMPT,
    build_goods_analysis_prompt,
    build_goods_analysis_prompt_metadata,
    build_location_mapping_prompt,
    build_location_mapping_prompt_metadata,
    build_script_design_prompt_with_metadata,
    TRANSITION_WELFARE_SELECTION_SYSTEM_PROMPT,
    build_transition_welfare_selection_prompt,
    build_transition_welfare_selection_prompt_metadata,
    filter_goods_analysis_summary,
)
from .selling_points import SeriesSellingPointsPreparer
from .xfz_goods_binding import (
    apply_xfz_goods_applicability,
    build_xfz_goods_models_context,
    xfz_goods_allows_model_context,
)


EXTERNAL_MODULE_NAMES = {
    **LEGACY_MODULE_ALIASES,
}
DEFAULT_DESIGN_MODEL = "my-openai-model-gpt-5.4"
SHORT_FORM_SCRIPT_MODEL = "deepseek-v4-pro"
USE_SINGLE_ITEM_SCRIPT_GENERATION = False
SINGLE_ITEM_SCRIPT_MODEL = DEFAULT_DESIGN_MODEL
BATCH_LLM_RETRY_MAX_ATTEMPTS = 3
BATCH_LLM_RETRY_BACKOFF_SECONDS = (1.0, 2.0, 4.0)
DIAGNOSTIC_ERROR_TEXT_LIMIT = 1000
TRANSITION_SCRIPT_COUNT = 5
TRANSITION_POLICY_SCRIPT_COUNT = 4
TRANSITION_INTRO_POLICY_SCRIPT_COUNT = 2


def _build_transition_copy_plan(policy_count: int) -> List[str]:
    """标记五个承接语位置分别使用政策话术还是兜底话术。"""

    selected_count = min(max(policy_count, 0), TRANSITION_POLICY_SCRIPT_COUNT)
    intro_count = min(selected_count, TRANSITION_INTRO_POLICY_SCRIPT_COUNT)
    return (
        ["intro_policy"] * intro_count
        + ["policy"] * (selected_count - intro_count)
        + ["fallback"] * (TRANSITION_SCRIPT_COUNT - selected_count)
    )


def _sample_transition_fallback_templates(
    count: int,
    *,
    is_undefined: bool,
) -> List[str]:
    """从本地选择兜底话术，避免政策缺失时生成虚构内容。"""

    if count <= 0:
        return []
    try:
        template_data = json.loads(
            Path(__file__).with_name("template.json").read_text(encoding="utf-8")
        )
        candidates = merge_unique_items(template_data.get("兜底承接语") or [])
    except (OSError, json.JSONDecodeError, AttributeError):
        candidates = []
    if not candidates:
        candidates = [
            "咱们直播间的朋友，购车好礼不容错过，点击小风车即可马上领取。",
            "来到直播间的朋友，好礼已经准备好了，点击小风车即可预约。",
        ]

    selected = (
        random.sample(candidates, k=count)
        if len(candidates) >= count
        else [candidates[index % len(candidates)] for index in range(count)]
    )
    if is_undefined:
        return [template.replace("点击小风车", "关注主播") for template in selected]
    return selected


class ScriptGenerationCancelledError(Exception):
    """流水线在协作式取消检查点抛出的异常。"""

    pass


class ScriptGenerationPipeline:
    """编排上下文准备、话术生成、结果校验和输出格式化。"""

    def __init__(
        self,
        client: UnifiedClient | None = None,
    ) -> None:
        self._client = client or UnifiedClient()
        self.available_models = sorted(MODEL_VENDOR_MAP.keys())
        if not self.available_models:
            raise RuntimeError("No approved models found in MODEL_VENDOR_MAP.")
        if DEFAULT_DESIGN_MODEL not in self.available_models:
            raise RuntimeError(
                f"Configured script design model not found in MODEL_VENDOR_MAP: {DEFAULT_DESIGN_MODEL}"
            )
        if SHORT_FORM_SCRIPT_MODEL not in self.available_models:
            raise RuntimeError(
                "Configured short-form script model not found in MODEL_VENDOR_MAP: "
                f"{SHORT_FORM_SCRIPT_MODEL}"
            )
        if SINGLE_ITEM_SCRIPT_MODEL not in self.available_models:
            raise RuntimeError(
                "Configured single-item script model not found in MODEL_VENDOR_MAP: "
                f"{SINGLE_ITEM_SCRIPT_MODEL}"
            )
        self.default_script_design_model = DEFAULT_DESIGN_MODEL
        self.use_single_item_script_generation = USE_SINGLE_ITEM_SCRIPT_GENERATION

    async def _check_cancelled(
        self,
        cancel_checker: Optional[Callable[[], Awaitable[bool]]],
    ) -> None:
        if cancel_checker is None:
            return
        if await cancel_checker():
            raise ScriptGenerationCancelledError("任务已中断")

    async def _emit_progress(
        self,
        request_context: Dict[str, Any],
        module_keys: List[str],
        result_modules: Dict[str, str],
        result_meta: Dict[str, Any],
        completed_modules: List[str],
        progress_callback: Optional[Callable[[Dict[str, Any]], Awaitable[None]]],
        *,
        current_module: str = "",
        include_diagnostics: bool = False,
    ) -> None:
        if progress_callback is None:
            return

        output_data: Dict[str, Any] = OrderedDict()
        for module_key in module_keys:
            if module_key not in result_modules:
                continue
            output_data[module_key] = format_module_result(
                module_key=module_key,
                content=result_modules[module_key],
                meta=result_meta.get(module_key) or {},
                request_context=request_context,
            )

        progress_payload = {
            "task_id": request_context["task_id"],
            "data": output_data,
            "completed_modules": list(completed_modules),
            "pending_modules": [
                key for key in module_keys if key not in completed_modules
            ],
            "current_module": current_module,
            "total_modules": len(module_keys),
        }
        if include_diagnostics:
            progress_payload["diagnostics"] = self._build_diagnostics(request_context)

        await progress_callback(progress_payload)

    def _build_diagnostics(self, request_context: Dict[str, Any]) -> Dict[str, Any]:
        runtime_trace = request_context.get("runtime_trace") or {}
        form_data = request_context.get("form_data") or {}
        retry_history = runtime_trace.get("retry_history") or {}
        return {
            "templates": request_context.get("template_trace") or {},
            "runtime": {
                "current_module": str(runtime_trace.get("current_module") or ""),
                "current_stage": str(runtime_trace.get("current_stage") or ""),
                "module_keys": list(runtime_trace.get("module_keys") or []),
                "design_model": str(form_data.get("design_model") or ""),
                "short_form_script_model": SHORT_FORM_SCRIPT_MODEL,
                "live_mode": str(form_data.get("mode") or ""),
                "live_conversion": str(form_data.get("live_conversion") or ""),
                "goods_count": len(request_context.get("goods") or []),
                "subject_count": len(form_data.get("models_data") or []),
                "retry_history": {
                    str(module_key): list(items or [])
                    for module_key, items in retry_history.items()
                },
                "failure": runtime_trace.get("failure"),
            },
        }

    def _set_runtime_trace(
        self,
        request_context: Dict[str, Any],
        **fields: Any,
    ) -> None:
        runtime_trace = request_context.setdefault("runtime_trace", {})
        for key, value in fields.items():
            runtime_trace[key] = value

    @staticmethod
    def _trim_diagnostic_error_text(value: Any) -> str:
        text = normalize_text(value)
        if len(text) <= DIAGNOSTIC_ERROR_TEXT_LIMIT:
            return text
        return f"{text[:DIAGNOSTIC_ERROR_TEXT_LIMIT]}..."

    def _record_retry_attempt(
        self,
        request_context: Dict[str, Any],
        *,
        module: str,
        attempt: int,
        max_attempts: int,
        retryable: bool,
        status: str,
        error: str = "",
    ) -> None:
        runtime_trace = request_context.setdefault("runtime_trace", {})
        retry_history = runtime_trace.setdefault("retry_history", {})
        history = retry_history.setdefault(module, [])
        history.append(
            {
                "attempt": attempt,
                "max_attempts": max_attempts,
                "retryable": retryable,
                "status": status,
                "error": self._trim_diagnostic_error_text(error),
            }
        )

    def _mark_failure(
        self,
        request_context: Dict[str, Any],
        *,
        module: str,
        stage: str,
        exc: Exception,
        attempt: int | None = None,
        max_attempts: int | None = None,
        retryable: bool | None = None,
    ) -> None:
        self._set_runtime_trace(
            request_context,
            current_module=module,
            current_stage=stage,
            failure={
                "module": module,
                "stage": stage,
                "error_type": type(exc).__name__,
                "error": self._trim_diagnostic_error_text(str(exc)),
                "attempt": attempt,
                "max_attempts": max_attempts,
                "retryable": retryable,
            },
        )

    @staticmethod
    def _is_retryable_batch_llm_error(exc: Exception) -> bool:
        if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
            return True
        text = str(exc or "").lower()
        retryable_markers = (
            "error code: 500",
            "status code: 500",
            "http 500",
            "504",
            "service_unavailable",
            "service unavailable",
            "server is overloaded",
            "overloaded or not ready",
            "gateway time-out",
            "gateway timeout",
            "timed out",
            "timeout",
        )
        return any(marker in text for marker in retryable_markers)

    @staticmethod
    def _get_batch_llm_retry_backoff_seconds(attempt: int) -> float:
        index = min(max(attempt - 1, 0), len(BATCH_LLM_RETRY_BACKOFF_SECONDS) - 1)
        return BATCH_LLM_RETRY_BACKOFF_SECONDS[index]

    async def _design_script_with_retry(
        self,
        request_context: Dict[str, Any],
        form_data: Dict[str, Any],
        *,
        module_key: str,
        stage: str,
        text: str,
        script_type: str,
        live_conversion: str = "",
        loop_prompt_name: str | None = None,
        trace_collector: Optional[List[Dict[str, Any]]] = None,
        metadata_extra: Optional[Dict[str, Any]] = None,
        excluded_template_terms: Optional[List[str]] = None,
        design_model: str | None = None,
    ) -> str:
        max_attempts = BATCH_LLM_RETRY_MAX_ATTEMPTS
        for attempt in range(1, max_attempts + 1):
            self._set_runtime_trace(
                request_context,
                current_module=module_key,
                current_stage=stage,
            )
            try:
                designed = await self._design_script(
                    text=text,
                    model=design_model or form_data["design_model"],
                    script_type=script_type,
                    live_conversion=live_conversion,
                    loop_prompt_name=loop_prompt_name,
                    trace_collector=trace_collector,
                    metadata_extra=metadata_extra,
                    excluded_template_terms=excluded_template_terms,
                )
                self._record_retry_attempt(
                    request_context,
                    module=module_key,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    retryable=False,
                    status="success",
                )
                return designed
            except Exception as exc:
                retryable = self._is_retryable_batch_llm_error(exc)
                attempt_status = (
                    "retrying" if retryable and attempt < max_attempts else "failed"
                )
                self._record_retry_attempt(
                    request_context,
                    module=module_key,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    retryable=retryable,
                    status=attempt_status,
                    error=str(exc),
                )
                if retryable and attempt < max_attempts:
                    await asyncio.sleep(
                        self._get_batch_llm_retry_backoff_seconds(attempt)
                        + random.uniform(0.0, 0.25)
                    )
                    continue
                self._mark_failure(
                    request_context,
                    module=module_key,
                    stage=stage,
                    exc=exc,
                    attempt=attempt,
                    max_attempts=max_attempts,
                    retryable=retryable,
                )
                raise
        raise RuntimeError(f"{module_key} 批量生成未返回有效结果")

    def _append_template_trace(
        self,
        request_context: Dict[str, Any],
        stage: str,
        metadata: Dict[str, Any],
    ) -> None:
        template_trace = request_context.setdefault("template_trace", {})
        template_trace.setdefault(stage, []).append(metadata)

    async def _run_stage(
        self,
        *,
        system_prompt: str,
        user_text: str,
        model: str,
        temperature: float = 0.7,
    ) -> str:
        memory = MemoryManager(system_prompt=system_prompt, stateful=False)
        response = await self._client.send_prompt(
            memory_manager=memory,
            user_prompt=user_text,
            model=model,
            temperature=temperature,
        )
        return (
            response.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
            .strip()
        )

    async def _summarize_goods_payload(
        self,
        payload: Dict[str, Any],
        *,
        model: str,
        live_conversion: str = "",
    ) -> str:
        image_hints = build_image_hints(payload)
        summary = await self._run_stage(
            system_prompt=GOODS_ANALYSIS_SYSTEM_PROMPT,
            user_text=build_goods_analysis_prompt(
                payload,
                image_hints,
                live_conversion=live_conversion,
            ),
            model=model,
        )
        return filter_goods_analysis_summary(summary)

    async def _select_transition_welfare_policies_with_llm(
        self,
        request_context: Dict[str, Any],
        policies: List[str],
        *,
        model: str,
    ) -> List[str]:
        """按编号对政策排序，同时完整保留原始政策文本。

        模型只能决定顺序。JSON 无效、编号重复或结果不完整时回退到原始顺序，
        避免静默丢失政策。
        """

        original_policies = merge_unique_items(policies)
        if not original_policies:
            return []
        trace = request_context.setdefault("template_trace", {}).setdefault(
            "transition_welfare_selection", []
        )
        trace_metadata = {
            **build_transition_welfare_selection_prompt_metadata(),
            "model": model,
            "original_policies": list(original_policies),
        }
        trace.append(trace_metadata)
        try:
            raw_content = await self._run_stage(
                system_prompt=TRANSITION_WELFARE_SELECTION_SYSTEM_PROMPT,
                user_text=build_transition_welfare_selection_prompt(original_policies),
                model=model,
                temperature=0.0,
            )
            parsed = self._extract_json_object(raw_content)
            raw_indexes = parsed.get("selected_policy_indexes")
            if not isinstance(raw_indexes, list):
                raise ValueError("selected_policy_indexes must be a list")
            indexes: List[int] = []
            for raw_index in raw_indexes:
                if isinstance(raw_index, bool):
                    continue
                try:
                    index = int(raw_index)
                except (TypeError, ValueError):
                    continue
                if 1 <= index <= len(original_policies) and index not in indexes:
                    indexes.append(index)
            expected_count = min(
                len(original_policies),
                TRANSITION_POLICY_SCRIPT_COUNT,
            )
            selected_indexes = indexes[:expected_count]
            if len(selected_indexes) != expected_count:
                raise ValueError(
                    f"LLM returned {len(selected_indexes)} valid policy indexes; "
                    f"expected {expected_count}"
                )
            selected = [original_policies[index - 1] for index in selected_indexes]
            trace_metadata.update(
                {
                    "selected_policy_indexes": selected_indexes,
                    "selected_policies": list(selected),
                    "source": "llm",
                }
            )
            return selected
        except Exception as exc:
            fallback = original_policies[:TRANSITION_POLICY_SCRIPT_COUNT]
            trace_metadata.update(
                {
                    "selected_policy_indexes": list(range(1, len(fallback) + 1)),
                    "selected_policies": list(fallback),
                    "source": "fallback_original_order",
                    "error": self._trim_diagnostic_error_text(str(exc)),
                }
            )
            return fallback

    async def _prepare_transition_welfare_policies(
        self,
        request_context: Dict[str, Any],
    ) -> None:
        """为承接语使用的首个车型预先筛选福利政策。"""

        form_data = request_context.get("form_data") or {}
        if normalize_text(form_data.get("live_conversion")).lower() in {"小房子", "xfz"}:
            request_context["transition_welfare_policies"] = {}
            return
        model = SHORT_FORM_SCRIPT_MODEL
        selected_by_model: Dict[str, List[str]] = {}
        for model_item in (form_data.get("models_data") or [])[:1]:
            normalized_model = normalize_model_card(model_item)
            model_title = _build_model_title(normalized_model)
            if not model_title or model_title == "未命名车型":
                continue
            selected_by_model[model_title] = await self._select_transition_welfare_policies_with_llm(
                request_context,
                normalized_model.get("welfare_policies") or [],
                model=model,
            )
        request_context["transition_welfare_policies"] = selected_by_model

    def _resolve_goods_context(
        self,
        request_context: Dict[str, Any],
        model_item: Dict[str, Any],
        *,
        point_name: str | None = None,
    ) -> str:
        car_model = _build_model_title(model_item)
        summaries: List[str] = []
        if point_name:
            summaries.extend(
                request_context.get("location_goods_contexts", {}).get((car_model, point_name), [])
            )
        summaries.extend(request_context.get("subject_goods_contexts", {}).get(car_model, []))
        return "\n\n".join(merge_unique_items(summaries))

    def _is_xfz_conversion(self, form_data: Dict[str, Any]) -> bool:
        return is_xfz_conversion(form_data)

    def _is_robot_walkthrough_mode(self, form_data: Dict[str, Any]) -> bool:
        return is_robot_walkthrough_mode(form_data)

    def _is_sit_live_mode(self, form_data: Dict[str, Any]) -> bool:
        return is_sit_live_mode(form_data)

    def _location_planner(self) -> LocationPlanner:
        return LocationPlanner(
            get_primary_talking_points=self._get_primary_talking_points,
            is_xfz_conversion=self._is_xfz_conversion,
        )

    def _loop_planner(self) -> LoopPlanner:
        return LoopPlanner(resolve_goods_context=self._resolve_goods_context)

    def _get_primary_talking_points(
        self,
        form_data: Dict[str, Any],
        model_item: Dict[str, Any],
    ) -> List[str]:
        return get_conversion_strategy(form_data).primary_talking_points(
            form_data,
            model_item,
        )

    def _build_loop_model_title(self, model_item: Dict[str, Any]) -> str:
        return self._loop_planner().build_model_title(model_item)

    def _build_loop_group_plan(
        self,
        form_data: Dict[str, Any],
        model_item: Dict[str, Any],
        copy_total: int,
        *,
        goods_context: str = "",
    ) -> List[Dict[str, Any]]:
        return self._loop_planner().build_group_plan(
            form_data,
            model_item,
            copy_total,
            goods_context=goods_context,
        )

    def _build_multi_model_loop_group_plan(
        self,
        request_context: Dict[str, Any],
        form_data: Dict[str, Any],
        model_items: List[Dict[str, Any]],
        *,
        copy_total: int,
    ) -> tuple[List[Dict[str, Any]], str]:
        return self._loop_planner().build_multi_model_group_plan(
            request_context,
            form_data,
            model_items,
            copy_total=copy_total,
        )

    def _build_conversion_requirement(
        self,
        form_data: Dict[str, Any],
        *,
        script_type: str,
    ) -> str:
        return get_conversion_strategy(form_data).conversion_requirement(
            form_data,
            script_type=script_type,
        )

    def _build_script_length_requirement(
        self,
        form_data: Dict[str, Any],
        *,
        script_type: str,
    ) -> str:
        return get_conversion_strategy(form_data).script_length_requirement(
            form_data,
            script_type=script_type,
        )

    def _resolve_loop_copy_total(self, form_data: Dict[str, Any]) -> int:
        if self._is_robot_walkthrough_mode(form_data):
            return random.randint(10, 15)
        return normalize_sit_loop_script_count(form_data.get("loop_script_count"))

    def _resolve_xfc_walk_shared_welfare_policies(
        self,
        model_items: List[Dict[str, Any]],
    ) -> List[str]:
        if not model_items:
            return []

        policy_lists = [
            merge_unique_items(item.get("welfare_policies") or [])
            for item in model_items
        ]
        shared_policies = [
            policy
            for policy in policy_lists[0]
            if all(policy in policies for policies in policy_lists[1:])
        ]
        return shared_policies

    def _resolve_location_copy_count(
        self,
        form_data: Dict[str, Any],
        *,
        point_name: str = "",
        matched_selling_points: List[str] | None = None,
        requested_count: Any = None,
    ) -> int:
        if self._is_robot_walkthrough_mode(form_data):
            return normalize_location_script_count(requested_count)
        return self._location_planner().resolve_copy_count(
            default_count=get_conversion_strategy(form_data).location_copy_count(form_data),
            point_name=point_name,
            matched_selling_points=matched_selling_points or [],
        )

    def _allocate_location_copy_counts(
        self,
        items: List[Dict[str, Any]],
        *,
        minimum_total: int = 20,
    ) -> List[int]:
        return self._location_planner().allocate_copy_counts(
            items,
            minimum_total=minimum_total,
        )

    @staticmethod
    def _series_additional_policies(model_item: Dict[str, Any]) -> List[str]:
        series_source = model_item.get("series_source")
        if not isinstance(series_source, dict):
            return []
        raw_policy = series_source.get("additional_policy")
        return merge_unique_items(
            raw_policy if isinstance(raw_policy, list) else [raw_policy]
        )

    def _allocate_location_additional_policy_counts(
        self,
        tasks: List[Dict[str, Any]],
        copy_counts: List[int],
        *,
        target_count: int = 3,
    ) -> List[int]:
        allocations = [0 for _ in tasks]
        task_indexes_by_model: Dict[str, List[int]] = {}
        for index, task in enumerate(tasks):
            model_item = task.get("model_item")
            if not isinstance(model_item, dict) or not self._series_additional_policies(
                model_item
            ):
                continue
            model_key = normalize_text(task.get("car_model")) or _build_model_title(
                model_item
            )
            if model_key:
                task_indexes_by_model.setdefault(model_key, []).append(index)

        for task_indexes in task_indexes_by_model.values():
            remaining = min(
                max(0, target_count),
                sum(max(0, int(copy_counts[index])) for index in task_indexes),
            )
            while remaining > 0:
                allocated_in_round = False
                for index in task_indexes:
                    if allocations[index] >= max(0, int(copy_counts[index])):
                        continue
                    allocations[index] += 1
                    remaining -= 1
                    allocated_in_round = True
                    if remaining == 0:
                        break
                if not allocated_in_round:
                    break
        return allocations

    def _extract_goods_loop_items_from_payload(
        self,
        payload: Dict[str, Any],
        *,
        summary: str = "",
        index_offset: int = 0,
    ) -> List[Dict[str, Any]]:
        return self._loop_planner().extract_goods_loop_items_from_payload(
            payload,
            summary=summary,
            index_offset=index_offset,
        )

    def _build_goods_group_name(
        self,
        *,
        goods_name: str,
        sku_name: str = "",
        goods_ids: List[str] | None = None,
        index: int = 1,
    ) -> str:
        return self._loop_planner().build_goods_group_name(
            goods_name=goods_name,
            sku_name=sku_name,
            goods_ids=goods_ids,
            index=index,
        )

    def _dedupe_loop_goods_items(
        self,
        items: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        return self._loop_planner().dedupe_goods_items(items)

    def _build_xfz_loop_group_plan(
        self,
        request_context: Dict[str, Any],
        form_data: Dict[str, Any],
        *,
        copy_total: int | None = None,
    ) -> List[Dict[str, Any]]:
        plan = self._loop_planner().build_xfz_group_plan(
            request_context,
            form_data,
            copy_total=copy_total,
        )
        include_selling_points = self._is_sit_live_mode(form_data)
        applicability = request_context.get("xfz_goods_applicability") or {}
        enriched_plan: List[Dict[str, Any]] = []
        for item in plan:
            goods_ids = merge_unique_items(item.get("goods_ids") or [])
            matched_model_titles: List[str] = []
            matched_model_contexts: List[str] = []
            match_statuses: List[str] = []
            for goods_id in goods_ids:
                applies_to = applicability.get(goods_id) or {}
                match_status = normalize_text(applies_to.get("match_status"))
                if match_status:
                    match_statuses.append(match_status)
                if match_status not in {"all", "matched"}:
                    continue
                matched_model_titles.extend(applies_to.get("model_titles") or [])
                model_context = (
                    build_xfz_goods_models_context(
                        request_context,
                        goods_id,
                        include_selling_points=include_selling_points,
                    )
                    if match_status == "all"
                    or (include_selling_points and match_status == "matched")
                    else ""
                )
                if model_context:
                    matched_model_contexts.append(model_context)
            enriched_plan.append(
                {
                    **item,
                    "matched_model_titles": merge_unique_items(matched_model_titles),
                    "matched_model_context": "\n\n".join(
                        merge_unique_items(matched_model_contexts)
                    ),
                    "model_match_status": ",".join(
                        merge_unique_items(match_statuses)
                    )
                    or "unknown",
                    "goods_type": (
                        "通用券"
                        if "all" in match_statuses
                        else "单车券"
                        if "matched" in match_statuses
                        else "商品券"
                    ),
                }
            )
        return enriched_plan

    def _build_loop_group_bindings(
        self,
        request_context: Dict[str, Any],
        group_plan: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        all_subject_ids = merge_unique_items(
            [
                subject_id
                for binding in request_context.get("subject_bindings") or []
                for subject_id in binding.get("subject_ids") or []
            ]
        )
        bindings: Dict[str, Dict[str, Any]] = {}
        for item in group_plan:
            group_name = normalize_text(item.get("group_name"))
            if not group_name:
                continue
            goods_ids = merge_unique_items(item.get("goods_ids") or [])
            explicit_subject_ids = merge_unique_items(item.get("subject_ids") or [])
            subject_ids = explicit_subject_ids or merge_unique_items(
                [
                    subject_id
                    for binding in request_context.get("subject_bindings") or []
                    if not goods_ids
                    or set(goods_ids).intersection(set(binding.get("goods_ids") or []))
                    for subject_id in binding.get("subject_ids") or []
                ]
            ) or all_subject_ids
            existing = bindings.setdefault(
                group_name,
                {
                    "subject_ids": [],
                    "goods_ids": [],
                },
            )
            existing["subject_ids"] = merge_unique_items(
                list(existing.get("subject_ids") or []) + subject_ids
            )
            existing["goods_ids"] = merge_unique_items(
                list(existing.get("goods_ids") or []) + goods_ids
            )
        return bindings

    def _resolve_loop_plan_binding(
        self,
        request_context: Dict[str, Any],
        plan_item: Dict[str, Any],
    ) -> Dict[str, List[Any]]:
        goods_ids = merge_unique_items(plan_item.get("goods_ids") or [])
        plan_goods = merge_unique_goods(plan_item.get("goods") or [])
        if not plan_goods and goods_ids:
            fallback_goods_name = normalize_text(plan_item.get("goods_name"))
            plan_goods = goods_from_ids(goods_ids, request_context.get("goods") or [])
            if fallback_goods_name and len(plan_goods) == 1 and not plan_goods[0].get("goods_name"):
                plan_goods[0]["goods_name"] = fallback_goods_name
        elif goods_ids:
            plan_goods = merge_unique_goods(
                plan_goods + goods_from_ids(goods_ids, request_context.get("goods") or [])
            )
        explicit_subject_ids = merge_unique_items(plan_item.get("subject_ids") or [])
        all_subject_ids = merge_unique_items(
            [
                subject_id
                for binding in request_context.get("subject_bindings") or []
                for subject_id in binding.get("subject_ids") or []
            ]
        )
        subject_ids = explicit_subject_ids or merge_unique_items(
            [
                subject_id
                for binding in request_context.get("subject_bindings") or []
                if not goods_ids
                or set(goods_ids).intersection(set(binding.get("goods_ids") or []))
                for subject_id in binding.get("subject_ids") or []
            ]
        ) or all_subject_ids
        return {"subject_ids": subject_ids, "goods_ids": goods_ids, "goods": plan_goods}

    def _resolve_location_output_binding(
        self,
        request_context: Dict[str, Any],
        *,
        car_model: str,
        point_name: str,
    ) -> Dict[str, Any]:
        binding = (request_context.get("location_bindings") or {}).get((car_model, point_name))
        if isinstance(binding, dict):
            goods_ids = merge_unique_items(binding.get("goods_ids") or [])
            return {
                "id": normalize_text(binding.get("id")),
                "subject_ids": merge_unique_items(binding.get("subject_ids") or []),
                "goods_ids": goods_ids,
                "goods": merge_unique_goods(
                    list(binding.get("goods") or [])
                    + goods_from_ids(goods_ids, request_context.get("goods") or [])
                ),
            }
        subject_binding = next(
            (
                item
                for item in request_context.get("subject_bindings") or []
                if normalize_text(item.get("car_model")) == normalize_text(car_model)
            ),
            {},
        )
        goods_ids = merge_unique_items(subject_binding.get("goods_ids") or [])
        return {
            "id": "",
            "subject_ids": merge_unique_items(subject_binding.get("subject_ids") or []),
            "goods_ids": goods_ids,
            "goods": merge_unique_goods(
                list(subject_binding.get("goods") or [])
                + goods_from_ids(goods_ids, request_context.get("goods") or [])
            ),
        }

    def _resolve_goods_context_for_ids(
        self,
        request_context: Dict[str, Any],
        goods_ids: List[str],
    ) -> str:
        goods_contexts_by_id = request_context.get("goods_contexts_by_id") or {}
        summaries: List[str] = []
        for goods_id in merge_unique_items(goods_ids or []):
            summaries.extend(goods_contexts_by_id.get(goods_id) or [])
        return "\n\n".join(merge_unique_items(summaries))

    def _build_xfz_location_goods_plan(
        self,
        request_context: Dict[str, Any],
        output_binding: Dict[str, Any],
        *,
        car_model: str,
    ) -> List[Dict[str, Any]]:
        goods = merge_unique_goods(output_binding.get("goods") or [])
        goods_ids = merge_unique_items(output_binding.get("goods_ids") or [])
        if not goods and goods_ids:
            goods = goods_from_ids(goods_ids, request_context.get("goods") or [])
        if not goods:
            return []

        plan: List[Dict[str, Any]] = []
        for goods_item in goods:
            goods_id = normalize_text(goods_item.get("goods_id"))
            if not goods_id:
                continue
            goods_name = normalize_text(goods_item.get("goods_name"))
            goods_context = self._resolve_goods_context_for_ids(
                request_context,
                [goods_id],
            )
            applies_to = (request_context.get("xfz_goods_applicability") or {}).get(
                goods_id
            ) or {}
            match_status = normalize_text(applies_to.get("match_status"))
            is_universal_goods = match_status == "all"
            allow_model_context = xfz_goods_allows_model_context(
                request_context, goods_id
            )
            applicable_models = [
                item
                for item in applies_to.get("models") or []
                if isinstance(item, dict)
            ]
            selected_model = None
            if allow_model_context and not is_universal_goods:
                compact_car_model = re.sub(r"\s+", "", normalize_text(car_model)).lower()
                selected_model = next(
                    (
                        item
                        for item in applicable_models
                        if re.sub(
                            r"\s+", "", _build_model_title(item)
                        ).lower()
                        == compact_car_model
                    ),
                    None,
                ) or next(iter(applicable_models), None)
            models_context = (
                build_xfz_goods_models_context(
                    request_context,
                    goods_id,
                )
                if allow_model_context or is_universal_goods
                else ""
            )
            if models_context:
                goods_context = "\n\n".join(
                    [section for section in (goods_context, models_context) if normalize_text(section)]
                )
            if is_universal_goods:
                universal_goods_label = goods_name or goods_id
                goods_context = "\n\n".join(
                    section
                    for section in (
                        "商品类型：通用券",
                        f"当前绑定的全系通用商品：{universal_goods_label}",
                        (
                            "多车系讲解节奏：讲完前一个车系、切换到后一个车系之前，"
                            "至少自然插入一次当前通用券的转化引导；不能把转化全部集中在开头和结尾。"
                            if len(applicable_models) > 1
                            else ""
                        ),
                        goods_context,
                    )
                    if normalize_text(section)
                )
            else:
                goods_context = "\n\n".join(
                    section
                    for section in (
                        "商品类型：单车券",
                        goods_context,
                    )
                    if normalize_text(section)
                )
            if not goods_context:
                goods_context = "当前绑定商品：" + (
                    f"{goods_name}（{goods_id}）" if goods_name else goods_id
                )
            plan.append(
                {
                    "goods": [goods_item],
                    "goods_ids": [goods_id],
                    "goods_context": goods_context,
                    "goods_type": "通用券" if is_universal_goods else "单车券",
                    "allow_model_context": allow_model_context,
                    "suppress_base_model_context": is_universal_goods,
                    "model_item": selected_model,
                    "model_selling_points": merge_unique_items(
                        (
                            f"{_build_model_title(model)}：{point}"
                            for model in applicable_models
                            for point in merge_unique_items(model.get("selling_points") or [])
                        )
                        if is_universal_goods
                        else (selected_model or {}).get("selling_points") or []
                    ),
                    "output_car_model": _build_model_title(selected_model)
                    if selected_model
                    else "",
                }
            )
        return plan

    async def _prepare_goods_contexts(self, request_context: Dict[str, Any]) -> None:
        goods_payloads = request_context.get("goods_payloads") or []
        subject_bindings = request_context.get("subject_bindings") or []
        location_bindings = request_context.get("location_bindings") or {}
        if not goods_payloads or not subject_bindings:
            request_context["subject_goods_contexts"] = {}
            request_context["location_goods_contexts"] = {}
            request_context["goods_contexts_by_id"] = {}
            request_context["loop_goods_items"] = []
            return

        summary_cache: Dict[str, str] = {}
        loop_goods_items: List[Dict[str, Any]] = []
        seen_loop_payload_keys: set[str] = set()
        subject_goods_contexts: Dict[str, List[str]] = {}
        location_goods_contexts: Dict[tuple[str, str], List[str]] = {}
        goods_contexts_by_id: Dict[str, List[str]] = {}
        design_model = request_context["form_data"].get("design_model") or self.default_script_design_model
        live_conversion = request_context["form_data"].get("live_conversion", "")

        def _with_internal_safety_boundary(
            summary: str,
            payload: Dict[str, Any],
        ) -> str:
            try:
                payload_text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
            except TypeError:
                payload_text = repr(payload)
            if not any(
                term in payload_text
                for term in (
                    "线上权益与线下不同享",
                    "线上权益与线下权益不同享",
                    "不可叠加",
                    "不同享",
                    "不能叠加",
                    '"superimposed_discounts": "false"',
                    '"superimposed_discounts": false',
                )
            ):
                return summary
            return (
                f"{summary}\n\n【内部安全边界】"
                "不得承诺本商品与门店优惠、补贴、置换、金融或赠品同时享受；"
                "正文不得介绍或解释此边界。"
            ).strip()

        payload_cache: Dict[str, Dict[str, Any]] = {}
        payloads_by_goods_id: Dict[str, List[Dict[str, Any]]] = {}
        unbound_goods_payloads: List[Dict[str, Any]] = []
        for goods_payload in goods_payloads:
            try:
                cache_key = json.dumps(goods_payload, ensure_ascii=False, sort_keys=True)
            except TypeError:
                cache_key = repr(goods_payload)
            if cache_key in payload_cache:
                continue
            payload_cache[cache_key] = goods_payload
            extracted_goods_ids = extract_goods_ids([goods_payload])
            if extracted_goods_ids:
                for goods_id in extracted_goods_ids:
                    payloads_by_goods_id.setdefault(goods_id, []).append(goods_payload)
            else:
                unbound_goods_payloads.append(goods_payload)

        has_explicit_goods_bindings = any(
            merge_unique_items(binding.get("goods_ids") or [])
            for binding in subject_bindings
        ) or any(
            merge_unique_items(binding.get("goods_ids") or [])
            for binding in location_bindings.values()
        )

        default_goods_payloads = (
            unbound_goods_payloads if has_explicit_goods_bindings else list(payload_cache.values())
        )

        async def _build_goods_context(goods_ids: List[str] | None = None) -> str:
            selected_payloads: List[Dict[str, Any]] = []
            for goods_id in merge_unique_items(goods_ids or []):
                selected_payloads.extend(payloads_by_goods_id.get(goods_id, []))
            selected_payloads.extend(default_goods_payloads)

            deduped_payloads: List[Dict[str, Any]] = []
            seen_payload_keys: set[str] = set()
            for payload in selected_payloads:
                try:
                    payload_key = json.dumps(payload, ensure_ascii=False, sort_keys=True)
                except TypeError:
                    payload_key = repr(payload)
                if payload_key in seen_payload_keys:
                    continue
                seen_payload_keys.add(payload_key)
                deduped_payloads.append(payload)

            summaries: List[str] = []
            for payload in deduped_payloads:
                try:
                    cache_key = json.dumps(payload, ensure_ascii=False, sort_keys=True)
                except TypeError:
                    cache_key = repr(payload)
                if cache_key not in summary_cache:
                    trace_metadata = {
                        **build_goods_analysis_prompt_metadata(
                            live_conversion=live_conversion
                        ),
                        "model": design_model,
                        "goods_ids": extract_goods_ids([payload]),
                        "payload_cache_key": cache_key,
                    }
                    self._append_template_trace(
                        request_context,
                        "goods_analysis",
                        trace_metadata,
                    )
                    summary_cache[cache_key] = normalize_text(
                        await self._summarize_goods_payload(
                            payload,
                            model=design_model,
                            live_conversion=live_conversion,
                        )
                    )
                    trace_metadata["analysis_result"] = summary_cache[cache_key]
                    if cache_key not in seen_loop_payload_keys:
                        seen_loop_payload_keys.add(cache_key)
                        loop_goods_items.extend(
                            self._extract_goods_loop_items_from_payload(
                                payload,
                                summary=summary_cache[cache_key],
                                index_offset=len(loop_goods_items),
                            )
                        )
                if summary_cache[cache_key]:
                    downstream_summary = _with_internal_safety_boundary(
                        summary_cache[cache_key],
                        payload,
                    )
                    summaries.append(downstream_summary)
                    for goods_id in extract_goods_ids([payload]):
                        goods_contexts_by_id.setdefault(goods_id, []).append(
                            downstream_summary
                        )
            return "\n\n".join(merge_unique_items(summaries))

        for binding in subject_bindings:
            car_model = normalize_text(binding.get("car_model"))
            if not car_model:
                continue
            goods_context = await _build_goods_context(binding.get("goods_ids") or [])
            if goods_context:
                subject_goods_contexts.setdefault(car_model, []).append(goods_context)

        for (car_model, location_name), binding in location_bindings.items():
            normalized_car_model = normalize_text(car_model)
            normalized_location_name = normalize_text(location_name)
            if not normalized_car_model or not normalized_location_name:
                continue
            goods_context = await _build_goods_context(binding.get("goods_ids") or [])
            if goods_context:
                location_goods_contexts.setdefault(
                    (normalized_car_model, normalized_location_name), []
                ).append(goods_context)

        request_context["subject_goods_contexts"] = {
            key: merge_unique_items(value)
            for key, value in subject_goods_contexts.items()
        }
        request_context["location_goods_contexts"] = {
            key: merge_unique_items(value)
            for key, value in location_goods_contexts.items()
        }
        request_context["goods_contexts_by_id"] = {
            key: merge_unique_items(value)
            for key, value in goods_contexts_by_id.items()
        }
        request_context["loop_goods_items"] = self._dedupe_loop_goods_items(loop_goods_items)

    def build_request_context(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        """将外部请求标准化为本次请求专属的流水线状态。

        ``form_data`` 保存面向提示词的业务字段；同级映射保留稳定 ID 和关联关系，
        供后续将生成文本还原为 API 响应对象。
        """

        task_id = normalize_text(payload.get("task_id"))
        design_model = self.default_script_design_model
        live_conversion = resolve_live_conversion(payload)

        subjects_raw = expand_subject_inputs(payload.get("subjects"))
        relationships_raw = payload.get("relationship")
        if not isinstance(relationships_raw, list):
            relationships_raw = []

        raw_goods = collect_request_goods(payload)
        goods = normalize_goods_items(raw_goods) if live_conversion == "小房子" else []
        goods_ids = [item["goods_id"] for item in goods] if live_conversion == "小房子" else []
        goods_payloads = (
            extract_goods_payloads(raw_goods) if live_conversion == "小房子" else []
        )

        normalized_relationships = normalize_relationships(relationships_raw)
        models_data, subject_bindings, location_bindings = build_models_data(
            subjects_raw,
            normalized_relationships,
            common_goods_ids=goods_ids,
        )
        form_data = {
            "mode": resolve_live_mode(payload),
            "platform": resolve_platform(payload),
            "category": resolve_category(payload),
            "live_conversion": live_conversion,
            "live_store": normalize_text(payload.get("live_store")),
            "loop_script_count": normalize_sit_loop_script_count(
                payload.get("loop_script_count")
            ),
            "models_data": models_data,
            "design_model": design_model,
            "uploaded_material_names": [],
            "uploaded_materials_text": "",
            "uploaded_material_errors": [],
        }
        request_context = {
            "task_id": task_id,
            "form_data": form_data,
            "goods": goods,
            "goods_ids": goods_ids,
            "goods_payloads": goods_payloads,
            "relationships": normalized_relationships,
            "subject_bindings": subject_bindings,
            "location_bindings": location_bindings,
            "subject_goods_contexts": {},
            "location_goods_contexts": {},
            "loop_goods_items": [],
            "loop_group_bindings": {},
            "template_trace": {
                "goods_analysis": [],
                "location_mapping": [],
                "script_generation": [],
            },
            "runtime_trace": {
                "current_module": "",
                "current_stage": "build_request_context",
                "module_keys": [],
                "retry_history": {},
                "failure": None,
            },
            "transition_welfare_policies": {},
        }
        if live_conversion == "小房子":
            apply_xfz_goods_applicability(
                request_context=request_context,
                goods_payloads=goods_payloads,
                goods=goods,
            )
        return request_context

    def validate_request(
        self,
        request_context: Dict[str, Any],
        *,
        module_keys: List[str],
    ) -> None:
        form_data = request_context["form_data"]
        errors: List[str] = []

        if not form_data["mode"]:
            errors.append("live_mode 不能为空")
        if not form_data["platform"]:
            errors.append("platform_type 不能为空")
        if not form_data["category"]:
            errors.append("live_industry 不能为空")
        if not form_data["models_data"]:
            errors.append("subjects 不能为空")

        if (
            "location" in module_keys
            and self._is_xfz_conversion(form_data)
            and self._is_robot_walkthrough_mode(form_data)
        ):
            known_goods_ids = set(request_context.get("goods_ids") or [])
            for relationship in request_context.get("relationships") or []:
                location_name = normalize_text(relationship.get("location_name"))
                if not location_name:
                    continue
                bound_goods_ids = merge_unique_items(relationship.get("goods_ids") or [])
                if not bound_goods_ids:
                    errors.append(f"小房子走播点位“{location_name}”必须绑定商品")
                    continue
                missing_goods_ids = [
                    goods_id for goods_id in bound_goods_ids if goods_id not in known_goods_ids
                ]
                if missing_goods_ids:
                    errors.append(
                        f"小房子走播点位“{location_name}”绑定的商品不存在："
                        + "、".join(missing_goods_ids)
                    )

        unsupported = [key for key in module_keys if key not in SUPPORTED_MODULE_KEYS]
        if unsupported:
            raise ValueError(f"不支持的模块：{', '.join(unsupported)}")

        errors.extend(validate_form_data(form_data, module_keys=module_keys))
        if errors:
            raise ValueError("；".join(errors))

    def _build_model_context(
        self,
        form_data: Dict[str, Any],
        model_item: Dict[str, Any],
        *,
        point_name: str | None = None,
        location_points: List[str] | None = None,
        point_trigger_words: List[str] | None = None,
        goods_context: str = "",
        suppress_model_specifics: bool = False,
        suppress_model_context: bool = False,
    ) -> str:
        is_xfz = self._is_xfz_conversion(form_data)
        primary_talking_points = self._get_primary_talking_points(form_data, model_item)
        sections = [
            f"直播模式：{form_data['mode']}",
            f"直播平台：{form_data['platform']}",
            f"直播品类：{form_data['category']}",
        ]
        if form_data.get("live_store"):
            sections.append(f"直播门店：{form_data['live_store']}")
        if form_data.get("live_conversion"):
            sections.append(f"转化方式：{form_data['live_conversion']}")
        if suppress_model_context:
            if is_xfz and self._is_sit_live_mode(form_data):
                sections.append(
                    "当前要求：以当前绑定商品为准，只使用商品资料中明确匹配的上传车系及其卖点；"
                    "不得使用当前展示车型或其他未匹配车系的名称、卖点、配置、价格或政策，不补充已过滤的中性或不利规则。"
                )
            else:
                sections.append(
                    "当前要求：只介绍当前绑定商品的核心权益、商品解析明确保留的有利规则和转化动作，不提当前展示车型及其卖点、配置、价格或车型政策，不补充已过滤的中性或不利规则。"
                )
        elif suppress_model_specifics:
            if is_xfz:
                sections.append(
                    "当前要求：以直播间信任、商品权益、福利政策、质保服务和转化为主，不提具体车型配置。"
                )
            else:
                sections.append("当前要求：只讲品牌信任、门店服务、福利政策和转化，不提具体车型，不讲具体卖点。")
            if not is_xfz and model_item.get("welfare_policies"):
                sections.append("当前直播福利政策：" + "；".join(model_item["welfare_policies"]))
            if model_item.get("audience_groups"):
                sections.append("当前直播适用群体：" + "、".join(model_item["audience_groups"]))
            if model_item.get("notes"):
                sections.append("当前直播补充说明：" + "；".join(model_item["notes"]))
        else:
            sections.append(
                ("当前商品分组：" if is_xfz else "当前车型：") + _build_model_title(model_item)
            )
            vehicle_level_label = format_vehicle_level_label(model_item)
            if vehicle_level_label:
                sections.append(
                    f"当前车型级别：{vehicle_level_label}。"
                    "必须按该级别表述车身类别，不得根据车名、价格或常识改称为 SUV、MPV 等其他类型。"
                )
            if primary_talking_points:
                sections.append(
                    ("当前商品讲解重点：" if is_xfz else "当前车型核心卖点：")
                    + "；".join(primary_talking_points)
                )
            if not is_xfz and model_item.get("welfare_policies"):
                sections.append(
                    "当前车型福利政策：" + "；".join(model_item["welfare_policies"])
                )
            if model_item.get("audience_groups"):
                sections.append(
                    ("当前商品适用群体：" if is_xfz else "当前车型适用群体：")
                    + "、".join(model_item["audience_groups"])
                )
            if model_item.get("notes"):
                sections.append(
                    ("当前商品规则/补充说明：" if is_xfz else "当前车型福利信息/补充说明：")
                    + "；".join(model_item["notes"])
                )
        if point_name:
            sections.append(f"当前直播点位：{point_name}")
        if point_trigger_words:
            sections.append("当前点位触发词：" + "；".join(point_trigger_words))
        if location_points and not suppress_model_specifics:
            sections.append("当前点位绑定卖点：" + "；".join(location_points))
        if goods_context:
            sections.append(f"当前关联商品信息：\n{goods_context}")
        return "\n\n".join(section for section in sections if normalize_text(section))

    def _build_generation_input(
        self,
        form_data: Dict[str, Any],
        model_item: Dict[str, Any],
        *,
        script_type: str,
        point_name: str | None = None,
        location_points: List[str] | None = None,
        point_trigger_words: List[str] | None = None,
        extra_requirement: str = "",
        goods_context: str = "",
        suppress_model_specifics: bool | None = None,
        suppress_model_context: bool = False,
        length_requirement_override: str | None = None,
    ) -> str:
        should_suppress_model_specifics = (
            script_type in {"开场话术", "承接话术", "下播话术", "循环话术"}
            if suppress_model_specifics is None
            else suppress_model_specifics
        )
        base = self._build_model_context(
            form_data,
            model_item,
            point_name=point_name,
            location_points=location_points,
            point_trigger_words=point_trigger_words,
            goods_context=goods_context,
            suppress_model_specifics=should_suppress_model_specifics,
            suppress_model_context=suppress_model_context,
        )
        requirement_parts = [
            length_requirement_override
            if length_requirement_override is not None
            else self._build_script_length_requirement(
                form_data,
                script_type=script_type,
            ),
            self._build_conversion_requirement(form_data, script_type=script_type),
            self._build_goods_non_stacking_requirement(goods_context),
            extra_requirement.strip(),
        ]
        requirement = "\n".join(part for part in requirement_parts if normalize_text(part))

        sections = [f"话术类型：{script_type}"]
        if requirement:
            sections.append(f"生成要求：{requirement}")
        sections.append(f"车型资料：\n{base}")
        return "\n\n".join(sections)

    @staticmethod
    def _build_goods_non_stacking_requirement(goods_context: str) -> str:
        normalized_context = normalize_text(goods_context)
        if not any(
            term in normalized_context
            for term in (
                "线上权益与线下不同享",
                "线上权益与线下权益不同享",
                "不可叠加",
                "不同享",
                "不能叠加",
                "不得承诺本商品与门店优惠",
            )
        ):
            return ""
        return (
            "商品权益互斥边界：当前商品内部信息存在不同享或不可叠加限制，正文不要主动介绍该限制，"
            "同时不得把商品权益与门店优惠、厂家/国家补贴、置换、金融、赠品等政策描述为同时享受。"
            "禁止使用“还能享”“再叠加”“额外再享”“该谈的优惠照常谈”“权益先锁、门店优惠照拿”等表达。"
            "未明确可同享的其他政策直接省略，不要解释选择方式。"
        )

    async def _design_script(
        self,
        *,
        text: str,
        model: str,
        script_type: str,
        live_conversion: str = "",
        loop_prompt_name: str | None = None,
        trace_collector: Optional[List[Dict[str, Any]]] = None,
        metadata_extra: Optional[Dict[str, Any]] = None,
        excluded_template_terms: Optional[List[str]] = None,
    ) -> str:
        copy_total = int((metadata_extra or {}).get("copy_total") or 1)
        template_variant_index = (metadata_extra or {}).get("template_variant_index")
        template_variant_count = (
            1
            if template_variant_index is not None
            else min(5, max(1, copy_total))
        )
        prompt, template_metadata = build_script_design_prompt_with_metadata(
            script_type=script_type,
            live_conversion=live_conversion,
            loop_prompt_name=loop_prompt_name,
            excluded_template_terms=excluded_template_terms,
            template_selection_context=text,
            template_variant_count=template_variant_count,
            template_variant_index=template_variant_index,
        )
        if trace_collector is not None:
            trace_collector.append(
                {
                    **template_metadata,
                    "model": model,
                    **(metadata_extra or {}),
                }
            )
        return await self._run_stage(
            system_prompt=prompt,
            user_text=text,
            model=model,
            temperature=0.5,
        )

    def _extract_json_object(self, text: str) -> Dict[str, Any]:
        cleaned = normalize_text(text)
        fenced_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
        if fenced_match:
            cleaned = fenced_match.group(1).strip()
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end < start:
            raise ValueError("LLM response does not contain a valid JSON object.")
        parsed = json.loads(cleaned[start : end + 1])
        if not isinstance(parsed, dict):
            raise ValueError("LLM response root is not an object.")
        return parsed

    async def _prepare_series_selling_points(self, request_context: Dict[str, Any]) -> None:
        await SeriesSellingPointsPreparer(
            run_stage=self._run_stage,
            default_model=self.default_script_design_model,
        ).prepare(
            request_context,
            extract_json_object=self._extract_json_object,
        )

    async def _map_locations(
        self,
        *,
        text: str,
        model: str,
        live_conversion: str = "",
        trace_collector: Optional[List[Dict[str, Any]]] = None,
        metadata_extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        prompt = build_location_mapping_prompt(live_conversion=live_conversion)
        selected_model = model if model in self.available_models else self.default_script_design_model
        if trace_collector is not None:
            trace_collector.append(
                {
                    **build_location_mapping_prompt_metadata(
                        live_conversion=live_conversion
                    ),
                    "requested_model": model,
                    "model": selected_model,
                    **(metadata_extra or {}),
                }
            )
        try:
            raw_content = await self._run_stage(
                system_prompt=prompt,
                user_text=text,
                model=selected_model,
                temperature=0.0,
            )
            return self._extract_json_object(raw_content)
        except Exception as exc:
            raise RuntimeError(f"点位卖点映射失败，模型 {selected_model} 执行异常：{exc}") from exc

    def _detect_location_category(self, point_name: str) -> str:
        return self._location_planner().detect_category(point_name)

    def _preferred_categories_for_selling_point(self, selling_point: str) -> List[str]:
        return self._location_planner().preferred_categories(selling_point)

    def _generate_default_trigger_words(self, point_name: str) -> List[str]:
        return self._location_planner().default_trigger_words(point_name)

    def _score_location_for_selling_point(self, point_name: str, selling_point: str) -> int:
        return self._location_planner().score(point_name, selling_point)

    def _is_low_priority_location(self, point_name: str) -> bool:
        return self._location_planner().is_low_priority_location(point_name)

    def _rebalance_location_selling_points(
        self,
        model_item: Dict[str, Any],
        locations: List[Dict[str, Any]],
        *,
        form_data: Dict[str, Any] | None = None,
    ) -> List[Dict[str, Any]]:
        return self._location_planner().rebalance_selling_points(
            model_item,
            locations,
            use_category_mapping=not (
                form_data is not None and self._is_xfz_conversion(form_data)
            ),
        )

    def _build_location_mapping_input(
        self,
        form_data: Dict[str, Any],
        model_item: Dict[str, Any],
        *,
        goods_context: str = "",
    ) -> str:
        return self._location_planner().build_mapping_input(
            form_data,
            model_item,
            goods_context=goods_context,
        )

    def _build_location_mapping_fallback(
        self,
        form_data: Dict[str, Any],
        model_item: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        raw_locations = normalize_locations(model_item.get("locations") or [])
        named_locations = [dict(point) for point in raw_locations if normalize_text(point.get("name"))]
        selling_points = self._get_primary_talking_points(form_data, model_item)
        if not named_locations:
            return raw_locations

        for point in named_locations:
            point["trigger_word"] = _normalize_location_trigger_words(point.get("trigger_word") or []) or self._generate_default_trigger_words(
                point.get("name", "")
            )
            point["matched_selling_points"] = merge_unique_items(
                point.get("matched_selling_points") or []
            )

        front_indexes = [
            index
            for index, point in enumerate(named_locations)
            if self._detect_location_category(point.get("name", "")) == "front"
        ]
        assigned_points = {
            value for point in named_locations for value in point.get("matched_selling_points") or []
        }
        unresolved = [point for point in selling_points if point not in assigned_points]
        front_rotation = 0
        use_legacy_mapping = self._is_xfz_conversion(form_data)

        for selling_point in unresolved:
            preferred_categories = (
                self._location_planner().legacy_preferred_categories(selling_point)
                if use_legacy_mapping
                else self._preferred_categories_for_selling_point(selling_point)
            )
            target_index = -1
            if "front" in preferred_categories and front_indexes:
                target_index = front_indexes[front_rotation % len(front_indexes)]
                front_rotation += 1
            else:
                scored_points = [
                    (
                        (
                            self._location_planner().legacy_score(
                                point.get("name", ""), selling_point
                            )
                            if use_legacy_mapping
                            else self._score_location_for_selling_point(
                                point.get("name", ""), selling_point
                            )
                        ),
                        index,
                    )
                    for index, point in enumerate(named_locations)
                ]
                scored_points.sort(key=lambda item: item[0], reverse=True)
                target_index = scored_points[0][1] if scored_points else -1
            if target_index >= 0:
                named_locations[target_index]["matched_selling_points"] = merge_unique_items(
                    list(named_locations[target_index].get("matched_selling_points") or [])
                    + [selling_point]
                )

        return named_locations

    def _apply_location_mapping_result(
        self,
        form_data: Dict[str, Any],
        model_item: Dict[str, Any],
        payload: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        existing_locations = normalize_locations(model_item.get("locations") or [])
        mapping_items = payload.get("location_mappings") or []
        mapping_by_name: Dict[str, Dict[str, Any]] = {}
        ordered_mappings: List[Dict[str, Any]] = []
        for item in mapping_items:
            if not isinstance(item, dict):
                continue
            location_name = normalize_text(item.get("location_name"))
            if not location_name:
                continue
            mapping_by_name[location_name] = item
            ordered_mappings.append(item)

        resolved_locations: List[Dict[str, Any]] = []
        for index, point in enumerate(existing_locations):
            point_name = normalize_text(point.get("name"))
            if not point_name:
                continue
            mapped_item = mapping_by_name.get(point_name)
            if mapped_item is None and index < len(ordered_mappings):
                mapped_item = ordered_mappings[index]
            mapped_trigger_words = _normalize_location_trigger_words(
                (mapped_item or {}).get("trigger_word") or (mapped_item or {}).get("trigger_words") or []
            )
            mapped_selling_points = normalize_mapping_selling_points(
                (mapped_item or {}).get("matched_selling_points") or []
            )
            resolved_locations.append(
                build_location_card(
                    name=point_name,
                    trigger_word=_normalize_location_trigger_words(point.get("trigger_word") or [])
                    or mapped_trigger_words
                    or self._generate_default_trigger_words(point_name),
                    matched_selling_points=merge_unique_items(
                        point.get("matched_selling_points") or []
                    )
                    or mapped_selling_points,
                    script_count=point.get("script_count"),
                )
            )

        return self._rebalance_location_selling_points(
            model_item,
            resolved_locations or existing_locations,
            form_data=form_data,
        )

    async def _resolve_locations_for_model(
        self,
        request_context: Dict[str, Any],
        form_data: Dict[str, Any],
        model_item: Dict[str, Any],
    ) -> Dict[str, Any]:
        normalized_model = normalize_model_card(model_item)
        goods_context = self._resolve_goods_context(request_context, normalized_model)
        raw_locations = normalized_model.get("locations") or []
        named_locations = [point for point in raw_locations if normalize_text(point.get("name"))]
        if not named_locations:
            return normalized_model

        def finalize_locations(locations: List[Dict[str, Any]]) -> Dict[str, Any]:
            return normalize_model_card(
                {
                    **normalized_model,
                    "locations": unique_location_trigger_words(locations),
                }
            )

        if normalize_text(form_data.get("mode")) != "机器人走播":
            finalized_locations = []
            for point in raw_locations:
                point_name = normalize_text(point.get("name"))
                finalized_locations.append(
                    build_location_card(
                        name=point_name,
                        trigger_word=_normalize_location_trigger_words(point.get("trigger_word") or [])
                        or self._generate_default_trigger_words(point_name),
                        matched_selling_points=point.get("matched_selling_points") or [],
                        script_count=point.get("script_count"),
                    )
                )
            return finalize_locations(finalized_locations)

        needs_ai_mapping = any(
            not merge_unique_items(point.get("matched_selling_points") or [])
            or not _normalize_location_trigger_words(point.get("trigger_word") or [])
            for point in named_locations
        )
        if not needs_ai_mapping:
            rebalanced_locations = self._rebalance_location_selling_points(
                normalized_model,
                normalized_model.get("locations") or [],
                form_data=form_data,
            )
            return finalize_locations(rebalanced_locations)

        try:
            mapping_result = await self._map_locations(
                text=self._build_location_mapping_input(
                    form_data,
                    normalized_model,
                    goods_context=goods_context,
                ),
                model=form_data.get("design_model") or self.default_script_design_model,
                live_conversion=form_data.get("live_conversion", ""),
                trace_collector=request_context.setdefault("template_trace", {}).setdefault(
                    "location_mapping", []
                ),
                metadata_extra={
                    "model_title": _build_model_title(normalized_model),
                },
            )
            applied_locations = self._apply_location_mapping_result(
                form_data,
                normalized_model,
                mapping_result,
            )
            return finalize_locations(applied_locations)
        except Exception as exc:
            _ = exc
            fallback_locations = self._build_location_mapping_fallback(form_data, normalized_model)
            fallback_locations = self._rebalance_location_selling_points(
                normalized_model,
                fallback_locations,
                form_data=form_data,
            )
            return finalize_locations(fallback_locations)

    async def _prepare_location_models(
        self,
        request_context: Dict[str, Any],
        form_data: Dict[str, Any],
        valid_models: List[Dict[str, Any]],
        cancel_checker: Optional[Callable[[], Awaitable[bool]]] = None,
    ) -> List[Dict[str, Any]]:
        resolved_models: List[Dict[str, Any]] = []
        for model_item in valid_models:
            await self._check_cancelled(cancel_checker)
            resolved_model = await self._resolve_locations_for_model(
                request_context,
                form_data,
                model_item,
            )
            resolved_models.append(resolved_model)
        return resolved_models

    async def _generate_single_script(
        self,
        request_context: Dict[str, Any],
        form_data: Dict[str, Any],
        model_item: Dict[str, Any],
        *,
        script_type: str,
        point_name: str | None = None,
        location_points: List[str] | None = None,
        point_trigger_words: List[str] | None = None,
        extra_requirement: str = "",
        loop_prompt_name: str | None = None,
    ) -> str:
        goods_context = self._resolve_goods_context(
            request_context,
            model_item,
            point_name=point_name,
        )
        source_text = self._build_generation_input(
            form_data,
            model_item,
            script_type=script_type,
            point_name=point_name,
            location_points=location_points,
            point_trigger_words=point_trigger_words,
            extra_requirement=extra_requirement,
            goods_context=goods_context,
        )
        content = normalize_text(
            await self._design_script(
                text=source_text,
                model=(
                    SHORT_FORM_SCRIPT_MODEL
                    if script_type in {"开场话术", "承接话术", "下播话术"}
                    else form_data["design_model"]
                ),
                script_type=script_type,
                live_conversion=form_data.get("live_conversion", ""),
                loop_prompt_name=loop_prompt_name,
                trace_collector=request_context.setdefault("template_trace", {}).setdefault(
                    "script_generation", []
                ),
                metadata_extra={
                    "module_key": {
                        "开场话术": "opening",
                        "承接话术": "transition",
                        "点位话术": "location",
                        "循环话术": "looping",
                        "下播话术": "ending",
                    }.get(script_type, ""),
                    "model_title": _build_model_title(model_item),
                    "point_name": point_name or "",
                    "location_points": list(location_points or []),
                    "point_trigger_words": list(point_trigger_words or []),
                },
            )
        )
        if not content:
            raise ValueError(f"{script_type} 生成结果为空")
        return content

    async def _generate_transition_scripts(
        self,
        request_context: Dict[str, Any],
        form_data: Dict[str, Any],
        model_item: Dict[str, Any],
    ) -> List[str]:
        """生成固定五条承接语，仅对超过50字的单条替换为兜底模板。

        有政策支撑的位置由模型生成；预定兜底位置使用本地模板。除输出无法
        解析外，不检查内容、动作或事实表达，也不因内容问题重新调用模型。
        """

        output_example = "\n\n".join(
            f"【第{index}份】\n对应承接话术正文"
            for index in range(1, TRANSITION_SCRIPT_COUNT + 1)
        )
        live_store = normalize_text(form_data.get("live_store"))
        live_conversion = normalize_text(form_data.get("live_conversion"))
        is_xfz = live_conversion.lower() in {"小房子", "xfz"}
        is_undefined = live_conversion.lower() in {"无", "undefined"}
        normalized_conversion = (
            "小房子" if is_xfz else "无" if is_undefined else "小风车"
        )
        if is_xfz:
            conversion_guidance = (
                "当前为小房子商品入口转化场景，只能使用‘点击屏幕下方黄色小房子’，禁止出现‘商品链接’或‘小风车’。"
                "必须根据当前商品信息自然介绍商品名称、实付金额、权益价值或明确抵扣方式，"
                "行动结果只允许使用‘抢购’或‘拍下’，不得使用‘购买、参与、了解、查看’。"
                "每条必须直接使用‘商品权益/金额，点击屏幕下方黄色小房子+抢购或拍下’结构，禁止加入直播间介绍，也不得重复介绍门店。"
                "商品金额与购买动作必须用逗号分开，禁止出现‘金额购买’这类粘连句。"
                "商品不足5项时，前面的条目逐个使用商品，缺失条目直接改写‘兜底承接语’底稿，不得重复介绍同一商品。"
                "退款、限时、名额等底稿承诺没有商品事实支撑时必须删除，但不能因此改掉商品入口动作。"
                "建议参考模版使用如“xxx抵xxx元”，“全系通用30000膨胀金重磅来袭”等方式，而非如“xxx专用xxx膨胀金，实付xxx元”这种平铺直叙的方式。"
                "行动引导必须位于商品权益之后，成稿中禁止出现压缩后的‘点小房子’。"
            )
        elif is_undefined:
            conversion_guidance = (
                "当前为无组件转化场景，沿用小风车模板的福利承接逻辑，"
                "使用‘关注主播’作为唯一入口表达；具体转化动作由你根据当前福利语义自行判断并自然生成，"
                "不按关键词套用固定动作，也不要求整批覆盖预设动作类型；"
                "禁止出现‘小风车’、‘小房子’、‘商品链接’或留下号码等其他入口表达。"
                "行动引导必须位于政策之后，先说清具体政策或福利，再自然承接关注主播。"
            )
        else:
            conversion_guidance = (
                "当前为小风车留资转化场景，只能使用‘小风车’，禁止出现‘小房子’或‘商品链接’。"
                "具体转化动作由你根据当前福利语义自行判断并自然生成，不按关键词套用固定动作，"
                "也不要求整批覆盖预设动作类型。"
                "禁止使用‘申领’，'了解'。"
            )
        welfare_policies = (
            []
            if is_xfz
            else merge_unique_items(
                (
                    request_context.get("transition_welfare_policies") or {}
                ).get(_build_model_title(model_item))
                or model_item.get("welfare_policies")
                or []
            )[:TRANSITION_POLICY_SCRIPT_COUNT]
        )
        transition_copy_plan = _build_transition_copy_plan(len(welfare_policies))
        policy_script_count = len(welfare_policies)
        intro_policy_script_count = min(
            policy_script_count,
            TRANSITION_INTRO_POLICY_SCRIPT_COUNT,
        )
        plain_policy_script_count = policy_script_count - intro_policy_script_count
        fallback_script_count = TRANSITION_SCRIPT_COUNT - policy_script_count
        selected_fallback_templates = (
            _sample_transition_fallback_templates(
                fallback_script_count,
                is_undefined=is_undefined,
            )
            if not is_xfz
            else []
        )
        if not is_xfz and not welfare_policies:
            return self._build_transition_fallback_scripts(
                form_data,
                fallback_templates=selected_fallback_templates,
            )
        goods_context = (
            normalize_text(self._resolve_goods_context(request_context, model_item))
            if is_xfz
            else ""
        )
        business_context = (
            (
                "当前商品信息：\n" + goods_context
                if goods_context
                else "当前商品信息：未提供。没有足够的真实商品信息支撑承接语，请全部改用兜底承接语生成通用话术。"
            )
            if is_xfz
            else (
                "车系福利政策（每项最多用于一条）：\n- "
                + "\n- ".join(welfare_policies)
                if welfare_policies
                else "车系福利政策：未提供。没有足够的真实政策支撑承接语，请全部改用兜底承接语生成通用话术。"
            )
        )
        if not is_xfz:
            business_context += (
                "\n上述政策已由福利筛选模型按力度排序并截取最关键的4项，只能按当前顺序逐条使用。"
                f"本批结构固定为：前{intro_policy_script_count}条使用‘直播间介绍+福利内容+转化’，"
                f"接着{plain_policy_script_count}条使用‘福利内容+转化’，"
                f"最后{fallback_script_count}条从‘兜底承接语’随机抽取不同底稿改写补足。"
                "兜底条不得写入上述具体福利政策，也不强制加入直播间介绍。"
                + (
                    "\n本次代码已随机抽取以下兜底底稿，按顺序逐条使用，不得改选：\n- "
                    + "\n- ".join(selected_fallback_templates)
                    if selected_fallback_templates
                    else ""
                )
            )
        xfz_product_facts = (
            self._extract_xfz_transition_product_facts(goods_context)
            if is_xfz
            else []
        )
        if is_xfz and len(xfz_product_facts) < TRANSITION_SCRIPT_COUNT:
            business_context += (
                f"\n当前共{len(xfz_product_facts)}项商品：前{len(xfz_product_facts)}条逐项使用不同商品，"
                f"剩余{TRANSITION_SCRIPT_COUNT - len(xfz_product_facts)}条直接使用兜底承接语；"
                "不得重复商品，不得加入门店或直播间介绍。"
            )
        business_instruction = (
            (
                "优先参照「承接语」模板改写，商品名称、金额、权益和购买规则必须严格遵循上述商品信息事实，"
                "不得编造优惠差额、抵扣金额、名额、期限或退款承诺。商品信息不少于5项时每条使用不同商品；"
                "商品少于5项时前N条逐个使用N项商品，剩余条目直接改写「兜底承接语」底稿，不得重复同一商品，也不得加入直播间介绍。"
                "不要使用车型卖点、车型配置、车系福利政策、适用群体或补充说明。"
            )
            if is_xfz
            else (
                "优先参照「承接语」模板改写，政策福利必须严格遵循上述车系福利政策事实，不得编造金额、补贴、名额或权益。"
                "每项明确政策最多支撑一条；不得拆分或重复同一政策凑够条数。"
                "最多生成4条政策型话术；若没有足够的车系福利政策，缺少的政策型位置连同固定第5条都改用「兜底承接语」模板，"
                "生成不承诺具体政策的通用话术。"
                "不要使用卖点，不要展开车型配置。"
            )
        )
        natural_context_instruction = (
            (
                "商品信息必须先整理成自然购买口语，再放入‘商品权益/金额+行动引导’结构，"
                "严格区分实付金额、权益价值和明确抵扣金额，不得加入直播间或门店介绍。"
            )
            if is_xfz
            else (
                "福利政策必须先补足自然购车语境；前两条政策型话术放入‘直播间介绍+购车政策+行动引导’结构，"
                "其余政策型话术放入‘购车政策+行动引导’结构，禁止把政策字段直接贴在门店名称后。"
                "例如‘国补2万元’写成‘购车综合国补2万元’，‘赠送4次小保养’写成‘购车赠送4次小保养’，‘首付20%起’写成‘购车首付20%起’。"
            )
        )
        intro_instruction = (
            "XFZ承接语不需要直播间介绍；每条直接从商品权益、金额或兜底福利起句，禁止出现‘这里是’、‘欢迎’、门店名称或重复介绍。"
            if is_xfz
            else (
                f"仅前{intro_policy_script_count}条政策型话术带入直播间自我介绍，严格参考模板使用‘这里是xxx’‘今天来到xxx’或‘今天在xxx’起句；"
                f"接着{plain_policy_script_count}条政策型话术必须直接从福利内容起句，不得加入直播间或门店介绍；"
                "兜底条按随机抽取的‘兜底承接语’底稿结构改写。所有话术禁止直接从门店简称起句，也禁止以‘欢迎来到’或‘欢迎’开头。"
            )
        )
        if is_xfz:
            action_instruction = (
                "结尾必须使用‘点击屏幕下方黄色小房子’并紧接‘抢购’或‘拍下’，"
                "不得使用商品链接、点击小房子或其他入口说法。"
            )
        elif is_undefined:
            action_instruction = (
                "结尾使用‘关注主播’承接，并由模型结合福利语义决定自然的行动结果；"
                "不得写成‘点击关注主播’或‘点关注主播’。"
            )
        else:
            action_instruction = (
                "结尾必须使用‘点击’和小风车入口，具体行动结果由模型结合福利语义决定。"
            )
        source_text = "\n".join(
            part
            for part in (
                f"直播间名称：{live_store}" if live_store and not is_xfz else "",
                f"当前转化组件：{normalized_conversion}",
                business_context,
                f"这一次请一次性生成 {TRANSITION_SCRIPT_COUNT} 条独立可用的承接话术。"
                + business_instruction
                + intro_instruction
                + (
                    "必须保留地区简称、可识别的门店简称、品牌和‘直播间’，只有确实无法识别门店名称时才使用‘直播间’或‘咱们直播间’，不得省略地区。"
                    "句子过长可做简化，例如‘深圳市鹏昌盛奇瑞汽车4S店直播间’可简化为‘深圳鹏昌盛奇瑞直播间’。"
                    if not is_xfz
                    else ""
                )
                + natural_context_instruction
                + conversion_guidance
                + action_instruction
                + "每条建议控制在26-29字，输出前逐条计算并严格满足30字上限。"
                "每条只输出正文，不得输出话术组名、分组信息或解释。"
                "第N份优先改写对应承接语底稿；业务信息不足时改写对应兜底承接语底稿，不得合并多套底稿骨架。"
                f"请严格按以下格式输出：\n{output_example}",
            )
            if part
        )
        designed = await self._design_script_with_retry(
            request_context,
            form_data,
            module_key="transition",
            stage="transition_generate_batch",
            text=source_text,
            script_type="承接话术",
            live_conversion=form_data.get("live_conversion", ""),
            trace_collector=request_context.setdefault("template_trace", {}).setdefault(
                "script_generation", []
            ),
            metadata_extra={
                "module_key": "transition",
                "copy_total": TRANSITION_SCRIPT_COUNT,
                "model_title": _build_model_title(model_item),
            },
            design_model=SHORT_FORM_SCRIPT_MODEL,
        )
        parsed_scripts = self._split_batched_scripts(
            normalize_text(designed),
            TRANSITION_SCRIPT_COUNT,
        )
        fallback_scripts = self._build_transition_fallback_scripts(
            form_data,
            goods_context=goods_context if is_xfz else "",
            fallback_templates=selected_fallback_templates,
        )
        if not parsed_scripts:
            return fallback_scripts

        if not is_xfz:
            # 兜底话术是事实安全边界，不属于模型创作结果。
            fallback_indexes = [
                index
                for index, copy_type in enumerate(transition_copy_plan)
                if copy_type == "fallback"
            ]
            for fallback_offset, script_index in enumerate(fallback_indexes):
                parsed_scripts[script_index] = selected_fallback_templates[
                    fallback_offset
                ]

        used_scripts = set(parsed_scripts)
        for index, content in enumerate(parsed_scripts):
            if len(content) <= 50:
                continue
            replacement = next(
                (
                    template
                    for template in fallback_scripts
                    if template not in used_scripts and len(template) <= 50
                ),
                next(
                    (template for template in fallback_scripts if len(template) <= 50),
                    content,
                ),
            )
            used_scripts.discard(content)
            used_scripts.add(replacement)
            parsed_scripts[index] = replacement
        return parsed_scripts

    @staticmethod
    def _extract_xfz_transition_product_facts(goods_context: str) -> List[str]:
        product_facts: List[str] = []
        for match in re.finditer(
            r"实付(?:金额)?\s*[:：]?\s*(\d+(?:\.\d+)?)\s*元"
            r".*?权益价值\s*[:：]?\s*(\d+(?:\.\d+)?)\s*元",
            goods_context,
            flags=re.S,
        ):
            actual_amount, benefit_value = match.groups()
            nearby_context = goods_context[max(0, match.start() - 180) : match.start()]
            if "膨胀金" in nearby_context:
                product_fact = f"{benefit_value}元膨胀金实付{actual_amount}元"
            else:
                product_fact = f"权益价值{benefit_value}元实付{actual_amount}元"
            if product_fact not in product_facts:
                product_facts.append(product_fact)
        return product_facts[:TRANSITION_SCRIPT_COUNT]

    @staticmethod
    def _build_transition_fallback_scripts(
        form_data: Dict[str, Any],
        *,
        goods_context: str = "",
        fallback_templates: Optional[List[str]] = None,
    ) -> List[str]:
        live_conversion = normalize_text(form_data.get("live_conversion")).lower()
        is_undefined = live_conversion in {"无", "undefined"}
        if live_conversion in {"小房子", "xfz"}:
            product_facts = ScriptGenerationPipeline._extract_xfz_transition_product_facts(
                goods_context
            )
            xfz_fallbacks = (
                "购车好券已备好，点击屏幕下方黄色小房子抢购",
                "多重福利好券可选，点击屏幕下方黄色小房子拍下",
                "购车福利已安排，点击屏幕下方黄色小房子抢购",
                "专属购车权益已备好，点击屏幕下方黄色小房子拍下",
                "重磅福利券先到手，点击屏幕下方黄色小房子抢购",
            )
            product_scripts = [
                f"{product_fact}，点击屏幕下方黄色小房子{action}"
                for product_fact, action in zip(
                    product_facts,
                    ("抢购", "拍下", "抢购", "拍下", "抢购"),
                )
            ]
            endings = tuple(
                product_scripts
                + list(xfz_fallbacks[: TRANSITION_SCRIPT_COUNT - len(product_scripts)])
            )
        else:
            sampled_fallbacks = list(fallback_templates or [])[:TRANSITION_SCRIPT_COUNT]
            if len(sampled_fallbacks) < TRANSITION_SCRIPT_COUNT:
                sampled_fallbacks.extend(
                    _sample_transition_fallback_templates(
                        TRANSITION_SCRIPT_COUNT - len(sampled_fallbacks),
                        is_undefined=is_undefined,
                    )
                )
            endings = tuple(sampled_fallbacks)
        fallback_scripts = list(endings)
        if all(len(content) <= 50 for content in fallback_scripts):
            return fallback_scripts
        return list(endings)

    def _split_batched_scripts(self, text: str, expected_count: int) -> List[str]:
        value = text or ""
        marker_patterns = [
            re.compile(r"【\s*第\s*(\d+)\s*份\s*】"),
            re.compile(r"(?:^|\n)\s*(?:第\s*)?(\d+)\s*(?:份|段|条)[：:、.)）\s]*"),
            re.compile(r"(?:^|\n)\s*(\d+)[.、)]\s+"),
        ]

        for marker_pattern in marker_patterns:
            matches = list(marker_pattern.finditer(value))
            if len(matches) < expected_count:
                continue

            scripts_by_index: Dict[int, str] = {}
            for idx, match in enumerate(matches):
                copy_index = int(match.group(1))
                if copy_index < 1 or copy_index > expected_count or copy_index in scripts_by_index:
                    continue
                start = match.end()
                end = matches[idx + 1].start() if idx + 1 < len(matches) else len(value)
                content = normalize_text(value[start:end])
                if content:
                    scripts_by_index[copy_index] = content

            if len(scripts_by_index) == expected_count:
                return [scripts_by_index[index] for index in range(1, expected_count + 1)]
        if expected_count == 1:
            single_script = normalize_text(value)
            if single_script:
                return [single_script]
        return []

    def _split_batched_loop_scripts(
        self,
        text: str,
        expected_count: int,
        group_plan: List[Dict[str, str]],
    ) -> List[Dict[str, str]]:
        parsed_scripts = self._split_batched_scripts(text, expected_count)
        if not parsed_scripts:
            return []

        allowed_group_names = {
            normalize_text(item.get("group_name")) for item in group_plan if normalize_text(item.get("group_name"))
        }
        result: List[Dict[str, str]] = []
        for index, script in enumerate(parsed_scripts):
            fallback_group_name = normalize_text((group_plan[index] or {}).get("group_name"))
            group_name = ""
            content_lines: List[str] = []
            for line_index, raw_line in enumerate(script.splitlines()):
                line = normalize_text(raw_line)
                if line_index == 0:
                    group_match = re.match(
                        r"^(?:【\s*(?:分组|group_name)\s*】|(?:分组|group_name)\s*[：:])\s*(.+)$",
                        line,
                        re.IGNORECASE,
                    )
                    if group_match:
                        group_name = normalize_text(group_match.group(1))
                        continue
                content_lines.append(raw_line)
            if allowed_group_names and group_name not in allowed_group_names:
                group_name = ""
            result.append(
                {
                    "group_name": group_name
                    or fallback_group_name
                    or WALKTHROUGH_LOOP_GROUP_NAME,
                    "content": normalize_text("\n".join(content_lines)),
                }
            )
        return result

    async def _generate_loop_script_batch(
        self,
        request_context: Dict[str, Any],
        form_data: Dict[str, Any],
        model_item: Dict[str, Any],
        *,
        copy_total: int,
        goods_context_override: str | None = None,
        group_plan_override: List[Dict[str, Any]] | None = None,
        model_context_override: str | None = None,
        suppress_model_context: bool = False,
        design_model: str | None = None,
        template_variant_index: int | None = None,
    ) -> List[Dict[str, str]]:
        resolved_goods_context = (
            goods_context_override
            if goods_context_override is not None
            else self._resolve_goods_context(request_context, model_item)
        )
        group_plan = (
            list(group_plan_override or [])
            or self._build_loop_group_plan(
                form_data,
                model_item,
                copy_total,
                goods_context=resolved_goods_context or "",
            )
        )
        is_xfz = self._is_xfz_conversion(form_data)
        has_xfz_goods_plan = is_xfz and bool(group_plan_override)
        has_matched_xfz_goods = False
        has_unmatched_xfz_goods = False
        excluded_template_terms: List[str] = []
        if has_xfz_goods_plan:
            copy_total = len(group_plan)
            context_blocks: List[str] = []
            seen_context_keys: set[str] = set()
            for item in group_plan:
                goods_ids = merge_unique_items(item.get("goods_ids") or [])
                context_key = "|".join(goods_ids) or normalize_text(
                    item.get("group_name")
                )
                matched_model_context = normalize_text(
                    item.get("matched_model_context")
                )
                match_status = normalize_text(item.get("model_match_status"))
                item_has_match = match_status != "unmatched" and bool(
                    matched_model_context
                    and merge_unique_items(item.get("matched_model_titles") or [])
                )
                has_matched_xfz_goods = has_matched_xfz_goods or item_has_match
                has_unmatched_xfz_goods = (
                    has_unmatched_xfz_goods or match_status == "unmatched"
                )
                if context_key in seen_context_keys:
                    continue
                seen_context_keys.add(context_key)
                block_lines = [
                    f"【商品分组资料：{normalize_text(item.get('group_name')) or context_key}】",
                    f"商品类型：{normalize_text(item.get('goods_type')) or '商品券'}",
                ]
                goods_context = normalize_text(item.get("goods_context"))
                if goods_context:
                    block_lines.append(goods_context)
                if matched_model_context:
                    block_lines.append(matched_model_context)
                elif match_status == "matched":
                    block_lines.append(
                        "当前为单车券，走播循环话术不输入也不讲解车系卖点。"
                        if self._is_robot_walkthrough_mode(form_data)
                        else "当前商品已匹配上传车系，但没有可用卖点；只介绍当前绑定商品。"
                    )
                else:
                    block_lines.append(
                        "当前没有可与该商品准确匹配的已上传车型资料，只使用商品信息生成。"
                    )
                context_blocks.append("\n".join(block_lines))
            resolved_goods_context = "\n\n".join(context_blocks)
            suppress_model_context = True

            matched_title_keys = {
                re.sub(r"\s+", "", normalize_text(title)).lower()
                for item in group_plan
                for title in item.get("matched_model_titles") or []
                if normalize_text(title)
            }
            uploaded_models = (
                (request_context.get("form_data") or {}).get("models_data") or []
            )
            for candidate in uploaded_models or [model_item]:
                candidate_title = _build_model_title(candidate)
                if (
                    re.sub(r"\s+", "", candidate_title).lower()
                    in matched_title_keys
                ):
                    continue
                series_source = candidate.get("series_source") or {}
                excluded_template_terms.extend(
                    [
                        candidate.get("model_name"),
                        self._build_loop_model_title(candidate),
                        series_source.get("series_name")
                        if isinstance(series_source, dict)
                        else "",
                    ]
                )
        sit_mode_has_selling_points = self._is_sit_live_mode(form_data) and any(
            normalize_text(item.get("selling_point")) for item in group_plan
        )
        natural_paragraph_requirement = (
            "每份话术建议根据内容推进自然分为3-5个短段，在互动开场、核心讲解、福利或权益转换、行动收口等语义发生变化时换段。"
            "不要输出“互动”“卖点讲解”“福利”“权益”“逼单”等结构标题、编号或标签；避免整篇挤成一个大段，也不要每句话单独换行。"
            "内容较短或语义连续时可以适当减少段落，不强制固定段数。"
        )
        if sit_mode_has_selling_points and not normalize_text(model_context_override):
            model_context_override = self._build_model_context(
                form_data,
                model_item,
                goods_context=resolved_goods_context or "",
                suppress_model_specifics=False,
            )
        if has_xfz_goods_plan:
            group_plan_lines = [
                (
                    f"{index}. group_name={item['group_name']}；商品={item.get('goods_name') or item['group_name']}；"
                    f"商品ID={'、'.join(item.get('goods_ids') or []) or '无'}；"
                    f"商品类型={normalize_text(item.get('goods_type')) or '商品券'}；"
                    f"匹配车型={'、'.join(item.get('matched_model_titles') or []) or '无'}；"
                    f"第{item.get('copy_index') or 1}/{item.get('copies_per_goods') or 1}条"
                )
                for index, item in enumerate(group_plan, start=1)
            ]
            output_example = "\n\n".join(
                f"【第{index}份】\n【分组】{group_plan[index - 1]['group_name']}\n对应话术正文"
                for index in range(1, copy_total + 1)
            )
        elif sit_mode_has_selling_points:
            group_plan_lines = [
                (
                    f"{index}. group_name={item['group_name']}；"
                    f"绑定车型={item.get('model_title') or self._build_loop_model_title(model_item)}；"
                    f"绑定卖点={item['selling_point']}；"
                    f"必须覆盖政策={'；'.join(item.get('required_policies') or []) or '无'}"
                )
                for index, item in enumerate(group_plan, start=1)
            ]
            output_example = "\n\n".join(
                f"【第{index}份】\n【分组】{group_plan[index - 1]['group_name']}\n对应话术正文"
                for index in range(1, copy_total + 1)
            )
        else:
            group_plan_lines = []
            output_example = "\n\n".join(
                f"【第{index}份】\n对应话术正文" for index in range(1, copy_total + 1)
            )
        if is_xfz:
            if has_xfz_goods_plan and self._is_robot_walkthrough_mode(form_data):
                extra_requirement = (
                    f"这一次请一次性生成 {copy_total} 段独立可用的走播循环话术。"
                    "每段必须绑定下面规划中的一个商品，且正文必须围绕该商品权益、商品解析明确保留的有利规则和转化动作展开。"
                    "循环话术不介绍车系卖点、配置、价格或车系政策；通用券必须完整、忠实讲述商品原始适用车系字段，不得按已上传车系缩减。"
                    "每个商品至少一条独立话术；如果规划里同一个商品出现多次，也要围绕同一商品权益换不同互动起手、权益切入和转化收口。"
                    "不得自行补充预约、手机号一致、实名、限购、不可叠加、限定范围或短期有效等中性或不利规则。"
                    "每段开头必须输出【分组】行，分组名必须完全使用下面规划里的 group_name。"
                    "本次循环话术商品规划：\n"
                    + "\n".join(group_plan_lines)
                    + "\n"
                    "转化表达统一使用“点击屏幕下方黄色小房子图标”；也可直接说“点开商品链接”，但同一句只选一种，不要并列重复，"
                    "不要把“小房子”和这个、下面这个、听明白、值不值、福利、权益等词组合成口播句。"
                    f"请严格按以下格式输出：\n{output_example}"
                )
            elif has_xfz_goods_plan:
                extra_requirement = (
                    f"这一次请一次性生成 {copy_total} 段独立可用的循环话术。"
                    "坐播模式下按商品分组，一个商品只对应一个话术组；每个商品的具体话术数量必须严格遵循下面的商品规划。"
                    "每段通常以600-1000字为目标；商品适用范围或匹配车型卖点较多时，允许自然扩展至1200字左右。"
                    "商品事实、适用车系原始字段和各匹配车系卖点的完整性优先，不得为了卡字数删减必要信息，也不要无意义重复凑篇幅。"
                    "每段结构必须与XFZ走播点位话术一致：互动 + 商品讲解 + 匹配车系卖点 + 逼单；这里只是不绑定点位，也不得出现点位名称、触发词或镜头位置描述。"
                    "每段必须绑定下面规划中的一个商品，明确介绍该商品及其核心权益，正文重点讲商品权益、补贴/券价值、商品解析明确保留的有利规则、匹配车系卖点和转化动作。"
                    "通用券每段都必须完整、忠实讲述商品原始适用车系字段，不得按已上传车系缩减；卖点只可来自适用范围内实际匹配的上传车系。"
                    "如果匹配到多个上传车系，每段必须逐一讲到每个车系，每个车系至少讲一个属于该车系的卖点；优先使用不同卖点，没有不同卖点时允许讲各车系共有但由各自资料支持的卖点。"
                    "连续讲解多个车系时，至少一次通用券转化必须出现在首个车系卖点之后、最后一个车系卖点之前，用自然承接句引导后再继续下一车系，不能把所有转化都堆在开头和结尾。"
                    "非全系商品只可介绍该商品实际匹配车系的卖点；没有匹配车系资料或没有可用卖点时只介绍商品，禁止借用其他上传车系的名称、卖点、配置、价格或政策。"
                    "不得介绍车系资料中传入的优惠、补贴、金融、赠品等福利内容。"
                    "同一商品的多条话术要在互动起手、商品权益切入、卖点展开和转化收口上明显不同。"
                    "不得自行补充预约、手机号一致、实名、限购、不可叠加、限定范围或短期有效等中性或不利规则。"
                    "每段开头必须输出【分组】行，分组名必须完全使用下面规划里的 group_name。"
                    "本次循环话术商品规划：\n"
                    + "\n".join(group_plan_lines)
                    + "\n"
                    "转化表达统一使用“点击屏幕下方黄色小房子图标”；也可直接说“点开商品链接”，但同一句只选一种，不要并列重复，"
                    "不要把“小房子”作为商品名、权益名、句子主语或讲解对象。"
                    f"请严格按以下格式输出：\n{output_example}"
                )
            elif self._is_robot_walkthrough_mode(form_data):
                extra_requirement = (
                    f"这一次请一次性生成 {copy_total} 段独立可用的走播循环话术。"
                    "每段都必须围绕当前关联商品权益展开，重点讲权益介绍、商品解析明确保留的有利规则和转化，不要写成车型卖点讲解。"
                    "不得自行补充预约、手机号一致、实名、限购、不可叠加、限定范围或短期有效等中性或不利规则。"
                    f"请严格按以下格式输出：\n{output_example}"
                )
            else:
                extra_requirement = (
                    f"这一次请一次性生成 {copy_total} 段独立可用的循环话术。"
                    "每段都必须围绕当前关联商品权益展开，车辆只作展示背景。"
                    "重点讲权益介绍、商品解析明确保留的有利规则和转化，不要写成车型卖点讲解。"
                    "不得自行补充预约、手机号一致、实名、限购、不可叠加、限定范围或短期有效等中性或不利规则。"
                    f"请严格按以下格式输出：\n{output_example}"
                )
        else:
            if sit_mode_has_selling_points:
                extra_requirement = (
                    f"这一次请一次性生成 {copy_total} 段独立可用的循环话术。"
                    "几段之间在互动开场、卖点讲解、福利表达和行动引导上要明显不同。"
                    "仅在本次坐播循环话术中，每段必须绑定一个且只绑定一个车型卖点。"
                    "如果本次分组规划涉及多个车型，不同车型要按规划轮流出现；每段只允许绑定其中一台车型的一个卖点，禁止混讲多个车型，也禁止把A车型卖点写到B车型上。"
                    "每段开头必须输出【分组】行，分组名必须完全使用下面规划里的 group_name。"
                    "绑定卖点必须作为正文主线，用场景、数据或体验展开，不能只在分组名中出现，也不能一句带过。"
                    "分组规划中的“必须覆盖政策”是对应段落的硬性任务：正文必须逐项明确讲出全部分配项，并忠实保留政策名称、金额、单位、适用对象和条件；不能只在分组规划中出现，也不能用“有补贴”“有置换”等泛化说法代替。"
                    "某个车型的政策只能由绑定该车型的段落完成覆盖，其他车型段落讲过同类政策不能替代；没有分配政策的段落仍可按直播节奏自然重复已有政策。"
                    "每段通常选择两至三类福利：完成开场互动后先自然带出一项具体福利，充分展开绑定卖点后，再补充一至两项福利并引导用户行动；不要写成机械固定的三段式。"
                    "整批话术要轮换现金优惠、置换补贴、分期方案、贴息、试驾礼、订车礼等已有福利，尤其不要每段开头都固定使用同一项；重点福利允许重复，但切入位置、搭配和说法要有变化。"
                    "每次带出福利时优先聚焦最适合当前卖点的一项，不要刚互动完就连续念多项，也不要每段都罗列完整政策；个别段落为了总结或促单可以自然组合多项福利。"
                    "可以说“先给大家放个福利”等自然口语，但不得出现“再释放一个福利”“福利钩子”“福利点”“福利释放”“福利环节”“逼单环节”等书面化或内容编排用语。"
                    "本次循环话术分组规划：\n"
                    + "\n".join(group_plan_lines)
                    + f"\n请严格按以下格式输出：\n{output_example}"
                )
            else:
                extra_requirement = (
                    f"这一次请一次性生成 {copy_total} 段独立可用的循环话术。"
                    "几段之间在互动起手、福利切入和转化收口上要明显不同。"
                    "全部内容都不要提及具体车型，也不要讲具体卖点。"
                    f"请严格按以下格式输出：\n{output_example}"
                )
        if (
            is_xfz and self._is_robot_walkthrough_mode(form_data)
        ) or (
            not is_xfz and self._is_sit_live_mode(form_data)
        ):
            extra_requirement += "\n" + natural_paragraph_requirement
        mismatch_length_requirement = None
        if (
            has_xfz_goods_plan
            and has_unmatched_xfz_goods
            and self._is_robot_walkthrough_mode(form_data)
        ):
            mismatch_length_requirement = (
                "篇幅要求：规划中“匹配车型=无”的分组，每条建议控制在180-350字且不设最低字数；"
                "商品信息较少时可以更短。存在明确匹配车型的分组可根据商品和卖点内容自然展开。"
            )
            extra_requirement += (
                "\n对于规划中“匹配车型=无”的商品，允许调整并简化原定结构，不要求凑齐互动、车型介绍、"
                "卖点讲解、福利政策等环节；只保留商品核心权益、商品解析明确保留的有利规则和一次自然转化即可。"
                "不得使用其他车型的名称、卖点、优惠、补贴、金融、质保或其他政策，"
                "也不得为了达到字数扩写、重复规则、补充未提供的内容或用泛化内容强行填充篇幅。"
            )
        elif has_xfz_goods_plan and has_unmatched_xfz_goods:
            extra_requirement += (
                "\n对于规划中“匹配车型=无”的商品，坐播每条仍以600-1000字为常规目标，必要时允许自然扩展至1200字左右，但只介绍当前商品的核心权益、"
                "商品解析明确保留的有利规则、互动和转化；不得使用其他车型的名称、卖点、配置、价格或政策，"
                "也不得编造商品或车型信息。"
            )
        if (
            has_xfz_goods_plan
            and has_matched_xfz_goods
            and self._is_robot_walkthrough_mode(form_data)
        ):
            extra_requirement += (
                "\n对于规划中已标注匹配车型的商品，循环话术不得展开对应车型卖点。"
                "通用券可以使用【商品分组资料】中的车系名称说明适用范围；单车券只围绕商品本身讲解。"
                "不得介绍车系资料中传入的优惠、补贴、金融、赠品等福利内容，也不得跨商品借用车型资料。"
            )
        if normalize_text(model_context_override):
            requirement_parts = [
                mismatch_length_requirement
                or self._build_script_length_requirement(
                    form_data,
                    script_type="循环话术",
                ),
                self._build_conversion_requirement(form_data, script_type="循环话术"),
                self._build_goods_non_stacking_requirement(resolved_goods_context),
                extra_requirement.strip(),
            ]
            requirement = "\n".join(
                part for part in requirement_parts if normalize_text(part)
            )
            source_sections = ["话术类型：循环话术"]
            if requirement:
                source_sections.append(f"生成要求：{requirement}")
            source_sections.append(f"车型资料：\n{normalize_text(model_context_override)}")
            source_text = "\n\n".join(source_sections)
        else:
            source_text = self._build_generation_input(
                form_data,
                model_item,
                script_type="循环话术",
                extra_requirement=extra_requirement,
                goods_context=resolved_goods_context,
                suppress_model_context=suppress_model_context,
                length_requirement_override=mismatch_length_requirement,
            )
        designed = await self._design_script_with_retry(
            request_context,
            form_data,
            module_key="looping",
            stage="looping_llm_request",
            text=source_text,
            script_type="循环话术",
            live_conversion=form_data.get("live_conversion", ""),
            loop_prompt_name="LOOP_PROMPT_BATCH",
            trace_collector=request_context.setdefault("template_trace", {}).setdefault(
                "script_generation", []
            ),
            metadata_extra={
                "module_key": "looping",
                "model_title": _build_model_title(model_item),
                "copy_total": copy_total,
                "group_plan": group_plan,
                "template_variant_index": template_variant_index,
            },
            excluded_template_terms=merge_unique_items(excluded_template_terms)
            if has_xfz_goods_plan
            else None,
            design_model=design_model,
        )
        self._set_runtime_trace(
            request_context,
            current_module="looping",
            current_stage="looping_parse_response",
        )
        parsed_scripts = self._split_batched_loop_scripts(
            normalize_text(designed),
            copy_total,
            group_plan,
        )
        if not parsed_scripts:
            error = ValueError("循环话术批量生成结果未按指定格式返回")
            self._mark_failure(
                request_context,
                module="looping",
                stage="looping_parse_response",
                exc=error,
            )
            raise error
        return parsed_scripts

    @staticmethod
    def _split_loop_group_plan_for_parallel_batches(
        group_plan: List[Dict[str, Any]],
    ) -> List[List[Dict[str, Any]]]:
        if len(group_plan) < 2:
            return [list(group_plan)] if group_plan else []
        typed_batches: Dict[str, List[Dict[str, Any]]] = {}
        for item in group_plan:
            goods_type = normalize_text(item.get("goods_type")) or "商品券"
            match_status = normalize_text(item.get("model_match_status"))
            batch_key = f"{goods_type}:unmatched" if match_status == "unmatched" else goods_type
            typed_batches.setdefault(batch_key, []).append(item)
        if len(typed_batches) > 1:
            return list(typed_batches.values())
        first_batch_size = (len(group_plan) + 1) // 2
        return [
            list(group_plan[:first_batch_size]),
            list(group_plan[first_batch_size:]),
        ]

    async def _generate_loop_script_batches_parallel(
        self,
        request_context: Dict[str, Any],
        form_data: Dict[str, Any],
        model_item: Dict[str, Any],
        *,
        group_plan: List[Dict[str, Any]],
        goods_context_override: str | None = None,
        model_context_override: str | None = None,
    ) -> List[Dict[str, str]]:
        batch_plans = self._split_loop_group_plan_for_parallel_batches(group_plan)
        if not batch_plans:
            return []
        batch_results = await asyncio.gather(
            *[
                self._generate_loop_script_batch(
                    request_context,
                    form_data,
                    model_item,
                    copy_total=len(batch_plan),
                    goods_context_override=goods_context_override,
                    group_plan_override=batch_plan,
                    model_context_override=model_context_override,
                )
                for batch_plan in batch_plans
            ],
            return_exceptions=True,
        )
        for result in batch_results:
            if isinstance(result, BaseException):
                raise result
        ordered_results: Dict[int, Dict[str, str]] = {}
        remaining_indexes = list(range(len(group_plan)))
        for batch_plan, result in zip(batch_plans, batch_results):
            if not isinstance(result, list):
                continue
            batch_indexes: List[int] = []
            for plan_item in batch_plan:
                matched_index = next(
                    (
                        index
                        for index in remaining_indexes
                        if group_plan[index] is plan_item
                    ),
                    None,
                )
                if matched_index is None:
                    matched_index = next(
                        index
                        for index in remaining_indexes
                        if group_plan[index] == plan_item
                    )
                remaining_indexes.remove(matched_index)
                batch_indexes.append(matched_index)
            for index, item in zip(batch_indexes, result):
                ordered_results[index] = item
        return [ordered_results[index] for index in sorted(ordered_results)]

    async def _generate_loop_scripts_sequentially(
        self,
        request_context: Dict[str, Any],
        form_data: Dict[str, Any],
        model_item: Dict[str, Any],
        *,
        group_plan: List[Dict[str, Any]],
        goods_context_override: str | None = None,
        model_context_override: str | None = None,
    ) -> List[Dict[str, str]]:
        results: List[Dict[str, str]] = []
        for template_variant_index, plan_item in enumerate(group_plan):
            generated = await self._generate_loop_script_batch(
                request_context,
                form_data,
                model_item,
                copy_total=1,
                goods_context_override=goods_context_override,
                group_plan_override=[plan_item],
                model_context_override=model_context_override,
                design_model=SINGLE_ITEM_SCRIPT_MODEL,
                template_variant_index=template_variant_index,
            )
            if len(generated) != 1:
                raise ValueError(
                    f"循环话术第{template_variant_index + 1}次单条请求应返回1条，"
                    f"实际返回{len(generated)}条"
                )
            results.extend(generated)
        return results

    async def _generate_location_script_batch(
        self,
        request_context: Dict[str, Any],
        form_data: Dict[str, Any],
        model_item: Dict[str, Any],
        *,
        point_name: str,
        location_points: List[str] | None = None,
        point_trigger_words: List[str] | None = None,
        copy_total: int,
        goods_context_override: str | None = None,
        suppress_model_specifics: bool = False,
        suppress_model_context: bool = False,
        additional_policies: List[str] | None = None,
        additional_policy_copy_count: int = 0,
        design_model: str | None = None,
        template_variant_index: int | None = None,
    ) -> List[str]:
        output_example = "\n\n".join(
            f"【第{index}份】\n对应话术正文" for index in range(1, copy_total + 1)
        )
        if self._is_xfz_conversion(form_data):
            extra_requirement = (
                f"这一次请一次性生成 {copy_total} 段独立可用的点位话术。"
                "每段通常以600-1000字为目标；商品适用范围或匹配车型卖点较多时，允许自然扩展至1200字左右。"
                "商品事实、适用车系原始字段和各匹配车系卖点的完整性优先，不得为了卡字数删减必要信息，也不要无意义重复凑篇幅。"
                "几段之间在互动起手、商品价值切入和转化表达上要明显不同。"
                "每段都必须明确介绍当前点位绑定的商品及其核心权益，不能只讲车辆、点位或泛化活动，也不能遗漏商品；车辆只作展示背景。"
                "点位名称和触发词只作展示场景与触发辅助，不用于判断商品适用车型；即使点位名称与汽车无关，也必须围绕已绑定商品正常生成。"
                "通用券每段都必须完整、忠实讲述商品原始适用车系字段，不得按已上传车系缩减；卖点只可来自范围内已匹配的上传车系。"
                "如果匹配到多个上传车系，每段必须逐一讲到每个车系，每个车系至少讲一个属于该车系的卖点；优先使用不同卖点，没有不同卖点时允许讲各车系共有但由各自资料支持的卖点。"
                "连续讲解多个车系时，至少一次通用券转化必须出现在首个车系卖点之后、最后一个车系卖点之前；用一句自然承接引导点击后再切换到下一车系，不能把所有转化都堆在开头和结尾。"
                "非全系商品只要明确匹配到已上传车系资料且当前输入提供了匹配车系卖点，每段就必须自然介绍该匹配车系卖点；不得介绍车系资料中传入的优惠、补贴、金融、赠品等福利内容。没有匹配车系资料或没有可用匹配卖点时必须只介绍商品，禁止借用其他已上传车系的名称、卖点、配置、价格和政策。"
                "不得自行补充预约、手机号一致、实名、限购、不可叠加、限定车型/门店/区域或短期有效等中性或不利规则。"
                "转化表达统一使用“点击屏幕下方黄色小房子图标”；也可直接说“点开商品链接”，但同一句只选一种，不要并列重复，"
                "不要把“小房子”和这个、下面这个、听明白、值不值、福利、权益等词组合成口播句。"
                f"请严格按以下格式输出：\n{output_example}"
            )
        else:
            extra_requirement = (
                f"这一次请一次性生成 {copy_total} 段独立可用的点位话术。"
                "几段之间在互动起手、痛点切入、福利切入和转化表达上要明显不同。"
                f"请严格按以下格式输出：\n{output_example}"
            )
            normalized_additional_policies = merge_unique_items(
                additional_policies or []
            )
            required_policy_copies = min(
                max(0, int(additional_policy_copy_count)),
                copy_total,
            )
            if normalized_additional_policies and required_policy_copies:
                extra_requirement += (
                    f"\n内部内容分配（仅供写作规划，禁止在正文中转述）：从本批 {copy_total} 段话术中选择 "
                    f"{required_policy_copies} 段，将以下当前车系补充权益自然融入福利、售后或转化内容："
                    + "；".join(normalized_additional_policies)
                    + "。入选话术需保留其中的具体权益事实，其他话术不再使用上述补充权益。"
                    "正文必须直接陈述用户能获得的具体优惠、服务或金融权益，"
                    "不得说明写作任务、覆盖数量、段落安排或信息是否完整，"
                    "也不要用空泛指代作为政策内容的引子。"
                )
        resolved_location_goods_context = (
            goods_context_override
            if goods_context_override is not None
            else self._resolve_goods_context(
                request_context,
                model_item,
                point_name=point_name,
            )
        )
        source_text = self._build_generation_input(
            form_data,
            model_item,
            script_type="点位话术",
            point_name=point_name,
            location_points=location_points,
            point_trigger_words=point_trigger_words,
            extra_requirement=extra_requirement,
            goods_context=resolved_location_goods_context,
            suppress_model_specifics=suppress_model_specifics,
            suppress_model_context=suppress_model_context,
        )
        designed = await self._design_script_with_retry(
            request_context,
            form_data,
            module_key="location",
            stage="location_llm_request",
            text=source_text,
            script_type="点位话术",
            live_conversion=form_data.get("live_conversion", ""),
            trace_collector=request_context.setdefault("template_trace", {}).setdefault(
                "script_generation", []
            ),
            metadata_extra={
                "module_key": "location",
                "model_title": _build_model_title(model_item),
                "point_name": point_name,
                "location_points": list(location_points or []),
                "point_trigger_words": list(point_trigger_words or []),
                "copy_total": copy_total,
                "additional_policies": list(additional_policies or []),
                "additional_policy_copy_count": additional_policy_copy_count,
                "template_variant_index": template_variant_index,
            },
            design_model=design_model,
        )
        self._set_runtime_trace(
            request_context,
            current_module="location",
            current_stage="location_parse_response",
        )
        parsed_scripts = self._split_batched_scripts(
            normalize_text(designed),
            copy_total,
        )
        if not parsed_scripts:
            error = ValueError("点位话术批量生成结果未按指定格式返回")
            self._mark_failure(
                request_context,
                module="location",
                stage="location_parse_response",
                exc=error,
            )
            raise error
        return parsed_scripts

    async def _generate_location_scripts_sequentially(
        self,
        request_context: Dict[str, Any],
        form_data: Dict[str, Any],
        model_item: Dict[str, Any],
        *,
        point_name: str,
        copy_total: int,
        template_index_start: int,
        additional_policy_copy_count: int = 0,
        **generation_kwargs: Any,
    ) -> List[str]:
        results: List[str] = []
        for copy_index in range(copy_total):
            generated = await self._generate_location_script_batch(
                request_context,
                form_data,
                model_item,
                point_name=point_name,
                copy_total=1,
                additional_policy_copy_count=(
                    1 if copy_index < additional_policy_copy_count else 0
                ),
                design_model=SINGLE_ITEM_SCRIPT_MODEL,
                template_variant_index=template_index_start + copy_index,
                **generation_kwargs,
            )
            if len(generated) != 1:
                raise ValueError(
                    f"点位“{point_name}”第{copy_index + 1}次单条请求应返回1条，"
                    f"实际返回{len(generated)}条"
                )
            results.extend(generated)
        return results

    async def _generate_scripts(
        self,
        request_context: Dict[str, Any],
        form_data: Dict[str, Any],
        *,
        module_keys: List[str],
        progress_callback: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
        cancel_checker: Optional[Callable[[], Awaitable[bool]]] = None,
        include_diagnostics: bool = False,
    ) -> tuple[Dict[str, str], Dict[str, Any]]:
        """生成指定模块，并在每个模块完成后上报进度。"""

        selected_keys = set(module_keys)
        result_modules: Dict[str, str] = {}
        result_meta: Dict[str, Any] = {}
        completed_modules: List[str] = []

        valid_models = [
            normalize_model_card(item)
            for item in (form_data.get("models_data") or [])
            if item.get("model_name") or item.get("model_variant")
        ]
        location_models = [
            item
            for item in valid_models
            if any(
                isinstance(point, dict) and normalize_text(point.get("name"))
                for point in (item.get("locations") or [])
            )
        ]
        if "location" in selected_keys and location_models:
            location_models = await self._prepare_location_models(
                request_context,
                form_data,
                location_models,
                cancel_checker=cancel_checker,
            )

        if "opening" in selected_keys and valid_models:
            self._set_runtime_trace(
                request_context,
                current_module="opening",
                current_stage="generate_opening",
                failure=None,
            )
            await self._check_cancelled(cancel_checker)
            designed = await self._generate_single_script(
                request_context,
                form_data,
                valid_models[0],
                script_type="开场话术",
            )
            result_modules["opening"] = designed
            completed_modules.append("opening")
            await self._emit_progress(
                request_context,
                module_keys,
                result_modules,
                result_meta,
                completed_modules,
                progress_callback,
                current_module="opening",
                include_diagnostics=include_diagnostics,
            )

        if "transition" in selected_keys and valid_models:
            self._set_runtime_trace(
                request_context,
                current_module="transition",
                current_stage="generate_transition",
                failure=None,
            )
            await self._check_cancelled(cancel_checker)
            transition_scripts = await self._generate_transition_scripts(
                request_context,
                form_data,
                valid_models[0],
            )
            result_modules["transition"] = "\n\n".join(
                f"【第{index}份】\n{content}"
                for index, content in enumerate(transition_scripts, start=1)
            )
            result_meta["transition"] = {
                "items": [{"content": content} for content in transition_scripts]
            }
            completed_modules.append("transition")
            await self._emit_progress(
                request_context,
                module_keys,
                result_modules,
                result_meta,
                completed_modules,
                progress_callback,
                current_module="transition",
                include_diagnostics=include_diagnostics,
            )

        if "ending" in selected_keys and valid_models:
            self._set_runtime_trace(
                request_context,
                current_module="ending",
                current_stage="generate_ending",
                failure=None,
            )
            await self._check_cancelled(cancel_checker)
            designed = await self._generate_single_script(
                request_context,
                form_data,
                valid_models[0],
                script_type="下播话术",
            )
            result_modules["ending"] = designed
            completed_modules.append("ending")
            await self._emit_progress(
                request_context,
                module_keys,
                result_modules,
                result_meta,
                completed_modules,
                progress_callback,
                current_module="ending",
                include_diagnostics=include_diagnostics,
            )

        if "looping" in selected_keys:
            self._set_runtime_trace(
                request_context,
                current_module="looping",
                current_stage="prepare_looping",
                failure=None,
            )
            loop_blocks: List[str] = []
            loop_meta: List[Dict[str, Any]] = []
            loop_models = valid_models
            common_goods_context_override: str | None = None
            xfz_loop_group_plan: List[Dict[str, Any]] = []
            loop_group_plan_override: List[Dict[str, Any]] = []
            loop_model_context_override = ""
            if self._is_xfz_conversion(form_data):
                total_loop_copy_count = self._resolve_loop_copy_total(form_data)
                xfz_loop_group_plan = self._build_xfz_loop_group_plan(
                    request_context,
                    form_data,
                    copy_total=total_loop_copy_count,
                )
            if self._is_xfz_conversion(form_data) and xfz_loop_group_plan and valid_models:
                loop_models = valid_models[:1]
                common_goods_context_override = "\n\n".join(
                    merge_unique_items(
                        [
                            normalize_text(item.get("goods_context"))
                            for item in xfz_loop_group_plan
                            if normalize_text(item.get("goods_context"))
                        ]
                    )
                )
                total_loop_copy_count = len(xfz_loop_group_plan)
                request_context["loop_group_bindings"] = self._build_loop_group_bindings(
                    request_context,
                    xfz_loop_group_plan,
                )
            else:
                if (
                    self._is_xfz_conversion(form_data)
                    and self._is_robot_walkthrough_mode(form_data)
                    and valid_models
                ):
                    loop_models = valid_models[:1]
                total_loop_copy_count = self._resolve_loop_copy_total(form_data)
                (
                    loop_group_plan_override,
                    loop_model_context_override,
                ) = self._build_multi_model_loop_group_plan(
                    request_context,
                    form_data,
                    loop_models,
                    copy_total=total_loop_copy_count,
                )
                if loop_group_plan_override:
                    request_context["loop_group_bindings"] = self._build_loop_group_bindings(
                        request_context,
                        loop_group_plan_override,
                    )
            if loop_models:
                await self._check_cancelled(cancel_checker)
                loop_model = loop_models[0]
                if (
                    self._is_robot_walkthrough_mode(form_data)
                    and normalize_text(form_data.get("live_conversion")).lower()
                    in {"小风车", "xfc"}
                ):
                    loop_model = {
                        **loop_model,
                        "welfare_policies": self._resolve_xfc_walk_shared_welfare_policies(
                            valid_models,
                        ),
                    }
                fallback_group_plan = list(xfz_loop_group_plan or loop_group_plan_override) or (
                    self._build_loop_group_plan(
                        form_data,
                        loop_model,
                        total_loop_copy_count,
                        goods_context=common_goods_context_override
                        if common_goods_context_override is not None
                        else self._resolve_goods_context(request_context, loop_model),
                    )
                )
                loop_generation_method = (
                    self._generate_loop_scripts_sequentially
                    if bool(
                        getattr(self, "use_single_item_script_generation", False)
                    )
                    else self._generate_loop_script_batches_parallel
                )
                batched_scripts = await loop_generation_method(
                    request_context,
                    form_data,
                    loop_model,
                    group_plan=fallback_group_plan,
                    goods_context_override=common_goods_context_override,
                    model_context_override=loop_model_context_override
                    if loop_group_plan_override
                    else None,
                )
                for index, item in enumerate(batched_scripts):
                    plan_item = (
                        fallback_group_plan[index]
                        if index < len(fallback_group_plan)
                        else {}
                    )
                    if isinstance(item, dict):
                        loop_group_name = (
                            normalize_text(item.get("group_name"))
                            or WALKTHROUGH_LOOP_GROUP_NAME
                        )
                        designed = normalize_text(item.get("content"))
                    else:
                        loop_group_name = (
                            normalize_text((fallback_group_plan[index] or {}).get("group_name"))
                            or WALKTHROUGH_LOOP_GROUP_NAME
                        )
                        designed = normalize_text(item)
                    output_binding = self._resolve_loop_plan_binding(
                        request_context,
                        plan_item if isinstance(plan_item, dict) else {},
                    )
                    loop_blocks.append(f"【车型】{loop_group_name}\n{designed}")
                    loop_meta.append(
                        {
                            "group_name": loop_group_name,
                            "subject_ids": []
                            if (
                                self._is_xfz_conversion(form_data)
                                or (
                                    self._is_robot_walkthrough_mode(form_data)
                                    and normalize_text(form_data.get("live_conversion")).lower()
                                    in {"小风车", "xfc"}
                                )
                            )
                            else output_binding["subject_ids"],
                            "goods": output_binding["goods"],
                            "goods_ids": output_binding["goods_ids"],
                        }
                    )
                result_modules["looping"] = "\n\n".join(loop_blocks).strip()
                result_meta["looping"] = {"items": loop_meta}
                await self._emit_progress(
                    request_context,
                    module_keys,
                    result_modules,
                    result_meta,
                    completed_modules,
                    progress_callback,
                    current_module="looping",
                    include_diagnostics=include_diagnostics,
                )
            if loop_blocks:
                if "looping" not in completed_modules:
                    completed_modules.append("looping")
                await self._emit_progress(
                    request_context,
                    module_keys,
                    result_modules,
                    result_meta,
                    completed_modules,
                    progress_callback,
                    current_module="looping",
                    include_diagnostics=include_diagnostics,
                )

        if "location" in selected_keys:
            self._set_runtime_trace(
                request_context,
                current_module="location",
                current_stage="generate_location",
                failure=None,
            )
            location_blocks: List[str] = []
            location_meta: List[Dict[str, Any]] = []
            xfz_walk_location_goods_seen: set[tuple[str, str]] = set()
            location_tasks: List[Dict[str, Any]] = []
            for model_item in location_models:
                for point in model_item.get("locations") or []:
                    point_name = normalize_text(point.get("name"))
                    if not point_name:
                        continue
                    trigger_words = _normalize_location_trigger_words(
                        point.get("trigger_word") or []
                    )
                    matched_points = merge_unique_items(point.get("matched_selling_points") or [])
                    car_model = _build_model_title(model_item)
                    output_binding = self._resolve_location_output_binding(
                        request_context,
                        car_model=car_model,
                        point_name=point_name,
                    )
                    requested_location_copy_count = self._resolve_location_copy_count(
                        form_data,
                        point_name=point_name,
                        matched_selling_points=matched_points,
                        requested_count=point.get("script_count"),
                    )
                    xfz_location_goods_plan = (
                        self._build_xfz_location_goods_plan(
                            request_context,
                            output_binding,
                            car_model=car_model,
                        )
                        if self._is_xfz_conversion(form_data)
                        and self._is_robot_walkthrough_mode(form_data)
                        else []
                    )
                    if xfz_location_goods_plan:
                        goods_copy_counts = allocate_round_robin_counts(
                            requested_location_copy_count,
                            len(xfz_location_goods_plan),
                        )
                        for goods_plan, goods_copy_count in zip(
                            xfz_location_goods_plan,
                            goods_copy_counts,
                        ):
                            goods_ids = merge_unique_items(goods_plan.get("goods_ids") or [])
                            binding_identity = normalize_text(output_binding.get("id")) or (
                                f"{car_model}|{point_name}"
                            )
                            dedupe_key = (binding_identity, "|".join(goods_ids))
                            if dedupe_key in xfz_walk_location_goods_seen:
                                continue
                            xfz_walk_location_goods_seen.add(dedupe_key)
                            generation_model_item = (
                                goods_plan.get("model_item")
                                if isinstance(goods_plan.get("model_item"), dict)
                                else model_item
                            )
                            generation_selling_points = merge_unique_items(
                                goods_plan.get("model_selling_points") or []
                            )
                            location_tasks.append(
                                {
                                    "model_item": generation_model_item,
                                    "point_name": point_name,
                                    "trigger_words": trigger_words,
                                    "location_points": generation_selling_points,
                                    "car_model": car_model,
                                    "output_binding": output_binding,
                                    "goods_plan": goods_plan,
                                    "base_count": goods_copy_count,
                                }
                            )
                    elif self._is_xfz_conversion(form_data):
                        # 小房子点位话术只有在明确绑定商品时才有业务意义。
                        continue
                    else:
                        location_tasks.append(
                            {
                                "model_item": model_item,
                                "point_name": point_name,
                                "trigger_words": trigger_words,
                                "location_points": matched_points,
                                "car_model": car_model,
                                "output_binding": output_binding,
                                "goods_plan": None,
                                "base_count": requested_location_copy_count,
                            }
                        )

            should_apply_location_minimum = not self._is_robot_walkthrough_mode(
                form_data
            ) and (
                self._is_xfz_conversion(form_data)
                or normalize_text(form_data.get("live_conversion")).lower()
                in {"小风车", "xfc"}
            )
            location_copy_counts = (
                self._allocate_location_copy_counts(location_tasks, minimum_total=20)
                if should_apply_location_minimum
                else [int(task["base_count"]) for task in location_tasks]
            )
            is_xfc = normalize_text(form_data.get("live_conversion")).lower() in {
                "小风车",
                "xfc",
            }
            additional_policy_copy_counts = (
                self._allocate_location_additional_policy_counts(
                    location_tasks,
                    location_copy_counts,
                )
                if is_xfc
                else [0 for _ in location_tasks]
            )
            location_template_index = 0
            for task, location_copy_total, additional_policy_copy_count in zip(
                location_tasks,
                location_copy_counts,
                additional_policy_copy_counts,
            ):
                await self._check_cancelled(cancel_checker)
                goods_plan = task.get("goods_plan")
                generation_kwargs: Dict[str, Any] = {}
                if isinstance(goods_plan, dict):
                    allow_model_context = bool(goods_plan.get("allow_model_context"))
                    generation_kwargs = {
                        "goods_context_override": normalize_text(
                            goods_plan.get("goods_context")
                        ),
                        "suppress_model_specifics": not allow_model_context,
                        "suppress_model_context": bool(
                            goods_plan.get("suppress_base_model_context")
                        )
                        or not allow_model_context,
                    }
                if is_xfc:
                    generation_kwargs.update(
                        {
                            "additional_policies": self._series_additional_policies(
                                task["model_item"]
                            ),
                            "additional_policy_copy_count": additional_policy_copy_count,
                        }
                    )
                if bool(getattr(self, "use_single_item_script_generation", False)):
                    single_item_kwargs = dict(generation_kwargs)
                    single_item_policy_count = int(
                        single_item_kwargs.pop("additional_policy_copy_count", 0) or 0
                    )
                    batched_scripts = await self._generate_location_scripts_sequentially(
                        request_context,
                        form_data,
                        task["model_item"],
                        point_name=task["point_name"],
                        location_points=task["location_points"],
                        point_trigger_words=task["trigger_words"],
                        copy_total=location_copy_total,
                        template_index_start=location_template_index,
                        additional_policy_copy_count=single_item_policy_count,
                        **single_item_kwargs,
                    )
                    location_template_index += location_copy_total
                else:
                    batched_scripts = await self._generate_location_script_batch(
                        request_context,
                        form_data,
                        task["model_item"],
                        point_name=task["point_name"],
                        location_points=task["location_points"],
                        point_trigger_words=task["trigger_words"],
                        copy_total=location_copy_total,
                        **generation_kwargs,
                    )
                for designed in batched_scripts:
                    location_blocks.append(
                        f"【车型】{task['car_model']}\n【点位】{task['point_name']}\n{designed}"
                    )
                    if isinstance(goods_plan, dict):
                        allow_model_context = bool(goods_plan.get("allow_model_context"))
                        location_meta.append(
                            {
                                "point_name": task["point_name"],
                                "car_model": normalize_text(
                                    goods_plan.get("output_car_model")
                                ),
                                "trigger_words": task["trigger_words"],
                                "matched_selling_points": task["location_points"]
                                if allow_model_context
                                else [],
                                "subject_ids": [],
                                "goods": goods_plan["goods"],
                                "goods_ids": merge_unique_items(
                                    goods_plan.get("goods_ids") or []
                                ),
                            }
                        )
                    else:
                        output_binding = task["output_binding"]
                        location_meta.append(
                            {
                                "point_name": task["point_name"],
                                "trigger_words": task["trigger_words"],
                                "matched_selling_points": task["location_points"],
                                "subject_ids": output_binding["subject_ids"],
                                "goods": output_binding["goods"],
                                "goods_ids": output_binding["goods_ids"],
                            }
                        )
                result_modules["location"] = "\n\n".join(location_blocks).strip()
                result_meta["location"] = {"items": location_meta}
                await self._emit_progress(
                    request_context,
                    module_keys,
                    result_modules,
                    result_meta,
                    completed_modules,
                    progress_callback,
                    current_module="location",
                    include_diagnostics=include_diagnostics,
                )
            if location_blocks:
                if "location" not in completed_modules:
                    completed_modules.append("location")
                await self._emit_progress(
                    request_context,
                    module_keys,
                    result_modules,
                    result_meta,
                    completed_modules,
                    progress_callback,
                    current_module="location",
                    include_diagnostics=include_diagnostics,
                )

        return result_modules, result_meta

    @observe(name="script_generate")
    async def generate(
        self,
        payload: Mapping[str, Any],
        *,
        progress_callback: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
        cancel_checker: Optional[Callable[[], Awaitable[bool]]] = None,
        include_diagnostics: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """为单次请求生成公共响应。

        准备顺序具有业务含义：商品分析可补充车型事实，政策筛选为承接语提供输入，
        卖点准备则为循环话术和点位话术规划提供输入。
        """

        request_context = self.build_request_context(payload)
        module_keys = resolve_module_keys(payload)
        should_include_diagnostics = (
            bool(payload.get("include_diagnostics") or payload.get("debug"))
            if include_diagnostics is None
            else include_diagnostics
        )
        try:
            await self._check_cancelled(cancel_checker)
            self._set_runtime_trace(request_context, current_stage="prepare_goods_contexts")
            await self._prepare_goods_contexts(request_context)
            await self._check_cancelled(cancel_checker)
            if "transition" in module_keys:
                self._set_runtime_trace(
                    request_context,
                    current_stage="prepare_transition_welfare_policies",
                )
                await self._prepare_transition_welfare_policies(request_context)
                await self._check_cancelled(cancel_checker)
            self._set_runtime_trace(
                request_context,
                current_stage="prepare_series_selling_points",
            )
            await self._prepare_series_selling_points(request_context)
            await self._check_cancelled(cancel_checker)
            self._set_runtime_trace(request_context, module_keys=module_keys)
            self._set_runtime_trace(request_context, current_stage="validate_request")
            self.validate_request(request_context, module_keys=module_keys)

            final_modules, module_meta = await self._generate_scripts(
                request_context,
                request_context["form_data"],
                module_keys=module_keys,
                progress_callback=progress_callback,
                cancel_checker=cancel_checker,
                include_diagnostics=should_include_diagnostics,
            )

            output_data: Dict[str, Any] = OrderedDict()
            for module_key in module_keys:
                if module_key not in final_modules:
                    continue
                output_data[module_key] = format_module_result(
                    module_key=module_key,
                    content=final_modules[module_key],
                    meta=module_meta.get(module_key) or {},
                    request_context=request_context,
                )

            self._set_runtime_trace(
                request_context,
                current_module="",
                current_stage="generate_complete",
            )
            result = {
                "task_id": request_context["task_id"],
                "data": output_data,
            }
            if should_include_diagnostics:
                result["diagnostics"] = self._build_diagnostics(request_context)
            return result
        except Exception as exc:
            runtime_trace = request_context.setdefault("runtime_trace", {})
            if runtime_trace.get("failure") is None:
                self._mark_failure(
                    request_context,
                    module=str(runtime_trace.get("current_module") or ""),
                    stage=str(runtime_trace.get("current_stage") or "generate"),
                    exc=exc,
                )
            try:
                setattr(
                    exc,
                    "script_generation_diagnostics",
                    self._build_diagnostics(request_context),
                )
            except Exception:
                pass
            raise
