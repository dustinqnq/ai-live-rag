from __future__ import annotations

"""行业共享的 prompt 渲染公共层。

本模块只负责把缓存中的结构化营销资产渲染进 prompt 模板：
1. 回复策略知识库（compressed.json）
2. 核心卖点（sell_point.json / 兼容别名）
3. 留资钩子（capital_retention_hook.json / 兼容别名）
4. strict QA（strict_qa.json）

各行业的 prompt 文件可直接复用这里的渲染结果，再在各自本地模板里拼出
口播 / 其它子链路的差异部分。
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from common.service.prompt_module_service import (
    fetch_merged_prompt_by_codes,
    fetch_merged_prompt_by_codes_async,
    get_prompt_source_mode,
)
from common.utils.cache_compat import (
    load_capital_retention_hook_doc_compat,
    load_generic_capital_retention_hook_doc_compat,
    load_generic_sell_point_doc_compat,
    load_sell_point_doc_compat,
)
from common.utils.cache_file_cache import load_cache_json

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UnifiedPromptAgentConfig:
    industry_name: str
    default_remote_prompt_codes: tuple[str, ...]
    local_prompt_getter: Callable[[], str]
    sell_point_dimensions: tuple[str, ...]
    hook_category_order: tuple[str, ...]


def _to_str(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _load_optional_doc(path: Path) -> Dict[str, Any]:
    try:
        data = load_cache_json(path)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _format_qa_items(qa: List[Dict[str, Any]]) -> str:
    if not qa:
        return "无"
    lines: List[str] = []
    for idx, item in enumerate(qa, 1):
        if not isinstance(item, dict):
            continue
        question = _to_str(item.get("question"))
        answer = _to_str(item.get("answer"))
        lines.append(f"{idx}. 问: {question}\n答: {answer}")
    return "\n\n".join(lines) if lines else "无"


def _format_strict_qa_items(strict_qa: List[Dict[str, Any]]) -> str:
    if not strict_qa:
        return "无"
    lines: List[str] = []
    for idx, item in enumerate(strict_qa, 1):
        if not isinstance(item, dict):
            continue
        lines.append(
            f"{idx}. id: {_to_str(item.get('id'))}\n"
            f"问题: {_to_str(item.get('question'))}\n"
            f"答案: {_to_str(item.get('answer'))}"
        )
    return "\n\n".join(lines) if lines else "无"


def _format_fallback_items(fallback_answers: List[Any]) -> str:
    if not fallback_answers:
        return "无"
    lines: List[str] = []
    for idx, item in enumerate(fallback_answers, 1):
        if isinstance(item, dict):
            content = _to_str(item.get("content"))
        else:
            content = _to_str(item)
        lines.append(f"{idx}. content: {content}")
    return "\n\n".join(lines) if lines else "无"


def _format_loop_dialogues(dialogues_flattened: List[Any]) -> str:
    if not dialogues_flattened:
        return "无"
    lines: List[str] = []
    for idx, item in enumerate(dialogues_flattened, 1):
        text = _to_str(item)
        if text:
            lines.append(f"[{idx}] {text}")
    return "\n".join(lines) if lines else "无"


def _extract_core_sell_points(sell_point_doc: Dict[str, Any], *, dimensions: Sequence[str]) -> Dict[str, Any]:
    result_raw = sell_point_doc.get("result")
    if isinstance(result_raw, dict):
        if any(dim in result_raw for dim in dimensions):
            result: Dict[str, List[str]] = {dim: [] for dim in dimensions}
            for dim in dimensions:
                values = result_raw.get(dim)
                if isinstance(values, list):
                    for item in values:
                        text = _to_str(item)
                        if text and text not in result[dim]:
                            result[dim].append(text)
                    continue
                if isinstance(values, dict):
                    for _, sub_values in values.items():
                        if not isinstance(sub_values, list):
                            continue
                        for item in sub_values:
                            text = _to_str(item)
                            if text and text not in result[dim]:
                                result[dim].append(text)
            return result
        model_result: Dict[str, Dict[str, List[str]]] = {}
        for model_name, model_values in result_raw.items():
            if not isinstance(model_values, dict):
                continue
            model_key = _to_str(model_name)
            if not model_key:
                continue
            model_dimensions: Dict[str, List[str]] = {dim: [] for dim in dimensions}
            for dim in dimensions:
                values = model_values.get(dim)
                if isinstance(values, list):
                    for item in values:
                        text = _to_str(item)
                        if text and text not in model_dimensions[dim]:
                            model_dimensions[dim].append(text)
                    continue
                if isinstance(values, dict):
                    for _, sub_values in values.items():
                        if not isinstance(sub_values, list):
                            continue
                        for item in sub_values:
                            text = _to_str(item)
                            if text and text not in model_dimensions[dim]:
                                model_dimensions[dim].append(text)
            if any(model_dimensions.values()):
                model_result[model_key] = model_dimensions
        if model_result:
            return model_result
    if isinstance(result_raw, list):
        fallback_dim = dimensions[0] if dimensions else "其他"
        values: List[str] = []
        for item in result_raw:
            text = _to_str(item)
            if text and text not in values:
                values.append(text)
        return {fallback_dim: values}
    return {dim: [] for dim in dimensions}


def _group_sales_hooks(hook_doc: Dict[str, Any], *, category_order: Sequence[str]) -> List[Dict[str, List[str]]]:
    hooks = hook_doc.get("hooks")
    grouped: Dict[str, List[str]] = {k: [] for k in category_order}
    if isinstance(hooks, list):
        for item in hooks:
            if not isinstance(item, dict):
                continue
            category = _to_str(item.get("category")) or "其他"
            evidence = _to_str(item.get("evidence")) or _to_str(item.get("hook"))
            if not evidence:
                continue
            if category not in grouped:
                category = "其他"
            if evidence not in grouped[category]:
                grouped[category].append(evidence)
    return [
        {category: grouped[category]}
        for category in category_order
        if grouped[category]
    ]


def _extract_strict_qa(strict_doc: Dict[str, Any]) -> List[Dict[str, str]]:
    items = strict_doc.get("items")
    result: List[Dict[str, str]] = []
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            question = _to_str(item.get("question"))
            answer = _to_str(item.get("answer"))
            if question and answer:
                result.append(
                    {
                        "id": _to_str(item.get("id")),
                        "question": question,
                        "answer": answer,
                    }
                )
    return result


def _pick_first_fallback_content(fallback_answers: Any) -> str:
    if not isinstance(fallback_answers, list) or not fallback_answers:
        return ""
    first = fallback_answers[0]
    if isinstance(first, dict):
        return _to_str(first.get("content"))
    return _to_str(first)


def render_prompt_with_cache(
    *,
    cache_dir: str | Path,
    prompt_template: str,
    config: UnifiedPromptAgentConfig,
) -> str:
    base = Path(cache_dir)
    compressed = _load_optional_doc(base / "compressed.json")
    strict_qa = _load_optional_doc(base / "strict_qa.json")

    if config.industry_name == "real_estate":
        sell_points = load_sell_point_doc_compat(base)
        hooks = load_capital_retention_hook_doc_compat(base)
    elif config.industry_name == "automotive":
        sell_points = load_sell_point_doc_compat(base)
        hooks = load_capital_retention_hook_doc_compat(base)
    else:
        sell_points = load_generic_sell_point_doc_compat(base)
        hooks = load_generic_capital_retention_hook_doc_compat(base)

    strategy_kb = {
        "直播主体": _to_str(compressed.get("live_subjects")),
        "开关播话术": _to_str(compressed.get("start_dialogue")),
        "循环话术": [_to_str(item) for item in (compressed.get("dialogues_flattened") or []) if _to_str(item)],
        "点位列表": [],
        "兜底话术": _pick_first_fallback_content(compressed.get("fallback_answers")),
        "互动话术": [],
    }
    locations = compressed.get("locations") or []
    if isinstance(locations, list):
        for loc in locations:
            if not isinstance(loc, dict):
                continue
            name = _to_str(loc.get("name"))
            if not name:
                continue
            dialogue_lines: List[str] = []
            dialogues = loc.get("dialogues") or []
            if isinstance(dialogues, list):
                for d in dialogues:
                    line = _to_str(d)
                    if line:
                        dialogue_lines.append(line)
            strategy_kb["点位列表"].append(
                {
                    "点位名称": name,
                    "点位触发词": _to_str(loc.get("trigger_words")),
                    "点位话术": dialogue_lines,
                }
            )
    strategy_kb["互动话术"] = [
        {
            "问题": _to_str(item.get("question")),
            "回答": _to_str(item.get("answer")),
        }
        for item in (compressed.get("qa") or [])
        if isinstance(item, dict)
    ]

    rendered = prompt_template or config.local_prompt_getter()
    rendered = rendered.replace("{{strategy_knowledge_base}}", json.dumps(strategy_kb, ensure_ascii=False, indent=2))
    rendered = rendered.replace(
        "{{core_selling_points}}",
        json.dumps(_extract_core_sell_points(sell_points, dimensions=config.sell_point_dimensions), ensure_ascii=False, indent=2),
    )
    rendered = rendered.replace(
        "{{sales_hooks}}",
        json.dumps(_group_sales_hooks(hooks, category_order=config.hook_category_order), ensure_ascii=False, indent=2),
    )
    rendered = rendered.replace(
        "{{strict_qa}}",
        json.dumps(_extract_strict_qa(strict_qa), ensure_ascii=False, indent=2),
    )
    rendered = rendered.replace("{{INDUSTRY_KNOWLEDGE_BLOCK}}", "")
    return rendered


async def render_prompt_with_cache_async(
    *,
    cache_dir: str | Path,
    prompt_template: str,
    config: UnifiedPromptAgentConfig,
) -> str:
    return render_prompt_with_cache(cache_dir=cache_dir, prompt_template=prompt_template, config=config)


__all__ = [
    "UnifiedPromptAgentConfig",
    "render_prompt_with_cache",
    "render_prompt_with_cache_async",
]
