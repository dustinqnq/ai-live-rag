#!/usr/bin/env python3
"""Batch call local automotive intent classify API and write results to Excel."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill


API_COLUMNS = [
    "接口返回意图",
    "接口返回子意图",
    "接口返回原因",
    "接口置信度",
    "单条耗时(ms)",
    "接口是否一致",
    "差异标记",
    "归一后是否一致",
    "归一后差异标记",
    "接口状态",
]


@dataclass
class RowTask:
    row_index: int
    row_id: str
    scope_id: str
    original_intent: str
    messages: list[dict[str, Any]]


@dataclass
class RowResult:
    row_index: int
    api_intent: str = ""
    api_sub_intent: str = ""
    api_reason: str = ""
    api_confidence: str = ""
    elapsed_ms: float = 0.0
    same_flag: str = ""
    diff_flag: str = ""
    normalized_same_flag: str = ""
    normalized_diff_flag: str = ""
    api_status: str = ""


def normalize_compare_intent(intent: str) -> str:
    text = str(intent or "").strip()
    if text in {"产品咨询", "价格咨询"}:
        return "产品/价格咨询"
    return text


def parse_messages(cell_value: Any) -> list[dict[str, Any]]:
    if not isinstance(cell_value, str) or not cell_value.strip():
        return []
    try:
        parsed = json.loads(cell_value)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    normalized: list[dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or item.get("user") or "").strip()
        content = str(item.get("content") or "").strip()
        if role and content:
            normalized.append({"role": role, "content": content})
    return normalized


def load_scope_id_map(json_path: Path | None) -> dict[str, str]:
    if not json_path:
        return {}
    with json_path.open("r", encoding="utf-8") as f:
        records = json.load(f)
    mapping: dict[str, str] = {}
    for record in records:
        row_id = str(record.get("编号") or record.get("id") or "").strip()
        scope_id = str(
            (record.get("输入") or {})
            .get("关键字参数", {})
            .get("数据ID")
            or ""
        ).strip()
        if row_id and scope_id and row_id not in mapping:
            mapping[row_id] = scope_id
    return mapping


def build_tasks(ws, scope_id_map: dict[str, str]) -> list[RowTask]:
    headers = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
    header_index = {str(v): idx + 1 for idx, v in enumerate(headers) if v}
    tasks: list[RowTask] = []
    for row_index in range(2, ws.max_row + 1):
        industry = ws.cell(row_index, header_index["行业"]).value
        if industry != "automotive":
            continue
        messages = parse_messages(ws.cell(row_index, header_index["消息内容"]).value)
        if not messages:
            continue
        row_id = str(ws.cell(row_index, header_index["编号"]).value or "")
        tasks.append(
            RowTask(
                row_index=row_index,
                row_id=row_id,
                scope_id=scope_id_map.get(row_id, ""),
                original_intent=str(ws.cell(row_index, header_index["输出意图"]).value or ""),
                messages=messages,
            )
        )
    return tasks


def call_api(task: RowTask, base_url: str, timeout: int, cache_root: str | None) -> RowResult:
    payload = {
        "industry": "automotive",
        "messages": task.messages,
    }
    if task.scope_id:
        payload["scope_id"] = task.scope_id
    if cache_root:
        payload["cache_root"] = cache_root
    started_at = time.perf_counter()
    try:
        response = requests.post(
            f"{base_url.rstrip('/')}/debug/automotive-intent-classify/send",
            json=payload,
            timeout=timeout,
        )
        elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
        response.raise_for_status()
        body = response.json()
        data = body.get("data") or {}
        classification = data.get("classification") or {}
        api_intent = str(classification.get("intent") or "")
        api_sub_intent = str(classification.get("sub_intent") or "")
        api_reason = str(classification.get("reason") or "")
        api_confidence = str(classification.get("confidence") if classification.get("confidence") is not None else "")
        same = api_intent == task.original_intent
        normalized_same = normalize_compare_intent(api_intent) == normalize_compare_intent(task.original_intent)
        return RowResult(
            row_index=task.row_index,
            api_intent=api_intent,
            api_sub_intent=api_sub_intent,
            api_reason=api_reason,
            api_confidence=api_confidence,
            elapsed_ms=elapsed_ms,
            same_flag="是" if same else "否",
            diff_flag="" if same else "意图不一致",
            normalized_same_flag="是" if normalized_same else "否",
            normalized_diff_flag="" if normalized_same else "归一后意图不一致",
            api_status=f"HTTP {response.status_code}",
        )
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 2)
        return RowResult(
            row_index=task.row_index,
            elapsed_ms=elapsed_ms,
            same_flag="否",
            diff_flag="接口调用失败",
            normalized_same_flag="否",
            normalized_diff_flag="接口调用失败",
            api_status=f"{type(exc).__name__}: {exc}",
        )


def write_result_columns(ws) -> dict[str, int]:
    start_col = ws.max_column + 1
    fill = PatternFill(fill_type="solid", fgColor="FCE4D6")
    font = Font(bold=True)
    index_map: dict[str, int] = {}
    for offset, name in enumerate(API_COLUMNS):
        col = start_col + offset
        ws.cell(1, col).value = name
        ws.cell(1, col).fill = fill
        ws.cell(1, col).font = font
        ws.cell(1, col).alignment = Alignment(horizontal="center", vertical="center")
        index_map[name] = col
    return index_map


def apply_row_result(ws, col_map: dict[str, int], result: RowResult) -> None:
    row = result.row_index
    values = {
        "接口返回意图": result.api_intent,
        "接口返回子意图": result.api_sub_intent,
        "接口返回原因": result.api_reason,
        "接口置信度": result.api_confidence,
        "单条耗时(ms)": result.elapsed_ms,
        "接口是否一致": result.same_flag,
        "差异标记": result.diff_flag,
        "归一后是否一致": result.normalized_same_flag,
        "归一后差异标记": result.normalized_diff_flag,
        "接口状态": result.api_status,
    }
    for header, value in values.items():
        ws.cell(row, col_map[header]).value = value

    for col in col_map.values():
        ws.cell(row, col).alignment = Alignment(vertical="top", wrap_text=True)


def style_new_columns(ws, col_map: dict[str, int]) -> None:
    widths = {
        "接口返回意图": 16,
        "接口返回子意图": 16,
        "接口返回原因": 56,
        "接口置信度": 12,
        "单条耗时(ms)": 14,
        "接口是否一致": 12,
        "差异标记": 14,
        "归一后是否一致": 14,
        "归一后差异标记": 18,
        "接口状态": 28,
    }
    for header, width in widths.items():
        col_letter = ws.cell(1, col_map[header]).column_letter
        ws.column_dimensions[col_letter].width = width


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="批量调用本地 automotive 意图分类接口并回写 Excel。")
    parser.add_argument("input", type=Path, help="输入 Excel 文件")
    parser.add_argument("output", type=Path, help="输出 Excel 文件")
    parser.add_argument("--zh-json", type=Path, help="用于按 编号 映射 scope_id 的 zh.json 文件")
    parser.add_argument("--base-url", default="http://127.0.0.1:8001", help="本地接口地址")
    parser.add_argument("--cache-root", default=None, help="透传给接口的 cache_root")
    parser.add_argument("--timeout", type=int, default=180, help="单次请求超时秒数")
    parser.add_argument("--workers", type=int, default=4, help="并发数")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    wb = load_workbook(args.input)
    ws = wb.active

    scope_id_map = load_scope_id_map(args.zh_json.expanduser().resolve() if args.zh_json else None)
    tasks = build_tasks(ws, scope_id_map)
    col_map = write_result_columns(ws)

    results: list[RowResult] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = [
            executor.submit(call_api, task, args.base_url, args.timeout, args.cache_root)
            for task in tasks
        ]
        for completed_count, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            results.append(result)
            if completed_count == 1 or completed_count % 10 == 0 or completed_count == len(futures):
                avg_elapsed_ms = sum(item.elapsed_ms for item in results) / len(results)
                print(
                    f"progress: {completed_count}/{len(futures)} | "
                    f"avg_elapsed_ms_so_far: {avg_elapsed_ms:.2f}"
                )

    for result in sorted(results, key=lambda item: item.row_index):
        apply_row_result(ws, col_map, result)

    style_new_columns(ws, col_map)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    wb.save(args.output)

    total = len(results)
    mismatched = sum(1 for item in results if item.diff_flag == "意图不一致")
    normalized_mismatched = sum(1 for item in results if item.normalized_diff_flag == "归一后意图不一致")
    failed = sum(1 for item in results if item.diff_flag == "接口调用失败")
    avg_elapsed_ms = sum(item.elapsed_ms for item in results) / total if total else 0.0
    print(f"automotive rows processed: {total}")
    print(f"intent mismatched: {mismatched}")
    print(f"normalized intent mismatched: {normalized_mismatched}")
    print(f"api failed: {failed}")
    print(f"average elapsed ms: {avg_elapsed_ms:.2f}")
    print(f"saved to: {args.output}")


if __name__ == "__main__":
    main()
