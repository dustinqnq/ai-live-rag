#!/usr/bin/env python3
"""Export message content and output intent from a translated Langfuse JSON file to Excel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill


def pick(mapping: dict, *keys: str, default=None):
    for key in keys:
        if isinstance(mapping, dict) and key in mapping:
            return mapping[key]
    return default


def load_industry_map(nas_cache_dir: Path) -> dict[str, str]:
    industry_map: dict[str, str] = {}
    if not nas_cache_dir.exists():
        return industry_map

    for industry_file in nas_cache_dir.glob("*/industry.json"):
        try:
            payload = json.loads(industry_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        cache_id = str(payload.get("id") or industry_file.parent.name)
        industry = str(payload.get("industry") or "")
        if cache_id:
            industry_map[cache_id] = industry
    return industry_map


def build_rows(records: list[dict], industry_map: dict[str, str]) -> list[list[str]]:
    rows: list[list[str]] = []
    for record in records:
        input_block = pick(record, "输入", "input", default={}) or {}
        kwargs = pick(input_block, "关键字参数", "kwargs", default={}) or {}
        messages = pick(kwargs, "消息", "messages", default=[]) or []
        data_id = str(pick(kwargs, "数据ID", "data_id", default="") or "")

        normalized_messages = []
        for message in messages:
            normalized_messages.append(
                {
                    "user": pick(message, "user", "角色", "role", default=""),
                    "content": pick(message, "content", "内容", default=""),
                }
            )

        output_block = pick(record, "输出", "output", default={}) or {}
        intent = pick(output_block, "意图", "intent", default="")
        turns = len(normalized_messages)
        industry = industry_map.get(data_id, "")

        rows.append(
            [
                str(pick(record, "编号", "id", default="") or ""),
                str(pick(record, "时间", "timestamp", default="") or ""),
                json.dumps(normalized_messages, ensure_ascii=False, indent=2),
                str(intent or ""),
                industry,
                turns,
            ]
        )
    return rows


def autosize(ws) -> None:
    widths = {
        "A": 34,
        "B": 24,
        "C": 80,
        "D": 14,
        "E": 18,
        "F": 10,
    }
    for col, width in widths.items():
        ws.column_dimensions[col].width = width


def write_excel(rows: list[list[str]], output_path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Langfuse消息"
    ws.freeze_panes = "A2"

    headers = ["编号", "时间", "消息内容", "输出意图", "行业", "轮次"]
    ws.append(headers)

    header_fill = PatternFill(fill_type="solid", fgColor="DCE6F1")
    header_font = Font(bold=True)

    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for row in rows:
        ws.append(row)

    for row_index in range(2, ws.max_row + 1):
        ws[f"A{row_index}"].alignment = Alignment(vertical="top")
        ws[f"B{row_index}"].alignment = Alignment(vertical="top")
        ws[f"C{row_index}"].alignment = Alignment(
            vertical="top",
            horizontal="left",
            wrap_text=True,
        )
        ws[f"D{row_index}"].alignment = Alignment(
            vertical="top",
            horizontal="center",
        )
        ws[f"E{row_index}"].alignment = Alignment(
            vertical="top",
            horizontal="center",
        )
        ws[f"F{row_index}"].alignment = Alignment(
            vertical="top",
            horizontal="center",
        )
        ws.row_dimensions[row_index].height = 78

    autosize(ws)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="从 Langfuse 的 zh.json 中提取消息内容和 intent，并导出为 Excel。"
    )
    parser.add_argument("input", type=Path, help="输入的 zh.json 文件路径")
    parser.add_argument("output", type=Path, help="输出的 xlsx 文件路径")
    parser.add_argument(
        "--nas-cache-dir",
        type=Path,
        required=True,
        help="nas_cache 目录路径，用于按 数据ID 查找行业。",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    nas_cache_dir = args.nas_cache_dir.expanduser().resolve()

    with input_path.open("r", encoding="utf-8") as f:
        records = json.load(f)

    industry_map = load_industry_map(nas_cache_dir)
    rows = build_rows(records, industry_map)
    write_excel(rows, output_path)

    print(f"已写入 {len(rows)} 行到: {output_path}")


if __name__ == "__main__":
    main()
