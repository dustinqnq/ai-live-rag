#!/usr/bin/env python3
"""Download and extract missing nas_cache directories for Langfuse records."""

from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

import requests


def find_missing_ids(json_path: Path, nas_cache_dir: Path) -> list[str]:
    with json_path.open("r", encoding="utf-8") as f:
        records = json.load(f)

    ordered_ids: list[str] = []
    seen: set[str] = set()
    for record in records:
        data_id = (
            record.get("输入", {})
            .get("关键字参数", {})
            .get("数据ID")
        )
        if not data_id or data_id in seen:
            continue
        if (nas_cache_dir / data_id / "industry.json").exists():
            continue
        seen.add(data_id)
        ordered_ids.append(data_id)
    return ordered_ids


def download_one(base_url: str, data_id: str, nas_cache_dir: Path) -> Path:
    payload = {
        "directory_name": data_id,
        "cache_root": "/nas/.cache",
    }
    target = nas_cache_dir / f"{data_id}.tar.gz"
    response = requests.post(f"{base_url}/download", json=payload, stream=True, timeout=120)
    response.raise_for_status()
    with target.open("wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
    return target


def extract_one(archive_path: Path, nas_cache_dir: Path) -> None:
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=nas_cache_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="下载缺失的 nas_cache 目录并解压。")
    parser.add_argument("json_path", type=Path, help="Langfuse zh.json 文件路径")
    parser.add_argument("nas_cache_dir", type=Path, help="nas_cache 目录路径")
    parser.add_argument(
        "--base-url",
        default="https://gateway-inner.myscrm.cn/ai-live-rag/",
        help="下载服务 base url",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    json_path = args.json_path.expanduser().resolve()
    nas_cache_dir = args.nas_cache_dir.expanduser().resolve()
    nas_cache_dir.mkdir(parents=True, exist_ok=True)

    missing_ids = find_missing_ids(json_path, nas_cache_dir)
    print(f"待下载数量: {len(missing_ids)}")
    for index, data_id in enumerate(missing_ids, start=1):
        print(f"[{index}/{len(missing_ids)}] 下载 {data_id}")
        archive_path = download_one(args.base_url.rstrip("/"), data_id, nas_cache_dir)
        extract_one(archive_path, nas_cache_dir)
        industry_file = nas_cache_dir / data_id / "industry.json"
        print(f"  已解压, industry.json 存在: {industry_file.exists()}")


if __name__ == "__main__":
    main()
