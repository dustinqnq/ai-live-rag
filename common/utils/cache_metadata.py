from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from common.utils.cache_file_cache import invalidate_cache_json, load_cache_json, read_cache_json
from common.utils.industry import DEFAULT_INDUSTRY


INDUSTRY_FILENAME = "industry.json"
ORIGINAL_PARAMS_FILENAME = "original_params.json"


def _unwrap_payload_root(payload: Any) -> Dict[str, Any]:
    """兼容直接 payload 与 {"payload": {...}} 两种入参形态。"""
    if not isinstance(payload, dict):
        return {}
    nested = payload.get("payload")
    if isinstance(nested, dict):
        return nested
    return payload


def extract_scope_id_from_payload(payload: Any) -> str:
    root = _unwrap_payload_root(payload)
    return str(root.get("scope_id") or root.get("id") or "").strip()


def extract_industry_from_payload(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""

    industry = str(payload.get("industry") or "").strip()
    if industry:
        return industry

    root = _unwrap_payload_root(payload)
    if root is payload:
        return ""
    return str(root.get("industry") or "").strip()


def _load_json_if_exists(path: Path) -> Optional[Any]:
    return read_cache_json(path, default=None)


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    tmp_path.replace(path)
    invalidate_cache_json(path)


def _extract_industry_from_cached_docs(*docs: Any) -> str:
    for doc in docs:
        if not isinstance(doc, dict):
            continue
        industry = str(doc.get("industry") or "").strip()
        if industry:
            return industry
    return ""


def _metadata_file_action(path: Path, next_doc: Any) -> str:
    """根据目标文件现状计算本次应呈现给下游的单文件动作。"""
    if not path.exists():
        return "created"
    existing_doc = _load_json_if_exists(path)
    if existing_doc != next_doc:
        return "replaced"
    return "unchanged"


def _summary_action(actions: Dict[str, str]) -> str:
    """把两个元数据文件的动作汇总成 cache_metadata.operation。"""
    values = set(actions.values())
    if "replaced" in values:
        return "replaced"
    if "created" in values:
        return "created"
    if "skipped" in values and values != {"skipped"}:
        return "updated"
    if values == {"skipped"}:
        return "skipped"
    return "unchanged"


def _metadata_file_result(
    *,
    filename: str,
    path: Path,
    action: str,
    success: bool,
    error: str = "",
) -> Dict[str, Any]:
    return {
        "file": filename,
        "path": str(path),
        "action": action,
        "success": success,
        "error": error or None,
    }


def sync_cache_metadata_with_report(
    base_dir: str | Path,
    *,
    scope_id: str,
    payload: Dict[str, Any],
    original_params_payload: Optional[Dict[str, Any]] = None,
    preserve_existing_original_params: bool = False,
    existing_raw: Optional[Dict[str, Any]] = None,
    existing_compressed: Optional[Dict[str, Any]] = None,
    persist: bool = True,
) -> Dict[str, Any]:
    """
    同步缓存目录中的元数据文件，并返回可透传给接口调用方的处理报告。

    该函数只负责 original_params.json 与 industry.json，不负责 raw.json、
    compressed.json、strict_qa.json、trace.json、sell_point.json 等业务缓存。
    /construct_cache 会根据 report.success 决定顶层 code 是否为 0。
    """
    base_path = Path(base_dir)

    incoming_industry = extract_industry_from_payload(payload)
    existing_industry = _extract_industry_from_cached_docs(
        load_cache_industry_doc(base_path),
        existing_raw,
        existing_compressed,
    )
    industry = incoming_industry or existing_industry

    actions: Dict[str, str] = {}
    files: Dict[str, Dict[str, Any]] = {}

    industry_path = base_path / INDUSTRY_FILENAME
    if industry:
        # industry.json 记录 scope 与行业的绑定关系，供 answer/update 等后续链路读取。
        next_industry_doc = {
            "id": str(scope_id).strip(),
            "industry": industry,
        }
        actions[INDUSTRY_FILENAME] = _metadata_file_action(industry_path, next_industry_doc)
        try:
            if persist and actions[INDUSTRY_FILENAME] != "unchanged":
                _write_json_atomic(industry_path, next_industry_doc)
            files[INDUSTRY_FILENAME] = _metadata_file_result(
                filename=INDUSTRY_FILENAME,
                path=industry_path,
                action=actions[INDUSTRY_FILENAME],
                success=True,
            )
        except Exception as exc:
            files[INDUSTRY_FILENAME] = _metadata_file_result(
                filename=INDUSTRY_FILENAME,
                path=industry_path,
                action=actions[INDUSTRY_FILENAME],
                success=False,
                error=str(exc),
            )
    else:
        actions[INDUSTRY_FILENAME] = "skipped"
        files[INDUSTRY_FILENAME] = _metadata_file_result(
            filename=INDUSTRY_FILENAME,
            path=industry_path,
            action="skipped",
            success=True,
        )

    original_params_path = base_path / ORIGINAL_PARAMS_FILENAME
    # original_params.json 保存 construct_cache 原始入参，update_cache 会用它重放构建。
    if preserve_existing_original_params and original_params_path.exists():
        actions[ORIGINAL_PARAMS_FILENAME] = "unchanged"
        original_params_doc = _load_json_if_exists(original_params_path)
    else:
        original_params_doc = original_params_payload if original_params_payload is not None else payload
        actions[ORIGINAL_PARAMS_FILENAME] = _metadata_file_action(original_params_path, original_params_doc)
    try:
        if persist and actions[ORIGINAL_PARAMS_FILENAME] != "unchanged":
            _write_json_atomic(original_params_path, original_params_doc)
        files[ORIGINAL_PARAMS_FILENAME] = _metadata_file_result(
            filename=ORIGINAL_PARAMS_FILENAME,
            path=original_params_path,
            action=actions[ORIGINAL_PARAMS_FILENAME],
            success=True,
        )
    except Exception as exc:
        files[ORIGINAL_PARAMS_FILENAME] = _metadata_file_result(
            filename=ORIGINAL_PARAMS_FILENAME,
            path=original_params_path,
            action=actions[ORIGINAL_PARAMS_FILENAME],
            success=False,
            error=str(exc),
        )

    changed = any(action in {"created", "replaced", "updated"} for action in actions.values())
    success = all(file_result.get("success") is True for file_result in files.values())
    return {
        "scope_id": str(scope_id).strip(),
        "changed": changed,
        "operation": _summary_action(actions),
        "original_params": actions[ORIGINAL_PARAMS_FILENAME],
        "industry": actions[INDUSTRY_FILENAME],
        "success": success,
        "files": files,
        "errors": [
            {
                "file": file_result.get("file"),
                "action": file_result.get("action"),
                "error": file_result.get("error"),
            }
            for file_result in files.values()
            if file_result.get("success") is not True
        ],
    }


def sync_cache_metadata(
    base_dir: str | Path,
    *,
    scope_id: str,
    payload: Dict[str, Any],
    original_params_payload: Optional[Dict[str, Any]] = None,
    preserve_existing_original_params: bool = False,
    existing_raw: Optional[Dict[str, Any]] = None,
    existing_compressed: Optional[Dict[str, Any]] = None,
) -> None:
    """
    兼容旧调用方的元数据同步入口。

    后台构建链路只关心成功或失败，不需要结构化 report；因此这里保持旧语义：
    成功时不返回内容，任一元数据文件处理失败时抛异常，让后台任务进入 error。
    """
    report = sync_cache_metadata_with_report(
        base_dir,
        scope_id=scope_id,
        payload=payload,
        original_params_payload=original_params_payload,
        preserve_existing_original_params=preserve_existing_original_params,
        existing_raw=existing_raw,
        existing_compressed=existing_compressed,
    )
    if not report.get("success"):
        raise OSError(json.dumps(report.get("errors") or [], ensure_ascii=False))


def load_cache_industry_doc(base_dir: str | Path) -> Optional[Dict[str, Any]]:
    data = _load_json_if_exists(Path(base_dir) / INDUSTRY_FILENAME)
    return data if isinstance(data, dict) else None


def load_original_params_doc(base_dir: str | Path) -> Optional[Dict[str, Any]]:
    data = _load_json_if_exists(Path(base_dir) / ORIGINAL_PARAMS_FILENAME)
    return data if isinstance(data, dict) else None


def load_original_params_doc_strict(base_dir: str | Path, *, scope_id: str = "") -> Dict[str, Any]:
    base_path = Path(base_dir)
    target_path = base_path / ORIGINAL_PARAMS_FILENAME

    try:
        data = load_cache_json(target_path)
    except FileNotFoundError as exc:
        prefix = f"scope_id={scope_id} " if str(scope_id).strip() else ""
        raise FileNotFoundError(
            f"{prefix}缺少 {ORIGINAL_PARAMS_FILENAME}；请先执行一次完整的 construct_cache 重建，再调用 update_cache"
        ) from exc
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError(f"{ORIGINAL_PARAMS_FILENAME} 解析失败: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"{ORIGINAL_PARAMS_FILENAME} 必须是 JSON 对象")

    return data


def resolve_cache_industry(
    cache_root: str | Path,
    scope_id: str,
    *,
    default_if_missing: str = "",
) -> str:
    base_dir = Path(cache_root) / str(scope_id)
    industry_path = base_dir / INDUSTRY_FILENAME

    try:
        data = load_cache_json(industry_path)
    except FileNotFoundError as exc:
        if default_if_missing:
            return default_if_missing
        raise FileNotFoundError(f"{INDUSTRY_FILENAME} missing: {industry_path}") from exc
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError(f"{INDUSTRY_FILENAME} invalid: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"{INDUSTRY_FILENAME} must be a JSON object")

    metadata_id = str(data.get("id") or "").strip()
    if not metadata_id:
        raise ValueError(f"{INDUSTRY_FILENAME} must contain non-empty string field 'id'")
    if metadata_id != str(scope_id):
        raise ValueError(
            f"{INDUSTRY_FILENAME}.id mismatch: expected {scope_id!r}, got {metadata_id!r}"
        )

    industry = str(data.get("industry") or "").strip()
    if not industry:
        raise ValueError(f"{INDUSTRY_FILENAME} must contain non-empty string field 'industry'")

    return industry


__all__ = [
    "DEFAULT_INDUSTRY",
    "INDUSTRY_FILENAME",
    "ORIGINAL_PARAMS_FILENAME",
    "extract_industry_from_payload",
    "extract_scope_id_from_payload",
    "load_cache_industry_doc",
    "load_original_params_doc",
    "load_original_params_doc_strict",
    "resolve_cache_industry",
    "sync_cache_metadata",
    "sync_cache_metadata_with_report",
]
