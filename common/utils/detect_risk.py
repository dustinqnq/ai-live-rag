from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

import aiohttp

from common.utils.fetch_api import getGatewaySetting

logger = logging.getLogger(__name__)

RISK_DETECT_TIMEOUT_SECONDS = 10
RISK_DETECT_PATH = "/nrfk-saas-backend/inner/open/detectByIdeaFactory"
RISK_LEVEL_MIDDLE_OR_ABOVE = {"MIDDLE", "HIGH"}
RISK_DETECT_BUSINESS_ID = "123e4567-e89b-12d3-a456-426614174000"


@dataclass(frozen=True)
class DetectRiskResult:
    risk_level: str
    replacements: Dict[str, str]
    raw_payload: Dict[str, Any]

    @property
    def has_replacements(self) -> bool:
        return bool(self.replacements)

    @property
    def has_middle_or_above_risk(self) -> bool:
        return self.risk_level in RISK_LEVEL_MIDDLE_OR_ABOVE


def _normalize_base_url(host_or_url: str) -> str:
    normalized = (host_or_url or "").strip().rstrip("/")
    return normalized.rstrip("/")


def _get_detect_risk_base_url() -> str:
    env_url = os.getenv("RISK_DETECT_BASE_URL", "").strip()
    if env_url:
        return _normalize_base_url(env_url)

    gateway_cfg = getGatewaySetting()
    inner_host = str(getattr(gateway_cfg, "InnerHost", "") or "").strip()
    return _normalize_base_url(inner_host)


def _extract_replacements(payload: Mapping[str, Any]) -> Dict[str, str]:
    replacements: Dict[str, str] = {}
    data = payload.get("data")
    if not isinstance(data, dict):
        return replacements

    risks = data.get("risks")
    if not isinstance(risks, list):
        return replacements

    for risk in risks:
        if not isinstance(risk, dict):
            continue
        text_info = risk.get("text_info")
        if not isinstance(text_info, dict):
            continue
        word_infos = text_info.get("word_infos")
        if not isinstance(word_infos, list):
            continue

        for word_info in word_infos:
            if not isinstance(word_info, dict):
                continue
            keyword = str(word_info.get("keyword") or "").strip()
            replace_word = str(word_info.get("replace_word") or "").strip()
            if keyword:
                replacements[keyword] = replace_word

    return replacements


def apply_risk_replacements(text: str, replacements: Mapping[str, str]) -> str:
    output = text
    for keyword in sorted(replacements.keys(), key=len, reverse=True):
        replace_word = str(replacements[keyword] or "")
        if keyword and replace_word:
            output = output.replace(keyword, replace_word)
    return output


async def _request_detect_risk_once(
    session: aiohttp.ClientSession,
    url: str,
    *,
    orgcode: str,
    scene_code: str,
    content: str,
) -> Optional[Dict[str, Any]]:
    async with session.post(
        url,
        params={"orgcode": orgcode},
        json={
            "business_id": RISK_DETECT_BUSINESS_ID,
            "scene_code": scene_code,
            "content": content,
        },
    ) as response:
        if response.status == 404:
            return None

        response.raise_for_status()
        payload = await response.json(content_type=None)
        if not isinstance(payload, dict):
            raise ValueError("detect risk response is not a JSON object")
        return payload


async def detect_text_risk(
    content: str,
    *,
    orgcode: str,
    scene_code: str,
) -> DetectRiskResult:
    base_url = _get_detect_risk_base_url()
    timeout = aiohttp.ClientTimeout(total=RISK_DETECT_TIMEOUT_SECONDS)
    last_error: Optional[Exception] = None

    async with aiohttp.ClientSession(timeout=timeout) as session:
        payload: Optional[Dict[str, Any]] = None
        try:
            payload = await _request_detect_risk_once(
                session,
                f"{base_url}{RISK_DETECT_PATH}",
                orgcode=orgcode,
                scene_code=scene_code,
                content=content,
            )
        except Exception as exc:
            last_error = exc

    if payload is None:
        if last_error is not None:
            raise RuntimeError(f"detect risk request failed: {last_error}") from last_error
        raise RuntimeError("detect risk request failed: no available endpoint")

    data = payload.get("data")
    if payload.get("code") != 0 or not isinstance(data, dict) or data.get("detect_status") != 1:
        raise ValueError(f"detect risk response invalid: {payload}")

    summary = data.get("summary")
    risk_level = ""
    if isinstance(summary, dict):
        risk_level = str(summary.get("risk_level") or "").strip().upper()

    return DetectRiskResult(
        risk_level=risk_level,
        replacements=_extract_replacements(payload),
        raw_payload=payload,
    )


async def oralize_with_risk_handling(
    pipeline: Any,
    text: str,
    *,
    pipeline_name: str,
    speech_type: int,
    speech_group: str,
    add_effects: bool,
    add_effects_probability: float,
    orgcode: Optional[str] = None,
    scene_code: Optional[str] = None,
) -> str:

    async def _run_oralize_once() -> str:
        return await pipeline.oralize(
            text,
            pipeline_name=pipeline_name,
            speech_type=speech_type,
            speech_group=speech_group,
            add_effects=add_effects,
            add_effects_probability=add_effects_probability,
        )

    normalized_orgcode = str(orgcode or "").strip()
    normalized_scene_code = str(scene_code or "").strip()

    first_output = await _run_oralize_once()
    if not normalized_orgcode or not normalized_scene_code:
        return first_output

    try:
        detect_result = await detect_text_risk(
            first_output,
            orgcode=normalized_orgcode,
            scene_code=normalized_scene_code,
        )
        if detect_result.has_replacements:
            return apply_risk_replacements(first_output, detect_result.replacements)
    except Exception:
        logger.exception("first-pass oralize risk handling failed, fallback to first oralize output")

    return first_output
