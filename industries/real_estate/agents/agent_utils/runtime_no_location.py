from __future__ import annotations

"""地产行业 no_location 运行时入口。

此文件是对 full runtime 的隔离副本，只服务“点位话术为空”的项目，
目的是把 no_location 改动封在新分支里，不回写到原地产点位链路。
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from common.llm_gateway.unified_client import DEFAULT_ANSWER_MODEL
from common.service.unified_reply_service import run_unified_reply

from .controls import (
    DEFAULT_COMPETITOR_PRECHECK,
    DEFAULT_FEATURE_TOPIC,
    DEFAULT_FOLLOWUP_HISTORY,
    DEFAULT_FOLLOWUP_REQUIRED_THIS_TURN,
    DEFAULT_HAS_USER_CONTACT,
    DEFAULT_RESISTANCE_CONTROL,
    _build_control_messages,
    infer_runtime_controls_with_llm_parallel,
)
from .prompts_no_location import _build_system_prompt_with_memory
from ...prompts.unified_prompt_agent_v2_no_location import build_unified_prompt_agent_from_cache_async


async def unified_fc(
    *,
    question: str,
    conversation_messages: Optional[List[Dict[str, str]]] = None,
    user_nick_name: str,
    live_subjects: str,
    start_dialogue: str,
    locations: str,
    dialogues_flattened: List[str],
    qa: list,
    strict_qa: list,
    fallback_answers: list,
    sell_point_doc: Optional[Dict[str, Any]] = None,
    live_context: Optional[Dict[str, Any]] = None,
    live_conversion: str = "",
    goods_info: Optional[List[Dict[str, Any]]] = None,
    picked_fallback: str,
    picked_need_rewrite: int,
    cache_dir: Optional[str | Path] = None,
    prompt_codes: Optional[List[str]] = None,
    system_prompt_override: Optional[str] = None,
    model: str = DEFAULT_ANSWER_MODEL,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_tokens: int = 200,
) -> Dict[str, Any]:
    # 仍然复用统一的 run_unified_reply 入口，只替换 no_location prompt 组装器。
    # 这样 full_location 的老 runtime 不需要因为这次需求做行为调整。
    return await run_unified_reply(
        question=question,
        conversation_messages=conversation_messages,
        user_nick_name=user_nick_name,
        live_subjects=live_subjects,
        start_dialogue=start_dialogue,
        locations=locations,
        dialogues_flattened=dialogues_flattened,
        qa=qa,
        strict_qa=strict_qa,
        fallback_answers=fallback_answers,
        sell_point_doc=sell_point_doc,
        live_context=live_context or {},
        live_conversion=live_conversion,
        goods_info=goods_info or [],
        picked_fallback=picked_fallback,
        picked_need_rewrite=picked_need_rewrite,
        cache_dir=cache_dir,
        # 上层如果不传 prompt_codes，就走 no_location prompt 文件里的默认远端编码，
        # 避免地产 no_location 分支误复用 full prompt 的远端版本。
        prompt_codes=prompt_codes,
        system_prompt_override=system_prompt_override,
        model=model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        default_followup_history=DEFAULT_FOLLOWUP_HISTORY,
        default_followup_required_this_turn=DEFAULT_FOLLOWUP_REQUIRED_THIS_TURN,
        default_has_user_contact=DEFAULT_HAS_USER_CONTACT,
        default_resistance_control=DEFAULT_RESISTANCE_CONTROL,
        default_competitor_precheck=DEFAULT_COMPETITOR_PRECHECK,
        default_feature_topic=DEFAULT_FEATURE_TOPIC,
        build_control_messages=_build_control_messages,
        infer_runtime_controls_with_llm_parallel=infer_runtime_controls_with_llm_parallel,
        build_system_prompt_with_memory=_build_system_prompt_with_memory,
        build_prompt_override_from_cache_async=build_unified_prompt_agent_from_cache_async,
    )


__all__ = ["unified_fc"]
