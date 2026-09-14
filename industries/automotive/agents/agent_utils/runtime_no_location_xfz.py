from __future__ import annotations

"""汽车行业小房子（xfz）商品链路专用 no_location 运行时入口。

本文件是小房子商品转化场景的无点位话术版本，与标准汽车 runtime_no_location 平行存在：
- 使用小房子专用的 Prompt 构建器（unified_prompt_agent_v2_no_location_xfz）
- 使用小房子专用的本地 Prompt 组装函数（prompts_no_location_xfz）
- 透传 live_mode / live_conversion / goods_info / location_dialogue_meta 等商品链路字段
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
    apply_vehicle_reply_policy,
    infer_runtime_controls_with_llm_parallel,
)
from .prompts_no_location_xfz import _build_system_prompt_with_memory
from ...prompts.unified_prompt_agent_v2_no_location_xfz import build_unified_prompt_agent_from_cache_async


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
    picked_fallback: str,
    picked_need_rewrite: int,
    cache_dir: Optional[str | Path] = None,
    prompt_codes: Optional[List[str]] = None,
    system_prompt_override: Optional[str] = None,
    live_mode: Any = None,
    live_conversion: str = "",
    goods_info: Optional[List[Dict[str, Any]]] = None,
    location_dialogue_meta: Optional[List[Any]] = None,
    model: str = DEFAULT_ANSWER_MODEL,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_tokens: int = 400,
) -> Dict[str, Any]:
    # 统一回复服务和控制协议仍复用原实现，只把 prompt 侧替换成 no_location 版本。
    # 这样汽车行业原有 full_location 行为与监控指标可以保持稳定。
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
        live_context=live_context,
        picked_fallback=picked_fallback,
        picked_need_rewrite=picked_need_rewrite,
        cache_dir=cache_dir,
        # 不主动注入 full prompt 的编码；上层留空时，自动使用 no_location 专属编码。
        prompt_codes=prompt_codes,
        system_prompt_override=system_prompt_override,
        live_mode=live_mode,
        live_conversion=live_conversion,
        goods_info=goods_info,
        location_dialogue_meta=location_dialogue_meta,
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
        # 门店车型四分类回复策略（vehicle_reply_policy）后处理器（全链路接入，与标准链路共用）
        vehicle_context_post_processor=apply_vehicle_reply_policy,
    )


__all__ = ["unified_fc"]
