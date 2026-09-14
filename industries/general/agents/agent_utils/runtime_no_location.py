from __future__ import annotations

"""通用行业 no_location 运行时入口。

这个文件刻意与原 full runtime 平行存在，而不是直接改原文件：
这样“有点位话术”的老链路可以保持不动，只让“无点位话术”项目切到这里。
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from common.llm_gateway.unified_client import DEFAULT_ANSWER_MODEL
from common.service.unified_reply_service import run_unified_reply

from ...prompts.unified_prompt_agent_v2_no_location import build_unified_prompt_agent_from_cache_async
from .controls import (
    DEFAULT_EXTERNAL_OBJECT_CONTEXT,
    DEFAULT_FEATURE_TOPIC,
    DEFAULT_FOLLOWUP_HISTORY,
    DEFAULT_FOLLOWUP_REQUIRED_THIS_TURN,
    DEFAULT_HAS_USER_CONTACT,
    DEFAULT_RESISTANCE_CONTROL,
    _build_control_messages,
    infer_runtime_controls_with_llm_parallel,
)
from .prompts_no_location import _build_system_prompt_with_memory

GENERAL_OBJECT_CONTROL_NAME = "external_object_context"
GENERAL_OBJECT_CONTROL_TIMING_NAME = "external_object_context_ms"
GENERAL_OBJECT_CONTROL_TIMING_DESC = "外部对象上下文"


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
    cached_industry: str = "",
    cache_dir: Optional[str | Path] = None,
    prompt_codes: Optional[List[str]] = None,
    system_prompt_override: Optional[str] = None,
    # 直播模式（1=坐播，2=机器人走播，3=主播提词），透传给声明需要的 Prompt 构建器
    live_mode: Any = None,
    # 转化方式（如 xfz/小房子），透传给声明需要的 Prompt 构建器
    live_conversion: str = "",
    # 商品详情列表，透传给声明需要的 Prompt 构建器
    goods_info: Optional[List[Dict[str, Any]]] = None,
    # 点位话术元数据列表，透传给声明需要的 Prompt 构建器
    location_dialogue_meta: Optional[List[Any]] = None,
    model: str = DEFAULT_ANSWER_MODEL,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_tokens: int = 200,
) -> Dict[str, Any]:
    # 这里沿用原 unified_reply_service 的控制协议，只替换成 no_location 的
    # prompt builder / system prompt builder。这样下游统计与控制块格式不需要重写。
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
        cached_industry=cached_industry,
        picked_fallback=picked_fallback,
        picked_need_rewrite=picked_need_rewrite,
        cache_dir=cache_dir,
        # no_location 分支通常不主动透传 full prompt_codes；若上层不传值，
        # 就由 no_location prompt 文件自己的默认编码生效，避免误拉到 full prompt。
        prompt_codes=prompt_codes,
        system_prompt_override=system_prompt_override,
        # 透传商品链路相关字段，由下游 Prompt 构建器按需消费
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
        default_competitor_precheck=DEFAULT_EXTERNAL_OBJECT_CONTEXT,
        default_feature_topic=DEFAULT_FEATURE_TOPIC,
        build_control_messages=_build_control_messages,
        infer_runtime_controls_with_llm_parallel=infer_runtime_controls_with_llm_parallel,
        build_system_prompt_with_memory=_build_system_prompt_with_memory,
        build_prompt_override_from_cache_async=build_unified_prompt_agent_from_cache_async,
        object_control_name=GENERAL_OBJECT_CONTROL_NAME,
        object_control_timing_name=GENERAL_OBJECT_CONTROL_TIMING_NAME,
        object_control_timing_desc=GENERAL_OBJECT_CONTROL_TIMING_DESC,
    )


__all__ = ["unified_fc"]
