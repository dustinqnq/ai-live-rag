from __future__ import annotations

"""汽车行业 no_location 运行时入口。

这里保持一份独立 runtime，是为了把“无点位话术”逻辑和原汽车 full prompt
彻底分开，允许两条链路并行存在、单独灰度和单独回滚。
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
    picked_fallback: str,
    picked_need_rewrite: int,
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
        default_competitor_precheck=DEFAULT_COMPETITOR_PRECHECK,
        default_feature_topic=DEFAULT_FEATURE_TOPIC,
        build_control_messages=_build_control_messages,
        infer_runtime_controls_with_llm_parallel=infer_runtime_controls_with_llm_parallel,
        build_system_prompt_with_memory=_build_system_prompt_with_memory,
        build_prompt_override_from_cache_async=build_unified_prompt_agent_from_cache_async,
        # 门店车型四分类回复策略（vehicle_reply_policy）后处理器：
        # 车型策略是门店级需求，不依赖转化类型，标准链路（小风车留资等）同样接入
        vehicle_context_post_processor=apply_vehicle_reply_policy,
    )


__all__ = ["unified_fc"]
