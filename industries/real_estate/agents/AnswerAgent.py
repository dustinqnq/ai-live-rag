from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from common.llm_gateway.langfuse_config import configure_langfuse_env
from common.llm_gateway.langfuse_trace import log_langfuse_trace_context_async
from common.service.proactive_question_service import (
    generate_proactive_question_reply,
    normalize_proactive_trigger_reason,
)
from common.utils import (
    build_combined_answer_agent_timing_metrics,
    build_default_answer_agent_timing_metrics,
    build_standard_answer_agent_result,
    elapsed_ms_since,
    normalize_location_result_name,
)
from common.utils.cache_compat import load_sell_point_doc_compat
from common.utils.cache_file_cache import load_cache_json
from common.utils.identity_meta_policy import count_recent_identity_meta_replies
from common.utils.request_preprocess import is_emoji_only_comment, normalize_reply_live_nickname

configure_langfuse_env()

try:
    from langfuse import observe
except ImportError:  # pragma: no cover - runtime compatibility fallback
    try:
        from langfuse.decorators import observe
    except ImportError:
        def observe(*args, **kwargs):
            if args and callable(args[0]) and len(args) == 1 and not kwargs:
                return args[0]

            def _decorator(func):
                return func

            return _decorator
from ..prompts import (
    DEFAULT_REMOTE_PROMPT_CODES,
)
from .agent_utils import (
    unified_fc,
)
from .agent_utils.runtime_no_location import unified_fc as unified_fc_no_location

logger = logging.getLogger(__name__)


class AnswerAgent:
    """
    回答代理，结合以下功能：
      1) 意图识别（A/B/C + 可选的点位）
      2) 无上下文回答（用于A类问题）
      3) 有上下文回答（用于B类问题）

    输入：
      - data_id: 项目ID，用于加载`.cache/{data_id}/compressed.json`
      - question: 用户问题

    缓存加载规则（当前版本）：
      - 仅使用`compressed.json`
      - `raw.json`被此代理完全忽略

    上下文重组（为单个字符串）遵循以下格式：

        项目名: live_subjects

        问答对:
        qa(问: qa.question

        答: qa.answer)

        开场白: start_dialogue

        循环话术:
        dialogues_flattened（按列表顺序注入）

        点位介绍

        locations.name：locations.trigger_words
        locations.name.dialogues用'\\n'连接

        （每个点位块用'\\n\\n\\n'分隔）

        兜底回答:
        fallback_answers

    合并后的上下文仅用于"有上下文回答"路径。
    """

    # `full_location` 与 `no_location_dialogues` 是这次新增的分流开关。
    # 目的不是改老地产 full prompt，而是在“点位话术为空”时给一条完全独立的
    # no_location 提示词/运行时链路，避免影响已有点位回复能力。
    _LOCATION_CAPABILITY_FULL = "full_location"
    _LOCATION_CAPABILITY_NO_DIALOGUES = "no_location_dialogues"

    _ROLE_LINE_PATTERN = re.compile(r"^\s*([^:\n：]{1,24})\s*[:：]\s*(.*)$")
    _TEXT_NORMALIZE_PATTERN = re.compile(
        r"[\s\u3000,，。！？!?:：；、\"'“”‘’（）()\[\]{}<>《》·…—\-]+"
    )
    _LOCATION_ACTION_KEYWORDS = (
        "带我看",
        "带您看",
        "带看",
        "想看",
        "想看看",
        "看看",
        "看下",
        "看一下",
        "看一看",
        "去看",
        "切到",
        "转到",
        "移动到",
        "镜头给到",
        "镜头切到",
        "给我看",
        "展示",
        "拍下",
        "拍一下",
        "拍一拍",
    )
    _LOCATION_INVITATION_KEYWORDS = (
        "想看哪里",
        "想看哪个",
        "看哪个房间",
        "看哪个空间",
        "带您看哪个",
        "您说一个点位",
        "说一个点位",
        "要不要看样板间",
    )
    _LOCATION_INFO_QUERY_KEYWORDS = (
        "多少钱",
        "价格",
        "总价",
        "单价",
        "首付",
        "月供",
        "面积",
        "多大",
        "几平",
        "多少平",
        "怎么样",
        "好不好",
        "能不能",
        "可不可以",
        "有没有",
    )
    _LOCATION_SHORT_SUFFIXES = ("呢", "呀", "啊", "吗", "嘛", "么", "哈", "吧")
    _ASSISTANT_ROLE_ALIASES = {
        "回答",
        "回答内容",
        "回复",
        "主播",
        "ai",
        "助手",
        "顾问",
        "置业",
        "销售",
        "assistant",
        "bot",
        "客服",
    }
    _VALID_DIALOGUE_ROLES = {"user", "assistant"}
    # 身份类闲聊首次命中仍按概率回应；近 5 个 user 轮次内一旦已有有效回复，
    # 后续规则命中的身份咨询直接静默，避免连续承接显得更像模板机。
    _IDENTITY_META_REPLY_PROBABILITY = 0.5
    _IDENTITY_META_USER_TURN_WINDOW = 5
    _IDENTITY_META_SHORT_UTTERANCES = (
        "ai",
        "ai?",
        "ai？",
        "机器人",
        "机器人?",
        "机器人？",
        "真人",
        "真人?",
        "真人？",
        "录播",
        "录播?",
        "录播？",
        "假人",
        "假人?",
        "假人？",
        "主播?",
        "主播？",
        "主播本人?",
        "主播本人？",
        "客服?",
        "客服？",
        "chatgpt?",
        "chatgpt？",
        "deepseek?",
        "deepseek？",
    )
    _IDENTITY_META_SHORT_UTTERANCES_COMPACT = {
        "ai",
        "机器人",
        "真人",
        "录播",
        "假人",
        "主播",
        "主播本人",
        "客服",
        "chatgpt",
        "deepseek",
    }
    _IDENTITY_META_QUESTION_PATTERNS = (
        re.compile(r"你是.{0,6}(机器人|ai|人工智能|真人|客服|主播)"),
        re.compile(r"(是不是|是吗|真的假的|真.?假).{0,6}(机器人|ai|真人|录播)"),
        re.compile(r"(主播|你).{0,4}(在吗|本人吗|真人吗|露脸吗)"),
        re.compile(r"(chatgpt|deepseek|大模型).{0,6}(吗|呀|啊|\?)?"),
        # 短句场景单独放宽，让“AI？”“真人？”“录播？”这类极短评论也能命中降频。
        re.compile(r"^(ai|机器人|真人|录播|假人|主播|主播本人|客服|chatgpt|deepseek)(吗|呀|啊|呢|哈)?[?？!]?$"),
    )
    _IDENTITY_META_FORCE_PATTERNS = (
        re.compile(r"你是.{0,8}(ai助手|ai助理|ai直播|机器人|ai|人工智能|大模型|真人|客服|主播)"),
        re.compile(r"^(ai直播|ai主播|ai助理|ai助手|机器人直播)(吧|吗|啊|呢|呀|了|\?)?$"),
        re.compile(r"(不像|不太像|不像是|不是|感觉不是).{0,6}(真人|主播本人|人)"),
    )
    _IDENTITY_META_EXCLUDE_PATTERNS = (
        # “想看看机器人/带我看看主播”这类动作意图应交给大模型判断，不做前置静默。
        re.compile(r"(看看|看下|看一下|想看|想看看|带我看).{0,8}(机器人|镜头|录播|真人|假人|主播本人|主播|客服|ai|人工智能|大模型|chatgpt|deepseek)"),
        # “机器人/镜头移动到哪里”属于点位控制，不应误判为身份类闲聊。
        re.compile(r"(机器人|镜头).{0,8}(移动|切|转|去|到|给我看|带我看|看看|看下|切到)"),
        # “AI功能/语音助手/大模型车机”属于产品咨询，也不应被静默。
        re.compile(r"(ai|人工智能|大模型|deepseek|chatgpt).{0,8}(功能|语音|座舱|车机|助手|智驾|导航|配置|版本|芯片)"),
    )

    def __init__(
        self,
        *,
        model: str = "my-openai-model-gpt-5.4",
        cache_root: str = ".cache",
    ) -> None:
        self._model = model
        self._cache_root = Path(cache_root)

    # ------------------------------------------------------------------
    # 公共API
    # ------------------------------------------------------------------
    @observe(name="answer")
    async def run_async(
        self,
        *,
        question: str,
        messages: Optional[List[Dict[str, str]]] = None,
        user_nick_name: str = "",
        data_id: str,
        live_context: Optional[Dict[str, Any]] = None,
        proactive_trigger_reason: str = "",
    ) -> Dict[str, Any]:
        """
        主入口（异步）- 统一单次Prompt版本。

        Args:
            question: 用户问题
            data_id: 项目ID，用于加载`.cache/{data_id}/compressed.json`

        返回一个字典，至少包含：
          - type: "location" | "ans_gut" | "ans_context"
          - answer: str（用于ans_gut / ans_context）
          - location: str（用于type == "location"）
          - class: "A" | "B" | "C"（意图分类结果，如果可用）
        ## 类别
        A，无需文档：用户的问题或者评论仅在打招呼、闲聊，例如你好，你是机器人吗；
        B，需要文档：用户的问题涉及到项目的具体信息，需要查看文档才能进行回复，例如询问价格、项目位置、和竞品对比等；
        C，移动机器人：在直播现场存在机器人，当用户希望机器人移动到某个具体点位查看时，属于此种类别.
        """
        start_time = time.time()
        run_perf_start = time.perf_counter()
        timing_metrics: Dict[str, float] = build_default_answer_agent_timing_metrics()

        def _build_timing_payload(extra_metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
            return build_combined_answer_agent_timing_metrics(
                answer_agent_timing=timing_metrics,
                total_ms=elapsed_ms_since(run_perf_start),
                extra_metrics=extra_metrics,
            )

        log_langfuse_trace_context_async(
            logger,
            "RealEstateAnswerAgent.run_async",
            data_id=data_id,
            model=self._model,
        )
        # 需求约束：主动提问触发词统一到固定枚举，避免上游传值差异导致分支错判。
        input_prepare_start = time.perf_counter()
        normalized_proactive_trigger = normalize_proactive_trigger_reason(proactive_trigger_reason)
        normalized_user_nick_name = self._to_str(user_nick_name)
        sanitized_question = self._strip_prefixed_nickname(
            text=question,
            user_nick_name=normalized_user_nick_name,
        )
        conversation_messages = self._normalize_conversation_messages(messages=messages)
        conversation_messages = self._sanitize_user_messages_with_nickname(
            messages=conversation_messages,
            user_nick_name=normalized_user_nick_name,
        )
        # 仅普通问答场景补 question；主动提问场景只使用已有 messages，避免重复追加。
        if not normalized_proactive_trigger:
            conversation_messages = self._append_question_if_needed(
                question=sanitized_question,
                conversation_messages=conversation_messages,
            )
        timing_metrics["input_prepare_ms"] = elapsed_ms_since(input_prepare_start)
        question_mode = "multi_turn" if conversation_messages else "single_turn"
        logger.info(
            "[AnswerAgent] run_async started - mode: %s, user_nick_name: %s, question: %s..., data_id: %s, proactive_trigger: %s",
            question_mode,
            normalized_user_nick_name,
            self._question_preview(question=sanitized_question, conversation_messages=conversation_messages),
            data_id,
            normalized_proactive_trigger or "none",
        )
        
        user_prompt_prepare_start = time.perf_counter()
        user_prompt = self._build_dialogue_user_prompt(
            question=sanitized_question,
            conversation_messages=conversation_messages,
        )
        latest_user_text = self._extract_latest_user_utterance(
            question=sanitized_question,
            conversation_messages=conversation_messages,
        )
        timing_metrics["user_prompt_prepare_ms"] = elapsed_ms_since(user_prompt_prepare_start)
        logger.info(
            "[AnswerAgent] user prompt prepared - mode: %s, raw_question_len: %s, merged_prompt_len: %s, latest_user_text: %s",
            question_mode,
            self._question_text_length(conversation_messages=conversation_messages),
            len(user_prompt),
            latest_user_text[:80],
        )

        # 身份类闲聊（如“你是机器人吗/是真人吗/录播吗”）沿用本地规则识别，
        # 首次按概率回应，近 5 个 user 轮次内已有回复时强制静默。
        identity_meta_precheck_start = time.perf_counter()
        if is_emoji_only_comment(latest_user_text):
            timing_metrics["identity_meta_precheck_ms"] = elapsed_ms_since(identity_meta_precheck_start)
            total_elapsed = time.time() - start_time
            logger.info(
                "[AnswerAgent] emoji-only comment filtered - latest_user_text: %s, total_time: %.3fs",
                latest_user_text[:80],
                total_elapsed,
            )
            return build_standard_answer_agent_result(
                result_type="irrelevant",
                intent="其他",
                result_class="其他",
                answer="",
                location="",
                is_rewrite_fallback=False,
                runtime_controls={
                    "emoji_only_comment_hit": True,
                    "emoji_only_comment_reason": "bracketed_emoji_only",
                    "emoji_only_comment_filtered": True,
                },
                llm_metrics={},
                timing_metrics=_build_timing_payload(),
            )
        # 当前问题和历史问题统一复用现有身份咨询规则；若近 5 个 user 轮次内
        # 已经出现过一次非空回复，则本轮直接静默，不再执行 50% 随机判断。
        recent_identity_reply_count = count_recent_identity_meta_replies(
            messages=conversation_messages,
            identity_matcher=self._detect_identity_meta_question,
            user_turn_window=self._IDENTITY_META_USER_TURN_WINDOW,
        )
        identity_reply_limit_hit = (
            recent_identity_reply_count >= 1
            and bool(self._detect_identity_meta_question(latest_user_text))
        )
        should_silence_meta, meta_hit_reason, meta_probability = self._should_silence_identity_meta_question(
            latest_user_text=latest_user_text,
            force_silence=identity_reply_limit_hit,
        )
        timing_metrics["identity_meta_precheck_ms"] = elapsed_ms_since(identity_meta_precheck_start)
        logger.info(
            "[AnswerAgent] identity_meta precheck - hit: %s, should_silence: %s, probability: %.2f, recent_reply_count: %s, reply_limit_hit: %s, reason: %s",
            bool(meta_hit_reason),
            should_silence_meta,
            meta_probability,
            recent_identity_reply_count,
            identity_reply_limit_hit,
            meta_hit_reason or "none",
        )
        if should_silence_meta:
            total_elapsed = time.time() - start_time
            logger.info(
                "[AnswerAgent] identity_meta silence applied - latest_user_text: %s, total_time: %.3fs",
                latest_user_text[:80],
                total_elapsed,
            )
            return build_standard_answer_agent_result(
                result_type="irrelevant",
                intent="其他",
                result_class="其他",
                answer="",
                location="",
                is_rewrite_fallback=False,
                runtime_controls={
                    "identity_meta_hit": True,
                    "identity_meta_hit_reason": meta_hit_reason,
                    "identity_meta_silenced": True,
                    "identity_meta_reply_probability": meta_probability,
                    "identity_meta_recent_reply_count": recent_identity_reply_count,
                    "identity_meta_reply_limit_hit": identity_reply_limit_hit,
                },
                llm_metrics={},
                timing_metrics=_build_timing_payload(),
            )

        # 只要触发开关有效，就直接进入主动提问链路，不走常规A/B/C问答流程。
        if normalized_proactive_trigger:
            logger.info(
                "[AnswerAgent] proactive_question branch started - trigger: %s",
                normalized_proactive_trigger,
            )
            proactive_generation_start = time.perf_counter()
            proactive_reply, llm_metrics, used_fallback = await generate_proactive_question_reply(
                model=self._model,
                cache_dir=self._cache_root / str(data_id),
                trigger_reason=normalized_proactive_trigger,
                user_nick_name=normalized_user_nick_name,
                latest_user_text=latest_user_text,
                question=sanitized_question,
                conversation_messages=conversation_messages,
            )
            timing_metrics["proactive_generation_ms"] = elapsed_ms_since(proactive_generation_start)
            total_elapsed = time.time() - start_time
            logger.info(
                "[AnswerAgent] proactive_question completed - answer_length: %s, fallback: %s, total_time: %.3fs",
                len(proactive_reply),
                used_fallback,
                total_elapsed,
            )
            return build_standard_answer_agent_result(
                result_type="proactive_question",
                intent="主动提问",
                result_class="主动提问",
                answer=self._normalize_answer_user_anchor(
                    answer=proactive_reply,
                    user_nick_name=normalized_user_nick_name,
                    conversation_messages=conversation_messages,
                ),
                location="",
                is_rewrite_fallback=used_fallback,
                runtime_controls={
                    "proactive_trigger_reason": normalized_proactive_trigger,
                },
                llm_metrics=llm_metrics,
                timing_metrics=_build_timing_payload(),
            )

        try:
            logger.info(f"[AnswerAgent] Loading compressed payload for data_id: {data_id}")
            payload_load_start = time.perf_counter()
            payload = self._load_compressed_payload(data_id)
            timing_metrics["payload_load_ms"] = elapsed_ms_since(payload_load_start)
            logger.info(f"[AnswerAgent] Payload loaded successfully")
        except Exception as e:
            logger.error(f"[AnswerAgent] Failed to load payload: {str(e)}")
            logger.error(f"[AnswerAgent] Traceback: {traceback.format_exc()}")
            raise

        try:
            logger.info(f"[AnswerAgent] Loading strict QA items for data_id: {data_id}")
            strict_qa_load_start = time.perf_counter()
            strict_items = self._load_strict_qa_items(data_id)
            timing_metrics["strict_qa_load_ms"] = elapsed_ms_since(strict_qa_load_start)
            logger.info(f"[AnswerAgent] Loaded {len(strict_items)} strict QA items")
        except Exception as e:
            logger.error(f"[AnswerAgent] Failed to load strict QA: {str(e)}")
            logger.error(f"[AnswerAgent] Traceback: {traceback.format_exc()}")
            raise

        sell_point_load_start = time.perf_counter()
        sell_point_doc = self._load_sell_point_doc(data_id)
        timing_metrics["sell_point_load_ms"] = elapsed_ms_since(sell_point_load_start)
        logger.info(
            "[AnswerAgent] Loaded sell_point document - has_result: %s",
            isinstance(sell_point_doc.get("result"), dict),
        )

        try:
            logger.info(f"[AnswerAgent] Building unified prompt input")
            unified_input_build_start = time.perf_counter()
            unified_input = self._build_unified_prompt_input(payload)
            unified_input["question"] = user_prompt
            unified_input["conversation_messages"] = conversation_messages
            unified_input["strict_qa"] = strict_items
            timing_metrics["unified_input_build_ms"] = elapsed_ms_since(unified_input_build_start)
            logger.info(f"[AnswerAgent] Unified input built - qa_count: {len(unified_input.get('qa', []))}, strict_qa_count: {len(strict_items)}, fallback_count: {len(unified_input.get('fallback_answers', []))}")
        except Exception as e:
            logger.error(f"[AnswerAgent] Failed to build unified input: {str(e)}")
            logger.error(f"[AnswerAgent] Traceback: {traceback.format_exc()}")
            raise

        local_location_followup_start = time.perf_counter()
        local_followup_location = self._resolve_recent_location_followup(
            latest_user_text=latest_user_text,
            conversation_messages=conversation_messages,
            payload=payload,
        )
        if local_followup_location:
            timing_metrics["result_transform_ms"] = elapsed_ms_since(local_location_followup_start)
            total_elapsed = time.time() - start_time
            result = build_standard_answer_agent_result(
                result_type="location",
                intent="点位问题",
                result_class="C",
                answer="",
                location=local_followup_location,
                is_rewrite_fallback=False,
                runtime_controls={
                    "local_location_followup_hit": True,
                    "local_location_followup_location": local_followup_location,
                },
                llm_metrics={},
                timing_metrics=_build_timing_payload(),
            )
            logger.info(
                "[AnswerAgent] local location follow-up resolved - location: %s, latest_user_text: %s, total_time: %.3fs",
                local_followup_location,
                latest_user_text[:80],
                total_elapsed,
            )
            return result

        try:
            logger.info(f"[AnswerAgent] Calling unified_fc with model: {self._model}")
            llm_start = time.time()
            unified_fc_start = time.perf_counter()
            cache_dir = self._cache_root / str(data_id)
            location_capability_mode = self._to_str(unified_input.get("location_capability_mode"))
            # 这里保留 full_location 分支的原始 unified_fc 调用，
            # no_location 只在外层加一条平行分支，避免共享参数改动波及老链路。
            if location_capability_mode == self._LOCATION_CAPABILITY_NO_DIALOGUES:
                unified_result = await unified_fc_no_location(
                    question=unified_input["question"],
                    conversation_messages=unified_input["conversation_messages"],
                    user_nick_name=normalized_user_nick_name,
                    live_subjects=unified_input["live_subjects"],
                    start_dialogue=unified_input["start_dialogue"],
                    locations=unified_input["locations"],
                    dialogues_flattened=unified_input["dialogues_flattened"],
                    qa=unified_input["qa"],
                    strict_qa=unified_input["strict_qa"],
                    fallback_answers=unified_input["fallback_answers"],
                    sell_point_doc=sell_point_doc,
                    live_context=live_context or {},
                    live_conversion=unified_input.get("live_conversion", ""),
                    goods_info=unified_input.get("goods_info", []),
                    picked_fallback=unified_input["picked_fallback"],
                    picked_need_rewrite=unified_input["picked_need_rewrite"],
                    cache_dir=cache_dir,
                    model=self._model,
                )
                unified_result = self._coerce_no_location_unified_result(
                    unified_result,
                    fallback_reply=self._to_str(unified_input.get("picked_fallback")),
                    fallback_need_rewrite=int(unified_input.get("picked_need_rewrite") or 2),
                )
            else:
                unified_result = await unified_fc(
                    question=unified_input["question"],
                    conversation_messages=unified_input["conversation_messages"],
                    user_nick_name=normalized_user_nick_name,
                    live_subjects=unified_input["live_subjects"],
                    start_dialogue=unified_input["start_dialogue"],
                    locations=unified_input["locations"],
                    dialogues_flattened=unified_input["dialogues_flattened"],
                    qa=unified_input["qa"],
                    strict_qa=unified_input["strict_qa"],
                    fallback_answers=unified_input["fallback_answers"],
                    sell_point_doc=sell_point_doc,
                    live_context=live_context or {},
                    live_conversion=unified_input.get("live_conversion", ""),
                    goods_info=unified_input.get("goods_info", []),
                    picked_fallback=unified_input["picked_fallback"],
                    picked_need_rewrite=unified_input["picked_need_rewrite"],
                    cache_dir=cache_dir,
                    prompt_codes=list(DEFAULT_REMOTE_PROMPT_CODES),
                    model=self._model,
                )
            llm_elapsed = time.time() - llm_start
            timing_metrics["unified_fc_ms"] = elapsed_ms_since(unified_fc_start)
            logger.info(f"[AnswerAgent] unified_fc completed in {llm_elapsed:.3f}s")
            logger.info(
                "[AnswerAgent] unified_result summary - type: %s, class: %s, answer_len: %s, has_location: %s",
                unified_result.get("type"),
                unified_result.get("class"),
                len(self._to_str(unified_result.get("reply_content"))),
                bool(self._to_str(unified_result.get("location"))),
            )
        except Exception as e:
            logger.error(f"[AnswerAgent] unified_fc failed: {str(e)}")
            logger.error(f"[AnswerAgent] Traceback: {traceback.format_exc()}")
            raise

        inner_type = unified_result.get("type", "")
        raw_class = unified_result.get("class", "")
        raw_intent = self._to_str(unified_result.get("intent"))
        raw_answer = unified_result.get("reply_content", "")
        loc = unified_result.get("location")
        need_rewrite = unified_result.get("need_rewrite")
        runtime_controls = unified_result.get("runtime_controls")
        nickname_safety_control = (
            runtime_controls.get("nickname_safety")
            if isinstance(runtime_controls, dict)
            else None
        )
        llm_metrics = unified_result.get("llm_metrics")
        downstream_timing_metrics = (
            unified_result.get("timing_metrics")
            if isinstance(unified_result.get("timing_metrics"), dict)
            else {}
        )
        result_transform_start = time.perf_counter()
        
        logger.info(
            f"[AnswerAgent] Processing result - type: {inner_type}, class: {raw_class}, "
            f"runtime_controls: {runtime_controls}"
        )

        if inner_type == "location" and loc:
            normalized_loc = normalize_location_result_name(loc, payload.get("locations"))
            timing_metrics["result_transform_ms"] = elapsed_ms_since(result_transform_start)
            result = build_standard_answer_agent_result(
                result_type="location",
                intent=raw_intent,
                result_class=raw_class or "C",
                answer="",
                location=normalized_loc,
                is_rewrite_fallback=False,
                runtime_controls=runtime_controls,
                llm_metrics=llm_metrics,
                timing_metrics=_build_timing_payload(downstream_timing_metrics),
            )
            logger.info(f"[AnswerAgent] Returning location result: {result}")
            return result

        if inner_type == "irrelevant":
            timing_metrics["result_transform_ms"] = elapsed_ms_since(result_transform_start)
            result = build_standard_answer_agent_result(
                result_type="irrelevant",
                intent=raw_intent,
                result_class="其他",
                answer="",
                location="",
                is_rewrite_fallback=False,
                runtime_controls=runtime_controls,
                llm_metrics=llm_metrics,
                timing_metrics=_build_timing_payload(downstream_timing_metrics),
            )
            logger.info(f"[AnswerAgent] Returning irrelevant result")
            return result

        if inner_type == "ans_gut":
            timing_metrics["result_transform_ms"] = elapsed_ms_since(result_transform_start)
            result = build_standard_answer_agent_result(
                result_type="ans_gut",
                intent=raw_intent,
                result_class=raw_class or "A",
                answer=self._normalize_answer_user_anchor(
                    answer=raw_answer,
                    user_nick_name=normalized_user_nick_name,
                    conversation_messages=conversation_messages,
                    nickname_safety_control=nickname_safety_control,
                ),
                location="",
                is_rewrite_fallback=False,
                runtime_controls=runtime_controls,
                llm_metrics=llm_metrics,
                timing_metrics=_build_timing_payload(downstream_timing_metrics),
            )
            logger.info(f"[AnswerAgent] Returning ans_gut result - answer_length: {len(raw_answer)}")
            return result

        if inner_type == "ans_context":
            final_answer = raw_answer

            timing_metrics["result_transform_ms"] = elapsed_ms_since(result_transform_start)
            result = build_standard_answer_agent_result(
                result_type="ans_context",
                intent=raw_intent,
                result_class=raw_class or "B",
                answer=self._normalize_answer_user_anchor(
                    answer=final_answer,
                    user_nick_name=normalized_user_nick_name,
                    conversation_messages=conversation_messages,
                    nickname_safety_control=nickname_safety_control,
                ),
                location="",
                is_rewrite_fallback=need_rewrite == 1,
                runtime_controls=runtime_controls,
                llm_metrics=llm_metrics,
                timing_metrics=_build_timing_payload(downstream_timing_metrics),
            )
            total_elapsed = time.time() - start_time
            logger.info(f"[AnswerAgent] Returning ans_context result - class: {result['class']}, is_rewrite_fallback: {result['is_rewrite_fallback']}, total_time: {total_elapsed:.3f}s")
            return result

        # Fallback for unknown type
        logger.warning(f"[AnswerAgent] Unknown inner_type: {inner_type}, returning default ans_context")
        total_elapsed = time.time() - start_time
        logger.info(f"[AnswerAgent] run_async completed in {total_elapsed:.3f}s")
        timing_metrics["result_transform_ms"] = elapsed_ms_since(result_transform_start)
        return build_standard_answer_agent_result(
            result_type="ans_context",
            intent=raw_intent,
            result_class="B",
            answer="",
            location="",
            is_rewrite_fallback=False,
            runtime_controls=runtime_controls,
            llm_metrics=llm_metrics,
            timing_metrics=_build_timing_payload(downstream_timing_metrics),
        )

    def run(
        self,
        *,
        question: str,
        messages: Optional[List[Dict[str, str]]] = None,
        user_nick_name: str = "",
        data_id: str,
        live_context: Optional[Dict[str, Any]] = None,
        proactive_trigger_reason: str = "",
    ) -> Dict[str, Any]:
        """
        同步便捷包装器。

        Args:
            question: 用户问题
            data_id: 项目ID，用于加载`.cache/{data_id}/compressed.json`
        """
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            return loop.run_until_complete(
                self.run_async(
                    question=question,
                    messages=messages,
                    user_nick_name=user_nick_name,
                    data_id=data_id,
                    live_context=live_context,
                    proactive_trigger_reason=proactive_trigger_reason,
                )
            )
        finally:
            try:
                # 关闭事件循环之前取消所有待处理的任务
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                loop.close()
            finally:
                asyncio.set_event_loop(None)

    # ------------------------------------------------------------------
    # 内部辅助函数：缓存加载和上下文构建
    # ------------------------------------------------------------------
    @staticmethod
    def _to_str(value: Any) -> str:
        """将任意值转换为字符串，None 返回空字符串。"""
        return "" if value is None else str(value).strip()

    @classmethod
    def _split_role_line(cls, line: str) -> Tuple[str, str]:
        match = cls._ROLE_LINE_PATTERN.match(cls._to_str(line))
        if not match:
            return "", ""
        return cls._to_str(match.group(1)), cls._to_str(match.group(2))

    @classmethod
    def _is_answer_role(cls, role: str) -> bool:
        role_key = cls._to_str(role).lower()
        return role_key in cls._ASSISTANT_ROLE_ALIASES

    @classmethod
    def _extract_last_user_utterance(cls, user_prompt: str) -> str:
        lines = [line.strip() for line in cls._to_str(user_prompt).splitlines() if line.strip()]
        for line in reversed(lines):
            role, content = cls._split_role_line(line)
            if role and content:
                if cls._is_answer_role(role):
                    continue
                return content
        return lines[-1] if lines else ""

    @classmethod
    def _normalize_conversation_messages(
        cls,
        *,
        messages: Optional[List[Dict[str, str]]],
    ) -> List[Dict[str, str]]:
        if not isinstance(messages, list):
            return []

        normalized: List[Dict[str, str]] = []
        for item in messages:
            if not isinstance(item, dict):
                continue
            role = cls._to_str(item.get("role")).lower()
            content = cls._to_str(item.get("content"))
            if role not in cls._VALID_DIALOGUE_ROLES or not content:
                continue
            normalized.append({"role": role, "content": content})
        return normalized

    @classmethod
    def _strip_prefixed_nickname(cls, *, text: str, user_nick_name: str) -> str:
        raw = cls._to_str(text)
        nick = cls._to_str(user_nick_name)
        if not raw or not nick:
            return raw
        prefix, content = cls._split_role_line(raw)
        if not (prefix and content):
            return raw
        prefix_norm = cls._normalize_match_text(prefix)
        nick_norm = cls._normalize_match_text(nick)
        if prefix_norm and nick_norm and prefix_norm == nick_norm:
            return content
        return raw

    @classmethod
    def _sanitize_user_messages_with_nickname(
        cls,
        *,
        messages: List[Dict[str, str]],
        user_nick_name: str,
    ) -> List[Dict[str, str]]:
        nick = cls._to_str(user_nick_name)
        if not nick:
            return messages
        sanitized: List[Dict[str, str]] = []
        for item in messages:
            role = cls._to_str(item.get("role")).lower()
            content = cls._to_str(item.get("content"))
            if role == "user" and content:
                content = cls._strip_prefixed_nickname(
                    text=content,
                    user_nick_name=nick,
                )
            sanitized.append({"role": role, "content": content})
        return sanitized

    @classmethod
    def _append_question_if_needed(
        cls,
        *,
        question: str,
        conversation_messages: List[Dict[str, str]],
    ) -> List[Dict[str, str]]:
        q_text = cls._to_str(question)
        if not q_text:
            return conversation_messages
        if conversation_messages:
            last_role = cls._to_str(conversation_messages[-1].get("role")).lower()
            last_content = cls._to_str(conversation_messages[-1].get("content"))
            if last_role == "user" and last_content == q_text:
                return conversation_messages
        return conversation_messages + [{"role": "user", "content": q_text}]

    @classmethod
    def _extract_last_user_from_messages(
        cls,
        messages: List[Dict[str, str]],
    ) -> str:
        for msg in reversed(messages):
            if cls._to_str(msg.get("role")).lower() == "user":
                content = cls._to_str(msg.get("content"))
                if content:
                    return content
        return ""

    def _extract_latest_user_utterance(
        self,
        *,
        question: str,
        conversation_messages: List[Dict[str, str]],
    ) -> str:
        if conversation_messages:
            return self._extract_last_user_from_messages(conversation_messages)
        return self._extract_last_user_utterance(self._to_str(question))

    def _build_dialogue_user_prompt(
        self,
        *,
        question: str,
        conversation_messages: List[Dict[str, str]],
    ) -> str:
        if conversation_messages:
            return self._extract_last_user_from_messages(conversation_messages)
        return self._to_str(question)

    @classmethod
    def _normalize_answer_user_anchor(
        cls,
        *,
        answer: str,
        user_nick_name: str,
        conversation_messages: Optional[List[Dict[str, str]]] = None,
        nickname_safety_control: Optional[Dict[str, Any]] = None,
    ) -> str:
        return normalize_reply_live_nickname(
            answer,
            user_nick_name,
            conversation_messages=conversation_messages,
            nickname_safety_control=nickname_safety_control,
        )

    def _question_preview(self, *, question: str, conversation_messages: List[Dict[str, str]]) -> str:
        if not conversation_messages:
            return question[:80]
        tail = conversation_messages[-3:]
        merged = " | ".join(
            f"{self._to_str(item.get('role'))}: {self._to_str(item.get('content'))}"
            for item in tail
        )
        return merged[:80]

    def _question_text_length(self, *, conversation_messages: List[Dict[str, str]]) -> int:
        return sum(len(self._to_str(item.get("content"))) for item in conversation_messages)

    @classmethod
    def _normalize_match_text(cls, text: str) -> str:
        normalized = cls._TEXT_NORMALIZE_PATTERN.sub("", cls._to_str(text).lower())
        return normalized

    @classmethod
    def _detect_identity_meta_question(cls, text: str) -> Optional[str]:
        """识别“你是不是机器人/AI/录播/真人”类身份闲聊。

        该识别只用于前置降频，不改变主链路里的正式意图分类。
        同时显式排除点位控制和 AI 功能咨询，避免误伤正常业务问题。
        对仅提及关键词但语义不明确的说法，统一交给大模型主链路判断。
        """
        content = cls._to_str(text).lower()
        if not content:
            return None
        compact_content = cls._normalize_match_text(content)

        for pattern in cls._IDENTITY_META_FORCE_PATTERNS:
            if pattern.search(content) or pattern.search(compact_content):
                return pattern.pattern

        for pattern in cls._IDENTITY_META_EXCLUDE_PATTERNS:
            if pattern.search(content) or pattern.search(compact_content):
                return None

        # 超短句优先兜住“一两个词+问号”的直播间常见发言，
        # 避免只靠长句模式导致“AI？”“真人？”漏判。
        if content in cls._IDENTITY_META_SHORT_UTTERANCES or compact_content in cls._IDENTITY_META_SHORT_UTTERANCES_COMPACT:
            return "short_utterance"

        for pattern in cls._IDENTITY_META_QUESTION_PATTERNS:
            if pattern.search(content) or pattern.search(compact_content):
                return pattern.pattern

        return None

    @classmethod
    def _should_silence_identity_meta_question(
        cls,
        *,
        latest_user_text: str,
        probability: Optional[float] = None,
        force_silence: bool = False,
    ) -> Tuple[bool, str, float]:
        """命中身份类问题后，优先执行频控上限，否则按概率决定是否空回复。"""
        hit_reason = cls._detect_identity_meta_question(latest_user_text)
        effective_probability = (
            cls._IDENTITY_META_REPLY_PROBABILITY
            if probability is None
            else max(0.0, min(float(probability), 1.0))
        )
        if not hit_reason:
            return False, "", effective_probability
        # 命中近 5 轮最多回复一次的上限时，优先强制静默，
        # 避免继续抽取 50% 概率后再次回答同类身份问题。
        if force_silence:
            return True, hit_reason, effective_probability
        should_silence = random.random() >= effective_probability
        return should_silence, hit_reason, effective_probability

    def _load_compressed_payload(self, data_id: str) -> Dict[str, Any]:
        """
        仅加载`.cache/{id}/compressed.json`。

        返回：
          - 完整的压缩载荷作为字典。

        注意：
          - `raw.json`在此版本中被故意忽略。
          - 如果`compressed.json`缺失或无效，抛出异常。
        """
        base_dir = self._cache_root / str(data_id)
        compressed_path = base_dir / "compressed.json"

        try:
            compressed = load_cache_json(compressed_path)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"compressed.json not found for id={data_id!r} at {compressed_path}"
            ) from exc

        if not isinstance(compressed, dict):
            raise ValueError(
                f"compressed.json for id={data_id!r} must be a JSON object."
            )

        return compressed

    def _load_merged_payload(self, data_id: str) -> Dict[str, Any]:
        """
        兼容旧命名：历史上该方法名为`_load_merged_payload`，当前实际仅加载compressed.json。
        """
        return self._load_compressed_payload(data_id)

    @classmethod
    def _normalize_trigger_words(cls, trigger_words: Any) -> List[str]:
        values: List[str] = []
        if isinstance(trigger_words, list):
            for item in trigger_words:
                token = cls._to_str(item)
                if token:
                    values.append(token)
        else:
            raw = cls._to_str(trigger_words)
            if raw:
                parts = raw.replace("，", ",").split(",")
                values.extend(cls._to_str(part) for part in parts if cls._to_str(part))

        dedup: List[str] = []
        for token in values:
            if token not in dedup:
                dedup.append(token)
        return dedup

    def _normalize_from_compressed(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        参考汽车行业注入链路：先将compressed.json规整为稳定结构，再注入运行时记忆模块。
        """
        live_subjects = self._to_str(data.get("live_subjects"))
        start_dialogue = self._to_str(data.get("start_dialogue"))

        dialogues_flattened_raw = data.get("dialogues_flattened") or []
        dialogues_flattened: List[str] = []
        if isinstance(dialogues_flattened_raw, list):
            for item in dialogues_flattened_raw:
                text = self._to_str(item)
                if text:
                    dialogues_flattened.append(text)
        else:
            text = self._to_str(dialogues_flattened_raw)
            if text:
                dialogues_flattened.append(text)

        qa_raw = data.get("qa") or []
        qa_list: List[Dict[str, Any]] = []
        if isinstance(qa_raw, list):
            for item in qa_raw:
                if not isinstance(item, dict):
                    continue
                q = self._to_str(item.get("question"))
                a = self._to_str(item.get("answer"))
                if not (q or a):
                    continue
                nr_raw = item.get("need_rewrite")
                nr = nr_raw if isinstance(nr_raw, int) and nr_raw in (1, 2) else 2
                qa_list.append(
                    {
                        "question": q,
                        "answer": a,
                        "need_rewrite": nr,
                    }
                )

        locations_raw = data.get("locations") or []
        locations: List[Dict[str, Any]] = []
        if isinstance(locations_raw, list):
            for loc in locations_raw:
                if not isinstance(loc, dict):
                    continue
                name = self._to_str(loc.get("name"))
                if not name:
                    continue

                dialogues = loc.get("dialogues") or []
                dialogue_lines: List[str] = []
                if isinstance(dialogues, list):
                    for d in dialogues:
                        line = self._to_str(d)
                        if line:
                            dialogue_lines.append(line)
                else:
                    line = self._to_str(dialogues)
                    if line:
                        dialogue_lines.append(line)

                locations.append(
                    {
                        "name": name,
                        "trigger_words": self._normalize_trigger_words(loc.get("trigger_words")),
                        "dialogues": dialogue_lines,
                    }
                )

        fallback_raw = data.get("fallback_answers") or []
        fallback_answers: List[Dict[str, Any]] = []
        if isinstance(fallback_raw, list):
            for item in fallback_raw:
                if isinstance(item, dict):
                    content = self._to_str(item.get("content"))
                    nr_raw = item.get("need_rewrite")
                    nr = nr_raw if isinstance(nr_raw, int) and nr_raw in (1, 2) else 2
                else:
                    content = self._to_str(item)
                    nr = 2
                if not content:
                    continue
                fallback_answers.append(
                    {
                        "content": content,
                        "need_rewrite": nr,
                    }
                )

        return {
            "live_subjects": live_subjects,
            "start_dialogue": start_dialogue,
            "dialogues_flattened": dialogues_flattened,
            "qa": qa_list,
            "locations": locations,
            "fallback_answers": fallback_answers,
            "live_conversion": self._to_str(data.get("live_conversion") or data.get("live_conversation")),
            "goods_info": [
                dict(item)
                for item in data.get("goods_info", [])
                if isinstance(item, dict)
            ]
            if isinstance(data.get("goods_info"), list)
            else [],
        }

    def _load_strict_qa_items(self, data_id: str) -> List[Dict[str, str]]:
        """
        加载`.cache/{id}/strict_qa.json`（版本化）。
        返回项目列表：[{"id": ..., "question": ..., "answer": ...}, ...]
        """
        base_dir = self._cache_root / str(data_id)
        strict_path = base_dir / "strict_qa.json"

        try:
            doc = load_cache_json(strict_path)
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(doc, dict) or doc.get("version") != 1:
            return []
        items = doc.get("items")
        if not isinstance(items, list):
            return []

        out: List[Dict[str, str]] = []
        for it in items:
            if not isinstance(it, dict):
                continue
            _id = it.get("id")
            q = it.get("question")
            a = it.get("answer")
            if not (isinstance(_id, str) and isinstance(q, str) and isinstance(a, str)):
                continue
            out.append({"id": _id, "question": q, "answer": a})
        return out

    def _load_sell_point_doc(self, data_id: str) -> Dict[str, Any]:
        """兼容加载新旧结构的卖点资产，不存在或异常时返回空字典。"""
        return load_sell_point_doc_compat(self._cache_root / str(data_id))

    def _pick_fallback(self, data: Dict[str, Any]) -> Tuple[str, int]:
        """
        从fallback_answers中随机选择一个兜底回答。

        支持：
        - List[str]（旧版）-> need_rewrite默认为2
        - List[{"content": str, "need_rewrite": 1|2}]
        """
        fb = data.get("fallback_answers") or []
        candidates: List[Tuple[str, int]] = []
        if isinstance(fb, list):
            for item in fb:
                if isinstance(item, dict):
                    content = self._to_str(item.get("content"))
                    nr = item.get("need_rewrite")
                    nr_int = nr if isinstance(nr, int) and nr in (1, 2) else 2
                    if content:
                        candidates.append((content, nr_int))
                else:
                    content = self._to_str(item)
                    if content:
                        candidates.append((content, 2))
        if not candidates:
            return "", 2
        return random.choice(candidates)

    @classmethod
    def _strip_location_short_suffix(cls, text: str) -> str:
        content = cls._normalize_match_text(text)
        while content:
            trimmed = content
            for suffix in cls._LOCATION_SHORT_SUFFIXES:
                if trimmed.endswith(cls._normalize_match_text(suffix)):
                    trimmed = trimmed[: -len(cls._normalize_match_text(suffix))]
                    break
            if trimmed == content:
                break
            content = trimmed
        return content

    @classmethod
    def _location_alias_map(cls, payload: Dict[str, Any]) -> Dict[str, str]:
        alias_to_name: Dict[str, str] = {}
        locations = payload.get("locations") if isinstance(payload, dict) else []
        if not isinstance(locations, list):
            return alias_to_name
        for loc in locations:
            if not isinstance(loc, dict):
                continue
            name = cls._to_str(loc.get("name"))
            if not name:
                continue
            for alias in (name, *cls._normalize_trigger_words(loc.get("trigger_words"))):
                key = cls._normalize_match_text(alias)
                if key and key not in alias_to_name:
                    alias_to_name[key] = name
        return alias_to_name

    @classmethod
    def _message_has_location_action(cls, text: str, alias_map: Dict[str, str]) -> bool:
        content = cls._to_str(text)
        compact = cls._normalize_match_text(content)
        if not compact:
            return False
        has_action = any(
            cls._normalize_match_text(keyword) in compact
            for keyword in cls._LOCATION_ACTION_KEYWORDS
        )
        if has_action and any(alias and alias in compact for alias in alias_map):
            if any(
                cls._normalize_match_text(keyword) in compact
                for keyword in cls._LOCATION_INFO_QUERY_KEYWORDS
            ):
                return False
            return True
        return any(
            cls._normalize_match_text(keyword) in compact
            for keyword in cls._LOCATION_INVITATION_KEYWORDS
        )

    @classmethod
    def _resolve_recent_location_followup(
        cls,
        *,
        latest_user_text: str,
        conversation_messages: List[Dict[str, str]],
        payload: Dict[str, Any],
    ) -> str:
        """Resolve terse multi-turn location switches like "客厅呢？".

        This guard is intentionally narrow: it only fires when the latest user
        text exactly matches a configured location alias after removing short
        particles, and recent real dialogue already established a location-view
        context. Single-turn "客厅呢？" stays on the LLM path so it can be
        answered as product content rather than forced into location control.
        """
        alias_map = cls._location_alias_map(payload)
        if not alias_map:
            return ""
        latest_key = cls._strip_location_short_suffix(latest_user_text)
        if not latest_key or latest_key not in alias_map:
            return ""
        if not isinstance(conversation_messages, list) or len(conversation_messages) < 2:
            return ""
        prior_messages = conversation_messages[:-1]
        for msg in reversed(prior_messages[-4:]):
            content = cls._to_str(msg.get("content"))
            if cls._message_has_location_action(content, alias_map):
                return alias_map[latest_key]
        return ""

    def _detect_location_capability_mode(self, locations: List[Dict[str, Any]]) -> str:
        """根据点位 `dialogues` 是否为空，判断当前项目是否具备点位话术能力。"""
        for loc in locations:
            if not isinstance(loc, dict):
                continue
            dialogues = loc.get("dialogues") or []
            if any(self._to_str(item) for item in dialogues):
                return self._LOCATION_CAPABILITY_FULL
        return self._LOCATION_CAPABILITY_NO_DIALOGUES

    def _coerce_no_location_unified_result(
        self,
        unified_result: Dict[str, Any],
        *,
        fallback_reply: str,
        fallback_need_rewrite: int,
    ) -> Dict[str, Any]:
        """no_location 分支的本地兜底改写。

        这层只在 no_location runtime 返回后执行：如果模型误吐出点位意图或
        location 类型，就统一改写成普通文本回答，并把意图归到“其他”，
        从而保证下游不会把这次回复继续当点位控制消费。
        """
        normalized_intent = self._to_str(unified_result.get("intent"))
        normalized_type = self._to_str(unified_result.get("type"))
        needs_coerce = ("点位" in normalized_intent) or (normalized_type == "location")
        result = dict(unified_result)
        result["location"] = ""
        result["locations"] = ""
        if not needs_coerce:
            return result
        reply_text = self._to_str(result.get("reply_content")) or self._to_str(result.get("reply")) or fallback_reply
        result.update(
            {
                "intent": "其他",
                "class": "B",
                "type": "ans_context",
                "reply_content": reply_text,
                "reply": reply_text,
                "need_rewrite": result.get("need_rewrite") or fallback_need_rewrite,
            }
        )
        return result

    def _build_unified_prompt_input(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        构建统一prompt所需的输入数据。
        """
        normalized = self._normalize_from_compressed(data)
        location_capability_mode = self._detect_location_capability_mode(normalized["locations"])
        live_subjects = normalized["live_subjects"]
        start_dialogue = normalized["start_dialogue"]
        dialogues_flattened_list = normalized["dialogues_flattened"]
        qa_formatted = normalized["qa"]

        locations = normalized["locations"]
        location_blocks = []
        # full_location 分支仍按老逻辑把点位块喂给 prompt；
        # no_location 分支故意不注入任何点位文本，让新 prompt 从输入层就看不到点位话术。
        if location_capability_mode == self._LOCATION_CAPABILITY_FULL:
            for loc in locations:
                name = self._to_str(loc.get("name"))
                if not name:
                    continue
                trigger_words = loc.get("trigger_words") or []
                trigger_str = "，".join(self._to_str(t) for t in trigger_words if self._to_str(t))

                dialogues = loc.get("dialogues") or []
                dialogue_lines = [self._to_str(d) for d in dialogues if self._to_str(d)]
                dialogues_text = "\n".join(dialogue_lines)

                block = f"{name}：{trigger_str}"
                if dialogues_text:
                    block += f"\n{dialogues_text}"
                location_blocks.append(block)

        locations_str = "\n\n\n".join(location_blocks)

        fallback_answers = normalized["fallback_answers"]
        picked_fallback, picked_need_rewrite = self._pick_fallback(
            {"fallback_answers": fallback_answers}
        )

        return {
            "live_subjects": live_subjects,
            "start_dialogue": start_dialogue,
            "locations": locations_str,
            "dialogues_flattened": dialogues_flattened_list,
            "qa": qa_formatted,
            "strict_qa": [],
            "fallback_answers": fallback_answers,
            "picked_fallback": picked_fallback,
            "picked_need_rewrite": picked_need_rewrite,
            "location_capability_mode": location_capability_mode,
            "live_conversion": normalized.get("live_conversion", ""),
            "goods_info": normalized.get("goods_info", []),
        }


__all__ = ["AnswerAgent"]
