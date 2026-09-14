from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from common.llm_gateway.langfuse_config import configure_langfuse_env
from common.llm_gateway.langfuse_trace import log_langfuse_trace_context_async
from common.llm_gateway.unified_client import DEFAULT_ANSWER_MODEL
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
from common.utils.cache_metadata import load_cache_industry_doc
from common.utils.cache_file_cache import load_cache_json

from common.utils.conversion_policy import build_conversion_policy, is_product_conversion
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

from ..prompts import DEFAULT_REMOTE_PROMPT_CODES
from .agent_utils import unified_fc
from .agent_utils.runtime_no_location import unified_fc as unified_fc_no_location
# 小房子（xfz）商品链路专用 runtime：无点位版本
from .agent_utils.runtime_no_location_xfz import unified_fc as unified_fc_no_location_xfz
# 小房子（xfz）商品链路专用 runtime：有点位版本
from .agent_utils.runtime_xfz import unified_fc as unified_fc_xfz

logger = logging.getLogger(__name__)


class AnswerAgent:
    """通用行业回答代理。"""

    # `full_location` 与 `no_location_dialogues` 是这次新增的分流开关。
    # 设计目标是：只在“点位话术为空”时切到独立 no_location prompt，
    # 有点位话术时继续走原来的 full prompt / full runtime，不改老逻辑行为。
    _LOCATION_CAPABILITY_FULL = "full_location"
    _LOCATION_CAPABILITY_NO_DIALOGUES = "no_location_dialogues"

    _ROLE_LINE_PATTERN = re.compile(r"^\s*([^:\n：]{1,24})\s*[:：]\s*(.*)$")
    _TEXT_NORMALIZE_PATTERN = re.compile(
        r"[\s\u3000,，。！？!?:：；、\"'“”‘’（）()\[\]{}<>《》·…—\-]+"
    )
    _ASSISTANT_ROLE_ALIASES = {
        "回答",
        "回答内容",
        "回复",
        "主播",
        "ai",
        "助手",
        "顾问",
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
        re.compile(r"(机器人|镜头).{0,8}(移动|切|转|去|到|给我看|带我看|看看|看下|切到|拍下|拍一下|拍一拍)"),
        re.compile(r"(ai|人工智能|大模型|deepseek|chatgpt).{0,8}(功能|工具|软件|服务|产品|介绍|价格|怎么用|怎么卖|套餐|能力)"),
    )

    def __init__(
        self,
        *,
        model: str = DEFAULT_ANSWER_MODEL,
        cache_root: str = ".cache",
        use_parallel_generation: bool = False,
        reply_model: str = DEFAULT_ANSWER_MODEL,
        tactics_model: str = DEFAULT_ANSWER_MODEL,
    ) -> None:
        self._model = model
        self._cache_root = Path(cache_root)
        self._use_parallel_generation = use_parallel_generation
        self._reply_model = reply_model
        self._tactics_model = tactics_model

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
        langfuse_trace_id: Optional[str] = None,
    ) -> Dict[str, Any]:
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
            "GeneralAnswerAgent.run_async",
            data_id=data_id,
            model=self._model,
            langfuse_trace_id=langfuse_trace_id,
        )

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
        if not normalized_proactive_trigger:
            conversation_messages = self._append_question_if_needed(
                question=sanitized_question,
                conversation_messages=conversation_messages,
            )
        timing_metrics["input_prepare_ms"] = elapsed_ms_since(input_prepare_start)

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

        identity_meta_precheck_start = time.perf_counter()
        if is_emoji_only_comment(latest_user_text):
            timing_metrics["identity_meta_precheck_ms"] = elapsed_ms_since(identity_meta_precheck_start)
            logger.info(
                "[GeneralAnswerAgent] emoji-only comment filtered - latest_user_text: %s, total_time: %.3fs",
                latest_user_text[:80],
                time.time() - start_time,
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
            "[GeneralAnswerAgent] identity_meta precheck - hit: %s, should_silence: %s, probability: %.2f, recent_reply_count: %s, reply_limit_hit: %s, reason: %s",
            bool(meta_hit_reason),
            should_silence_meta,
            meta_probability,
            recent_identity_reply_count,
            identity_reply_limit_hit,
            meta_hit_reason or "none",
        )
        if should_silence_meta:
            logger.info(
                "[GeneralAnswerAgent] identity_meta silence applied - latest_user_text: %s, total_time: %.3fs",
                latest_user_text[:80],
                time.time() - start_time,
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

        if normalized_proactive_trigger:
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
                runtime_controls={"proactive_trigger_reason": normalized_proactive_trigger},
                llm_metrics=llm_metrics,
                timing_metrics=_build_timing_payload(),
            )

        payload_load_start = time.perf_counter()
        payload = self._load_compressed_payload(data_id)
        timing_metrics["payload_load_ms"] = elapsed_ms_since(payload_load_start)
        strict_qa_load_start = time.perf_counter()
        strict_items = self._load_strict_qa_items(data_id)
        timing_metrics["strict_qa_load_ms"] = elapsed_ms_since(strict_qa_load_start)
        sell_point_load_start = time.perf_counter()
        sell_point_doc = self._load_sell_point_doc(data_id)
        timing_metrics["sell_point_load_ms"] = elapsed_ms_since(sell_point_load_start)
        cached_industry_load_start = time.perf_counter()
        cached_industry = self._load_cached_industry(data_id)
        timing_metrics["cached_industry_load_ms"] = elapsed_ms_since(cached_industry_load_start)

        unified_input_build_start = time.perf_counter()
        unified_input = self._build_unified_prompt_input(payload)
        unified_input["question"] = user_prompt
        unified_input["conversation_messages"] = conversation_messages
        unified_input["strict_qa"] = strict_items
        timing_metrics["unified_input_build_ms"] = elapsed_ms_since(unified_input_build_start)

        cache_dir = self._cache_root / str(data_id)
        unified_fc_start = time.perf_counter()
        location_capability_mode = self._to_str(unified_input.get("location_capability_mode"))
        is_product_conversion_scene = self._is_product_conversion_scene(
            live_conversion=unified_input.get("live_conversion"),
            cache_dir=cache_dir,
            goods_info=unified_input.get("goods_info"),
        )
        # 先按 live_mode 决定有无点位，再按 conversion_policy 决定是否走商品链路。
        # 商品链路覆盖小房子与小黄车，入口名称由 conversion_policy 控制，不在路由处写死。
        if location_capability_mode == self._LOCATION_CAPABILITY_NO_DIALOGUES:
            no_location_runtime = unified_fc_no_location_xfz if is_product_conversion_scene else unified_fc_no_location
            unified_result = await no_location_runtime(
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
                live_context=live_context,
                cached_industry=cached_industry,
                live_mode=unified_input.get("live_mode"),
                live_conversion=unified_input.get("live_conversion", ""),
                goods_info=unified_input.get("goods_info", []),
                location_dialogue_meta=unified_input.get("location_dialogue_meta", []),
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
            full_runtime = unified_fc_xfz if is_product_conversion_scene else unified_fc
            prompt_code_kwargs = {} if is_product_conversion_scene else {"prompt_codes": list(DEFAULT_REMOTE_PROMPT_CODES)}
            unified_result = await full_runtime(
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
                live_context=live_context,
                cached_industry=cached_industry,
                live_mode=unified_input.get("live_mode"),
                live_conversion=unified_input.get("live_conversion", ""),
                goods_info=unified_input.get("goods_info", []),
                location_dialogue_meta=unified_input.get("location_dialogue_meta", []),
                picked_fallback=unified_input["picked_fallback"],
                picked_need_rewrite=unified_input["picked_need_rewrite"],
                cache_dir=cache_dir,
                model=self._model,
                **prompt_code_kwargs,
            )
        timing_metrics["unified_fc_ms"] = elapsed_ms_since(unified_fc_start)

        result_transform_start = time.perf_counter()
        result = self._transform_unified_result(
            unified_result=unified_result,
            user_nick_name=normalized_user_nick_name,
            conversation_messages=conversation_messages,
            locations=payload.get("locations"),
        )
        timing_metrics["result_transform_ms"] = elapsed_ms_since(result_transform_start)
        downstream_timing_metrics = (
            unified_result.get("timing_metrics")
            if isinstance(unified_result.get("timing_metrics"), dict)
            else {}
        )
        result["timing_metrics"] = _build_timing_payload(downstream_timing_metrics)
        logger.info(
            "[GeneralAnswerAgent] completed - data_id: %s, type: %s, intent: %s, elapsed: %.3fs",
            data_id,
            result.get("type"),
            result.get("intent"),
            time.time() - start_time,
        )
        return result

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
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                loop.close()
            finally:
                asyncio.set_event_loop(None)

    @staticmethod
    def _to_str(value: Any) -> str:
        return "" if value is None else str(value).strip()

    @classmethod
    def _split_role_line(cls, line: str) -> Tuple[str, str]:
        match = cls._ROLE_LINE_PATTERN.match(cls._to_str(line))
        if not match:
            return "", ""
        return cls._to_str(match.group(1)), cls._to_str(match.group(2))

    @classmethod
    def _is_answer_role(cls, role: str) -> bool:
        return cls._to_str(role).lower() in cls._ASSISTANT_ROLE_ALIASES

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
            if role in cls._VALID_DIALOGUE_ROLES and content:
                normalized.append({"role": role, "content": content})
        return normalized

    @classmethod
    def _normalize_match_text(cls, text: str) -> str:
        return cls._TEXT_NORMALIZE_PATTERN.sub("", cls._to_str(text).lower())

    @classmethod
    def _strip_prefixed_nickname(cls, *, text: str, user_nick_name: str) -> str:
        raw = cls._to_str(text)
        nick = cls._to_str(user_nick_name)
        if not raw or not nick:
            return raw
        prefix, content = cls._split_role_line(raw)
        if not (prefix and content):
            return raw
        if cls._normalize_match_text(prefix) == cls._normalize_match_text(nick):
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
                content = cls._strip_prefixed_nickname(text=content, user_nick_name=nick)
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
    def _extract_last_user_from_messages(cls, messages: List[Dict[str, str]]) -> str:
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

    def _load_compressed_payload(self, data_id: str) -> Dict[str, Any]:
        compressed_path = self._cache_root / str(data_id) / "compressed.json"
        try:
            compressed = load_cache_json(compressed_path)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"compressed.json not found for id={data_id!r} at {compressed_path}") from exc
        if not isinstance(compressed, dict):
            raise ValueError(f"compressed.json for id={data_id!r} must be a JSON object.")
        return compressed

    def _load_strict_qa_items(self, data_id: str) -> List[Dict[str, str]]:
        strict_path = self._cache_root / str(data_id) / "strict_qa.json"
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
        for item in items:
            if not isinstance(item, dict):
                continue
            sid = item.get("id")
            question = item.get("question")
            answer = item.get("answer")
            if isinstance(sid, str) and isinstance(question, str) and isinstance(answer, str):
                out.append({"id": sid, "question": question, "answer": answer})
        return out

    def _load_sell_point_doc(self, data_id: str) -> Dict[str, Any]:
        sell_point_path = self._cache_root / str(data_id) / "sell_point.json"
        try:
            doc = load_cache_json(sell_point_path)
        except (OSError, json.JSONDecodeError):
            return {}
        return doc if isinstance(doc, dict) else {}

    def _load_cached_industry(self, data_id: str) -> str:
        try:
            doc = load_cache_industry_doc(self._cache_root / str(data_id))
        except Exception:
            return ""
        if not isinstance(doc, dict):
            return ""
        return self._to_str(doc.get("industry"))

    def _normalize_trigger_words(self, trigger_words: Any) -> List[str]:
        values: List[str] = []
        if isinstance(trigger_words, list):
            for item in trigger_words:
                token = self._to_str(item)
                if token:
                    values.append(token)
        else:
            raw = self._to_str(trigger_words)
            if raw:
                values.extend(self._to_str(part) for part in raw.replace("，", ",").split(",") if self._to_str(part))
        deduped: List[str] = []
        for token in values:
            if token not in deduped:
                deduped.append(token)
        return deduped

    def _normalize_live_conversion(self, data: Dict[str, Any]) -> str:
        """兼容当前字段 live_conversion 以及早期文档里误写的 live_conversation。"""
        return self._to_str(data.get("live_conversion")) or self._to_str(data.get("live_conversation"))

    def _normalize_goods_info(self, goods_info: Any) -> List[Dict[str, Any]]:
        """商品详情是新增可选字段；旧缓存没有时返回空列表，不影响原评论回复链路。"""
        if not isinstance(goods_info, list):
            return []
        normalized: List[Dict[str, Any]] = []
        for item in goods_info:
            if isinstance(item, dict):
                normalized.append(dict(item))
        return normalized

    def _normalize_dialogue_meta(self, value: Any) -> List[Any]:
        """点位话术元信息由缓存构建侧去重，这里只做安全拷贝与类型兜底。"""
        if isinstance(value, list):
            return deepcopy(value)
        if isinstance(value, dict):
            return [deepcopy(value)]
        return []

    def _is_product_conversion(self, value: Any) -> bool:
        """商品转化路由：小房子和小黄车共用商品 Prompt。"""
        return is_product_conversion(value)

    def _is_product_conversion_scene(self, *, live_conversion: Any, cache_dir: Any, goods_info: Any = None) -> bool:
        """按统一转化策略判断是否进入商品 Prompt。

        默认优先脚本文本渠道；脚本真实带商品时，改用 live_conversion。
        """
        try:
            from common.service.unified_reply_service import _build_runtime_lead_capture_policy
            lead_capture_policy = _build_runtime_lead_capture_policy(cache_dir)
        except Exception:
            lead_capture_policy = {}
        conversion_policy = build_conversion_policy(
            live_conversion=live_conversion,
            lead_capture_policy=lead_capture_policy,
            goods_info=goods_info,
            cache_dir=cache_dir,
        )
        return bool(conversion_policy.get("is_product_conversion"))

    def _resolve_location_capability_mode(self, *, live_mode: Any, detected_mode: str) -> str:
        """新缓存优先使用 live_mode；旧缓存缺字段时回退到原来的点位话术检测。"""
        text = self._to_str(live_mode)
        if text == "1":
            return self._LOCATION_CAPABILITY_NO_DIALOGUES
        if text in {"2", "3"}:
            return self._LOCATION_CAPABILITY_FULL
        return detected_mode

    def _normalize_from_compressed(self, data: Dict[str, Any]) -> Dict[str, Any]:
        dialogues_flattened: List[str] = []
        raw_dialogues = data.get("dialogues_flattened") or []
        if isinstance(raw_dialogues, list):
            dialogues_flattened = [self._to_str(item) for item in raw_dialogues if self._to_str(item)]

        qa_list: List[Dict[str, Any]] = []
        raw_qa = data.get("qa") or []
        if isinstance(raw_qa, list):
            for item in raw_qa:
                if not isinstance(item, dict):
                    continue
                question = self._to_str(item.get("question"))
                answer = self._to_str(item.get("answer"))
                if not (question or answer):
                    continue
                nr_raw = item.get("need_rewrite")
                qa_list.append(
                    {
                        "question": question,
                        "answer": answer,
                        "need_rewrite": nr_raw if isinstance(nr_raw, int) and nr_raw in (1, 2) else 2,
                    }
                )

        locations: List[Dict[str, Any]] = []
        raw_locations = data.get("locations") or []
        if isinstance(raw_locations, list):
            for loc in raw_locations:
                if not isinstance(loc, dict):
                    continue
                name = self._to_str(loc.get("name"))
                if not name:
                    continue
                dialogues_raw = loc.get("dialogues") or []
                dialogues = (
                    [self._to_str(item) for item in dialogues_raw if self._to_str(item)]
                    if isinstance(dialogues_raw, list)
                    else []
                )
                locations.append(
                    {
                        "name": name,
                        "trigger_words": self._normalize_trigger_words(loc.get("trigger_words")),
                        "dialogues": dialogues,
                        "dialogue_meta": self._normalize_dialogue_meta(loc.get("dialogue_meta")),
                    }
                )

        fallback_answers: List[Dict[str, Any]] = []
        fallback_raw = data.get("fallback_answers") or []
        if isinstance(fallback_raw, list):
            for item in fallback_raw:
                if isinstance(item, dict):
                    content = self._to_str(item.get("content"))
                    nr_raw = item.get("need_rewrite")
                    need_rewrite = nr_raw if isinstance(nr_raw, int) and nr_raw in (1, 2) else 2
                else:
                    content = self._to_str(item)
                    need_rewrite = 2
                if content:
                    fallback_answers.append({"content": content, "need_rewrite": need_rewrite})

        return {
            "live_subjects": self._to_str(data.get("live_subjects")),
            "start_dialogue": self._to_str(data.get("start_dialogue")),
            "live_mode": data.get("live_mode"),
            "live_conversion": self._normalize_live_conversion(data),
            "goods_info": self._normalize_goods_info(data.get("goods_info")),
            "dialogues_flattened": dialogues_flattened,
            "qa": qa_list,
            "locations": locations,
            "location_dialogue_meta": [loc.get("dialogue_meta") or [] for loc in locations],
            "fallback_answers": fallback_answers,
        }

    def _pick_fallback(self, data: Dict[str, Any]) -> Tuple[str, int]:
        fallback_answers = data.get("fallback_answers") or []
        candidates: List[Tuple[str, int]] = []
        if isinstance(fallback_answers, list):
            for item in fallback_answers:
                if isinstance(item, dict):
                    content = self._to_str(item.get("content"))
                    nr = item.get("need_rewrite")
                    need_rewrite = nr if isinstance(nr, int) and nr in (1, 2) else 2
                else:
                    content = self._to_str(item)
                    need_rewrite = 2
                if content:
                    candidates.append((content, need_rewrite))
        return random.choice(candidates) if candidates else ("", 2)

    def _detect_location_capability_mode(self, locations: List[Dict[str, Any]]) -> str:
        """根据压缩包里的点位话术是否为空，决定走 full 还是 no_location 分支。"""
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
        """no_location 分支的本地安全兜底。

        即使 no_location prompt 已明确禁止输出点位结果，模型偶发误回
        `intent=点位问题` 或 `type=location` 时，这里仍会在本地把结果改写回
        普通文本回答，并清空 location 字段，避免下游继续消费点位控制结果。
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
        normalized = self._normalize_from_compressed(data)
        detected_location_mode = self._detect_location_capability_mode(normalized["locations"])
        location_capability_mode = self._resolve_location_capability_mode(
            live_mode=normalized.get("live_mode"),
            detected_mode=detected_location_mode,
        )
        location_blocks: List[str] = []
        # 新缓存由 live_mode 明确决定有无点位；旧缓存缺 live_mode 时沿用点位话术检测。
        # no_location 分支仍不注入点位文本，避免模型重新学到点位输出。
        if location_capability_mode == self._LOCATION_CAPABILITY_FULL:
            for loc in normalized["locations"]:
                name = self._to_str(loc.get("name"))
                trigger_words = loc.get("trigger_words") or []
                trigger_str = "，".join(self._to_str(token) for token in trigger_words if self._to_str(token))
                dialogue_lines = [self._to_str(item) for item in loc.get("dialogues") or [] if self._to_str(item)]
                block = f"{name}：{trigger_str}"
                if dialogue_lines:
                    block += "\n" + "\n".join(dialogue_lines)
                location_blocks.append(block)

        picked_fallback, picked_need_rewrite = self._pick_fallback(
            {"fallback_answers": normalized["fallback_answers"]}
        )
        return {
            "live_subjects": normalized["live_subjects"],
            "start_dialogue": normalized["start_dialogue"],
            "live_mode": normalized.get("live_mode"),
            "live_conversion": normalized.get("live_conversion", ""),
            "goods_info": normalized.get("goods_info", []),
            "locations": "\n\n\n".join(location_blocks),
            "location_dialogue_meta": normalized.get("location_dialogue_meta", []),
            "dialogues_flattened": normalized["dialogues_flattened"],
            "qa": normalized["qa"],
            "strict_qa": [],
            "fallback_answers": normalized["fallback_answers"],
            "picked_fallback": picked_fallback,
            "picked_need_rewrite": picked_need_rewrite,
            "location_capability_mode": location_capability_mode,
        }

    @classmethod
    def _detect_identity_meta_question(cls, text: str) -> Optional[str]:
        """识别明确的“你是不是机器人/AI/录播/真人”类身份闲聊。"""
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

    def _transform_unified_result(
        self,
        *,
        unified_result: Dict[str, Any],
        user_nick_name: str,
        conversation_messages: Optional[List[Dict[str, str]]] = None,
        locations: Any = None,
    ) -> Dict[str, Any]:
        self._normalize_general_runtime_aliases(unified_result)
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
        timing_metrics = unified_result.get("timing_metrics")

        if inner_type == "location" and loc:
            return {
                "type": "location",
                "intent": raw_intent,
                "class": raw_class or "C",
                "location": normalize_location_result_name(loc, locations),
                "answer": "",
                "is_rewrite_fallback": False,
                "runtime_controls": runtime_controls,
                "llm_metrics": llm_metrics,
                "timing_metrics": timing_metrics,
            }

        if inner_type == "irrelevant":
            return {
                "type": "irrelevant",
                "intent": raw_intent,
                "class": "其他",
                "answer": "",
                "location": "",
                "is_rewrite_fallback": False,
                "runtime_controls": runtime_controls,
                "llm_metrics": llm_metrics,
                "timing_metrics": timing_metrics,
            }

        if inner_type == "ans_gut":
            return {
                "type": "ans_gut",
                "intent": raw_intent,
                "class": raw_class or "A",
                "answer": self._normalize_answer_user_anchor(
                    answer=raw_answer,
                    user_nick_name=user_nick_name,
                    conversation_messages=conversation_messages,
                    nickname_safety_control=nickname_safety_control,
                ),
                "location": "",
                "is_rewrite_fallback": False,
                "runtime_controls": runtime_controls,
                "llm_metrics": llm_metrics,
                "timing_metrics": timing_metrics,
            }

        final_answer = raw_answer

        return {
            "type": "ans_context",
            "intent": raw_intent,
            "class": raw_class or "B",
            "answer": self._normalize_answer_user_anchor(
                answer=final_answer,
                user_nick_name=user_nick_name,
                conversation_messages=conversation_messages,
                nickname_safety_control=nickname_safety_control,
            ),
            "location": "",
            "is_rewrite_fallback": need_rewrite == 1,
            "runtime_controls": runtime_controls,
            "llm_metrics": llm_metrics,
            "timing_metrics": timing_metrics,
        }

    @staticmethod
    def _normalize_general_runtime_aliases(unified_result: Dict[str, Any]) -> None:
        runtime_controls = unified_result.get("runtime_controls")
        if isinstance(runtime_controls, dict):
            external_object_context = runtime_controls.get("external_object_context")
            competitor_precheck = runtime_controls.get("competitor_precheck")
            if isinstance(external_object_context, dict) and not isinstance(competitor_precheck, dict):
                runtime_controls["competitor_precheck"] = dict(external_object_context)
            if isinstance(competitor_precheck, dict) and not isinstance(external_object_context, dict):
                runtime_controls["external_object_context"] = dict(competitor_precheck)

        timing_metrics = unified_result.get("timing_metrics")
        if isinstance(timing_metrics, dict):
            runtime_control_timing = timing_metrics.get("runtime_control_timing")
            if isinstance(runtime_control_timing, dict):
                if (
                    "external_object_context_ms" in runtime_control_timing
                    and "competitor_precheck_ms" not in runtime_control_timing
                ):
                    runtime_control_timing["competitor_precheck_ms"] = runtime_control_timing["external_object_context_ms"]
                if (
                    "competitor_precheck_ms" in runtime_control_timing
                    and "external_object_context_ms" not in runtime_control_timing
                ):
                    runtime_control_timing["external_object_context_ms"] = runtime_control_timing["competitor_precheck_ms"]


__all__ = ["AnswerAgent"]
