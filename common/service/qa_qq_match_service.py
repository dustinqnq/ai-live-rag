from __future__ import annotations

"""QQ 语义匹配控制：用最后一轮用户评论召回相关 QA 问题。

该模块只做运行时裁剪，不修改磁盘缓存。失败时返回 disabled 控制结果，
调用方应回退使用全量 QA，保证 /answer 主链路可用性优先。
"""

import json
import logging
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from common.llm_gateway.memory_manager import MemoryManager
from common.llm_gateway.unified_client import UnifiedClient, normalize_model_name
from common.utils.cache_file_cache import load_cache_json

logger = logging.getLogger(__name__)

DEFAULT_QA_QQ_MATCH_MODEL = "qwen3-4b-instruct-2507"
DEFAULT_QA_QQ_MATCH_MAX_TOKENS = 256
DEFAULT_QA_QQ_MATCH_MAX_COUNT = 10
ANSWER_QA_QQ_MATCH_ENABLED_APOLLO_FIELD = "QaQqMatchEnabled"
_ENV_FALSE_VALUES = {"0", "false", "no", "off", "disabled"}

QA_QQ_MATCH_SYSTEM_PROMPT = """你是一个"QQ语义匹配器"，负责在用户最后一轮评论和候选 QA 的 question 之间选择最能回答本轮问题的 question。

任务：
1. 最后一轮用户评论是主判断依据；历史多轮对话只用于补全"这个 / 那个 / 它 / 还有呢"等明确指代。
2. 只比较用户评论和候选 question，不要使用也不要推断 answer。
3. 优先选择能直接回答本轮问题的 question；只有当候选 question 的核心实体和询问属性都匹配时才返回。
4. 硬性排除规则：
   - 只共享"什么 / 多少 / 哪家 / 怎么样"等疑问词，视为无关。
   - 用户问题包含明确实体词时，禁止返回不包含该实体或其同义词的 question。
   - 用户问名称/主体时，禁止返回价格、总价、优惠、面积、户型、时间等其他属性 question。
5. 同一个关键词下要区分属性，不要因为共享关键词就混选：
   - "什么物业 / 哪家物业 / 物业是哪家"优先匹配"物业公司"，不要匹配"物业费"或"物业怎么样"。
   - "物业费多少"优先匹配"物业费"。
   - "物业怎么样 / 物业好不好"优先匹配物业服务质量相关 question。
6. 必须按以下步骤判断：
   A. 先从 last_user_comment 抽取核心实体词和询问属性。例如"什么物业？" => 实体=物业，属性=名称/公司/主体。
   B. 如果候选 question 中存在包含该实体词或同义词的项，只能在这些项里选择；禁止返回不含该实体的 question。
   C. 如果属性是名称/公司/主体，优先选包含"公司 / 哪家 / 品牌 / 开发商 / 物业公司 / 物管公司"的 question。
7. 短问和省略问法要按口语理解；"什么X / 哪个X / 哪家X"通常是在问 X 的名称、类别、品牌或所属方。
8. 反例：用户问"什么物业"，如果候选有"物业公司"，只能返回"物业公司"；"一百一十三的优惠后总价多少"、"价格多少"、"物业费"、"物业怎么样"都不要返回。
9. 示例：last_user_comment="什么物业？"，候选 question 包含"物业公司"和"一百一十三的优惠后总价多少"时，只返回"物业公司"对应序号。
10. 如果最后一轮同时问多个点，返回所有能回答这些点的 question 序号。
11. 只有明显无关、跨主题、跨实体且无法帮助回答的问题，才不要返回。
12. 最多返回 10 个最相关的 question 序号，按相关性从高到低排序，不要输出重复序号。
13. 如果没有任何可能相关 question，返回空数组。

只输出 JSON 对象，不要解释：
{"matched_indices":[1,2]}"""

_TEXT_COMPACT_PATTERN = re.compile(r"[\s\u3000,，。.!！?？；;：:、/\\|（）()\[\]【】{}<>《》\"'“”‘’`~·\-_=+]+")
_QUESTION_ALIAS_SPLIT_PATTERN = re.compile(r"[；;\n\r\t、/|]+")
_QUERY_PREFIX_NOISE = (
    "请问一下",
    "想问一下",
    "问一下",
    "想问下",
    "了解一下",
    "咨询一下",
    "请问",
)
_QUERY_SUFFIX_NOISE = ("吗", "呢", "啊", "呀", "嘛", "么", "哈", "呀")
_QUERY_CORE_NOISE = (
    "请问",
    "一下",
    "是什么",
    "是哪个",
    "是哪家",
    "是哪一个",
    "什么",
    "哪个",
    "哪家",
    "哪一个",
    "谁家",
    "多少",
    "几",
    "怎么样",
    "怎么",
    "如何",
    "好不好",
    "贵不贵",
)
_QUESTION_WORDS = ("什么", "哪家", "哪个", "哪一个", "谁家", "多少", "几", "怎么样", "如何", "好不好")
_GENERIC_QUESTION_ALIASES = {
    "什么",
    "哪个",
    "哪家",
    "哪一个",
    "谁家",
    "多少",
    "多少钱",
    "几",
    "怎么样",
    "如何",
    "好不好",
    "吗",
}
_WEAK_LOCAL_ALIASES = {
    "面积",
    "多大",
    "几平",
    "多少平",
    "平",
    "大",
    "项目",
    "介绍",
    "配套",
    "位置",
    "哪里",
    "在哪",
}
_MULTI_QUERY_CONNECTORS = ("还有", "以及", "并且", "同时", "另外", "再问", "顺便", "和", "跟", "与", "及")
_ORG_QUERY_WORDS = ("什么", "哪家", "哪个", "哪一个", "谁家")
_ORG_QUERY_BLOCK_WORDS = ("费", "多少钱", "价格", "单价", "贵", "怎么样", "好不好", "服务", "资质")
# 短问里的"什么/哪家 + 业务名词"通常是在问品牌/主体名称。
# 这里先覆盖高频主体类问题，避免被同关键词的费用、评价类问题稀释。
_ORG_TOPIC_ALIASES = {
    "物业": ("物业公司", "物业是哪家", "哪家物业", "物业品牌", "物业方", "物管公司"),
    "物管": ("物管公司", "物业公司", "物管是哪家", "哪家物管"),
    "开发商": ("开发商", "开发公司", "开发商是哪家", "哪家开发商"),
}


def is_answer_qa_qq_match_enabled() -> bool:
    # 部署默认不跑 QQ 匹配；只有配置中心 Answer.QaQqMatchEnabled 显式开启后才裁剪 QA，
    # 未配置时调用方会把全量 QA 直接送进主提示词。
    raw_value = None
    try:
        from common.utils.fetch_api import getAnswerSetting

        cfg = getAnswerSetting()
        raw_value = getattr(cfg, ANSWER_QA_QQ_MATCH_ENABLED_APOLLO_FIELD, None)
    except Exception as exc:
        logger.debug("[qa_qq_match] answer setting unavailable, keep disabled: %s", exc)
    if raw_value is None:
        return False
    normalized = str(raw_value).strip().strip("\"'").lower()
    return bool(normalized) and normalized not in _ENV_FALSE_VALUES


def default_qa_match_control(reason: str = "disabled") -> Dict[str, Any]:
    return {
        "enabled": False,
        "status": reason,
        "model": DEFAULT_QA_QQ_MATCH_MODEL,
        "qa_count": 0,
        "matched_indices": [],
        "matched_source_indices": [],
        "matched_count": 0,
        "last_user_comment": "",
    }


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _compact_match_text(text: Any) -> str:
    return _TEXT_COMPACT_PATTERN.sub("", str(text or "").strip().lower())


def _strip_query_core(text: str) -> str:
    """提取短问核心词，例如"请问什么物业啊" -> "物业"。"""
    core = _compact_match_text(text)
    for prefix in _QUERY_PREFIX_NOISE:
        compact_prefix = _compact_match_text(prefix)
        if compact_prefix and core.startswith(compact_prefix):
            core = core[len(compact_prefix) :]
            break
    changed = True
    while changed and core:
        changed = False
        for suffix in _QUERY_SUFFIX_NOISE:
            compact_suffix = _compact_match_text(suffix)
            if compact_suffix and core.endswith(compact_suffix):
                core = core[: -len(compact_suffix)]
                changed = True
                break
    for token in _QUERY_CORE_NOISE:
        compact_token = _compact_match_text(token)
        if compact_token:
            core = core.replace(compact_token, "")
    return core


def _question_aliases(question: Any) -> List[str]:
    """把脚本里用分号/换行维护的同义问法拆成可匹配别名。"""
    raw = str(question or "").strip()
    aliases: List[str] = []
    for part in [raw, *_QUESTION_ALIAS_SPLIT_PATTERN.split(raw)]:
        compact = _compact_match_text(part)
        # 纯疑问词别名没有业务实体信息，参与粗排会把"多少/什么"相关的无关 QA 拉进候选池。
        if compact in _GENERIC_QUESTION_ALIASES or compact in _WEAK_LOCAL_ALIASES:
            continue
        if compact and compact not in aliases:
            aliases.append(compact)
    return aliases


def _detect_org_query_topic(query_norm: str) -> str:
    """识别"什么物业/哪家开发商"这类主体名称问题。"""
    if not any(word in query_norm for word in _ORG_QUERY_WORDS):
        return ""
    if any(word in query_norm for word in _ORG_QUERY_BLOCK_WORDS):
        return ""
    core = _strip_query_core(query_norm)
    for topic in _ORG_TOPIC_ALIASES:
        if topic in core:
            return topic
    return ""


def _looks_like_multi_question(text: str) -> bool:
    """识别一轮里同时问多个点的情况，用于观测强信号来源。"""
    raw = str(text or "").strip()
    compact = _compact_match_text(raw)
    if not compact:
        return False
    question_word_count = sum(compact.count(_compact_match_text(word)) for word in _QUESTION_WORDS)
    if question_word_count >= 2:
        return True
    if raw.count("?") + raw.count("？") >= 2:
        return True
    has_connector = any(_compact_match_text(connector) in compact for connector in _MULTI_QUERY_CONNECTORS)
    return has_connector and question_word_count >= 1


def _overlap_score(query_norm: str, alias_norm: str) -> int:
    if len(query_norm) < 2 or len(alias_norm) < 2:
        return 0
    query_chars = {char for char in query_norm if "\u4e00" <= char <= "\u9fff" or char.isalnum()}
    alias_chars = {char for char in alias_norm if "\u4e00" <= char <= "\u9fff" or char.isalnum()}
    if not query_chars or not alias_chars:
        return 0
    overlap = query_chars & alias_chars
    if len(overlap) < 2:
        return 0
    return min(45, 14 + len(overlap) * 6)


def score_qa_question_for_query(last_user_comment: str, qa_question: Dict[str, Any]) -> Tuple[int, str]:
    """本地强信号评分，只使用 question 字段，避免把 answer 内容带入匹配。"""
    query_norm = _compact_match_text(last_user_comment)
    if not query_norm:
        return 0, ""

    query_core = _strip_query_core(query_norm)
    org_topic = _detect_org_query_topic(query_norm)
    best_score = 0
    best_reason = ""
    for alias in _question_aliases(qa_question.get("q")):
        score = 0
        reason = ""
        if alias == query_norm:
            score, reason = 120, "exact_question"
        elif query_norm and query_norm in alias:
            score, reason = 96 if len(query_norm) >= 3 else 82, "query_contains"
        elif alias and alias in query_norm:
            score, reason = 96 if len(alias) >= 3 else 82, "question_contains"

        if query_core:
            if alias == query_core and score < 98:
                score, reason = 98, "exact_core"
            elif query_core in alias and score < 74:
                score, reason = 74, "core_contains"
            elif alias in query_core and len(alias) >= 2 and score < 72:
                score, reason = 72, "alias_in_core"

        # 主体名称类短问强提权：什么物业 -> 物业公司。
        if org_topic:
            org_aliases = _ORG_TOPIC_ALIASES.get(org_topic) or ()
            if alias in org_aliases:
                score, reason = 130, "org_alias_exact"
            elif any(org_alias in alias for org_alias in org_aliases):
                score, reason = max(score, 112), "org_alias_contains"

        # 字符重叠只作为弱信号，并基于去疑问词后的 core 计算，避免"什么时候"误蹭"什么"。
        overlap = _overlap_score(query_core or query_norm, alias)
        if overlap > score:
            score, reason = overlap, "char_overlap"

        if score > best_score:
            best_score = score
            best_reason = reason

    return best_score, best_reason


def infer_local_strong_signal_matches(
    *,
    last_user_comment: str,
    qa_questions: Sequence[Dict[str, Any]],
    max_count: int = DEFAULT_QA_QQ_MATCH_MAX_COUNT,
) -> Tuple[List[int], Dict[str, Any]]:
    """产出本地强信号 list1；只补召回，不替代模型、不缩小模型候选池。"""
    multi_question = _looks_like_multi_question(last_user_comment)
    scored: List[Dict[str, Any]] = []
    for item in qa_questions:
        if not isinstance(item, dict):
            continue
        score, reason = score_qa_question_for_query(last_user_comment, item)
        # 只收强信号：精确/别名/核心词/主体名称命中；字符重叠等弱信号不进 list1。
        if score < 80 or reason == "char_overlap" or reason == "core_contains":
            continue
        scored.append({**item, "local_score": score, "local_reason": reason})
    if not scored:
        return [], {
            "local_signal_strategy": "none",
            "multi_question": multi_question,
        }

    scored.sort(key=lambda item: (-int(item.get("local_score") or 0), int(item.get("source_index") or 0)))
    top_score = int(scored[0].get("local_score") or 0)
    source_indices: List[int] = []
    for item in scored:
        try:
            source_index = int(item.get("source_index") or item.get("index"))
        except (TypeError, ValueError):
            continue
        if source_index > 0 and source_index not in source_indices:
            source_indices.append(source_index)
        if max_count and len(source_indices) >= max_count:
            break

    return source_indices, {
        "local_signal_strategy": "strong",
        "top_local_score": top_score,
        "top_local_reason": str(scored[0].get("local_reason") or ""),
        "multi_question": multi_question,
    }


def _read_cache_json(path: Path) -> Dict[str, Any]:
    try:
        data = load_cache_json(path)
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except Exception as exc:
        logger.warning("[qa_qq_match] failed to read cache json %s: %s", path, exc)
        return {}


def _has_effective_qa_groups(qa_groups: Any) -> bool:
    if not isinstance(qa_groups, list):
        return False
    for group in qa_groups:
        if not isinstance(group, dict):
            continue
        dialogues = group.get("dialogues") or []
        if not isinstance(dialogues, list):
            continue
        for item in dialogues:
            if not isinstance(item, dict):
                continue
            if str(item.get("question") or "").strip():
                return True
    return False


def cache_has_qa_groups(cache_dir: str | Path | None) -> bool:
    """判断缓存源数据里是否存在有效 qa_groups。

    没有 cache_dir 时保守返回 True，避免影响非缓存调用；有 cache_dir 时，
    只有 original_params/raw/trace 中能看到有效 qa_groups 才启用 QQ 匹配。
    """
    if not cache_dir:
        return True

    base = Path(cache_dir)
    for filename in ("original_params.json", "raw.json"):
        data = _read_cache_json(base / filename)
        if data and "qa_groups" in data:
            return _has_effective_qa_groups(data.get("qa_groups"))

    trace_doc = _read_cache_json(base / "trace.json")
    source_objects = trace_doc.get("source_objects") if isinstance(trace_doc, dict) else {}
    if isinstance(source_objects, dict) and "qa_groups" in source_objects:
        return _has_effective_qa_groups(source_objects.get("qa_groups"))
    return False


def normalize_qq_messages(messages: Sequence[Dict[str, Any]] | None) -> List[Dict[str, str]]:
    normalized: List[Dict[str, str]] = []
    if not _is_sequence(messages):
        return normalized
    for item in messages:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "user").strip().lower()
        if role not in {"user", "assistant"}:
            role = "user"
        content = str(item.get("content") or "").strip()
        if content:
            normalized.append({"role": role, "content": content})
    return normalized


def get_last_user_comment(messages: Sequence[Dict[str, str]]) -> str:
    for item in reversed(list(messages or [])):
        if str(item.get("role") or "").strip().lower() != "user":
            continue
        content = str(item.get("content") or "").strip()
        if content:
            return content
    return ""


def build_qa_questions(qa: Sequence[Any] | None) -> List[Dict[str, Any]]:
    qa_questions: List[Dict[str, Any]] = []
    if not _is_sequence(qa):
        return qa_questions
    for source_index, item in enumerate(qa, start=1):
        if not isinstance(item, dict):
            continue
        question = str(item.get("question") or "").strip()
        if not question:
            continue
        qa_questions.append(
            {
                "index": len(qa_questions) + 1,
                "q": question,
                "source_index": source_index,
            }
        )
    return qa_questions


def build_qa_qq_user_prompt(
    *,
    messages: Sequence[Dict[str, str]],
    qa_questions: Sequence[Dict[str, Any]],
) -> Tuple[str, str]:
    last_user_comment = get_last_user_comment(messages)
    prompt_qa_questions = [
        {
            "index": item.get("index"),
            "q": str(item.get("q") or "").strip(),
        }
        for item in qa_questions
        if isinstance(item, dict) and str(item.get("q") or "").strip()
    ]
    payload = {
        "conversation_history": list(messages[:-1]) if messages and messages[-1].get("role") == "user" else list(messages),
        "last_user_comment": last_user_comment,
        "qa_questions": prompt_qa_questions,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")), last_user_comment


def _extract_text_from_response(response: Dict[str, Any]) -> str:
    message = ((response.get("choices") or [{}])[0] or {}).get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts).strip()
    return ""


def _extract_json_object(text: str) -> Dict[str, Any]:
    raw = str(text or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`").strip()
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(raw[start : end + 1])
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def normalize_matched_indices(value: Any, max_index: int, max_count: int = 0) -> List[int]:
    raw_items = value if isinstance(value, list) else ([] if value is None else [value])
    indices: List[int] = []
    for item in raw_items:
        try:
            index = int(str(item).strip())
        except (TypeError, ValueError):
            continue
        if index < 1 or index > max_index or index in indices:
            continue
        indices.append(index)
    if max_count and max_count > 0 and len(indices) > max_count:
        indices = indices[:max_count]
    return indices


def map_matched_indices_to_source_indices(
    qa_questions: Sequence[Dict[str, Any]],
    matched_indices: Sequence[int],
) -> List[int]:
    questions_by_index: Dict[int, Dict[str, Any]] = {}
    for item in qa_questions:
        if not isinstance(item, dict):
            continue
        try:
            candidate_index = int(item.get("index"))
        except (TypeError, ValueError):
            continue
        questions_by_index[candidate_index] = item

    source_indices: List[int] = []
    for candidate_index in matched_indices:
        item = questions_by_index.get(candidate_index)
        if not item:
            continue
        try:
            source_index = int(item.get("source_index") or candidate_index)
        except (TypeError, ValueError):
            continue
        if source_index < 1 or source_index in source_indices:
            continue
        source_indices.append(source_index)
    return source_indices


def merge_unique_indices(*groups: Sequence[int], max_count: int = 0) -> List[int]:
    merged: List[int] = []
    for group in groups:
        for item in group or []:
            try:
                index = int(item)
            except (TypeError, ValueError):
                continue
            if index < 1 or index in merged:
                continue
            merged.append(index)
            if max_count and len(merged) >= max_count:
                return merged
    return merged


async def infer_qa_qq_match_control(
    *,
    client: UnifiedClient,
    messages: Sequence[Dict[str, Any]] | None,
    qa: Sequence[Any] | None,
    model: str = DEFAULT_QA_QQ_MATCH_MODEL,
    max_tokens: int = DEFAULT_QA_QQ_MATCH_MAX_TOKENS,
    max_count: int = DEFAULT_QA_QQ_MATCH_MAX_COUNT,
) -> Tuple[Dict[str, Any], float]:
    started = time.perf_counter()
    normalized_messages = normalize_qq_messages(messages)
    last_user_comment = get_last_user_comment(normalized_messages)
    qa_questions = build_qa_questions(qa)
    if not is_answer_qa_qq_match_enabled():
        # 配置中心未开启时不执行本地强规则和模型调用，调用方会回退全量 QA。
        control = default_qa_match_control("disabled_by_config")
        control.update(
            {
                "qa_count": len(qa_questions),
                "last_user_comment": last_user_comment,
            }
        )
        return control, (time.perf_counter() - started) * 1000.0
    if not last_user_comment or not qa_questions:
        control = default_qa_match_control("skipped_empty_input")
        control.update(
            {
                "qa_count": len(qa_questions),
                "last_user_comment": last_user_comment,
            }
        )
        return control, (time.perf_counter() - started) * 1000.0

    try:
        normalized_model = normalize_model_name(model)
        local_started = time.perf_counter()
        local_source_indices, local_meta = infer_local_strong_signal_matches(
            last_user_comment=last_user_comment,
            qa_questions=qa_questions,
            max_count=max_count,
        )
        local_signal_latency_ms = (time.perf_counter() - local_started) * 1000.0
        user_prompt, _ = build_qa_qq_user_prompt(
            messages=normalized_messages,
            qa_questions=qa_questions,
        )
        memory = MemoryManager(system_prompt=QA_QQ_MATCH_SYSTEM_PROMPT, stateful=False)
        call_started = time.perf_counter()
        response = await client.send_prompt(
            memory_manager=memory,
            user_prompt=user_prompt,
            model=normalized_model,
            temperature=0.0,
            max_tokens=max(16, min(int(max_tokens or DEFAULT_QA_QQ_MATCH_MAX_TOKENS), 1024)),
            response_format={"type": "json_object"},
        )
        model_call_latency_ms = (time.perf_counter() - call_started) * 1000.0
        raw_content = _extract_text_from_response(response)
        parsed = _extract_json_object(raw_content)
        model_matched_indices = normalize_matched_indices(
            parsed.get("matched_indices") or parsed.get("indices") or parsed.get("matched") or parsed.get("ids"),
            max_index=len(qa_questions),
            max_count=max_count,
        )
        model_source_indices = map_matched_indices_to_source_indices(qa_questions, model_matched_indices)
        matched_source_indices = merge_unique_indices(
            local_source_indices,
            model_source_indices,
            max_count=max_count,
        )
        control = {
            "enabled": True,
            "status": "ok",
            "model": normalized_model,
            "qa_count": len(qa_questions),
            "match_source": "local_strong_plus_model",
            "matched_indices": matched_source_indices,
            "matched_source_indices": matched_source_indices,
            "matched_count": len(matched_source_indices),
            "local_strong_indices": local_source_indices,
            "local_strong_count": len(local_source_indices),
            "model_matched_indices": model_matched_indices,
            "model_matched_source_indices": model_source_indices,
            "model_matched_count": len(model_source_indices),
            "last_user_comment": last_user_comment,
            "local_signal_latency_ms": round(local_signal_latency_ms, 2),
            "model_call_latency_ms": round(model_call_latency_ms, 2),
            **local_meta,
        }
        logger.info(
            "[qa_qq_match] completed - qa_count: %s, matched_count: %s, local_indices: %s, model_indices: %s, final_source_indices: %s, local_signal_ms: %.2f, model_call_latency_ms: %.2f",
            len(qa_questions),
            len(matched_source_indices),
            local_source_indices,
            model_source_indices,
            matched_source_indices,
            local_signal_latency_ms,
            model_call_latency_ms,
        )
        return control, (time.perf_counter() - started) * 1000.0
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        logger.warning("[qa_qq_match] failed, fallback to full qa: %s", exc)
        control = default_qa_match_control("error")
        control.update(
            {
                "qa_count": len(qa_questions),
                "last_user_comment": last_user_comment,
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        return control, elapsed_ms


def apply_qa_match_control_to_qa(
    qa: Sequence[Any] | None,
    qa_match_control: Optional[Dict[str, Any]],
) -> List[Any]:
    source = list(qa or []) if _is_sequence(qa) else []
    control = qa_match_control if isinstance(qa_match_control, dict) else {}
    if not control.get("enabled") or control.get("status") != "ok":
        return source
    indices_key = "matched_source_indices" if "matched_source_indices" in control else "matched_indices"
    indices = normalize_matched_indices(control.get(indices_key), max_index=len(source))
    if not indices:
        return []
    return [source[index - 1] for index in indices]
