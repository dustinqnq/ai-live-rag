from __future__ import annotations

"""公共工具层：JSON 解析修复、结果归一化、指标提取。"""

import ast
import json
import re
from typing import Any, Dict, List, Optional

try:
    from json_repair import json_repair as _json_repair_module
except ImportError:
    _json_repair_module = None

# 中文标点到英文标点翻译表，先做基础清洗再进行 JSON 解析。
_JSON_PUNCT_TRANSLATION = str.maketrans(
    {
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "，": ",",
        "：": ":",
        "；": ";",
        "（": "(",
        "）": ")",
        "｛": "{",
        "｝": "}",
        "［": "[",
        "］": "]",
    }
)
_JSON_UNQUOTED_KEY_PATTERN = re.compile(r'([{,]\s*)([A-Za-z_][A-Za-z0-9_-]*)\s*:')
_JSON_MIXED_KEY_QUOTE_PATTERN = re.compile(r"([,{]\s*)'([A-Za-z_][A-Za-z0-9_-]*)\"")
_JSON_TRAILING_COMMA_PATTERN = re.compile(r",\s*([}\]])")
_JSON_FENCE_WRAPPER_PATTERN = re.compile(
    r"^```(?:json)?\s*(.*?)\s*```$", flags=re.IGNORECASE | re.DOTALL
)

def build_json_object_response_format(model: Any) -> Optional[Dict[str, str]]:
    """为支持 JSON mode 的 DeepSeek V4 模型生成强制 JSON 对象输出参数。"""
    normalized = str(model or "").strip().lower()
    if normalized in {"deepseek-v4-pro", "deepseek-v4-flash"}:
        return {"type": "json_object"}
    return None


def _normalize_json_like_text(raw_text: str) -> str:
    """将类 JSON 文本标准化（去代码块、替换标点、修复尾逗号等）。"""
    text = raw_text.strip()
    if not text:
        return ""

    fence_match = _JSON_FENCE_WRAPPER_PATTERN.match(text)
    if fence_match:
        text = fence_match.group(1).strip()

    text = text.translate(_JSON_PUNCT_TRANSLATION)
    text = _JSON_MIXED_KEY_QUOTE_PATTERN.sub(r'\1"\2"', text)
    text = _JSON_UNQUOTED_KEY_PATTERN.sub(r'\1"\2":', text)
    text = _JSON_TRAILING_COMMA_PATTERN.sub(r"\1", text)
    text = re.sub(r"\bNone\b", "null", text)
    text = re.sub(r"\bTrue\b", "true", text)
    text = re.sub(r"\bFalse\b", "false", text)

    brace_gap = text.count("{") - text.count("}")
    if brace_gap > 0:
        text = f"{text}{'}' * brace_gap}"

    bracket_gap = text.count("[") - text.count("]")
    if bracket_gap > 0:
        text = f"{text}{']' * bracket_gap}"

    return text


def _coerce_object_to_dict(obj: Any) -> Dict[str, Any]:
    """将解析结果尽量收敛到 dict。"""
    if isinstance(obj, dict):
        return obj
    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                return item
    return {}


def _parse_python_literal_dict(text: str) -> Dict[str, Any]:
    """回退解析：支持 Python 字面量 dict / list[dict]。"""
    try:
        obj = ast.literal_eval(text)
    except (SyntaxError, TypeError, ValueError):
        return {}
    return _coerce_object_to_dict(obj)


def _try_parse_with_json_repair_dict(text: str) -> Dict[str, Any]:
    """使用 json_repair.loads 尝试修复并解析。"""
    if _json_repair_module is None or not isinstance(text, str):
        return {}

    source = text.strip()
    if not source:
        return {}

    try:
        repaired_obj = _json_repair_module.loads(source)
    except Exception:
        return {}
    return _coerce_object_to_dict(repaired_obj)


def _response_model(resp: Any) -> str:
    """提取响应中的模型名。"""
    if isinstance(resp, dict):
        model = resp.get("model")
        if isinstance(model, str):
            return model
    return ""


def _message_content_to_text(content: Any, *, strip: bool) -> str:
    """将不同形态的 message.content 统一提取成文本。"""
    text = ""
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if not isinstance(item, dict):
                continue
            item_text = item.get("text")
            if isinstance(item_text, str):
                parts.append(item_text)
                continue
            item_content = item.get("content")
            if isinstance(item_content, str):
                parts.append(item_content)
        if parts:
            text = "".join(parts)
        else:
            try:
                text = json.dumps(content, ensure_ascii=False, default=str)
            except (TypeError, ValueError):
                text = str(content)
    elif content is None:
        text = ""
    else:
        text = str(content)
    return text.strip() if strip else text


def _get_message_content_raw(resp: Dict[str, Any]) -> str:
    """提取原始 content，不做 strip，便于日志排查空白输出。"""
    try:
        content = resp.get("choices", [{}])[0].get("message", {}).get("content")
    except (AttributeError, IndexError, KeyError, TypeError):
        return ""
    return _message_content_to_text(content, strip=False)


def _get_message_content(resp: Dict[str, Any]) -> str:
    """提取 OpenAI 风格响应中的 choices[0].message.content。"""
    try:
        content = resp.get("choices", [{}])[0].get("message", {}).get("content")
    except (AttributeError, IndexError, KeyError, TypeError):
        return ""
    return _message_content_to_text(content, strip=True)


def _norm_text(value: Any) -> str:
    """统一字符串化：None -> 空串，其余 -> strip 后字符串。"""
    return "" if value is None else str(value).strip()


def _extract_completion_tokens(resp: Dict[str, Any]) -> int:
    """提取 completion token 数，兼容 output_tokens 字段。"""
    if not isinstance(resp, dict):
        return 0
    usage = resp.get("usage")
    if not isinstance(usage, dict):
        return 0

    raw_completion = usage.get("completion_tokens")
    if raw_completion is None:
        raw_completion = usage.get("output_tokens")
    if isinstance(raw_completion, int):
        return raw_completion
    try:
        return int(raw_completion)
    except (TypeError, ValueError):
        return 0


def _build_llm_metrics(
    *,
    resp: Dict[str, Any],
    fallback_total_latency: float,
    requested_stream: bool,
) -> Dict[str, Any]:
    """构建统一 LLM 指标字典。"""
    raw = resp.get("stream_metrics") if isinstance(resp, dict) else None
    raw_metrics = raw if isinstance(raw, dict) else {}

    mode = _norm_text(raw_metrics.get("mode"))
    if not mode:
        mode = "stream" if requested_stream else "non_stream"

    total_latency = raw_metrics.get("total_latency")
    if not isinstance(total_latency, (int, float)) or total_latency < 0:
        total_latency = fallback_total_latency
    total_latency = float(max(total_latency, 0.0))

    ttft = raw_metrics.get("ttft")
    if not isinstance(ttft, (int, float)) or ttft < 0:
        ttft = total_latency
    ttft = float(min(max(ttft, 0.0), total_latency))

    completion_tokens = raw_metrics.get("completion_tokens")
    if not isinstance(completion_tokens, int):
        completion_tokens = _extract_completion_tokens(resp)
    completion_tokens = max(completion_tokens, 0)

    tpot = raw_metrics.get("tpot")
    if not isinstance(tpot, (int, float)) or tpot < 0:
        token_window = total_latency - ttft
        if completion_tokens > 0 and token_window > 0:
            tpot = completion_tokens / token_window
        else:
            tpot = 0.0
    tpot = float(max(tpot, 0.0))

    return {
        "mode": mode,
        "total_latency": total_latency,
        "ttft": ttft,
        "tpot": tpot,
        "completion_tokens": completion_tokens,
    }


def _derive_from_intent(intent_value: Any) -> Dict[str, str]:
    """根据 intent 字段推断 class/type 兜底值。"""
    intent = _norm_text(intent_value)
    if not intent:
        return {"class": "B", "type": "ans_context"}
    if "点位" in intent:
        return {"class": "C", "type": "location"}
    if "闲聊" in intent:
        return {"class": "A", "type": "ans_gut"}
    if "竞品" in intent:
        return {"class": "竞品", "type": "ans_context"}
    if "其他" in intent:
        return {"class": "其他", "type": "irrelevant"}
    if "产品" in intent or "价格" in intent:
        return {"class": "B", "type": "ans_context"}
    return {"class": "B", "type": "ans_context"}


def _normalize_prompt_intent(intent_value: Any) -> str:
    """规范化 prompt 的 intent 字段到稳定中文枚举。"""
    intent = _norm_text(intent_value)
    if not intent:
        return ""
    if "主动提问" in intent:
        return "主动提问"
    if "竞品" in intent:
        return "竞品咨询"
    if "点位" in intent:
        return "点位问题"
    if "闲聊" in intent:
        return "闲聊"
    if "其他" in intent or "无关" in intent:
        return "其他"
    if "价格" in intent:
        return "价格咨询"
    if "产品" in intent:
        return "产品咨询"
    return intent


def _normalize_response_field_aliases(result: Dict[str, Any]) -> Dict[str, Any]:
    """归一化当前模型协议中的字段别名。"""
    mapped = dict(result)
    if "reply" in mapped and "reply_content" not in mapped:
        mapped["reply_content"] = mapped["reply"]
    if "answer" in mapped and "reply_content" not in mapped:
        mapped["reply_content"] = mapped["answer"]
    if "locations" in mapped and "location" not in mapped:
        mapped["location"] = mapped["locations"]
    if "intent" in mapped:
        inferred = _derive_from_intent(mapped.get("intent"))
        if "class" not in mapped:
            mapped["class"] = inferred["class"]
        if "type" not in mapped:
            mapped["type"] = inferred["type"]
    return mapped


def _extract_first_json_object(text: str) -> str:
    """从文本中截取第一个完整 JSON 对象。"""
    if not isinstance(text, str):
        return ""
    n = len(text)
    for start in range(n):
        if text[start] != "{":
            continue
        depth = 0
        in_string = False
        escaped = False
        for idx in range(start, n):
            ch = text[idx]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
                continue
            if ch == "{":
                depth += 1
                continue
            if ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : idx + 1]
    return ""


def _candidate_json_texts(raw_text: str) -> List[str]:
    """生成 JSON 候选文本：原文、清洗文本、代码块内容和首个对象子串。"""
    text = raw_text.strip()
    if not text:
        return []
    candidates: List[str] = [text]

    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if fence_match:
        block = fence_match.group(1).strip()
        if block:
            candidates.append(block)

    obj_sub = _extract_first_json_object(text)
    if obj_sub:
        candidates.append(obj_sub.strip())

    normalized = _normalize_json_like_text(text)
    if normalized and normalized != text:
        candidates.append(normalized)
        normalized_obj_sub = _extract_first_json_object(normalized)
        if normalized_obj_sub:
            candidates.append(normalized_obj_sub.strip())

    out: List[str] = []
    seen = set()
    for item in candidates:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _try_parse_json_dict(text: str) -> Dict[str, Any]:
    """尝试 json.loads 并收敛为 dict。"""
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, TypeError, ValueError):
        return {}
    return _coerce_object_to_dict(obj)


def _repair_and_parse_json_dict(text: str) -> Dict[str, Any]:
    """修复并解析 JSON 文本。优先走 json_repair.loads，再走内置兜底。"""
    normalized = _normalize_json_like_text(text)

    for candidate in (text, normalized):
        parsed = _try_parse_with_json_repair_dict(candidate)
        if parsed:
            return parsed

    for candidate in (normalized, text):
        parsed = _try_parse_json_dict(candidate)
        if parsed:
            return parsed
        literal = _parse_python_literal_dict(candidate)
        if literal:
            return literal

    return {}


def _parse_json_response(raw_text: str) -> Dict[str, Any]:
    """统一 JSON 解析入口（标准解析 → json_repair.loads → 内置兜底）。"""
    candidates = _candidate_json_texts(raw_text)
    for candidate in candidates:
        parsed = _try_parse_json_dict(candidate)
        if parsed:
            return parsed

    for candidate in candidates:
        parsed = _repair_and_parse_json_dict(candidate)
        if parsed:
            return parsed

    return {}


def _unwrap_embedded_unified_reply(reply: str) -> str:
    """移除被错误嵌入到 reply 字段中的完整统一结果 JSON。"""
    text = reply.strip()
    if not text:
        return text

    for candidate in _candidate_json_texts(text):
        embedded = _try_parse_json_dict(candidate)
        if not embedded:
            continue
        if not {"intent", "reply"}.issubset(embedded):
            continue
        if not {"locations", "location", "type", "class"}.intersection(embedded):
            continue
        embedded_reply = _normalize_response_field_aliases(embedded).get("reply_content")
        if isinstance(embedded_reply, str) and embedded_reply.strip():
            return embedded_reply.strip()

    return text


def _normalize_unified_result(
    parsed: Dict[str, Any],
    *,
    has_user_contact: bool = False,
) -> Dict[str, Any]:
    """统一输出结果结构并做业务兜底。"""
    merged = _normalize_response_field_aliases(parsed)

    clazz = merged.get("class")
    msg_type = merged.get("type")
    loc = merged.get("location")
    reply = merged.get("reply_content")
    intent = _normalize_prompt_intent(merged.get("intent"))

    if isinstance(clazz, str):
        clazz_text = _norm_text(clazz)
        if clazz_text in {"A", "闲聊"}:
            clazz = "A"
        elif clazz_text in {"B", "产品", "价格", "产品咨询", "价格咨询"}:
            clazz = "B"
        elif clazz_text in {"C", "点位", "点位问题"}:
            clazz = "C"
        elif "竞品" in clazz_text:
            clazz = "竞品"
        elif clazz_text in {"其他", "无关", "irrelevant"}:
            clazz = "其他"

    if isinstance(msg_type, str):
        msg_type_text = _norm_text(msg_type)
        if msg_type_text in {"location", "点位"}:
            msg_type = "location"
        elif msg_type_text in {"ans_gut", "gut"}:
            msg_type = "ans_gut"
        elif msg_type_text in {"ans_context", "answer", "reply", "text"}:
            msg_type = "ans_context"
        elif msg_type_text in {"irrelevant", "其他", "无关"}:
            msg_type = "irrelevant"

    if not isinstance(clazz, str) or clazz not in {"A", "B", "C", "竞品", "其他"}:
        clazz = "B"
    if not isinstance(msg_type, str) or msg_type not in {"location", "ans_gut", "ans_context", "irrelevant"}:
        msg_type = "ans_context"
    if not isinstance(reply, str):
        reply = ""
    else:
        reply = _unwrap_embedded_unified_reply(reply)
    if not isinstance(loc, str) or not loc.strip():
        loc = None

    if has_user_contact and (clazz == "其他" or msg_type == "irrelevant"):
        clazz = "B"
        msg_type = "ans_context"
        if intent == "其他":
            intent = "产品咨询"

    # 对外统一收敛：模型若判成价格咨询，最终返回仍按产品咨询输出。
    if intent == "价格咨询":
        intent = "产品咨询"

    if msg_type != "location":
        loc = None
    if msg_type in {"location", "irrelevant"}:
        reply = ""

    return {
        "intent": intent,
        "class": clazz,
        "type": msg_type,
        "location": loc,
        "reply_content": reply,
    }


def _run_local_parser_smoke_test() -> None:
    raw_text = (
        '小阿Q朋友，{"intent":"产品咨询","reply":"小阿Q朋友，2点以后可以去，咱们团购券是到店直接核销，'
        '不用预约，工作日周末都能用。您是更想看看招牌油泼面，还是想搭配肉夹馍、擀面皮这类一起吃？",'
        '"locations":"","strict_id":"","need_rewrite":1,"goods_id":"","goods_ids":[]}。'
    )
    parsed = _parse_json_response(raw_text)
    normalized = _normalize_unified_result(parsed)
    print(json.dumps({"parsed": parsed, "normalized": normalized}, ensure_ascii=False, indent=2))


# if __name__ == "__main__":
#     _run_local_parser_smoke_test()
