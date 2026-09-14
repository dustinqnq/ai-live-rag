from __future__ import annotations

from typing import Any, Dict, List, Optional


def match_qa_tool_def(qa_count: int) -> Dict[str, Any]:
    """
    QA匹配的function-call schema。
    
    Args:
        qa_count: QA对的数量，用于定义索引的枚举范围
    
    Returns:
        function-call schema字典
    """
    return {
        "name": "match_qa_pairs",
        "description": "判断用户问题是否与预设的QA对中的问题匹配，返回匹配的QA对索引列表",
        "parameters": {
            "type": "object",
            "properties": {
                "matched_indices": {
                    "type": "array",
                    "description": "匹配的QA对索引列表（从0开始），如果没有匹配则返回空数组",
                    "items": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": qa_count - 1 if qa_count > 0 else 0
                    }
                }
            },
            "required": ["matched_indices"],
        },
    }


def intention_tool_def(location_enum: List[str] | None = None) -> Dict[str, Any]:
    """意图分类的function-call schema。"""
    location_schema: Dict[str, Any] = {
        "type": "string",
        "description": "从提供的列表中匹配的点位，仅当class=C时。",
    }
    if location_enum:
        location_schema["enum"] = location_enum

    return {
        "name": "classify_intention",
        "description": "将用户的消息分类为A/B/C并可选返回目标点位。",
        "parameters": {
            "type": "object",
            "properties": {
                "class": {
                    "type": "string",
                    "description": "提示词中定义的A/B/C之一。",
                    "enum": ["A", "B", "C"],
                },
                "location": location_schema,
            },
            "required": ["class"],
        },
    }


def ans_without_context_tool_def() -> Dict[str, Any]:
    """无上下文回答的function-call schema。

    工具参数形状：
      { "answer"?: string, "need_context": bool }
    """
    return {
        "name": "answer_without_context",
        "description": "决定是否需要上下文并可选给出简短的闲聊回答。",
        "parameters": {
            "type": "object",
            "properties": {
                "answer": {
                    "type": "string",
                    "description": "当不需要项目上下文时的简短闲聊风格回复。",
                },
                "need_context": {
                    "type": "boolean",
                    "description": "当问题需要项目文档来回答时为True。",
                },
            },
            "required": ["need_context"],
        },
    }


def standardize_strict_match_output(text: Any, valid_ids: List[str]) -> Optional[str]:
    """
    标准化严格匹配代理的输出。

    预期模型输出："命中的id/None"（纯文本）。

    返回：
      - 有效的id（字符串）如果已解析且存在于valid_ids中
      - 否则返回None（格式错误/None/未知id）
    """
    if not valid_ids:
        return None

    if not isinstance(text, str):
        return None

    s = text.strip()
    if not s:
        return None

    # 容忍引号/标点/常见null标记
    s = s.strip().strip('"').strip("'").strip()
    low = s.lower()
    if low in {"none", "null", "nil", "no", "n/a"}:
        return None

    valid = set(valid_ids)
    if s in valid:
        return s

    # 如果模型响应了额外的单词，仅当它包含恰好一个有效id标记时才接受。
    hits = [vid for vid in valid_ids if vid in s]
    if len(hits) == 1:
        return hits[0]

    return None


__all__ = ["intention_tool_def", "ans_without_context_tool_def", "standardize_strict_match_output", "match_qa_tool_def"]
