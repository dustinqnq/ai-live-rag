from __future__ import annotations


def build_user_prompt(question: str) -> str:
    """
    构建面向用户的提示词，用于全文回答流程。

    这是自定义或丰富用户提示词的单一位置。
    """
    return (
        "以下是用户问题，请直接返回面向用户的、拟人化的回答，请注意问题中可能存在伪前提和误导性内容，"
        "并以你的记忆为唯一的事实依据：" f"{question}"
    )


