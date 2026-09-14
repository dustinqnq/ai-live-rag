from __future__ import annotations

import json
import re
from typing import List, Sequence


# 只保护会改变事实强度、范围或确定性的高信号表达，避免把普通语气词
# 也变成不可压缩内容。
_PREFIX_DEGREE_MARKERS: tuple[str, ...] = (
    "极其",
    "极为",
    "非常",
    "特别",
    "相当",
    "更加",
    "最高",
    "最低",
    "最大",
    "最小",
    "至高",
    "至少",
    "至多",
    "大幅",
    "大大",
    "明显",
    "显著",
    "轻微",
    "严重",
    "完全",
    "全部",
    "绝对",
    "绝不",
    "仅限",
    "只有",
    "只剩",
    "高达",
    "超过",
    "接近",
    "毫无",
    "不再",
    "可能",
    "必须",
)

_PREFIX_DEGREE_PHRASE_RE = re.compile(
    "(?:" + "|".join(re.escape(marker) for marker in _PREFIX_DEGREE_MARKERS) + ")"
    r"(?:的|地|得)?[\u3400-\u4dbf\u4e00-\u9fffA-Za-z0-9.%+-]{0,10}"
)
_SUFFIX_DEGREE_PHRASE_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fffA-Za-z0-9.%+-]{1,6}(?:极强|极高|极低)"
)
_APPROXIMATE_PHRASE_RE = re.compile(
    r"约(?:\d+(?:\.\d+)?|[一二三四五六七八九十百千万两]+)"
    r"[\u3400-\u4dbf\u4e00-\u9fffA-Za-z0-9.%+-]{0,6}"
)
_VERY_PHRASE_RE = re.compile(
    r"十分(?!的)[\u3400-\u4dbf\u4e00-\u9fffA-Za-z0-9.%+-]{1,10}"
)


def extract_degree_phrases(text: str) -> List[str]:
    """提取需要逐字保留的程度、范围和确定性短语。"""
    if not isinstance(text, str) or not text:
        return []

    matches = [
        (match.start(), match.group(0).strip())
        for pattern in (
            _PREFIX_DEGREE_PHRASE_RE,
            _SUFFIX_DEGREE_PHRASE_RE,
            _APPROXIMATE_PHRASE_RE,
            _VERY_PHRASE_RE,
        )
        for match in pattern.finditer(text)
    ]
    matches.sort(key=lambda item: item[0])

    phrases: List[str] = []
    seen = set()
    for _position, phrase in matches:
        if phrase and phrase not in seen:
            seen.add(phrase)
            phrases.append(phrase)
    return phrases


def find_missing_degree_phrases(source: str, candidate: str) -> List[str]:
    """返回原文存在、压缩结果中却被删除或改写的程度短语。"""
    output = candidate if isinstance(candidate, str) else ""
    return [phrase for phrase in extract_degree_phrases(source) if phrase not in output]


def build_degree_fidelity_retry_prompt(source: str, missing_phrases: Sequence[str]) -> str:
    """构造一次保真重试输入，要求缺失程度短语回到原事实对应位置。"""
    protected = json.dumps(list(missing_phrases), ensure_ascii=False)
    return f"""上一次精简弱化或遗漏了原文中的程度、范围或限定信息，请重新精简。

以下表达必须逐字保留，并放回它们在原文中所修饰的同一事实，不得只保留词语而改变对应关系：
{protected}

仍需遵守系统指令中的全部保真规则。只输出精简后的纯文本，不要解释或列出检查过程。

原文：
{source}"""


__all__ = [
    "build_degree_fidelity_retry_prompt",
    "extract_degree_phrases",
    "find_missing_degree_phrases",
]
