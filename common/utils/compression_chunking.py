from __future__ import annotations

from typing import List


DEFAULT_COMPRESSION_CHUNK_CHARS = 1200
SENTENCE_BREAK_CHARS = frozenset("。.!！?？")


def split_text_by_sentence_boundaries(text: str) -> List[str]:
    if not isinstance(text, str):
        return []

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    units: List[str] = []
    current: List[str] = []

    def flush() -> None:
        value = "".join(current).strip()
        current.clear()
        if value:
            units.append(value)

    for char in normalized:
        if char == "\n":
            flush()
            continue
        current.append(char)
        if char in SENTENCE_BREAK_CHARS:
            flush()
    flush()
    return units


def build_medium_text_chunks(
    text: str,
    *,
    target_chars: int = DEFAULT_COMPRESSION_CHUNK_CHARS,
) -> List[str]:
    if not isinstance(text, str):
        return []
    try:
        target = max(int(target_chars or DEFAULT_COMPRESSION_CHUNK_CHARS), 1)
    except (TypeError, ValueError):
        target = DEFAULT_COMPRESSION_CHUNK_CHARS
    units = split_text_by_sentence_boundaries(text)
    chunks: List[str] = []
    current: List[str] = []
    current_len = 0

    def flush() -> None:
        nonlocal current_len
        value = "\n".join(current).strip()
        current.clear()
        current_len = 0
        if value:
            chunks.append(value)

    for unit in units:
        pieces = [
            unit[index:index + target]
            for index in range(0, len(unit), target)
        ] or [unit]
        for piece in pieces:
            piece_len = len(piece)
            separator_len = 1 if current else 0
            if current and current_len + separator_len + piece_len > target:
                flush()
            current.append(piece)
            current_len += (1 if current_len else 0) + piece_len
            if piece_len >= target:
                flush()

    flush()
    return chunks
