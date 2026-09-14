"""话术请求数量的边界与分配规则。"""

from __future__ import annotations

from typing import Any, Collection, List


SIT_LOOP_SCRIPT_COUNTS = (5, 10, 15, 20)
DEFAULT_SIT_LOOP_SCRIPT_COUNT = 10
MAX_SIT_LOOP_SCRIPT_COUNT = max(SIT_LOOP_SCRIPT_COUNTS)

LOCATION_SCRIPT_COUNTS = (1, 2, 3, 4, 5)
DEFAULT_LOCATION_SCRIPT_COUNT = 2
MAX_LOCATION_SCRIPT_COUNT = max(LOCATION_SCRIPT_COUNTS)


def normalize_script_count(
    value: Any,
    *,
    allowed: Collection[int],
    default: int,
    invalid_fallback: int,
) -> int:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return invalid_fallback
    if isinstance(value, float) and not value.is_integer():
        return invalid_fallback
    try:
        normalized = int(value)
    except (TypeError, ValueError):
        return invalid_fallback
    return normalized if normalized in allowed else invalid_fallback


def normalize_sit_loop_script_count(value: Any) -> int:
    return normalize_script_count(
        value,
        allowed=SIT_LOOP_SCRIPT_COUNTS,
        default=DEFAULT_SIT_LOOP_SCRIPT_COUNT,
        invalid_fallback=MAX_SIT_LOOP_SCRIPT_COUNT,
    )


def normalize_location_script_count(value: Any) -> int:
    return normalize_script_count(
        value,
        allowed=LOCATION_SCRIPT_COUNTS,
        default=DEFAULT_LOCATION_SCRIPT_COUNT,
        invalid_fallback=MAX_LOCATION_SCRIPT_COUNT,
    )


def allocate_round_robin_counts(total: int, group_count: int) -> List[int]:
    """均匀分配话术数量，并保证每组至少一条。"""

    if group_count <= 0:
        return []
    counts = [0] * group_count
    for index in range(max(int(total), group_count)):
        counts[index % group_count] += 1
    return counts
