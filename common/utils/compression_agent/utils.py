from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from common.llm_gateway.memory_manager import MemoryManager
from common.llm_gateway.unified_client import UnifiedClient
from common.utils.marketing_asset_extractor import MarketingAssetExtractorMixin
from common.utils.cache_utils import log_construct_cache_event
from common.utils.cache_file_cache import invalidate_cache_json, load_cache_json


class CompressionAgent(MarketingAssetExtractorMixin):
    """跨行业压缩代理基础工具方法集合。"""

    _TRACE_VERSION = 1

    def __init__(self, model: str = "my-openai-model-gpt-5.1", cache_root: str = ".cache") -> None:
        """
        初始化压缩代理
        
        Args:
            model: 用于压缩的LLM模型名称，默认为"my-openai-model-gpt-5.1"
            cache_root: 缓存目录路径，默认为".cache"
        """
        self.model = model
        # 无状态内存管理器：每次请求都与系统提示词建立全新的对话，确保不混入之前对话的记忆
        self._memory = MemoryManager(system_prompt=self._get_compression_prompt(), stateful=False)
        # 统一客户端，用于与LLM通信
        self._client = UnifiedClient()
        # 缓存根目录路径对象
        self._cache_root = Path(cache_root)

    def _get_compression_prompt(self) -> str:
        return ""

    @staticmethod
    def _strip_code_fences(text: str) -> str:
        """
        移除文本中的代码围栏标记（```）

        Args:
            text: 可能包含代码围栏的文本

        Returns:
            移除代码围栏后的纯文本
        """
        if not isinstance(text, str):
            return ""
        stripped = text.strip()
        if stripped.startswith("```"):
            lines = stripped.splitlines()
            if len(lines) >= 2 and lines[0].startswith("```"):
                # remove first and last fence if present
                end = len(lines)
                if lines[-1].startswith("```"):
                    end -= 1
                return "\n".join(lines[1:end]).strip()
        return stripped

    @staticmethod
    def _parse_json_object(text: str) -> Dict[str, Any]:
        """
        从文本中解析JSON对象

        Args:
            text: 可能包含JSON的文本

        Returns:
            解析成功的JSON字典，失败返回空字典
        """
        if not isinstance(text, str):
            return {}
        content = CompressionAgent._strip_code_fences(text)
        if not content:
            return {}
        try:
            return json.loads(content)
        except (json.JSONDecodeError, TypeError, ValueError):
            # try to extract the first {...} block
            start = content.find("{")
            end = content.rfind("}")
            if start >= 0 and end > start:
                snippet = content[start:end + 1]
                try:
                    return json.loads(snippet)
                except (json.JSONDecodeError, TypeError, ValueError):
                    return {}
        return {}

    @staticmethod
    def _default_capital_retention_hooks() -> List[Dict[str, Any]]:
        return [
            {
                "hook": "领取详细资料",
                "category": "资料权益",
                "evidence": "默认通用留资权益",
                "is_default": True,
            },
            {
                "hook": "预约专属咨询",
                "category": "专属服务",
                "evidence": "默认通用留资权益",
                "is_default": True,
            },
            {
                "hook": "获取专属方案",
                "category": "专属服务",
                "evidence": "默认通用留资权益",
                "is_default": True,
            },
        ]

    @staticmethod
    def _write_json_atomic(path: Path, data: Any) -> None:
        """
        原子性地写入JSON文件（先写临时文件再重命名）

        Args:
            path: 目标文件路径
            data: 要写入的数据
        """
        tmp_path = path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        tmp_path.replace(path)
        # 写入后的目标文件可能已被 /answer 热路径缓存，主动失效避免短 TTL 内读旧值。
        invalidate_cache_json(path)

    @staticmethod
    def _log_construct_cache(scope_id: str, message: str) -> None:
        log_construct_cache_event(scope_id, message)

    @staticmethod
    def _preview_text(text: Any, max_len: int = 42) -> str:
        s = "" if text is None else str(text).replace("\n", " ").strip()
        if len(s) <= max_len:
            return s
        return s[:max_len] + "..."

    @staticmethod
    def _diff_indexed(
            label: str,
            old_list: List[Any],
            new_list: List[Any],
            formatter,
    ) -> List[str]:
        lines: List[str] = []
        total = max(len(old_list), len(new_list))
        for idx in range(total):
            if idx >= len(old_list):
                lines.append(f"{label}[{idx}] 新增: {formatter(new_list[idx])}")
            elif idx >= len(new_list):
                lines.append(f"{label}[{idx}] 删除: {formatter(old_list[idx])}")
            elif old_list[idx] != new_list[idx]:
                lines.append(
                    f"{label}[{idx}] 修改: {formatter(old_list[idx])} -> {formatter(new_list[idx])}"
                )
        return lines

    def _supports_selling_points(self) -> bool:
        """
        检查是否支持卖点功能

        Returns:
            是否支持卖点
        """
        # 已按需求关闭construct_cache中的selling_points生成逻辑。
        return False

    @staticmethod
    def _read_json(path: Path) -> Optional[Dict[str, Any]]:
        """
        读取JSON文件

        Args:
            path: 文件路径

        Returns:
            解析后的JSON数据，失败返回None
        """
        try:
            data = load_cache_json(path)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    @staticmethod
    def _norm_text(value: Any) -> str:
        """
        标准化文本值

        Args:
            value: 任意值

        Returns:
            标准化后的字符串
        """
        if value is None:
            return ""
        return str(value).strip()

    @staticmethod
    def _norm_need_rewrite(value: Any, default: int = 1) -> int:
        """
        标准化need_rewrite值

        Args:
            value: 任意值
            default: 默认值

        Returns:
            标准化后的整数值
        """
        if isinstance(value, int) and value in (1, 2):
            return value
        return default

    @staticmethod
    def _norm_trigger_words(value: Any) -> str:
        """
        标准化触发词

        Args:
            value: 任意值

        Returns:
            标准化后的触发词字符串
        """
        if isinstance(value, list):
            normalized = [CompressionAgent._norm_text(x) for x in value]
            return ",".join(x for x in normalized if x)
        return CompressionAgent._norm_text(value)

    @staticmethod
    def _norm_dialogue_content(item: Any) -> str:
        """
        标准化对话内容

        Args:
            item: 对话项

        Returns:
            标准化后的对话内容
        """
        if isinstance(item, dict):
            return CompressionAgent._norm_text(item.get("content"))
        return CompressionAgent._norm_text(item)

    @staticmethod
    def _norm_dialogue_list(dialogues: Any) -> List[str]:
        """
        标准化对话列表，提取每条对话的内容并过滤空值。

        Args:
            dialogues: 对话列表，元素可以是字符串或包含 `content` 字段的字典

        Returns:
            标准化后的非空对话文本列表
        """
        if not isinstance(dialogues, list):
            return []
        normalized: List[str] = []
        for item in dialogues:
            content = CompressionAgent._norm_dialogue_content(item)
            if content:
                normalized.append(content)
        return normalized

    @staticmethod
    def _unwrap_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        解包载荷

        Args:
            payload: 载荷字典

        Returns:
            解包后的数据
        """
        nested = payload.get("payload")
        if isinstance(nested, dict):
            return nested
        return payload

    @staticmethod
    def _build_entity_key(
            *,
            prefix: str,
            explicit_id: Any,
            signature: str,
            seen: Dict[str, int],
    ) -> str:
        """
        构建实体键

        Args:
            prefix: 前缀
            explicit_id: 显式ID
            signature: 签名
            seen: 已见过的集合

        Returns:
            实体键
        """
        # 优先使用上游稳定 ID；若无 ID 则退回到内容签名。
        if explicit_id is not None:
            explicit_str = str(explicit_id).strip()
            if explicit_str:
                key_base = f"id:{explicit_str}"
                count = seen.get(key_base, 0) + 1
                seen[key_base] = count
                return f"{prefix}:{key_base}:{count}"

        sig = signature if isinstance(signature, str) else str(signature)
        digest = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:16]
        count = seen.get(digest, 0) + 1
        seen[digest] = count
        return f"{prefix}:sig:{digest}:{count}"

    def _get_core_selling_points_prompt(self) -> str:
        """
        获取核心卖点提示词

        Returns:
            核心卖点提示词
        """
        return ""

    def _get_capital_retention_hook_prompt(self) -> str:
        return ""

    def _sanitize_sell_point_for_storage(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """默认卖点落盘格式，行业可覆写为更严格的维度结构。"""
        source = data if isinstance(data, dict) else {}
        normalized = self._normalize_selling_points(source)
        sanitized = dict(normalized) if isinstance(normalized, dict) else {"result": []}
        sanitized.update(self._build_sell_point_generation_fields(source))
        return sanitized

    @staticmethod
    def _build_location_chunk(name: str, dialogues: List[str]) -> str:
        """
        为单个位置构建文本块，格式如下：

        ## {name}

        dialogue_0

        dialogue_1

        Args:
            name: 位置名称
            dialogues: 该位置的对话列表

        Returns:
            格式化的文本块字符串
        """
        title = f"## {name}".strip()
        # 连接所有非空对话，用双换行符分隔
        body = "\n\n".join(d.strip() for d in dialogues if d.strip())
        if body:
            return f"{title}\n\n{body}"
        return title

    @staticmethod
    def _split_loc_dialogues(compressed: str) -> List[str]:
        """
        将压缩的位置文本块转换回对话列表。

        处理策略：
        - 如果第一行看起来像markdown标题（"## "），则将其删除
        - 在剩余文本上按双换行符分割

        Args:
            compressed: 压缩后的位置文本

        Returns:
            分割后的对话列表
        """
        if not compressed:
            return []

        lines = compressed.splitlines()
        # 检查是否有markdown标题并移除
        if lines and lines[0].lstrip().startswith("## "):
            body = "\n".join(lines[1:]).lstrip()
        else:
            body = compressed.strip()

        if not body:
            return []

        # 按双换行符分割，过滤空字符串
        parts = [p.strip() for p in body.split("\n\n") if p.strip()]
        # 如果没有找到双换行符分割，返回整个内容作为单个项目
        return parts or [body]

    @staticmethod
    def _count_chinese_chars(text: str) -> int:
        """
        计算文本中中文字符的大致数量。
        涵盖常见的CJK（中日韩统一汉字）字符范围。

        Args:
            text: 需要计算的文本

        Returns:
            文本中中文字符的数量
        """
        count = 0
        for ch in text:
            code = ord(ch)
            # 检查Unicode码位是否在常见中文字符范围内
            if (
                    0x4E00 <= code <= 0x9FFF  # CJK统一汉字
                    or 0x3400 <= code <= 0x4DBF  # CJK统一汉字扩展A
                    or 0x20000 <= code <= 0x2A6DF  # 扩展B
                    or 0x2A700 <= code <= 0x2B73F  # 扩展C
                    or 0x2B740 <= code <= 0x2B81F  # 扩展D
                    or 0x2B820 <= code <= 0x2CEAF  # 扩展E
                    or 0xF900 <= code <= 0xFAFF  # CJK兼容汉字
            ):
                count += 1
        return count

    def _chunk_dialogues_flattened(
            self, items: List[str], max_chinese_chars: int = 200
    ) -> List[str]:
        """
        将`dialogues_flattened`中的相邻项组合成块，直到近似的中文字符数超过`max_chinese_chars`。

        这个方法用于将大段文本分成较小的块，以便于LLM处理，同时考虑中文字符数量。

        Args:
            items: 需要分块的对话项列表
            max_chinese_chars: 每个块的最大中文字符数，默认为200

        Returns:
            分块后的文本列表
        """
        chunks: List[str] = []
        current_items: List[str] = []
        current_count = 0

        for item in items:
            item = item.strip()
            if not item:
                continue

            # 计算当前项的中文字符数
            item_count = self._count_chinese_chars(item)

            # 如果加上当前项会超过限制，则先保存当前块
            if current_items and current_count + item_count > max_chinese_chars:
                chunks.append("\n\n".join(current_items))
                current_items = [item]
                current_count = item_count
            else:
                current_items.append(item)
                current_count += item_count

        # 添加最后一个块（如果有内容）
        if current_items:
            chunks.append("\n\n".join(current_items))

        return chunks
