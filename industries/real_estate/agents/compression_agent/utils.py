from __future__ import annotations

from common.utils.compression_agent.utils import CompressionAgent as CommonCompressionAgentUtils

from ...prompts import (
    capital_retention_hook_prompt,
    compression_prompt,
    core_selling_points_prompt,
)


class CompressionAgent(CommonCompressionAgentUtils):
    """地产压缩代理基础工具方法集合。"""

    def _get_compression_prompt(self) -> str:
        return compression_prompt

    def _get_core_selling_points_prompt(self) -> str:
        return core_selling_points_prompt

    def _get_capital_retention_hook_prompt(self) -> str:
        return capital_retention_hook_prompt
