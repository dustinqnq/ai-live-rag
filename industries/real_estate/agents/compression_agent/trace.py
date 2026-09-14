from __future__ import annotations

from common.utils.compression_agent.trace import CompressionAgent as CommonCompressionAgentTrace

from .utils import CompressionAgent as CompressionAgentUtils


class CompressionAgent(CompressionAgentUtils, CommonCompressionAgentTrace):
    """地产压缩代理的追踪与校验方法集合。"""
