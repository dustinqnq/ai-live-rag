from __future__ import annotations

from common.utils.compression_agent.runtime import CompressionAgent as CommonCompressionAgentRuntime

from .trace import CompressionAgent as CompressionAgentTrace


class CompressionAgent(CompressionAgentTrace, CommonCompressionAgentRuntime):
    """地产压缩代理的运行时压缩方法集合。"""
