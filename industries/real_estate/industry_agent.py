from typing import Dict, Optional

from common.interfaces.base_agent import BaseIndustryAgent
from common.llm_gateway.unified_client import DEFAULT_ANSWER_MODEL, normalize_model_name
from .agents.CompressionAgent import CompressionAgent
from .agents.AnswerAgent import AnswerAgent


class RealEstateIndustryAgent(BaseIndustryAgent):
    """
    房地产行业代理。
    
    实现了 BaseIndustryAgent 接口，提供房地产行业的压缩代理和回答代理。
    """
    
    def __init__(self, cache_root: str = ".cache"):
        self._cache_root = cache_root
        self._compression_agent = None
        self._answer_agents: Dict[str, AnswerAgent] = {}
    
    def get_compression_agent(self) -> CompressionAgent:
        """
        获取房地产行业的压缩代理实例。
        
        Returns:
            CompressionAgent 实例
        """
        if self._compression_agent is None:
            self._compression_agent = CompressionAgent(cache_root=self._cache_root)
        return self._compression_agent
    
    def get_answer_agent(self, model: Optional[str] = None) -> AnswerAgent:
        """
        获取房地产行业的回答代理实例。

        Returns:
            AnswerAgent 实例
        """
        model_name = normalize_model_name(model or DEFAULT_ANSWER_MODEL)
        if model_name not in self._answer_agents:
            self._answer_agents[model_name] = AnswerAgent(
                model=model_name,
                cache_root=self._cache_root,
            )
        return self._answer_agents[model_name]

    @property
    def industry_name(self) -> str:
        """
        获取行业名称标识。
        
        Returns:
            "real_estate"
        """
        return "real_estate"
