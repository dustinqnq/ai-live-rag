from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from pathlib import Path


class BaseCompressionAgent(ABC):
    """
    压缩代理的抽象基类。
    
    所有行业的压缩代理都应该继承这个基类，并实现 construct_cache 方法。
    """
    
    def __init__(self, cache_root: str = ".cache"):
        self._cache_root = Path(cache_root)
    
    @abstractmethod
    async def construct_cache(self, payload: Dict[str, Any], *, force_full_rebuild: bool = False) -> None:
        """
        根据行业特定的数据结构构建缓存。
        
        Args:
            payload: 行业特定的数据载荷
            force_full_rebuild: 是否强制全量重建缓存
        """
        pass


class BaseAnswerAgent(ABC):
    """
    回答代理的抽象基类。
    
    所有行业的回答代理都应该继承这个基类，并实现 run_async 方法。
    """
    
    def __init__(self, cache_root: str = ".cache"):
        self._cache_root = Path(cache_root)
    
    @abstractmethod
    async def run_async(
        self,
        *,
        question: str,
        messages: Optional[List[Dict[str, str]]] = None,
        user_nick_name: str = "",
        data_id: str,
        live_context: Optional[Dict[str, Any]] = None,
        proactive_trigger_reason: str = "",
    ) -> Dict[str, Any]:
        """
        根据用户问题生成回答。
        
        Args:
            question: 用户问题
            data_id: 项目ID，用于加载缓存
        
        Returns:
            包含回答信息的字典，至少包含：
              - type: "location" | "ans_gut" | "ans_context" | "irrelevant"
              - answer: str（用于ans_gut / ans_context）
              - location: str（用于type == "location"）
              - class: "A" | "B" | "C"（意图分类结果）
        """
        pass
    
    def run(
        self,
        *,
        question: str,
        messages: Optional[List[Dict[str, str]]] = None,
        user_nick_name: str = "",
        data_id: str,
        live_context: Optional[Dict[str, Any]] = None,
        proactive_trigger_reason: str = "",
    ) -> Dict[str, Any]:
        """
        同步便捷包装器。
        """
        import asyncio
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            return loop.run_until_complete(
                self.run_async(
                    question=question,
                    messages=messages,
                    user_nick_name=user_nick_name,
                    data_id=data_id,
                    live_context=live_context,
                    proactive_trigger_reason=proactive_trigger_reason,
                )
            )
        finally:
            try:
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                loop.close()
            finally:
                asyncio.set_event_loop(None)


class BaseIndustryAgent(ABC):
    """
    行业代理的抽象基类。
    
    每个行业应该实现一个继承自这个基类的代理类，
    提供该行业的压缩代理和回答代理。
    """
    
    @abstractmethod
    def get_compression_agent(self) -> BaseCompressionAgent:
        """
        获取该行业的压缩代理实例。
        
        Returns:
            BaseCompressionAgent 实例
        """
        pass
    
    @abstractmethod
    def get_answer_agent(self, model: Optional[str] = None) -> BaseAnswerAgent:
        """
        获取该行业的回答代理实例。

        Returns:
            BaseAnswerAgent 实例
        """
        pass
    
    @property
    @abstractmethod
    def industry_name(self) -> str:
        """
        获取行业名称标识。
        
        Returns:
            行业标识符，如 "real_estate", "automotive" 等
        """
        pass
