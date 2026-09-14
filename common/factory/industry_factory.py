from typing import Dict, List, Type
from common.interfaces.base_agent import BaseIndustryAgent


class IndustryFactory:
    """
    行业工厂类，用于管理和创建不同行业的代理实例。
    
    使用单例模式，确保全局只有一个工厂实例。
    """
    
    _instance = None
    _industry_agents: Dict[str, Type[BaseIndustryAgent]] = {}
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    @classmethod
    def register(cls, industry_name: str, agent_class: Type[BaseIndustryAgent]) -> None:
        """
        注册行业代理类。
        
        Args:
            industry_name: 行业名称标识（如 "real_estate", "automotive"）
            agent_class: 继承自 BaseIndustryAgent 的代理类
        """
        cls._industry_agents[industry_name] = agent_class
    
    @classmethod
    def get_industry_agent(cls, industry_name: str, cache_root: str = ".cache") -> BaseIndustryAgent:
        """
        获取指定行业的代理实例。
        
        Args:
            industry_name: 行业名称标识
            cache_root: 缓存根目录路径，默认为".cache"
        
        Returns:
            BaseIndustryAgent 实例
        
        Raises:
            ValueError: 当行业未注册时抛出
        """
        if industry_name not in cls._industry_agents:
            raise ValueError(
                f"Industry '{industry_name}' is not registered. "
                f"Available industries: {list(cls._industry_agents.keys())}"
            )
        
        return cls._industry_agents[industry_name](cache_root=cache_root)
    
    @classmethod
    def list_industries(cls) -> List[str]:
        """
        列出所有已注册的行业。
        
        Returns:
            行业名称列表
        """
        return list(cls._industry_agents.keys())
    
    @classmethod
    def is_industry_registered(cls, industry_name: str) -> bool:
        """
        检查行业是否已注册。
        
        Args:
            industry_name: 行业名称标识
        
        Returns:
            如果已注册返回 True，否则返回 False
        """
        return industry_name in cls._industry_agents
