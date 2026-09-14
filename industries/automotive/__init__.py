from .industry_agent import AutomotiveIndustryAgent
from common.factory.industry_factory import IndustryFactory

# 注册汽车行业代理到工厂
IndustryFactory.register("automotive", AutomotiveIndustryAgent)

__all__ = ["AutomotiveIndustryAgent"]
