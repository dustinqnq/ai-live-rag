from .industry_agent import RealEstateIndustryAgent
from common.factory.industry_factory import IndustryFactory

# 注册房地产行业代理到工厂
IndustryFactory.register("real_estate", RealEstateIndustryAgent)

__all__ = ["RealEstateIndustryAgent"]
