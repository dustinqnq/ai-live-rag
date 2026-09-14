from .industry_agent import GeneralIndustryAgent
from common.factory.industry_factory import IndustryFactory

IndustryFactory.register("general", GeneralIndustryAgent)

__all__ = ["GeneralIndustryAgent"]
