from .marketing_extract import (
    automotive_capital_retention_hook_prompt,
    automotive_core_selling_points_prompt,
)
from . import unified_prompt_agent_v2 as _unified_prompt_agent_v2

DEFAULT_REMOTE_PROMPT_CODES = _unified_prompt_agent_v2.DEFAULT_REMOTE_PROMPT_CODES
build_unified_prompt_agent_from_cache = _unified_prompt_agent_v2.build_unified_prompt_agent_from_cache
build_unified_prompt_agent_from_cache_async = _unified_prompt_agent_v2.build_unified_prompt_agent_from_cache_async
unified_prompt_agent = getattr(_unified_prompt_agent_v2, "unified_prompt_agent", "")

unified_prompt = unified_prompt_agent
