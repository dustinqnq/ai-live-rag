"""agent_utils 包入口模块。

本包是地产行业 AI 直播助手的「工具层」，负责：
1. 公共工具（JSON 解析修复、结果归一化、指标提取）—— common.py
2. 运行时控制信号（追问控制、留资控制、抗性控制）—— controls.py
3. Prompt 组装（运行时记忆块与控制信号块注入）—— prompts.py
4. 统一回复主流程编排（对外唯一入口 unified_fc）—— runtime.py

对外仅暴露 unified_fc 函数，上层业务方只需调用此函数即可完成
「控制信号推理 → Prompt 注入 → LLM 生成 → 结构化归一」的全链路。
"""

# 从 runtime 模块导入统一回复主流程函数，作为本包的唯一公开 API
from .runtime import unified_fc

# 限制 import * 时只导出 unified_fc，防止内部实现被外部误引用
__all__ = ["unified_fc"]

