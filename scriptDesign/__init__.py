"""直播话术生成模块的公共接口。

流水线采用延迟导入，避免仅查询任务状态的调用方初始化较重的模型和链路追踪依赖。
"""

from .job_service import (
    interrupt_script_generate_job,
    reconcile_interrupted_script_generate_jobs,
    start_script_generate_job,
)

__all__ = [
    "EXTERNAL_MODULE_NAMES",
    "ScriptGenerationPipeline",
    "start_script_generate_job",
    "interrupt_script_generate_job",
    "reconcile_interrupted_script_generate_jobs",
]


def __getattr__(name: str):
    if name == "EXTERNAL_MODULE_NAMES":
        from .pipeline import EXTERNAL_MODULE_NAMES

        return EXTERNAL_MODULE_NAMES
    if name == "ScriptGenerationPipeline":
        from .pipeline import ScriptGenerationPipeline

        return ScriptGenerationPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
