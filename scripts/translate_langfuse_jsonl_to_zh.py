#!/usr/bin/env python3
"""Convert Langfuse JSONL exports into Chinese-readable JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


KEY_MAP = {
    "id": "编号",
    "timestamp": "时间",
    "name": "名称",
    "userId": "用户ID",
    "sessionId": "会话ID",
    "release": "发布版本",
    "version": "版本",
    "environment": "环境",
    "tags": "标签",
    "bookmarked": "已收藏",
    "public": "公开",
    "input": "输入",
    "output": "输出",
    "metadata": "元数据",
    "comments": "评论",
    "args": "参数列表",
    "kwargs": "关键字参数",
    "question": "问题",
    "messages": "消息",
    "role": "角色",
    "content": "内容",
    "user_nick_name": "用户昵称",
    "data_id": "数据ID",
    "enable_colloquial": "启用口语化",
    "colloquial_probability": "口语化概率",
    "live_context": "直播上下文",
    "loop_groups": "循环话术组",
    "location_name": "位置名称",
    "interaction_guides": "互动引导",
    "type": "类型",
    "intent": "意图",
    "class": "分类",
    "answer": "回答",
    "location": "位置",
    "is_rewrite_fallback": "是否改写兜底",
    "runtime_controls": "运行时控制",
    "followup_history": "追问历史",
    "followup_required_this_turn": "本轮是否需要追问",
    "has_user_contact": "是否已有用户联系方式",
    "resistance": "抗拒识别",
    "is_resistance": "是否抗拒",
    "category": "类别",
    "raw_category": "原始类别",
    "competitor_precheck": "竞品预检查",
    "has_competitor_project": "是否存在竞品项目",
    "competitor_project_name": "竞品项目名称",
    "force_competitor_intent": "是否强制竞品意图",
    "competitor_branch": "竞品分支",
    "current_industry": "当前行业",
    "current_business_domain": "当前业务域",
    "feature_topic": "特性主题",
    "small": "小类",
    "followup_feature_mode": "追问特性模式",
    "selected_feature": "已选特性",
    "selected_feature_big": "已选特性大类",
    "selected_feature_hint": "已选特性提示",
    "selected_feature_example": "已选特性示例",
    "selected_feature_reason": "已选特性原因",
    "selected_feature_evidence": "已选特性证据",
    "followup_feature_pool_json": "追问特性池",
    "followup_feature_words": "追问特性词",
    "current_subject_context": "当前主题上下文",
    "has_current_vehicle": "是否已有当前车型",
    "current_vehicle_name": "当前车型名称",
    "source": "来源",
    "confidence": "置信度",
    "reason": "原因",
    "lead_capture_policy": "线索收集策略",
    "enabled": "是否启用",
    "selected_channel": "已选渠道",
    "available_channels": "可用渠道",
    "label": "标签名",
    "channel_type": "渠道类型",
    "priority_keyword": "优先关键词",
    "evidence": "证据",
    "extractor": "提取器",
    "selection_strategy": "选择策略",
    "llm_metrics": "LLM指标",
    "mode": "模式",
    "total_latency": "总延迟",
    "ttft": "首字延迟",
    "tpot": "每输出 token 时间",
    "completion_tokens": "输出 token 数",
    "hedged_request": "对冲请求",
    "secondary_started": "是否启动备用请求",
    "winner": "胜出请求",
    "elapsed_ms": "耗时毫秒",
    "timing_metrics": "计时指标",
    "answer_agent_timing": "回答代理耗时",
    "input_prepare_ms": "输入准备耗时毫秒",
    "input_prepare_breakdown_log_langfuse_ms": "Langfuse 日志处理耗时毫秒",
    "input_prepare_breakdown_normalize_trigger_ms": "触发词标准化耗时毫秒",
    "input_prepare_breakdown_normalize_nickname_ms": "昵称标准化耗时毫秒",
    "input_prepare_breakdown_strip_question_nickname_ms": "问题昵称清洗耗时毫秒",
    "input_prepare_breakdown_normalize_messages_ms": "消息标准化耗时毫秒",
    "input_prepare_breakdown_sanitize_user_messages_ms": "用户消息清洗耗时毫秒",
    "input_prepare_breakdown_append_question_ms": "追加问题耗时毫秒",
    "user_prompt_prepare_ms": "用户提示词准备耗时毫秒",
    "identity_meta_precheck_ms": "身份元信息预检查耗时毫秒",
    "proactive_generation_ms": "主动生成耗时毫秒",
    "payload_load_ms": "载荷加载耗时毫秒",
    "strict_qa_load_ms": "严格问答加载耗时毫秒",
    "sell_point_load_ms": "卖点加载耗时毫秒",
    "cached_industry_load_ms": "缓存行业加载耗时毫秒",
    "unified_input_build_ms": "统一输入构建耗时毫秒",
    "unified_fc_ms": "统一函数调用耗时毫秒",
    "result_transform_ms": "结果转换耗时毫秒",
    "total_ms": "总耗时毫秒",
    "unified_fc_timing": "统一函数调用耗时",
    "concurrent_prepare_ms": "并发准备耗时毫秒",
    "system_prompt_build_ms": "系统提示词构建耗时毫秒",
    "memory_prepare_ms": "记忆准备耗时毫秒",
    "llm_primary_call_ms": "主模型调用耗时毫秒",
    "llm_recovery_retry_ms": "恢复重试耗时毫秒",
    "result_normalize_ms": "结果标准化耗时毫秒",
    "runtime_control_timing": "运行时控制耗时",
    "followup_control_ms": "追问控制耗时毫秒",
    "lead_contact_control_ms": "联系方式控制耗时毫秒",
    "resistance_control_ms": "抗拒控制耗时毫秒",
    "competitor_precheck_ms": "竞品预检查耗时毫秒",
    "feature_topic_control_ms": "特性主题控制耗时毫秒",
    "current_vehicle_control_ms": "当前车型控制耗时毫秒",
    "live_context_control_ms": "直播上下文控制耗时毫秒",
    "feature_pool_prepare_ms": "特性池准备耗时毫秒",
    "post_process_ms": "后处理耗时毫秒",
    "parallel_total_ms": "并行总耗时毫秒",
    "resourceAttributes": "资源属性",
    "scope": "范围",
    "telemetry.sdk.language": "遥测SDK语言",
    "telemetry.sdk.name": "遥测SDK名称",
    "telemetry.sdk.version": "遥测SDK版本",
    "service.name": "服务名称",
    "public_key": "公钥",
}

VALUE_MAP = {
    "answer": "回答",
    "default": "默认",
    "stream": "流式",
    "primary": "主请求",
    "none": "无",
    "rule_only_v1": "规则提取_v1",
    "priority_keyword_v1": "优先关键词策略_v1",
    "onscreen_cta": "屏上引导入口",
    "direct_message": "私信",
    "not_asked": "未追问",
}


def try_parse_json_string(value: str) -> Any:
    stripped = value.strip()
    if not stripped:
        return value
    if stripped[0] not in "[{":
        return value
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return value


def translate_key(key: str) -> str:
    return KEY_MAP.get(key, key)


def translate_scalar(value: Any) -> Any:
    if isinstance(value, str):
        parsed = try_parse_json_string(value)
        if parsed is not value:
            return convert(parsed)
        return VALUE_MAP.get(value, value)
    return value


def convert(data: Any) -> Any:
    if isinstance(data, dict):
        return {translate_key(key): convert(value) for key, value in data.items()}
    if isinstance(data, list):
        return [convert(item) for item in data]
    return translate_scalar(data)


def convert_jsonl(input_path: Path, output_path: Path) -> tuple[int, int]:
    converted_rows = []
    total_rows = 0
    for line in input_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        total_rows += 1
        row = json.loads(line)
        converted_rows.append(convert(row))

    output_path.write_text(
        json.dumps(converted_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return total_rows, len(converted_rows)


def build_output_path(input_path: Path) -> Path:
    if input_path.suffix == ".jsonl":
        return input_path.with_name(f"{input_path.stem}.zh.json")
    return input_path.with_name(f"{input_path.name}.zh.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="把 Langfuse 导出的 JSONL 文件整理成中文可读 JSON。"
    )
    parser.add_argument("input", type=Path, help="Langfuse 导出的 JSONL 文件路径")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="输出文件路径，默认与输入文件同目录，文件名追加 .zh.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    output_path = (args.output or build_output_path(input_path)).expanduser().resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"输入文件不存在: {input_path}")

    total_rows, converted_rows = convert_jsonl(input_path, output_path)
    print(f"已处理 {converted_rows}/{total_rows} 行")
    print(f"输出文件: {output_path}")


if __name__ == "__main__":
    main()
