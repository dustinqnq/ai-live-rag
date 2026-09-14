from __future__ import annotations

import asyncio
import logging
import random
import re
from typing import Sequence

from langfuse import observe

from common.llm_gateway.memory_manager import MemoryManager
from common.llm_gateway.unified_client import UnifiedClient
from common.models import DEFAULT_ADD_EFFECTS_PROBABILITY

from .local_prompts import (
    add_effects as build_add_effects_prompt,
    oralize_prompt_for_short,
    single_pass,
)


logger = logging.getLogger(__name__)


def _count_chinese_chars(text: str) -> int:
    """统计短文案路由使用的中文字符数。"""
    return len(re.findall(r"[\u4e00-\u9fa5]", text))


def _split_paragraphs(text: str) -> list[str]:
    """读取调用方按换行提供的段落，不主动重排正文。"""
    return [paragraph.strip() for paragraph in text.strip().split("\n") if paragraph.strip()]


def _derive_request_count(paragraph_count: int) -> int:
    """根据段落数限制并发请求最多三路，避免产生过小批次。"""
    if paragraph_count <= 0:
        return 0
    if paragraph_count <= 3:
        return 1
    if paragraph_count <= 9:
        return 2
    return 3


def _split_evenly(paragraphs: list[str], request_count: int) -> list[list[str]]:
    """按连续段落尽量均分，保留原始顺序。"""
    if request_count <= 0 or request_count > len(paragraphs):
        raise ValueError("request_count must be between 1 and paragraph count.")
    base_size, remainder = divmod(len(paragraphs), request_count)
    chunks: list[list[str]] = []
    start = 0
    for index in range(request_count):
        chunk_size = base_size + (1 if index < remainder else 0)
        chunks.append(paragraphs[start : start + chunk_size])
        start += chunk_size
    return chunks


def _normalize_paragraph_count(text: str, expected_count: int) -> str:
    """尽量规整段落数，但不因模型段落数不一致而让请求失败。"""
    paragraphs = _split_paragraphs(text)
    if expected_count <= 0:
        return "\n".join(paragraphs)
    if len(paragraphs) > expected_count:
        # 多拆时按位置合并，接受少量语义边界损失，优先保证服务可用。
        grouped = _split_evenly(paragraphs, expected_count)
        paragraphs = [" ".join(group) for group in grouped]
    # 少拆时无法凭空补写内容，直接保留模型输出，不抛出段落数量异常。
    return "\n".join(paragraphs)


def _validate_probability(value: float) -> float:
    """在随机判断前校验公开的音效概率参数。"""
    if not 0.0 <= value <= 1.0:
        raise ValueError("add_effects_probability must be between 0 and 1.")
    return value


def _should_skip_effects(
    *,
    add_effects: bool,
    speech_type: int,
    add_effects_probability: float,
) -> bool:
    """按话术类型和概率决定是否执行可选音效阶段。"""
#     speech_type_mapping = {
#     1: "基础话术-开场话术",
#     2: "基础话术-下播话术",
#     3: "基础话术-异常兜底",
#     4: "基础话术-点位前往",
#     5: "基础话术-点位等待",
#     6: "基础话术-互动兜底",
#     7: "循环话术",
#     8: "互动话术",
#     9: "点位话术",
# }
    if not add_effects or speech_type in (4, 5, 7):
        return True
    if speech_type in (1, 2):
        return random.random() >= 0.6
    return random.random() >= add_effects_probability


class SingleRefinePipeline:
    """并行润色段落，合并后按需执行整篇音效润色。"""

    SHORT_TEXT_THRESHOLD = 50
    # 单个批次的总预算包含主模型失败后的备用模型调用。
    BATCH_TIMEOUT_SECONDS = 120.0
    BATCH_RETRY_COUNT = 1
    DEFAULT_MODELS = (
        "deepseek-v4-flash",     # 文案主模型
        "Doubao-seed-2.1-pro",   # 文案备用模型
        "deepseek-v4-pro",       # 音效主模型
        "Doubao-seed-2.1-pro",   # 音效备用模型
    )

    def __init__(
        self,
        client: UnifiedClient | None = None,
        models: Sequence[str] = DEFAULT_MODELS,
    ) -> None:
        if len(models) not in (3, 4):
            raise ValueError(
                "single_refine pipeline requires refine primary/fallback and effects "
                "primary/fallback models."
            )
        self._client = client or UnifiedClient()
        if len(models) == 3:
            self._primary_model, self._fallback_model, self._effects_model = tuple(models)
            self._effects_fallback_model = self._fallback_model
        else:
            (
                self._primary_model,
                self._fallback_model,
                self._effects_model,
                self._effects_fallback_model,
            ) = tuple(models)

    async def _run_stage(self, *, system_prompt: str, user_text: str, model: str) -> str:
        """发送一次无状态请求，并统一网关返回结构。"""
        memory = MemoryManager(system_prompt=system_prompt, stateful=False)
        response = await self._client.send_prompt(
            memory_manager=memory,
            user_prompt=user_text,
            model=model,
        )
        output = (
            response.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
            .strip()
        )
        if not output:
            raise RuntimeError(f"Oralize model '{model}' returned empty content.")
        return output

    async def _run_refine_stage(self, *, system_prompt: str, user_text: str) -> str:
        """先调用文案主模型，失败后用同一提示词调用备用模型。"""
        try:
            return await self._run_stage(
                system_prompt=system_prompt,
                user_text=user_text,
                model=self._primary_model,
            )
        except Exception:
            logger.exception(
                "Primary oralize model failed; retrying with fallback: primary=%s fallback=%s",
                self._primary_model,
                self._fallback_model,
            )
        return await self._run_stage(
            system_prompt=system_prompt,
            user_text=user_text,
            model=self._fallback_model,
        )

    async def _run_effects_stage(self, *, system_prompt: str, user_text: str) -> str:
        """使用独立的音效主模型和备用模型执行音效润色。"""
        try:
            return await asyncio.wait_for(
                self._run_stage(
                    system_prompt=system_prompt,
                    user_text=user_text,
                    model=self._effects_model,
                ),
                timeout=self.BATCH_TIMEOUT_SECONDS,
            )
        except Exception:
            logger.exception(
                "Primary effects model failed; retrying with fallback: primary=%s fallback=%s",
                self._effects_model,
                self._effects_fallback_model,
            )
        return await asyncio.wait_for(
            self._run_stage(
                system_prompt=system_prompt,
                user_text=user_text,
                model=self._effects_fallback_model,
            ),
            timeout=self.BATCH_TIMEOUT_SECONDS,
        )

    async def _refine_chunk(self, paragraphs: list[str]) -> str:
        """润色一组连续段落，并尽量规整模型返回的段落边界。"""
        output = await self._run_refine_stage(
            system_prompt=single_pass(num_parts=len(paragraphs)),
            user_text="\n".join(paragraphs),
        )
        return _normalize_paragraph_count(output, len(paragraphs))

    async def _refine_short_text(self, paragraphs: list[str]) -> str:
        """使用短文案专用提示词润色完整短文本。"""
        output = await self._run_refine_stage(
            system_prompt=oralize_prompt_for_short(),
            user_text="\n".join(paragraphs),
        )
        return _normalize_paragraph_count(output, len(paragraphs))

    async def _run_refine_batch(
        self,
        paragraphs: list[str],
        *,
        is_short: bool,
    ) -> str:
        """为单个批次增加超时边界；超时由上层批次重试逻辑处理。"""
        operation = self._refine_short_text if is_short else self._refine_chunk
        return await asyncio.wait_for(
            operation(paragraphs),
            timeout=self.BATCH_TIMEOUT_SECONDS,
        )

    async def _refine_batches(
        self,
        batches: list[list[str]],
        *,
        is_short: bool,
    ) -> tuple[list[str], bool, bool]:
        """并发执行批次，返回结果、是否有失败批次、是否全部失败。"""
        results: list[str | BaseException] = list(
            await asyncio.gather(
                *(self._run_refine_batch(batch, is_short=is_short) for batch in batches),
                return_exceptions=True,
            )
        )

        for _ in range(self.BATCH_RETRY_COUNT):
            failed_indexes = [
                index
                for index, result in enumerate(results)
                if isinstance(result, BaseException)
                and not isinstance(result, asyncio.CancelledError)
            ]
            if not failed_indexes:
                break

            # 只重新发送失败批次；成功批次保留，避免重复计费和重复改写。
            retried = await asyncio.gather(
                *(
                    self._run_refine_batch(batches[index], is_short=is_short)
                    for index in failed_indexes
                ),
                return_exceptions=True,
            )
            for index, result in zip(failed_indexes, retried):
                results[index] = result

        outputs: list[str] = []
        failed_count = 0
        for index, result in enumerate(results):
            if isinstance(result, asyncio.CancelledError):
                raise result
            if isinstance(result, BaseException):
                failed_count += 1
                logger.error(
                    "Oralize batch failed after retries; returning source batch: "
                    "batch=%s attempts=%s error=%s",
                    index + 1,
                    self.BATCH_RETRY_COUNT + 1,
                    result,
                )
                # 批次重试耗尽后只回填该批次原文，不影响其他成功批次。
                outputs.append("\n".join(batches[index]))
            else:
                outputs.append(result)
        return outputs, failed_count > 0, failed_count == len(results)

    async def oralize(
        self,
        text: str,
        *,
        speech_type: int = 7,
        speech_group: str = "",
        add_effects: bool = False,
        add_effects_probability: float = DEFAULT_ADD_EFFECTS_PROBABILITY,
    ) -> str:
        """润色文本，必要时并行处理，最后对合并结果执行音效阶段。"""
        source = text.strip()
        if not source:
            return ""
        probability = _validate_probability(add_effects_probability)
        paragraphs = _split_paragraphs(source)
        chinese_chars = _count_chinese_chars(source)
        # 短文案按完整原文判断，长文案切片后不会因单片较短而误走短提示词。
        if chinese_chars <= self.SHORT_TEXT_THRESHOLD:
            refined_chunks, has_refine_failures, all_refine_failed = (
                await self._refine_batches([paragraphs], is_short=True)
            )
        else:
            # 批次并发执行，但 gather 返回顺序仍与输入批次一致。
            request_count = _derive_request_count(len(paragraphs))
            chunks = _split_evenly(paragraphs, request_count)
            refined_chunks, has_refine_failures, all_refine_failed = (
                await self._refine_batches(chunks, is_short=False)
            )
        refined_output = "\n".join(refined_chunks)
        if all_refine_failed:
            logger.error("All oralize batches failed; returning the complete source text.")
            return source
        if has_refine_failures:
            # 失败批次已经回填原文，跳过音效，避免再次改写未润色内容。
            return refined_output
        skip_effects = _should_skip_effects(
            add_effects=add_effects,
            speech_type=speech_type,
            add_effects_probability=probability,
        )
        # 极短文本和被话术类型/概率拦截的请求跳过音效，避免 TTS 标记过于密集。
        if chinese_chars <= 30 or skip_effects:
            return refined_output

        try:
            return await self._run_effects_stage(
                system_prompt=build_add_effects_prompt(
                    speech_type=speech_type,
                    speech_group=speech_group,
                ),
                user_text=refined_output,
            )
        except Exception:
            # 音效失败不应丢弃已经完成的文案润色结果。
            logger.exception("Both effects models failed; returning refined output.")
            return refined_output


class VoxPipeline:
    """兼容路由层，当前所有请求都转发到默认口语化管线。"""

    DEFAULT_PIPELINE_NAME = "default"

    def __init__(
        self,
        client: UnifiedClient | None = None,
        pipeline: SingleRefinePipeline | None = None,
    ) -> None:
        # 保留路由层作为兼容边界，当前实际只启用一条默认管线。
        self._pipeline = pipeline or SingleRefinePipeline(client=client)

    @observe(name="oralize")
    async def oralize(
        self,
        text: str,
        pipeline_name: str = DEFAULT_PIPELINE_NAME,
        *,
        speech_type: int = 7,
        speech_group: str = "",
        add_effects: bool = False,
        add_effects_probability: float = DEFAULT_ADD_EFFECTS_PROBABILITY,
    ) -> str:
        return await self._pipeline.oralize(
            text,
            speech_type=speech_type,
            speech_group=speech_group,
            add_effects=add_effects,
            add_effects_probability=add_effects_probability,
        )
