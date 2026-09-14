# uncompyle6 version 3.9.3
# Python bytecode version base 3.8.0 (3413)
# Decompiled from: Python 3.8.5 (default, Sep  4 2020, 02:22:02) 
# [Clang 10.0.0 ]
# Embedded file name: /Users/soikit/Desktop/AI中台/ai-live-rag/common/utils/marketing_asset_extractor.py
# Compiled at: 2026-03-12 10:41:48
# Size of source mod 2**32: 55512 bytes
from __future__ import annotations
import asyncio, hashlib, json, re, time
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from common.llm_gateway.memory_manager import MemoryManager
from common.utils.incremental_marketing_updater import IncrementalMarketingUpdater
from common.utils.unified_reply_common import build_json_object_response_format
from common.utils.cache_utils import log_construct_cache_event
from common.utils.cache_file_cache import load_cache_json
from common.utils.lead_capture_channels import (
    LEAD_CAPTURE_CHANNEL_SPECS,
    build_lead_capture_channel_item,
    normalize_lead_capture_channel_id,
)

class MarketingAssetExtractorMixin:
    __doc__ = "\n    行业通用的营销资产提取器。\n\n    提供以下能力：\n    - 核心卖点提取与标准化\n    - 留资钩子提取与标准化\n    - 缓存文件健康检查\n    - need_rewrite-only 变更识别（用于跳过不必要重提取）\n\n    说明：\n    - 具体行业通过覆写 `_get_core_selling_points_prompt` / `_get_capital_retention_hook_prompt`\n      提供提示词。\n    - 若提示词为空，将跳过模型调用并返回统一结构。\n    "
    _client: Any
    model: str
    _MARKETING_EXTRACTION_MODEL = "my-openai-model-gpt-5.1"
    _MARKETING_EXTRACTION_MIN_ITEMS = 10
    _MARKETING_EXTRACTION_MAX_TOKENS = 16384
    _LEAD_CAPTURE_SENTENCE_SPLIT_RE = re.compile(r"[\n\r。！？!?；;]+")
    _LEAD_CAPTURE_NEGATION_PREFIXES = ("没有", "不支持", "不能", "不要", "禁止", "无需", "无须", "不用", "别")
    _LEAD_CAPTURE_NEGATION_SUFFIXES = ("不用", "不要", "不支持", "禁止", "无效")

    def _get_marketing_extraction_model(self) -> "str":
        return self._MARKETING_EXTRACTION_MODEL

    def _candidate_marketing_models(self) -> "List[str]":
        primary = str(self._get_marketing_extraction_model() or "").strip()
        candidates = []
        if primary:
            candidates.append(primary)
            if primary.startswith("azure:"):
                base = primary.split(":", 1)[1].strip()
                if base:
                    candidates.append(base)
        deduped = []
        for item in candidates:
            if item and item not in deduped:
                deduped.append(item)
        return deduped

    def _build_sell_point_generation_fields(self, data: "Any") -> "Dict[str, Any]":
        point_count = len(self._selling_point_texts(data))
        if not isinstance(data, dict):
            return {
                "generation_status": "empty",
                "generation_point_count": 0,
                "generation_updated_at": datetime.now().isoformat(timespec="seconds"),
            }
        if data.get("ok") is False:
            status = "failed"
        elif point_count > 0:
            status = "success"
        else:
            status = "empty"
        result = {
            "generation_status": status,
            "generation_point_count": point_count,
            "generation_updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        meta = data.get("meta")
        if isinstance(meta, dict) and meta.get("model"):
            result["generation_model"] = meta.get("model")
        if "error" in data:
            result["generation_error"] = data.get("error")
        return result

    @staticmethod
    def _log_construct_cache(scope_id: str, message: str) -> None:
        log_construct_cache_event(scope_id, message)

    def _log_sell_point_construct_cache(self, scope_id: "Optional[str]", message: "str") -> None:
        scope = str(scope_id or "").strip()
        if not scope:
            return
        self._log_construct_cache(scope, f"【sell_point】{message}")

    @staticmethod
    def _dedupe_text_list(values: "List[Any]") -> "List[str]":
        out = []
        seen = set()
        for value in values:
            text = str(value or "").strip()
            if not text:
                continue
            if text in seen:
                continue
            seen.add(text)
            out.append(text)
        return out

    def _selling_point_texts(self, data: "Any") -> "List[str]":
        if not isinstance(data, dict):
            return []
        candidates = []
        result = data.get("result")
        if isinstance(result, list):
            candidates.extend(result)
        points = data.get("points")
        if isinstance(points, list):
            for item in points:
                if not isinstance(item, dict):
                    continue
                candidates.append(item.get("point"))
        return self._dedupe_text_list(candidates)

    def _merge_selling_point_data(self, base_data: "Dict[str, Any]", extra_data: "Dict[str, Any]") -> "Dict[str, Any]":
        merged_points = []
        seen = set()

        def _consume_point_items(data: "Any") -> None:
            if not isinstance(data, dict):
                return
            points = data.get("points")
            if isinstance(points, list):
                for item in points:
                    if not isinstance(item, dict):
                        continue
                    point = str(item.get("point") or "").strip()
                    if not point or point in seen:
                        continue
                    seen.add(point)
                    merged_points.append(dict(item))
            result = data.get("result")
            if isinstance(result, list):
                for text in result:
                    point = str(text or "").strip()
                    if not point or point in seen:
                        continue
                    seen.add(point)
                    merged_points.append(
                        {
                            "category": "其他",
                            "point": point,
                            "scores": {
                                "difference": 10.0,
                                "attraction": 10.0,
                                "credibility": 10.0,
                            },
                        }
                    )

        _consume_point_items(base_data)
        _consume_point_items(extra_data)
        return self._normalize_selling_points({'points':merged_points})

    @staticmethod
    def _hook_items(data: "Any") -> "List[Dict[str, Any]]":
        if not isinstance(data, dict):
            return []
        hooks = data.get("hooks")
        if not isinstance(hooks, list):
            return []
        out = []
        for item in hooks:
            if not isinstance(item, dict):
                continue
            hook = str(item.get("hook") or item.get("policy") or item.get("name") or "").strip()
            if not hook:
                continue
            out.append({'hook':hook, 
             'category':str(item.get("category") or "").strip() or "其他", 
             'evidence':str(item.get("evidence") or "").strip()})
        return out

    @staticmethod
    def _extract_response_text(response: "Dict[str, Any]") -> "str":
        try:
            message = (response.get("choices") or [{}])[0].get("message") or {}
        except (KeyError, IndexError, AttributeError, TypeError):
            return ""
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str) and text.strip():
                        parts.append(text.strip())
            return "\n".join(parts).strip()
        return str(content or "").strip()

    @staticmethod
    def _merge_hook_items(base_items: "List[Dict[str, Any]]", extra_items: "List[Dict[str, Any]]") -> "List[Dict[str, Any]]":
        merged = []
        seen = set()
        for item in base_items + extra_items:
            if not isinstance(item, dict):
                continue
            key = str(item.get("hook") or "").strip()
            if not key or key in seen:
                continue
            seen.add(key)
            merged.append({'hook':key, 
             'category':str(item.get("category") or "").strip() or "其他", 
             'evidence':str(item.get("evidence") or "").strip()})
        return merged

    async def _call_marketing_model(self, *, system_prompt: "str", user_prompt: "str") -> "str":
        memory = MemoryManager(system_prompt=system_prompt, stateful=False)
        logger = logging.getLogger(__name__)
        token_candidates = []
        for value in (self._MARKETING_EXTRACTION_MAX_TOKENS, 8192, 4096, 2048, 1024):
            if isinstance(value, int) and value > 0 and value not in token_candidates:
                token_candidates.append(value)
        errors = []
        for model_name in self._candidate_marketing_models():
            for max_tokens in token_candidates:
                try:
                    response_format = build_json_object_response_format(model_name)
                    response = await self._client.send_prompt(memory_manager=memory,
                      user_prompt=user_prompt,
                      model=model_name,
                      temperature=0.2,
                      top_p=0.9,
                      max_tokens=max_tokens,
                      response_format=response_format)
                    text = self._extract_response_text(response)
                    if text:
                        if model_name != self._get_marketing_extraction_model():
                            logger.warning(f"[营销资产提取] 模型别名回退成功：{self._get_marketing_extraction_model()} -> {model_name}")
                        return text
                except Exception as exc:
                    errors.append(f"model={model_name}, max_tokens={max_tokens}, err={exc}")
                    if isinstance(exc, ValueError) and "not approved" in str(exc):
                        break
                    continue
        if errors:
            logger.error("[营销资产提取] 模型调用失败，已尝试回退。%s", " | ".join(errors[-3:]))
        return ""

    def _build_selling_point_refill_prompt(self, source_text: "str", existing: "List[str]") -> "str":
        existing_text = json.dumps(existing, ensure_ascii=False)
        return f"""{source_text}

已提取卖点（可能不足）：
{existing_text}

请从上面整段资料中继续补充“未出现过”的卖点，要求：
1. 仅输出 JSON：{{"result":[...]}}；
2. 与已有卖点不重复；
3. 尽量细粒度拆分，不要过度合并；
4. 目标总数至少 {self._MARKETING_EXTRACTION_MIN_ITEMS} 条（若文本信息不足则尽可能多提取）；
5. 不要编造，必须来自原文。"""

    def _build_hook_refill_prompt(self, source_text: "str", existing_hooks: "List[str]") -> "str":
        existing_text = json.dumps(existing_hooks, ensure_ascii=False)
        return f"""{source_text}

已提取福利钩子（可能不足）：
{existing_text}

请从上面整段资料中继续补充“未出现过”的福利型留资钩子，要求：
1. 仅输出 JSON：{{"hooks":[{{"hook":"", "category":"", "evidence":""}}]}}；
2. 只保留会推动留资/加企微/预约到访的福利政策；
3. 与已有钩子不重复，尽量细分，不要过度合并；
4. 目标总数至少 {self._MARKETING_EXTRACTION_MIN_ITEMS} 条（若文本信息不足则尽可能多提取）；
5. 不要编造，证据必须来自原文。"""

    @staticmethod
    def _coerce_score(value: "Any") -> "float":
        if isinstance(value, bool):
            return 0.0
        elif isinstance(value, (int, float)):
            result = float(value)
        else:
            if isinstance(value, str):
                try:
                    result = float(value.strip())
                except ValueError:
                    return 0.0

            else:
                return 0.0
        if result < 0:
            return 0.0
        if result > 10:
            return 10.0
        return result

    def _normalize_selling_points(self, data: "Dict[str, Any]") -> "Dict[str, Any]":
        points_raw = data.get("points") if isinstance(data, dict) else None
        points_raw = points_raw if isinstance(points_raw, list) else []
        if not points_raw and isinstance(data, dict):
            result_raw = data.get("result")
            if isinstance(result_raw, list):
                synthetic_points = []
                for text in result_raw:
                    point_text = str(text or "").strip()
                    if not point_text:
                        continue
                    synthetic_points.append({'category':"其他", 
                     'point':point_text, 
                     'scores':{'difference':10.0,  'attraction':10.0,  'credibility':10.0}})
                points_raw = synthetic_points
        normalized = []
        for item in points_raw:
            if not isinstance(item, dict):
                pass
            else:
                category = str(item.get("category") or "").strip() or "其他"
                point = str(item.get("point") or "").strip()
                if not point:
                    pass
                else:
                    scores = item.get("scores") if isinstance(item.get("scores"), dict) else {}
                    diff = self._coerce_score(scores.get("difference"))
                    attraction = self._coerce_score(scores.get("attraction"))
                    credibility = self._coerce_score(scores.get("credibility"))
                    total = round((diff + attraction + credibility) / 3.0, 2)
                    normalized_item = {'category':category, 
                     'point':point, 
                     'scores':{'difference':diff, 
                      'attraction':attraction, 
                      'credibility':credibility}, 
                     'total_score':total}
                    feature = str(item.get("feature") or item.get("feature_name") or "").strip()
                    if feature:
                        normalized_item["feature"] = feature[:20]
                    feature_aliases = item.get("feature_aliases")
                    if isinstance(feature_aliases, list):
                        aliases = []
                        for alias in feature_aliases:
                            alias_text = str(alias or "").strip()
                            if alias_text and alias_text not in aliases:
                                aliases.append(alias_text[:20])
                        if aliases:
                            normalized_item["feature_aliases"] = aliases[:5]
                    source_key = item.get("source_key")
                    if isinstance(source_key, str):
                        if source_key.strip():
                            normalized_item["source_key"] = source_key.strip()
                    source_keys = item.get("source_keys")
                    if isinstance(source_keys, list):
                        if len(source_keys) > 0:
                            normalized_item["source_keys"] = source_keys
                    normalized.append(normalized_item)
        else:
            normalized.sort(key=(lambda x: x["total_score"]), reverse=True)
            for idx, item in enumerate(normalized, start=1):
                item["rank"] = idx
                item["id"] = f"p{idx}"
                item["level"] = "核心卖点" if item["total_score"] >= 8 else "次要卖点"
            else:
                core_points = [str(item.get("point") or "").strip() for item in normalized if str(item.get("level") or "").strip() == "核心卖点" and str(item.get("point") or "").strip()]
                return {'version':1, 
                 'ok':True, 
                 'points':normalized, 
                 'result':core_points, 
                 'meta':{"model": (self._get_marketing_extraction_model())}}

    @staticmethod
    def _default_capital_retention_hooks() -> "List[Dict[str, Any]]":
        return []

    @staticmethod
    def _infer_hook_category(hook: "str", fallback: "Any"='') -> "str":
        category = str(fallback or "").strip()
        if category:
            return category
        text = hook.strip()
        if any((key in text for key in ('资料', '户型图', '价格表', '手册', '清单'))):
            return "资料权益"
        if any((key in text for key in ('到访', '打车', '报销', '专车', '接送'))):
            return "到访权益"
        if any((key in text for key in ('成交', '选房', '优先', '家电', '礼包', '礼品'))):
            return "成交权益"
        if any((key in text for key in ('折扣', '优惠', '特价', '减免', '补贴'))):
            return "价格优惠"
        return "其他"

    def _normalize_capital_retention_hooks(self, data: "Any", *, raw: "str"="", fallback_reason: "str"="", apply_default: "bool"=True) -> "Dict[str, Any]":
        hooks_raw = data.get("hooks") if isinstance(data, dict) else None
        hooks_raw = hooks_raw if isinstance(hooks_raw, list) else []
        hooks = []
        seen = set()
        for item in hooks_raw:
            if not isinstance(item, dict):
                pass
            else:
                hook = self._norm_text(item.get("hook") or item.get("policy") or item.get("name"))
                if not hook:
                    pass
                else:
                    source_key = self._norm_text(item.get("source_key"))
                    dedupe_key = (hook, source_key)
                    if dedupe_key in seen:
                        pass
                    else:
                        seen.add(dedupe_key)
                        evidence = self._norm_text(item.get("evidence"))
                        hook_item = {'hook':hook, 
                         'category':(self._infer_hook_category)(hook, item.get("category")), 
                         'evidence':evidence, 
                         'is_default':False}
                        if source_key:
                            hook_item["source_key"] = source_key
                        source_keys = item.get("source_keys")
                        if isinstance(source_keys, list):
                            if len(source_keys) > 0:
                                hook_item["source_keys"] = source_keys
                        hooks.append(hook_item)
        else:
            used_default = False
            if apply_default:
                default_hooks = hooks or self._default_capital_retention_hooks()
                if default_hooks:
                    hooks = default_hooks
                    used_default = True
            for idx, item in enumerate(hooks, start=1):
                item["id"] = f"h{idx}"
                item["rank"] = idx
            else:
                result = {'version':1, 
                 'ok':True, 
                 'hooks':hooks, 
                 'used_default':used_default, 
                 'meta':{"model": (self._get_marketing_extraction_model())}}
                if fallback_reason:
                    result["fallback_reason"] = fallback_reason
                if raw:
                    result["raw"] = raw
                return result

    def _get_lead_capture_channel_prompt(self) -> "str":
        return ""

    def _empty_lead_capture_channel_doc(self, *, fallback_reason: "str"="", raw: "str"="", extractor: "str"="empty_v1") -> "Dict[str, Any]":
        result = {'version':1,
         'ok':True,
         'enabled':False,
         'channels':[],
         'meta':{'extractor':extractor,
          'model':(self._get_marketing_extraction_model())}}
        if fallback_reason:
            result["fallback_reason"] = fallback_reason
        if raw:
            result["raw"] = raw
        return result

    @classmethod
    def _lead_capture_sentences(cls, source_text: "str") -> "List[str]":
        if not isinstance(source_text, str):
            return []
        sentences = []
        for chunk in cls._LEAD_CAPTURE_SENTENCE_SPLIT_RE.split(source_text):
            text = str(chunk or "").strip()
            if text:
                sentences.append(text)
        return sentences

    @staticmethod
    def _compact_lead_capture_text(text: "Any") -> "str":
        return re.sub(r"\s+", "", str(text or "").strip())

    def _is_negated_lead_capture_match(self, compact_sentence: "str", start_idx: "int", end_idx: "int") -> "bool":
        prefix = compact_sentence[max(0, start_idx - 4):start_idx]
        suffix = compact_sentence[end_idx:end_idx + 4]
        for token in self._LEAD_CAPTURE_NEGATION_PREFIXES:
            if prefix.endswith(token) or token in prefix:
                return True
        for token in self._LEAD_CAPTURE_NEGATION_SUFFIXES:
            if suffix.startswith(token):
                return True
        return False

    @staticmethod
    def _is_within_blocked_ranges(start_idx: "int", end_idx: "int", blocked_ranges: "List[tuple[int, int]]") -> "bool":
        for blocked_start, blocked_end in blocked_ranges:
            if start_idx >= blocked_start and end_idx <= blocked_end:
                return True
        return False

    def _find_lead_capture_match_in_sentence(self, sentence: "str", aliases: "Any") -> "bool":
        compact_sentence = self._compact_lead_capture_text(sentence)
        if not compact_sentence:
            return False
        alias_texts = []
        if isinstance(aliases, (tuple, list)):
            for alias in aliases:
                compact_alias = self._compact_lead_capture_text(alias)
                if compact_alias and compact_alias not in alias_texts:
                    alias_texts.append(compact_alias)
        alias_texts.sort(key=len, reverse=True)
        blocked_ranges: List[tuple[int, int]] = []
        for compact_alias in alias_texts:
            search_start = 0
            while True:
                start_idx = compact_sentence.find(compact_alias, search_start)
                if start_idx < 0:
                    break
                end_idx = start_idx + len(compact_alias)
                search_start = start_idx + 1
                if self._is_within_blocked_ranges(start_idx, end_idx, blocked_ranges):
                    continue
                if self._is_negated_lead_capture_match(compact_sentence, start_idx, end_idx):
                    blocked_ranges.append((start_idx, end_idx))
                    continue
                return True
        return False

    def _find_lead_capture_aliases_in_sentence(self, sentence: "str", aliases: "Any") -> "List[str]":
        compact_sentence = self._compact_lead_capture_text(sentence)
        if not compact_sentence:
            return []
        alias_entries: List[tuple[str, str]] = []
        if isinstance(aliases, (tuple, list)):
            for alias in aliases:
                alias_text = str(alias or "").strip()
                compact_alias = self._compact_lead_capture_text(alias_text)
                if compact_alias:
                    alias_entries.append((alias_text, compact_alias))
        candidates: List[tuple[int, int, str]] = []
        blocked_ranges: List[tuple[int, int]] = []
        for alias_text, compact_alias in alias_entries:
            search_start = 0
            while True:
                start_idx = compact_sentence.find(compact_alias, search_start)
                if start_idx < 0:
                    break
                end_idx = start_idx + len(compact_alias)
                search_start = start_idx + 1
                if self._is_within_blocked_ranges(start_idx, end_idx, blocked_ranges):
                    continue
                if self._is_negated_lead_capture_match(compact_sentence, start_idx, end_idx):
                    blocked_ranges.append((start_idx, end_idx))
                    continue
                candidates.append((start_idx, end_idx, alias_text))
        candidates.sort(key=lambda item: (item[0], -(item[1] - item[0]), item[2]))
        matches: List[str] = []
        occupied: List[tuple[int, int]] = []
        seen_labels: set[str] = set()
        for start_idx, end_idx, alias_text in candidates:
            if alias_text in seen_labels:
                continue
            overlapped = False
            for occupied_start, occupied_end in occupied:
                if not (end_idx <= occupied_start or start_idx >= occupied_end):
                    overlapped = True
                    break
            if overlapped:
                continue
            occupied.append((start_idx, end_idx))
            seen_labels.add(alias_text)
            matches.append(alias_text)
        return matches

    def _find_first_lead_capture_evidence(self, source_text: "str", channel_id: "str") -> "str":
        normalized_channel_id = normalize_lead_capture_channel_id(channel_id)
        if not normalized_channel_id:
            return ""
        spec = next((item for item in LEAD_CAPTURE_CHANNEL_SPECS if item.get("id") == normalized_channel_id), None)
        if not isinstance(spec, dict):
            return ""
        for sentence in self._lead_capture_sentences(source_text):
            if self._find_lead_capture_match_in_sentence(sentence, spec.get("aliases", ())):
                return sentence
        return ""

    def _find_first_lead_capture_label(self, source_text: "str", channel_id: "str") -> "str":
        normalized_channel_id = normalize_lead_capture_channel_id(channel_id)
        if not normalized_channel_id:
            return ""
        spec = next((item for item in LEAD_CAPTURE_CHANNEL_SPECS if item.get("id") == normalized_channel_id), None)
        if not isinstance(spec, dict):
            return ""
        for sentence in self._lead_capture_sentences(source_text):
            matches = self._find_lead_capture_aliases_in_sentence(sentence, spec.get("aliases", ()))
            if matches:
                return str(matches[0] or "").strip()
        return ""

    def _extract_rule_based_lead_capture_channels(self, source_text: "str") -> "Dict[str, Any]":
        if not source_text:
            return self._empty_lead_capture_channel_doc(fallback_reason="empty_source", extractor="empty_v1")
        channels = []
        seen_channel_labels = set()
        for sentence in self._lead_capture_sentences(source_text):
            for spec in LEAD_CAPTURE_CHANNEL_SPECS:
                if spec.get("extractable") is False:
                    continue
                channel_id = str(spec.get("id") or "").strip()
                if not channel_id:
                    continue
                matched_labels = self._find_lead_capture_aliases_in_sentence(sentence, spec.get("aliases", ()))
                for matched_label in matched_labels:
                    dedupe_key = (channel_id, str(matched_label or "").strip())
                    if dedupe_key in seen_channel_labels:
                        continue
                    seen_channel_labels.add(dedupe_key)
                    channels.append(
                        build_lead_capture_channel_item(
                            channel_id,
                            label=matched_label,
                            evidence=sentence,
                            source_key="full_payload",
                        )
                    )
        result = {'version':1,
         'ok':True,
         'enabled':bool(channels),
         'channels':channels,
         'meta':{'extractor':'rule_only_v1',
          'model':(self._get_marketing_extraction_model())}}
        if not channels:
            result["meta"]["extractor"] = "empty_v1"
            result["fallback_reason"] = "rule_empty"
        return result

    def _normalize_lead_capture_channels(self, data: "Any", *, source_text: "str"="", raw: "str"="", fallback_reason: "str"="", extractor: "str"="llm_fallback_v1") -> "Dict[str, Any]":
        channels_raw = data.get("channels") if isinstance(data, dict) else data if isinstance(data, list) else []
        channels = []
        seen_channel_labels = set()
        if isinstance(channels_raw, list):
            for item in channels_raw:
                if isinstance(item, dict):
                    channel_id = normalize_lead_capture_channel_id(item.get("id") or item.get("label") or item.get("name"))
                    evidence = self._norm_text(item.get("evidence") or item.get("text") or item.get("content"))
                    label = self._norm_text(item.get("label") or item.get("name"))
                    source_key = self._norm_text(item.get("source_key")) or "full_payload"
                    source_keys = item.get("source_keys")
                else:
                    channel_id = normalize_lead_capture_channel_id(item)
                    evidence = ""
                    label = self._norm_text(item)
                    source_key = "full_payload"
                    source_keys = None
                if not channel_id:
                    continue
                verified_evidence = ""
                if evidence:
                    verified_evidence = self._find_first_lead_capture_evidence(evidence, channel_id)
                if not verified_evidence and source_text:
                    verified_evidence = self._find_first_lead_capture_evidence(source_text, channel_id)
                if source_text and not verified_evidence:
                    continue
                resolved_label = ""
                if verified_evidence:
                    resolved_label = self._find_first_lead_capture_label(verified_evidence, channel_id)
                if not resolved_label and source_text:
                    resolved_label = self._find_first_lead_capture_label(source_text, channel_id)
                if not resolved_label and normalize_lead_capture_channel_id(label) == channel_id:
                    resolved_label = label
                channel_item = build_lead_capture_channel_item(
                    channel_id,
                    label=resolved_label,
                    evidence=verified_evidence or evidence,
                    source_key=source_key,
                    source_keys=source_keys,
                )
                if channel_item:
                    dedupe_key = (channel_item.get("id"), channel_item.get("label"))
                    if dedupe_key in seen_channel_labels:
                        continue
                    seen_channel_labels.add(dedupe_key)
                    channels.append(channel_item)
        for idx, item in enumerate(channels, start=1):
            item["rank"] = idx
        result = {'version':1,
         'ok':True,
         'enabled':bool(channels),
         'channels':channels,
         'meta':{'extractor':extractor,
          'model':(self._get_marketing_extraction_model())}}
        if fallback_reason:
            result["fallback_reason"] = fallback_reason
        if raw:
            result["raw"] = raw
        return result

    async def _extract_lead_capture_channels_from_text(self, source_text: "str", *, scope_id: "Optional[str]"=None) -> "Dict[str, Any]":
        if not source_text:
            return self._empty_lead_capture_channel_doc(fallback_reason="empty_source", extractor="empty_v1")
        rule_result = self._extract_rule_based_lead_capture_channels(source_text)
        rule_channels = rule_result.get("channels") if isinstance(rule_result, dict) else []
        if isinstance(rule_channels, list) and rule_channels:
            if scope_id:
                self._log_construct_cache(scope_id, f"【lead_capture_channel】规则抽取命中 {len(rule_channels)} 个渠道，跳过大模型兜底。")
            return rule_result
        prompt = self._get_lead_capture_channel_prompt()
        if not (isinstance(prompt, str) and prompt.strip()):
            return self._empty_lead_capture_channel_doc(fallback_reason="empty_prompt", extractor="empty_v1")
        if scope_id:
            self._log_construct_cache(scope_id, "【lead_capture_channel】规则抽取为空，开始调用大模型兜底。")
        content = await self._call_marketing_model(system_prompt=prompt, user_prompt=source_text)
        parsed = self._parse_json_object(content)
        if not parsed:
            return self._empty_lead_capture_channel_doc(fallback_reason="invalid_json", raw=content, extractor="empty_v1")
        normalized = self._normalize_lead_capture_channels(parsed, source_text=source_text, raw=content, extractor="llm_fallback_v1")
        channels = normalized.get("channels") if isinstance(normalized, dict) else []
        if isinstance(channels, list) and channels:
            if scope_id:
                self._log_construct_cache(scope_id, f"【lead_capture_channel】大模型兜底命中 {len(channels)} 个渠道。")
            return normalized
        return self._empty_lead_capture_channel_doc(fallback_reason="filtered_empty", raw=content, extractor="empty_v1")

    def _build_marketing_sections(self, payload: "Dict[str, Any]", trace: "Optional[Dict[str, Any]]"=None) -> "Dict[str, str]":
        """
        将载荷按业务分段，供营销资产做增量提取。

        分段维度固定为：
        - live_subjects
        - start_dialogue
        - fallback_answers（按条目拆分）
        - locations（按点位拆分）
        - dialogues_flattened（按块拆分）
        - qa（按问答拆分）
        """
        sections = {}
        seen = {}

        def _make_section_key(prefix, signature):
            if prefix not in seen:
                seen[prefix] = {}
            digest = hashlib.sha1(signature.encode("utf-8")).hexdigest()[:12]
            count = seen[prefix].get(digest, 0) + 1
            seen[prefix][digest] = count
            return f"{prefix}:sig:{digest}:{count}"

        def _chunk_text_items(items, max_chars=1200, max_items=8):
            chunks = []
            current = []
            current_len = 0
            for item in items:
                item = item.strip()
                if not item:
                    pass
                else:
                    item_len = len(item)
                    if not current or current_len + item_len > max_chars or len(current) >= max_items:
                        chunks.append("\n\n".join(current))
                        current = [item]
                        current_len = item_len
                    else:
                        current.append(item)
                        current_len += item_len
            else:
                if current:
                    chunks.append("\n\n".join(current))
                return chunks

        live_subjects = payload.get("live_subjects") if isinstance(payload, dict) else None
        if isinstance(live_subjects, str):
            if live_subjects.strip():
                sections["live_subjects"] = f"【直播主体】{live_subjects.strip()}"
        else:
            start_dialogue = payload.get("start_dialogue") if isinstance(payload, dict) else None
            if isinstance(start_dialogue, str) and start_dialogue.strip():
                start_key = "start_dialogue"
                if isinstance(trace, dict):
                    trace_start = trace.get("start_dialogue")
                    if isinstance(trace_start, dict):
                        trace_key = str(trace_start.get("key") or "").strip()
                        if trace_key:
                            start_key = trace_key
                sections[start_key] = f"【开场话术】\n{start_dialogue.strip()}"
        fallback_answers = payload.get("fallback_answers") if isinstance(payload, dict) else []
        if isinstance(fallback_answers, list):
            trace_fb = trace.get("fallback_answers") if isinstance(trace, dict) else []
            for idx, item in enumerate(fallback_answers):
                content = item.get("content") if isinstance(item, dict) else item
                if isinstance(content, str):
                    if content.strip():
                        text = content.strip()
                        key = _make_section_key("fallback_answers", text)
                        if isinstance(trace_fb, list) and idx < len(trace_fb) and isinstance(trace_fb[idx], dict):
                            trace_key = str(trace_fb[idx].get("key") or "").strip()
                            if trace_key:
                                key = trace_key
                    sections[key] = "【互动兜底】\n" + text

        locations = payload.get("locations") if isinstance(payload, dict) else []
        if isinstance(locations, list):
            trace_locs = trace.get("locations") if isinstance(trace, dict) else []
            for idx, loc in enumerate(locations):
                if not isinstance(loc, dict):
                    pass
                else:
                    name = loc.get("name")
                    dialogues = loc.get("dialogues") or []
                    if not isinstance(dialogues, list):
                        pass
                    else:
                        texts = [d.strip() for d in dialogues if isinstance(d, str) if d.strip()]
                        if not texts:
                            pass
                        else:
                            title = f"【点位】{name}".strip() if (isinstance(name, str) and name.strip()) else "【点位】"
                            block = title + "\n" + "\n".join(texts)
                            signature = f"{title}\n" + "\n".join(texts)
                            key = _make_section_key("locations", signature)
                            if isinstance(trace_locs, list):
                                if idx < len(trace_locs):
                                    if isinstance(trace_locs[idx], dict):
                                        trace_key = str(trace_locs[idx].get("key") or "").strip()
                                        if trace_key:
                                            key = trace_key
                            sections[key] = block

        flattened = payload.get("dialogues_flattened") if isinstance(payload, dict) else []
        if isinstance(flattened, list):
            trace_df = trace.get("dialogues_flattened") if isinstance(trace, dict) else []
            texts = [d.strip() for d in flattened if isinstance(d, str) if d.strip()]
            if texts:
                for idx, item in enumerate(texts):
                    signature = item
                    key = _make_section_key("dialogues_flattened", signature)
                    if isinstance(trace_df, list):
                        if idx < len(trace_df):
                            if isinstance(trace_df[idx], dict):
                                trace_key = str(trace_df[idx].get("key") or "").strip()
                                if trace_key:
                                    key = trace_key
                    sections[key] = "【循环话术】\n" + item

        qa_list = payload.get("qa") if isinstance(payload, dict) else []
        if isinstance(qa_list, list):
            trace_qa = trace.get("qa") if isinstance(trace, dict) else []
            for idx, qa in enumerate(qa_list):
                if not isinstance(qa, dict):
                    pass
                else:
                    question = qa.get("question")
                    answer = qa.get("answer")
                    if isinstance(question, str):
                        if question.strip():
                            lines = [
                             f"Q: {question.strip()}"]
                            if isinstance(answer, str):
                                if answer.strip():
                                    lines.append(f"A: {answer.strip()}")
                        text = "\n".join(lines)
                        signature = text
                        key = _make_section_key("qa", signature)
                        if isinstance(trace_qa, list):
                            if idx < len(trace_qa):
                                if isinstance(trace_qa[idx], dict):
                                    trace_key = str(trace_qa[idx].get("key") or "").strip()
                                    if trace_key:
                                        key = trace_key
                        sections[key] = "【QA】\n" + text

        return sections

    @staticmethod
    def _diff_marketing_sections(old_sections: "Dict[str, str]", new_sections: "Dict[str, str]") -> "tuple[List[str], List[str]]":
        changed = []
        removed = []
        for key, value in new_sections.items():
            if old_sections.get(key) != value:
                changed.append(key)
            for key in old_sections:
                if key not in new_sections:
                    removed.append(key)
                return (
                 changed, removed)

    @staticmethod
    def _all_items_have_source_key(data: "Dict[str, Any]", field: "str") -> "bool":
        """
        检查所有条目是否有 source_key 或 source_keys

        支持两种格式：
        1. 单个 source_key: "key:value"
        2. 多个 source_keys: ["key1:value", "key2:value", ...]
        """
        items = data.get(field) if isinstance(data, dict) else None
        if not isinstance(items, list):
            return False
        for item in items:
            if not isinstance(item, dict):
                return False
            source_keys = item.get("source_keys")
            if isinstance(source_keys, list) and len(source_keys) > 0:
                continue
            if str(item.get("source_key") or "").strip():
                continue
            return False
        return True

    @staticmethod
    def _source_keys_subset(data, field, valid_keys):
        """
        检查所有条目的 source_key(s) 是否都在 valid_keys 中

        支持单个 source_key 或 source_keys 列表
        """
        items = data.get(field) if isinstance(data, dict) else None
        if not isinstance(items, list):
            return False
        for item in items:
            if not isinstance(item, dict):
                return False
            source_keys = item.get("source_keys")
            if isinstance(source_keys, list) and len(source_keys) > 0:
                if not all((str(k) in valid_keys for k in source_keys if k)):
                    return False
                continue
            key = str(item.get("source_key") or "").strip()
            if not key or key not in valid_keys:
                return False
        return True

    @staticmethod
    def _attach_source_key(items: "List[Dict[str, Any]]", source_key: "str") -> "List[Dict[str, Any]]":
        normalized = []
        for item in items:
            if not isinstance(item, dict):
                pass
            else:
                copied = dict(item)
                copied["source_key"] = source_key
                normalized.append(copied)
        else:
            return normalized

    @staticmethod
    def _collect_item_source_keys(item: "Dict[str, Any]") -> "List[str]":
        keys = []
        source_keys = item.get("source_keys")
        if isinstance(source_keys, list):
            for key in source_keys:
                text = str(key or "").strip()
                if text:
                    keys.append(text)

        source_key = str(item.get("source_key") or "").strip()
        if source_key:
            keys.append(source_key)
        seen = set()
        out = []
        for key in keys:
            if key in seen:
                pass
            else:
                seen.add(key)
                out.append(key)
        else:
            return out

    def _build_marketing_index(self, *, sell_point_data, hook_data, trace):
        """
        构建营销资产图索引（source <-> asset）
        """
        source_to_assets = {}
        asset_to_sources = {'points':{},  'hooks':{}}
        points = sell_point_data.get("points") if isinstance(sell_point_data, dict) else []
        hooks = hook_data.get("hooks") if isinstance(hook_data, dict) else []
        if not isinstance(points, list):
            points = []
        if not isinstance(hooks, list):
            hooks = []
        for item in points:
            if not isinstance(item, dict):
                continue
            asset_id = str(item.get("id") or "").strip()
            if not asset_id:
                continue
            src_keys = self._collect_item_source_keys(item)
            asset_to_sources["points"][asset_id] = src_keys
            for key in src_keys:
                source_to_assets.setdefault(key, {'points':[],  'hooks':[]})
                source_to_assets[key]["points"].append(asset_id)

        for item in hooks:
            if not isinstance(item, dict):
                continue
            asset_id = str(item.get("id") or "").strip()
            if not asset_id:
                continue
            src_keys = self._collect_item_source_keys(item)
            asset_to_sources["hooks"][asset_id] = src_keys
            for key in src_keys:
                source_to_assets.setdefault(key, {'points':[],  'hooks':[]})
                source_to_assets[key]["hooks"].append(asset_id)

        trace_keys = []
        if isinstance(trace, dict):
            trace_keys = sorted(IncrementalMarketingUpdater._extract_trace_keys(trace).keys())
        return {'version':1, 
         'source_to_assets':source_to_assets, 
         'asset_to_sources':asset_to_sources, 
         'trace_keys':trace_keys, 
         'meta':{"model": (self.model)}}

    @staticmethod
    def _build_section_cache_key(*, asset_type, model, prompt, section_text):
        payload = json.dumps({
         'asset_type': asset_type, 
         'model': model, 
         'prompt': prompt, 
         'section_text': section_text},
          ensure_ascii=False,
          sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _try_get_cached_section_result(self, *, cache_store, asset_type, section_text) -> "Optional[List[Dict[str, Any]]]":
        if not isinstance(cache_store, dict):
            return None
        else:
            prompt = self._get_core_selling_points_prompt() if asset_type == "points" else self._get_capital_retention_hook_prompt()
            cache_key = self._build_section_cache_key(asset_type=asset_type,
              model=(self.model),
              prompt=(str(prompt or "")),
              section_text=section_text)
            item = cache_store.get(cache_key)
            if not isinstance(item, dict):
                return None
            values = item.get(asset_type)
            if not isinstance(values, list):
                return None
            return [dict(x) for x in values if isinstance(x, dict)]

    def _put_cached_section_result(self, *, cache_store, asset_type, section_text, values):
        if not isinstance(cache_store, dict):
            return
        prompt = self._get_core_selling_points_prompt() if asset_type == "points" else self._get_capital_retention_hook_prompt()
        cache_key = self._build_section_cache_key(asset_type=asset_type,
          model=(self.model),
          prompt=(str(prompt or "")),
          section_text=section_text)
        cached = cache_store.get(cache_key)
        if not isinstance(cached, dict):
            cached = {}
        cached[asset_type] = [dict(x) for x in values if isinstance(x, dict)]
        cache_store[cache_key] = cached

    @staticmethod
    def _log_preview(value: "Any", *, limit: "int"=12000) -> "str":
        if isinstance(value, str):
            text = value
        else:
            try:
                text = json.dumps(value, ensure_ascii=False, sort_keys=True)
            except (TypeError, ValueError):
                text = str(value)
        if len(text) <= limit:
            return text
        return f"{text[:limit]}...<truncated, total_chars={len(text)}>"

    async def _extract_core_selling_points_from_text(self, source_text: "str", *, scope_id: "Optional[str]"=None) -> "Dict[str, Any]":
        if not source_text:
            return {'version':1, 
             'ok':True,  'points':[],  'meta':{"model": (self._get_marketing_extraction_model())}}
        prompt = self._get_core_selling_points_prompt()
        if not (isinstance(prompt, str) and prompt.strip()):
            return {'version':1, 
             'ok':True, 
             'points':[],  'skip_reason':"empty_prompt", 
             'meta':{"model": (self._get_marketing_extraction_model())}}
        content = await self._call_marketing_model(system_prompt=prompt, user_prompt=source_text)
        logger = logging.getLogger(__name__)
        logger.info(
            "[营销资产提取][sell_point] 大模型原始返回（解析前），chars=%s, preview=%s",
            len(content) if isinstance(content, str) else 0,
            self._log_preview(content),
        )
        self._log_sell_point_construct_cache(
            scope_id,
            f"大模型原始返回（解析前），chars={len(content) if isinstance(content, str) else 0}, preview={self._log_preview(content)}",
        )
        parsed = self._parse_json_object(content)
        logger.info(
            "[营销资产提取][sell_point] 大模型返回 JSON 解析结果，parsed_ok=%s, preview=%s",
            bool(parsed),
            self._log_preview(parsed),
        )
        self._log_sell_point_construct_cache(
            scope_id,
            f"大模型返回 JSON 解析结果，parsed_ok={bool(parsed)}, preview={self._log_preview(parsed)}",
        )
        if not parsed:
            return {'version':1,  'ok':False, 
             'points':[],  'error':"invalid_json", 
             'raw':content, 
             'meta':{"model": (self._get_marketing_extraction_model())}}
        normalized = self._normalize_selling_points(parsed)
        logger.info(
            "[营销资产提取][sell_point] 标准化后结果，point_count=%s, preview=%s",
            len(self._selling_point_texts(normalized)),
            self._log_preview(normalized),
        )
        self._log_sell_point_construct_cache(
            scope_id,
            f"标准化后结果，point_count={len(self._selling_point_texts(normalized))}, preview={self._log_preview(normalized)}",
        )
        merged = normalized
        for _ in range(2):
            current = self._selling_point_texts(merged)
            if len(current) >= self._MARKETING_EXTRACTION_MIN_ITEMS:
                break
            refill_prompt = self._build_selling_point_refill_prompt(source_text, current)
            refill_content = await self._call_marketing_model(system_prompt=prompt, user_prompt=refill_prompt)
            logger.info(
                "[营销资产提取][sell_point] 补充提取大模型原始返回（解析前），existing_count=%s, chars=%s, preview=%s",
                len(current),
                len(refill_content) if isinstance(refill_content, str) else 0,
                self._log_preview(refill_content),
            )
            self._log_sell_point_construct_cache(
                scope_id,
                (
                    "补充提取大模型原始返回（解析前），"
                    f"existing_count={len(current)}, "
                    f"chars={len(refill_content) if isinstance(refill_content, str) else 0}, "
                    f"preview={self._log_preview(refill_content)}"
                ),
            )
            refill_parsed = self._parse_json_object(refill_content)
            logger.info(
                "[营销资产提取][sell_point] 补充提取 JSON 解析结果，parsed_ok=%s, preview=%s",
                bool(refill_parsed),
                self._log_preview(refill_parsed),
            )
            self._log_sell_point_construct_cache(
                scope_id,
                f"补充提取 JSON 解析结果，parsed_ok={bool(refill_parsed)}, preview={self._log_preview(refill_parsed)}",
            )
            if not refill_parsed:
                break
            refill_norm = self._normalize_selling_points(refill_parsed)
            next_merged = self._merge_selling_point_data(merged, refill_norm)
            if len(self._selling_point_texts(next_merged)) <= len(current):
                break
            merged = next_merged
        return merged

    async def _extract_capital_retention_hooks_from_text(self, source_text: "str", *, apply_default: "bool") -> "Dict[str, Any]":
        if not source_text:
            return self._normalize_capital_retention_hooks({}, fallback_reason="empty_source",
              apply_default=apply_default)
        prompt = self._get_capital_retention_hook_prompt()
        if not (isinstance(prompt, str) and prompt.strip()):
            return self._normalize_capital_retention_hooks({}, fallback_reason="empty_prompt",
              apply_default=apply_default)
        content = await self._call_marketing_model(system_prompt=prompt, user_prompt=source_text)
        parsed = self._parse_json_object(content)
        if not parsed:
            return self._normalize_capital_retention_hooks({}, raw=content,
              fallback_reason="invalid_json",
              apply_default=apply_default)
        normalized = self._normalize_capital_retention_hooks(parsed, apply_default=apply_default)
        merged_items = self._hook_items(normalized)
        for _ in range(2):
            if len(merged_items) >= self._MARKETING_EXTRACTION_MIN_ITEMS:
                break
            refill_prompt = self._build_hook_refill_prompt(source_text, [item.get("hook") for item in merged_items])
            refill_content = await self._call_marketing_model(system_prompt=prompt, user_prompt=refill_prompt)
            refill_parsed = self._parse_json_object(refill_content)
            if not refill_parsed:
                break
            refill_norm = self._normalize_capital_retention_hooks(refill_parsed, apply_default=False)
            refill_items = self._hook_items(refill_norm)
            next_items = self._merge_hook_items(merged_items, refill_items)
            if len(next_items) <= len(merged_items):
                break
            merged_items = next_items
        return self._normalize_capital_retention_hooks({'hooks':merged_items}, apply_default=apply_default)

    async def _extract_marketing_assets_with_delta(self, *, existing_raw, next_raw, existing_trace=None, next_trace=None, existing_sell_point, existing_capital_retention_hook, existing_lead_capture_channel=None, section_extract_cache=None, section_cache_index=None, return_timing=False, force_rebuild=False, scope_id=None):
        """
        增量更新（整体提取版）：
        - 卖点/钩子一律基于完整输入整体提取，不再按 section 分段提取。
        - 只要输入文本有变更，就并行重提取卖点与钩子，不再依赖 source_key 做增删改。
        """
        _ = section_extract_cache
        _ = section_cache_index
        points_elapsed = 0.0
        hooks_elapsed = 0.0
        lead_capture_elapsed = 0.0
        import logging
        logger = logging.getLogger(__name__)
        existing_points = existing_sell_point.get("points") if isinstance(existing_sell_point, dict) else None
        existing_hooks = existing_capital_retention_hook.get("hooks") if isinstance(existing_capital_retention_hook, dict) else None
        force_rebuild_hooks = isinstance(existing_points, list) and len(existing_points) > 0 and isinstance(existing_hooks, list) and len(existing_hooks) == 0
        if force_rebuild_hooks:
            logger.warning("[营销资产提取] 检测到历史 hooks 为空且卖点存在，触发 hooks 自愈重建。")
        if (not force_rebuild) and (not force_rebuild_hooks) and existing_raw == next_raw and isinstance(existing_sell_point, dict) and isinstance(existing_capital_retention_hook, dict) and isinstance(existing_lead_capture_channel, dict):
            logger.info("[营销资产提取] 输入未变更，直接复用现有数据")
            if return_timing:
                return (
                 existing_sell_point, existing_capital_retention_hook, existing_lead_capture_channel, "reuse", {'sell_point_elapsed':0.0,  'capital_retention_hook_elapsed':0.0,  'lead_capture_channel_elapsed':0.0})
            return (
             existing_sell_point, existing_capital_retention_hook, existing_lead_capture_channel, "reuse")
        next_source_text = self._build_selling_points_source(next_raw if isinstance(next_raw, dict) else {})
        source_hash = hashlib.sha256(next_source_text.encode("utf-8")).hexdigest()[:16] if next_source_text else ""
        if force_rebuild:
            logger.info(f"[营销资产提取] 强制重建，执行整体重提取（source_hash={source_hash}）。")
        else:
            logger.info(f"[营销资产提取] 文本有变更，执行整体重提取（source_hash={source_hash}）。")

        async def _extract_points_full():
            start = time.perf_counter()
            data = await self._extract_core_selling_points_from_text(next_source_text, scope_id=scope_id)
            elapsed = time.perf_counter() - start
            normalized = self._normalize_selling_points(data)
            points = normalized.get("points") or []
            if isinstance(points, list):
                for item in points:
                    if isinstance(item, dict):
                        item["source_key"] = item.get("source_key") or "full_payload"
            return (
             normalized, elapsed)

        async def _extract_hooks_full():
            start = time.perf_counter()
            data = await self._extract_capital_retention_hooks_from_text(next_source_text, apply_default=True)
            elapsed = time.perf_counter() - start
            normalized = self._normalize_capital_retention_hooks(data, apply_default=True)
            hooks = normalized.get("hooks") or []
            if isinstance(hooks, list):
                for item in hooks:
                    if isinstance(item, dict):
                        item["source_key"] = item.get("source_key") or "full_payload"
            return (
             normalized, elapsed)

        async def _extract_lead_capture_full():
            start = time.perf_counter()
            data = await self._extract_lead_capture_channels_from_text(next_source_text, scope_id=scope_id)
            elapsed = time.perf_counter() - start
            normalized = self._normalize_lead_capture_channels(
                data if isinstance(data, dict) else {},
                source_text=next_source_text,
                extractor=str(((data if isinstance(data, dict) else {}).get("meta") or {}).get("extractor") or "empty_v1"),
            )
            if not normalized.get("channels"):
                normalized = self._empty_lead_capture_channel_doc(
                    fallback_reason=str((data if isinstance(data, dict) else {}).get("fallback_reason") or "empty"),
                    raw=str((data if isinstance(data, dict) else {}).get("raw") or ""),
                    extractor=str(((data if isinstance(data, dict) else {}).get("meta") or {}).get("extractor") or "empty_v1"),
                )
            channels = normalized.get("channels") or []
            if isinstance(channels, list):
                for item in channels:
                    if isinstance(item, dict):
                        item["source_key"] = item.get("source_key") or "full_payload"
            return (
             normalized, elapsed)

        pair_start = time.perf_counter()
        point_result, hook_result, lead_capture_result = await (asyncio.gather)(_extract_points_full(), _extract_hooks_full(), _extract_lead_capture_full())
        pair_elapsed = time.perf_counter() - pair_start
        sell_point_data, points_elapsed = point_result
        capital_retention_hook_data, hooks_elapsed = hook_result
        lead_capture_channel_data, lead_capture_elapsed = lead_capture_result
        if not isinstance(sell_point_data, dict):
            sell_point_data = self._normalize_selling_points({})
        if not isinstance(capital_retention_hook_data, dict):
            capital_retention_hook_data = self._normalize_capital_retention_hooks({}, apply_default=True)
        if not isinstance(lead_capture_channel_data, dict):
            lead_capture_channel_data = self._empty_lead_capture_channel_doc(fallback_reason="invalid_payload", extractor="empty_v1")

        def _extract_point_items(doc):
            if not isinstance(doc, dict):
                return []
            collected = []
            points = doc.get("points")
            if isinstance(points, list):
                for item in points:
                    if isinstance(item, dict):
                        text = str(item.get("point") or "").strip()
                    else:
                        text = str(item or "").strip()
                    if text:
                        collected.append(text)
            if collected:
                return collected
            result_obj = doc.get("result")
            if isinstance(result_obj, list):
                for item in result_obj:
                    text = str(item or "").strip()
                    if text:
                        collected.append(text)
                return collected
            if isinstance(result_obj, dict):
                def _collect_nested_points(value):
                    if isinstance(value, list):
                        for item in value:
                            text = str(item or "").strip()
                            if text:
                                collected.append(text)
                        return
                    if isinstance(value, dict):
                        for nested_value in value.values():
                            _collect_nested_points(nested_value)

                _collect_nested_points(result_obj)
            return collected

        mode = "incremental"
        points_for_log = _extract_point_items(sell_point_data)
        hooks_for_log = capital_retention_hook_data.get("hooks") if isinstance(capital_retention_hook_data, dict) else []
        hooks_for_log = hooks_for_log if isinstance(hooks_for_log, list) else []
        channels_for_log = lead_capture_channel_data.get("channels") if isinstance(lead_capture_channel_data, dict) else []
        channels_for_log = channels_for_log if isinstance(channels_for_log, list) else []
        logger.info(f'[营销资产提取] 最终结果：卖点={len(points_for_log)}个, 钩子={len(hooks_for_log)}个, 渠道={len(channels_for_log)}个')
        if return_timing:
            timing = {'sell_point_elapsed':points_elapsed,  'capital_retention_hook_elapsed':hooks_elapsed,  'lead_capture_channel_elapsed':lead_capture_elapsed,  'parallel_wall_elapsed':pair_elapsed}
            return (
             sell_point_data, capital_retention_hook_data, lead_capture_channel_data, mode, timing)
        return (
         sell_point_data, capital_retention_hook_data, lead_capture_channel_data, mode)

    @staticmethod
    def _selling_points_cache_ok(path: "Path") -> "bool":
        try:
            data = load_cache_json(path)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return False
        else:
            if not isinstance(data, dict):
                return False
            if data.get("ok") is False:
                return False
            points = data.get("points")
            if isinstance(points, list):
                return True
            result = data.get("result")
            return isinstance(result, list)

    @staticmethod
    def _capital_retention_hook_cache_ok(path: "Path") -> "bool":
        try:
            data = load_cache_json(path)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return False
        else:
            if not isinstance(data, dict):
                return False
            if data.get("ok") is False:
                return False
            hooks = data.get("hooks")
            return isinstance(hooks, list)

    @staticmethod
    def _lead_capture_channel_cache_ok(path: "Path") -> "bool":
        try:
            data = load_cache_json(path)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return False
        else:
            if not isinstance(data, dict):
                return False
            if data.get("ok") is False:
                return False
            channels = data.get("channels")
            if not isinstance(channels, list):
                return False
            enabled = data.get("enabled")
            if isinstance(enabled, bool) and enabled and not channels:
                return False
            return True

    @staticmethod
    def _strip_need_rewrite_fields(data: "Any") -> "Any":
        if isinstance(data, dict):
            return {str(key): MarketingAssetExtractorMixin._strip_need_rewrite_fields(value) for key, value in data.items() if str(key) != "need_rewrite"}
        if isinstance(data, list):
            return [MarketingAssetExtractorMixin._strip_need_rewrite_fields(item) for item in data]
        return data

    def _is_need_rewrite_only_source_change(self, old_source: "Dict[str, Any]", new_source: "Dict[str, Any]") -> "bool":
        if not isinstance(old_source, dict) or not isinstance(new_source, dict):
            return False
        if old_source == new_source:
            return False
        return self._strip_need_rewrite_fields(old_source) == self._strip_need_rewrite_fields(new_source)

    def _should_refresh_marketing_assets(self, *, existing_trace, next_trace, sell_point_path, capital_retention_hook_path, lead_capture_channel_path=None):
        if not self._selling_points_cache_ok(sell_point_path):
            return True
        if not self._capital_retention_hook_cache_ok(capital_retention_hook_path):
            return True
        if isinstance(lead_capture_channel_path, Path) and not self._lead_capture_channel_cache_ok(lead_capture_channel_path):
            return True
        if not isinstance(existing_trace, dict) or not isinstance(next_trace, dict):
            return True
        old_source = existing_trace.get("source_objects")
        new_source = next_trace.get("source_objects")
        if not isinstance(old_source, dict) or not isinstance(new_source, dict):
            return True
        if old_source == new_source:
            return False
        if self._is_need_rewrite_only_source_change(old_source, new_source):
            return False
        return True

    def _get_core_selling_points_prompt(self) -> "str":
        return ""

    def _get_capital_retention_hook_prompt(self) -> "str":
        return ""

    async def _extract_core_selling_points(self, payload: "Dict[str, Any]") -> "Dict[str, Any]":
        """
        提取核心卖点

        注意：这是全量提取方法，会将整个 payload 作为一个整体提取。
        提取结果会添加 source_key = "full_payload"，以便增量更新逻辑识别。
        """
        source_text = self._build_selling_points_source(payload)
        result = await self._extract_core_selling_points_from_text(source_text)
        points = result.get("points") or []
        for point in points:
            if isinstance(point, dict):
                point["source_key"] = point.get("source_key") or "full_payload"
        return result

    async def _extract_capital_retention_hooks(self, payload: "Dict[str, Any]") -> "Dict[str, Any]":
        """
        提取留资钩子

        注意：这是全量提取方法，会将整个 payload 作为一个整体提取。
        提取结果会添加 source_key = "full_payload"，以便增量更新逻辑识别。
        """
        source_text = self._build_selling_points_source(payload)
        result = await self._extract_capital_retention_hooks_from_text(source_text, apply_default=True)
        hooks = result.get("hooks") or []
        for hook in hooks:
            if isinstance(hook, dict):
                hook["source_key"] = hook.get("source_key") or "full_payload"
        return result

    @staticmethod
    def _strip_code_fences(text: str) -> str:
        if not isinstance(text, str):
            return ""
        stripped = text.strip()
        if stripped.startswith("```"):
            lines = stripped.splitlines()
            if len(lines) >= 2 and lines[0].startswith("```"):
                end = len(lines)
                if lines[-1].startswith("```"):
                    end -= 1
                return "\n".join(lines[1:end]).strip()
        return stripped

    @staticmethod
    def _parse_json_object(text: str) -> Dict[str, Any]:
        if not isinstance(text, str):
            return {}
        content = MarketingAssetExtractorMixin._strip_code_fences(text)
        if not content:
            return {}
        try:
            return json.loads(content)
        except (json.JSONDecodeError, TypeError, ValueError):
            start = content.find("{")
            end = content.rfind("}")
            if start >= 0 and end > start:
                snippet = content[start : end + 1]
                try:
                    return json.loads(snippet)
                except (json.JSONDecodeError, TypeError, ValueError):
                    return {}
        return {}

    @staticmethod
    def _norm_text(value: "Any") -> "str":
        if value is None:
            return ""
        return str(value).strip()

    def _build_selling_points_source(self, payload: "Dict[str, Any]") -> "str":
        """构建卖点提取的源文本"""
        parts: "List[str]" = []
        live_subjects = payload.get("live_subjects")
        if isinstance(live_subjects, str) and live_subjects.strip():
            parts.append(f"【直播主体】{live_subjects.strip()}")
        start_dialogue = payload.get("start_dialogue")
        if isinstance(start_dialogue, str) and start_dialogue.strip():
            parts.append(f"【开场话术】\n{start_dialogue.strip()}")
        fb_texts: "List[str]" = []
        fallback_answers = payload.get("fallback_answers") or []
        if isinstance(fallback_answers, list):
            for item in fallback_answers:
                content = item.get("content") if isinstance(item, dict) else item
                if isinstance(content, str) and content.strip():
                    fb_texts.append(content.strip())
        if fb_texts:
            parts.append("【互动兜底】\n" + "\n".join(fb_texts))
        locations = payload.get("locations") or []
        if isinstance(locations, list):
            for loc in locations:
                if not isinstance(loc, dict):
                    continue
                name = loc.get("name")
                dialogues = loc.get("dialogues") or []
                if not isinstance(dialogues, list):
                    continue
                texts = [d.strip() for d in dialogues if isinstance(d, str) and d.strip()]
                if not texts:
                    continue
                title = f"【点位】{name}".strip() if isinstance(name, str) and name.strip() else "【点位】"
                parts.append(title + "\n" + "\n".join(texts))
        flattened = payload.get("dialogues_flattened") or []
        if isinstance(flattened, list):
            texts = [d.strip() for d in flattened if isinstance(d, str) and d.strip()]
            if texts:
                parts.append("【循环话术】\n" + "\n".join(texts))
        qa_texts: "List[str]" = []
        qa_list = payload.get("qa") or []
        if isinstance(qa_list, list):
            for qa in qa_list:
                if not isinstance(qa, dict):
                    continue
                q = qa.get("question")
                a = qa.get("answer")
                if isinstance(q, str) and q.strip():
                    qa_texts.append(f"Q: {q.strip()}")
                    if isinstance(a, str) and a.strip():
                        qa_texts.append(f"A: {a.strip()}")
        if qa_texts:
            parts.append("【QA】\n" + "\n".join(qa_texts))
        return "\n\n".join(parts).strip()


__all__ = [
 "MarketingAssetExtractorMixin"]
