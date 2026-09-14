from datetime import datetime
import re
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from common.utils.industry import AUTOMOTIVE_INDUSTRY, normalize_industry_for_storage
from scriptDesign.script_counts import normalize_sit_loop_script_count

DEFAULT_ADD_EFFECTS_PROBABILITY = 0.2

ALLOWED_DIALOGUE_ROLES = {"user", "assistant"}
DEFAULT_ANSWER_MODEL_PUBLIC = "deepseek-v4-flash"
_FALLBACK_ALLOWED_MODELS = {
    DEFAULT_ANSWER_MODEL_PUBLIC,
    "deepseek-v4-pro",
}


def _default_live_context_item() -> Dict[str, str]:
    return {"id": "", "timestamp": ""}


def _is_valid_live_context_timestamp(value: Any) -> bool:
    if isinstance(value, (int, float)):
        return True
    if not isinstance(value, str):
        return False

    text = value.strip().strip("\"'")
    if not text:
        return True
    if re.fullmatch(r"-?\d+(\.\d+)?", text):
        return True

    try:
        datetime.fromisoformat(text.replace("Z", "+00:00"))
        return True
    except ValueError:
        pass

    for fmt in (
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S.%f",
        "%Y/%m/%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y/%m/%dT%H:%M:%S.%f",
        "%Y/%m/%dT%H:%M:%S",
    ):
        try:
            datetime.strptime(text, fmt)
            return True
        except ValueError:
            continue

    parts = text.split(":")
    if len(parts) != 3:
        return False
    try:
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = float(parts[2])
    except ValueError:
        return False
    return 0 <= hours < 24 and 0 <= minutes < 60 and 0 <= seconds < 60


ROLE_ALIASES = {
    "users": "user",
}
PROACTIVE_TRIGGER_REASON_ALIASES = {
    "followup_no_reply": "followup_no_reply",
    "manual_trigger": "manual_trigger",
    "manual": "manual_trigger",
    "auto": "manual_trigger",
    "invoke": "manual_trigger",
    "proactive": "manual_trigger",
    "room_silent": "manual_trigger",
}


class ApiResponse(BaseModel):
    """
    Unified API response payload.

    {
        "code": 0,
        "msg": "",
        "err_details": "",
        "data": {...}
    }
    """

    code: int = 0
    msg: str = ""
    err_details: str = ""
    data: Optional[Dict[str, Any]] = None


class LiveContext(BaseModel):
    """
    /answer接口中的直播间实时上下文。

    对外协议使用话术级 id：
    - loop_dialogue.id 对应 round_groups[].dialogues[].id
    - location_dialogue.id 对应 locations[].dialogues[].id
    旧 loop_groups/location_name 只在内部解析层派生，不再作为对外字段声明。
    """

    model_config = ConfigDict(extra="allow")
    loop_dialogue: Any = Field(default_factory=_default_live_context_item)
    location_dialogue: Any = Field(default_factory=_default_live_context_item)
    interaction_guides: List[str] = Field(default_factory=list)

    @field_validator("loop_dialogue", "location_dialogue", mode="before")
    @classmethod
    def validate_live_context_value(cls, value: Any) -> Any:
        if value is None:
            return _default_live_context_item()
        if isinstance(value, dict):
            normalized = dict(value)
            if "timstamp" in normalized:
                raise ValueError(
                    "live_context.loop_dialogue/location_dialogue received unknown field 'timstamp'; "
                    "please use 'timestamp'"
                )
            normalized.setdefault("id", "")
            normalized.setdefault("timestamp", "")
            ts = normalized.get("timestamp")
            if not _is_valid_live_context_timestamp(ts):
                raise ValueError(
                    "live_context.loop_dialogue/location_dialogue.timestamp 格式非法；"
                    "支持数字 epoch、ISO/日期时间（含年月日）或 HH:MM:SS（历史兼容）"
                )
            if isinstance(ts, str):
                normalized["timestamp"] = ts.strip().strip("\"'")
            return normalized
        if isinstance(value, str):
            return value.strip()
        return str(value).strip()

    @field_validator("interaction_guides", mode="before")
    @classmethod
    def validate_interaction_guides(cls, value: Any) -> List[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("live_context.interaction_guides must be a list of strings")

        normalized: List[str] = []
        for idx, item in enumerate(value):
            if not isinstance(item, str):
                raise ValueError(f"live_context.interaction_guides[{idx}] must be a string")
            text = item.strip()
            if not text:
                raise ValueError(f"live_context.interaction_guides[{idx}] must not be empty")
            normalized.append(text)
        return normalized


class AnswerRequest(BaseModel):
    """
    /answer接口的请求体。
    
    通用请求模型，所有行业共享相同的结构。
    """
    model_config = ConfigDict(extra="ignore")
    question: str = ""
    messages: Optional[List[Dict[str, str]]] = None
    user_nick_name: str = ""
    scope_id: str
    live_context: LiveContext = Field(default_factory=LiveContext)
    model: str = DEFAULT_ANSWER_MODEL_PUBLIC
    proactive_trigger_reason: str = ""

    @model_validator(mode="before")
    @classmethod
    def reject_removed_industry_field(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "industry" in data:
                data = dict(data)
                data.pop("industry", None)
        return data

    @field_validator("live_context", mode="before")
    @classmethod
    def default_live_context(cls, value: Any) -> Any:
        if value is None:
            return {}
        return value

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("question must be a string")
        return value.strip()

    @field_validator("user_nick_name")
    @classmethod
    def validate_user_nick_name(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("user_nick_name must be a string")
        return value.strip()

    @field_validator("messages")
    @classmethod
    def validate_messages(cls, value: Any) -> Optional[List[Dict[str, str]]]:
        if value is None:
            return None
        if not isinstance(value, list):
            raise ValueError("messages must be a list")

        normalized: List[Dict[str, str]] = []
        for idx, item in enumerate(value):
            if not isinstance(item, dict):
                raise ValueError(f"messages[{idx}] must be an object with role/content")
            role_raw = item.get("role")
            content_raw = item.get("content")
            if not isinstance(role_raw, str):
                raise ValueError(f"messages[{idx}].role must be a string")
            role = ROLE_ALIASES.get(role_raw.strip().lower(), role_raw.strip().lower())
            if role not in ALLOWED_DIALOGUE_ROLES:
                raise ValueError(f"messages[{idx}].role must be one of {sorted(ALLOWED_DIALOGUE_ROLES)}")
            if not isinstance(content_raw, str):
                raise ValueError(f"messages[{idx}].content must be a string")
            content = content_raw.strip()
            if not content:
                raise ValueError(f"messages[{idx}].content must not be empty")
            normalized.append({"role": role, "content": content})
        return normalized

    @field_validator("proactive_trigger_reason")
    @classmethod
    def validate_proactive_trigger_reason(cls, value: Any) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ValueError("proactive_trigger_reason must be a string")
        reason = value.strip().lower()
        if not reason:
            return ""
        return PROACTIVE_TRIGGER_REASON_ALIASES.get(reason, "manual_trigger")

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: Any) -> str:
        if value is None:
            return DEFAULT_ANSWER_MODEL_PUBLIC
        if not isinstance(value, str):
            raise ValueError("model must be a string")
        model_name = value.strip() or DEFAULT_ANSWER_MODEL_PUBLIC
        try:
            from common.llm_gateway.unified_client import normalize_model_name
        except (ImportError, AttributeError):
            if model_name in _FALLBACK_ALLOWED_MODELS:
                return model_name
            raise ValueError(f"Unsupported model: {model_name}")
        return normalize_model_name(model_name)

    @model_validator(mode="after")
    def validate_question_or_messages(self) -> "AnswerRequest":
        proactive_mode = bool(self.proactive_trigger_reason)
        has_question = bool(self.question)
        has_messages = bool(self.messages)

        if has_question and has_messages:
            raise ValueError("question and messages are mutually exclusive; provide only one")

        if not proactive_mode and not (has_question or has_messages):
            raise ValueError("either question or messages must be provided")

        if has_messages and not has_question and not proactive_mode:
            msgs = self.messages or []
            has_user = any(item.get("role") == "user" for item in msgs if isinstance(item, dict))
            if not has_user:
                raise ValueError("messages must contain at least one user message")

        return self


class ConstructCacheRequest(BaseModel):
    """Request body for /construct_cache."""

    model_config = ConfigDict(extra="allow")
    industry: str = "general"
    car_series_specs: Optional[List[Dict[str, Any]]] = None
    all_car_series: Optional[List[Any]] = None

    @model_validator(mode="before")
    @classmethod
    def normalize_optional_automotive_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        normalized = dict(data)
        nested_payload = normalized.get("payload") if isinstance(normalized.get("payload"), dict) else None
        if isinstance(nested_payload, dict):
            nested_payload = dict(nested_payload)
            normalized["payload"] = nested_payload
        raw_industry = normalized.get("industry")
        if raw_industry is None and isinstance(nested_payload, dict):
            raw_industry = nested_payload.get("industry")
        try:
            effective_industry = normalize_industry_for_storage(raw_industry or "general")
        except ValueError:
            return normalized
        if effective_industry != AUTOMOTIVE_INDUSTRY:
            normalized.pop("car_series_specs", None)
            normalized.pop("car_series_specs_db", None)
            if isinstance(nested_payload, dict):
                nested_payload.pop("car_series_specs", None)
                nested_payload.pop("car_series_specs_db", None)
            return normalized

        alias_value = normalized.pop("car_series_specs_db", None)
        if "car_series_specs" not in normalized and alias_value is not None:
            normalized["car_series_specs"] = alias_value
        return normalized

    @field_validator("industry")
    @classmethod
    def validate_industry(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("industry must be a string")
        normalized = value.strip()
        if not normalized:
            return "general"
        return normalized

    @field_validator("car_series_specs", mode="before")
    @classmethod
    def validate_car_series_specs(cls, value: Any) -> Optional[List[Dict[str, Any]]]:
        if value is None:
            return None
        if not isinstance(value, list):
            raise ValueError("car_series_specs must be a list of objects")

        normalized: List[Dict[str, Any]] = []
        for idx, item in enumerate(value):
            if not isinstance(item, dict):
                raise ValueError(f"car_series_specs[{idx}] must be an object")

            series_item = dict(item)
            car_specs = series_item.get("car_specs")
            if car_specs is not None:
                if not isinstance(car_specs, list):
                    raise ValueError(f"car_series_specs[{idx}].car_specs must be a list")
                normalized_specs: List[Dict[str, Any]] = []
                for spec_idx, spec in enumerate(car_specs):
                    if not isinstance(spec, dict):
                        raise ValueError(
                            f"car_series_specs[{idx}].car_specs[{spec_idx}] must be an object"
                        )
                    spec_item = dict(spec)
                    spec_detail = spec_item.get("spec_detail")
                    if spec_detail is not None and not isinstance(spec_detail, dict):
                        raise ValueError(
                            f"car_series_specs[{idx}].car_specs[{spec_idx}].spec_detail must be an object"
                        )
                    normalized_specs.append(spec_item)
                series_item["car_specs"] = normalized_specs

            normalized.append(series_item)

        return normalized

    @field_validator("all_car_series", mode="before")
    @classmethod
    def validate_all_car_series(cls, value: Any) -> Optional[List[Any]]:
        if value is None:
            return None
        if not isinstance(value, list):
            raise ValueError("all_car_series must be a JSON list")
        return value


class DownloadRequest(BaseModel):
    """Request body for /download."""

    directory_name: str
    cache_root: str = "/nas/.cache"


class UploadRequest(BaseModel):
    """
    /upload接口的请求体。

    用于上传本地目录到缓存根目录。
    """
    model_config = ConfigDict(extra="allow")

    directory_name: str
    cache_root: str = "/nas/.cache"
    source_dir: Optional[str] = None
    target_directory_name: Optional[str] = None

    @field_validator(
        "directory_name",
        "source_dir",
        "target_directory_name",
        mode="before",
    )
    @classmethod
    def normalize_optional_text(cls, value: Any) -> Optional[str]:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("upload path fields must be strings")
        normalized = value.strip()
        return normalized or None

    @field_validator("cache_root")
    @classmethod
    def validate_cache_root(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("cache_root must be a string")
        normalized = value.strip()
        if not normalized:
            raise ValueError("cache_root must not be empty")
        return normalized


class UpdateCacheRequest(BaseModel):
    """
    /update_cache接口的请求体。

    支持三种更新方式：
    - 指定单个scope_id
    - 指定多个scope_id（scope_id数组或scope_ids）
    - update_all=true 全量扫描缓存scope目录并批量重建

    注意：
    - /update_cache 是内部开发重建接口，不提供给业务方直接调用
    - 每个scope目录必须存在 original_params.json，作为重建的权威输入
    """

    scope_id: Optional[Union[str, List[str]]] = None
    scope_ids: List[str] = Field(default_factory=list)
    update_all: bool = False
    industry: str = "general"
    cache_root: str = "/nas/.cache"
    max_concurrency: int = Field(default=5, ge=1, le=50)

    @field_validator("scope_id")
    @classmethod
    def validate_scope_id(cls, value: Any) -> Optional[Union[str, List[str]]]:
        if value is None:
            return None
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, list):
            normalized: List[str] = []
            for idx, item in enumerate(value):
                if not isinstance(item, str):
                    raise ValueError(f"scope_id[{idx}] must be a string")
                scope_id = item.strip()
                if scope_id:
                    normalized.append(scope_id)
            return normalized
        raise ValueError("scope_id must be a string or a list of strings")

    @field_validator("industry")
    @classmethod
    def validate_industry(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("industry must be a string")
        normalized = value.strip()
        if not normalized:
            return "general"
        from common.utils.industry import normalize_construct_cache_industry

        return normalize_construct_cache_industry(normalized)

    @field_validator("cache_root")
    @classmethod
    def validate_cache_root(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("cache_root must be a string")
        normalized = value.strip()
        if not normalized:
            raise ValueError("cache_root must not be empty")
        return normalized

    @field_validator("scope_ids")
    @classmethod
    def validate_scope_ids(cls, value: Any) -> List[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("scope_ids must be a list")
        normalized: List[str] = []
        for idx, item in enumerate(value):
            if not isinstance(item, str):
                raise ValueError(f"scope_ids[{idx}] must be a string")
            scope_id = item.strip()
            if scope_id:
                normalized.append(scope_id)
        return normalized

    @model_validator(mode="after")
    def validate_scope_selector(self) -> "UpdateCacheRequest":
        has_scope_id = bool(self.scope_id)
        has_scope_ids = bool(self.scope_ids)
        if not self.update_all and not (has_scope_id or has_scope_ids):
            raise ValueError("provide scope_id/scope_ids, or set update_all=true")
        return self


class OralizeRequest(BaseModel):
    """Request body for /oralize and /oralize_async."""

    text: str
    pipeline_name: str = Field(
        default="default",
        description="Compatibility field. Oralization currently always uses default.",
    )
    speech_type: int = Field(
        default=7,
        ge=1,
        le=9,
        description="Speech type, in range [1, 9].",
    )
    speech_group: str = Field(
        default="",
        description="Speech group.",
    )
    add_effects: bool = Field(
        default=False,
        description="Whether to enable sound effects stage.",
    )
    add_effects_probability: float = Field(
        default=DEFAULT_ADD_EFFECTS_PROBABILITY,
        ge=0.0,
        le=1.0,
        description="Probability of running add_effects stage, in range [0, 1].",
    )
    callback_url: Optional[str] = Field(
        default=None,
        description="Optional callback URL for oralize_async.",
    )
    orgcode: Optional[str] = Field(default=None, description="orgcode for detect risk words")
    risk_scene_code: Optional[str] = Field(default=None, description="risk_scene_code for detect risk words")


class OralizeStateRequest(BaseModel):
    """Request body for /get_oralize_state."""

    request_id: str


class ScriptGenerateRequest(BaseModel):
    """Request body for async script generation."""

    model_config = ConfigDict(extra="allow")

    callback: str
    subjects: List[Any] = Field(default_factory=list)
    goods: List[Any] = Field(default_factory=list)
    relationship: List[Any] = Field(default_factory=list)
    live_mode: Any = None
    platform_type: Any = None
    live_industry: str = ""
    live_conversion: str = ""
    live_store: str = ""
    generate_range: Any = 0
    loop_script_count: int = 10

    @field_validator("loop_script_count", mode="before")
    @classmethod
    def normalize_loop_script_count(cls, value: Any) -> int:
        return normalize_sit_loop_script_count(value)

    @field_validator("live_industry", "live_conversion", "live_store", mode="before")
    @classmethod
    def normalize_text_fields(cls, value: Any) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            return str(value).strip()
        return value.strip()

    @field_validator("callback", mode="before")
    @classmethod
    def normalize_callback(cls, value: Any) -> str:
        if value is None:
            raise ValueError("callback is required")
        if not isinstance(value, str):
            raise ValueError("callback must be a string")
        normalized = value.strip()
        if not normalized:
            raise ValueError("callback must not be empty")
        return normalized

    @field_validator("subjects", "goods", "relationship", mode="before")
    @classmethod
    def normalize_list_fields(cls, value: Any) -> List[Any]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("subjects/goods/relationship must be a list")
        return value


class ScriptInterruptRequest(BaseModel):
    """Request body for interrupting async script generation."""

    task_id: str

    @field_validator("task_id")
    @classmethod
    def validate_task_id(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("task_id must be a string")
        normalized = value.strip()
        if not normalized:
            raise ValueError("task_id must not be empty")
        return normalized
