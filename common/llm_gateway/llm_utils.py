import json

from typing import Any, Dict, List, Optional, Union, Tuple
import json
import jsonschema
from jsonschema import Draft7Validator, ValidationError
def parse_deepseek_response(resp: Dict[str, Any]) -> Tuple[Dict[str, int], str, str]:
    """
    Returns (token_usage, assistant_output, reasoning_text).
    token_usage: {'prompt_tokens': int, 'completion_tokens': int, 'total_tokens': int}
      - prompt_tokens will be adjusted so that any cached_tokens are discounted
        (DeepSeek-style ~0.25x, Doubao-seed-1.6 ~0.2x).
    assistant_output:  message.content + flattened tool-call arguments
    reasoning_text:    message.reasoning_content  (may be '')
    """
    # -------- token usage --------
    usage = resp.get("usage") or {}
    if not isinstance(usage, dict):
        usage = {}

    # Support both DeepSeek-style and Doubao-style usage fields
    # DeepSeek:  prompt_tokens / completion_tokens / prompt_tokens_details
    # Doubao:   input_tokens  / output_tokens     / input_tokens_details
    if "input_tokens" in usage or "input_tokens_details" in usage:
        # Doubao-style
        raw_prompt = usage.get("input_tokens", 0)
        raw_complete = usage.get("output_tokens", 0)
        details = usage.get("input_tokens_details") or {}
    else:
        # DeepSeek / OpenAI-style
        raw_prompt = usage.get("prompt_tokens", 0)
        raw_complete = usage.get("completion_tokens", 0)
        details = usage.get("prompt_tokens_details") or {}
    if not isinstance(details, dict):
        details = {}

    total = usage.get("total_tokens", 0)

    # adjust prompt_tokens for cached tokens
    cached = details.get("cached_tokens", 0)

    model_name = resp.get("model", "").lower()
    # cached tokens price factor:
    # Doubao-seed-1.6: 1/5 (0.2)
    # Others (DeepSeek): 1/4 (0.25)
    if "doubao" in model_name or "seed" in model_name:
        cache_factor = 5.0
    else:
        cache_factor = 4.0

    if cached:
        # subtract full count of cached, then add back 1/X of them
        adjusted_prompt = raw_prompt - cached + cached / cache_factor
        # round to nearest integer
        prompt_tokens = int(round(adjusted_prompt))
    else:
        prompt_tokens = raw_prompt

    token_usage = {
        "prompt_tokens":     prompt_tokens,
        "completion_tokens": raw_complete,
        "total_tokens":      total,
    }

    # -------- message fields --------
    # Handle Doubao format (output list)
    if "output" in resp and isinstance(resp["output"], list):
        output_item = resp["output"][0]
        # Doubao content is a list of objects
        content_list = output_item.get("content", [])
        if isinstance(content_list, list):
            text_parts = []
            for part in content_list:
                if part.get("type") == "output_text":
                    text_parts.append(part.get("text", ""))
            content = "".join(text_parts)
        else:
            content = str(content_list)
            
        reasoning = "" # Doubao doesn't seem to provide reasoning in this format
        
        # Extract tool calls if any (not shown in example but structure might exist)
        # Doubao might return tool calls differently. For now, assuming text.
        
    else:
        # Standard OpenAI/DeepSeek format
        msg        = resp["choices"][0]["message"]
        content    = (msg.get("content")           or "").strip()
        reasoning  = (msg.get("reasoning_content") or "").strip()

    # -------- tool-calls -> readable JSON --------
    ts: List[str] = []
    # Only look for tool calls in standard format for now, unless Doubao examples show otherwise
    if "choices" in resp:
        msg = resp["choices"][0]["message"]
        for call in msg.get("tool_calls", []):
            if call.get("type") != "function":
                continue
            fn = call.get("function", {}) or {}
            args_raw = fn.get("arguments", "")
            try:
                parsed_args = json.loads(args_raw)
                args_pretty = json.dumps(parsed_args, ensure_ascii=False, indent=2)
            except Exception:
                # Fall back to the raw string if JSON is invalid
                args_pretty = str(args_raw)
            ts.append(f'⚙️ {fn.get("name", "<unknown>")} arguments:\n{args_pretty}')

    assistant_output = "\n\n".join(
        s for s in [content, *ts] if s
    )

    return token_usage, assistant_output, reasoning





def _is_valid_function_call(
    message: Dict[str, Any],
    function_defs: List[Dict[str, Any]],
    ignore_enum_mismatches: bool = True
) -> bool:
    """
    Return True iff `message["function_call"]["arguments"]`
      • is syntactically valid JSON, and
      • (if jsonschema + schema present) conforms to the schema
        for the declared function,
        *except*:
         - enum‐mismatches are non‐fatal if `ignore_enum_mismatches=True`
         - length‐mismatches (minItems/maxItems) are always fatal
    """
    fn_call = message.get("function_call")
    if not fn_call:
        return True

    fn_name = fn_call.get("name")
    arg_str = fn_call.get("arguments", "{}")

    # 1) JSON syntax check
    try:
        args_obj = json.loads(arg_str)
    except json.JSONDecodeError:
        return False

    # 2) If no jsonschema available, accept
    if jsonschema is None:
        return True

    # 3) Find the schema for this function (if any)
    schema = next(
        (f.get("parameters") for f in function_defs if f.get("name") == fn_name),
        None
    )
    if schema is None:
        return True

    # 4) Collect all validation errors
    validator = Draft7Validator(schema)
    errors = list(validator.iter_errors(args_obj))

    if not errors:
        return True

    # 5) Classify errors
    fatal_validators = {"minItems", "maxItems"}

    for err in errors:
        if err.validator in fatal_validators:
            # length‐mismatch → always fatal
            return False

        if err.validator == "enum":
            if ignore_enum_mismatches:
                # skip over enum mismatches
                continue
            else:
                # treat enum mismatch as fatal
                return False

        # you could add other fatal checks here, e.g.:
        # if err.validator in ("required", "type"):
        #     return False

    # if we get here, only non‐fatal errors were seen
    return True




def transform_tools(
    tools: Optional[List[Dict[str, Any]]]
) -> Optional[List[Dict[str, Any]]]:
    """
    Normalize a list of tool definitions.

    There are two supported input formats:
      1. Shorthand: list of dicts with keys "name", "description", "parameters".
      2. Full: list of dicts with keys "type": "function", "function": {...}.

    Returns:
      - A list of tools in the full format (or None if no tools were provided).

    Raises ValueError if any tool definition is invalid.
    """
    if not tools:
        return None

    normalized: List[Dict[str, Any]] = []
    for t in tools:
        # Already in full format
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            fn = t["function"]
            name = fn.get("name")
            if not name:
                raise ValueError(f"Function tool missing 'name': {fn}")
            normalized.append({"type": "function", "function": fn})
            continue

        # Shorthand format
        name = t.get("name")
        desc = t.get("description")
        params = t.get("parameters")
        if not (isinstance(name, str) and isinstance(desc, str) and isinstance(params, dict)):
            raise ValueError(f"Invalid shorthand tool definition: {t}")

        normalized.append({
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": params
            }
        })

    return normalized


def transform_tc(data: Any) -> Any:
    """
    If data is a dict containing a 'name' key whose value is a string,
    wrap it in {'type': 'function', 'function': data}; otherwise return data unchanged.
    """
    if isinstance(data, dict) and "name" in data and isinstance(data["name"], str):
        return {"type": "function", "function": data}
    return data

