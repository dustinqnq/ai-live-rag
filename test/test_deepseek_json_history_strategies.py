"""Direct, live DeepSeek tests for JSON output across real serial history.

This diagnostic intentionally does not call the local ``/answer`` endpoint.
It loads the real automotive cache and renders the production automotive
system prompt, then sends the request to DeepSeek through ``UnifiedClient``.
From round two onward the request contains the messages returned by the
previous round; no answers are pre-written or concatenated into fake history.

Run explicitly because the test uses the configured live DeepSeek credentials::

    conda run -n ai-live python test/test_deepseek_json_history_strategies.py --repeat 3
    RUN_DEEPSEEK_LIVE=1 pytest -q test/test_deepseek_json_history_strategies.py
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.llm_gateway.memory_manager import MemoryManager
from common.llm_gateway.unified_client import MODEL_VENDOR_MAP, UnifiedClient, normalize_model_name


SCOPE_ID = os.getenv("DEEPSEEK_TEST_SCOPE_ID", "846454d2-8413-11f1-b359-0242ac110003")
CACHE_ROOT = PROJECT_ROOT / ".cache"
RESPONSE_FORMAT = {"type": "json_object"}

# These are deliberately sent one at a time.  Each subsequent call receives
# the actual assistant content captured from the preceding DeepSeek call.
HISTORY_QUESTIONS = (
    "瑞虎8现在有哪些版本？",
    "指导价大概多少？",
    "最近有什么优惠？",
    "置换补贴能和优惠一起用吗？",
)
FINAL_QUESTION = "那首付和月供怎么安排？"


@dataclass
class DirectCall:
    strategy: str
    round_number: int
    question: str
    request_messages: List[Dict[str, str]]
    raw_content: str
    parsed: Any
    ok: bool
    parse_error: str
    elapsed_ms: float
    system_prompt_chars: int
    system_prompt_sha256: str


def _message_content(response: Dict[str, Any]) -> str:
    choices = response.get("choices") if isinstance(response, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    message = choices[0].get("message")
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(item.get("text") or item.get("content") or "")
            if isinstance(item, dict)
            else str(item)
            for item in content
        )
    return "" if content is None else str(content)


def _json_object_status(raw_content: str) -> Tuple[bool, Any, str]:
    """Strictly judge the provider content; do not repair or extract fences."""
    if not raw_content:
        return False, None, "empty response content"
    try:
        parsed = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        return False, None, f"JSONDecodeError: {exc.msg} (line {exc.lineno}, column {exc.colno})"
    if not isinstance(parsed, dict):
        return False, parsed, f"decoded {type(parsed).__name__}, expected object"
    return True, parsed, ""


def _plain_text_from_real_response(raw_content: str) -> str:
    """Turn the actual previous response into the problematic plain-text history."""
    ok, parsed, _ = _json_object_status(raw_content)
    if ok:
        for field in ("reply_content", "reply", "answer"):
            value = parsed.get(field)
            if isinstance(value, str) and value.strip():
                return value
    # This fallback is still the exact provider output, never a prewritten answer.
    return raw_content


def _cache_dir() -> Path:
    cache_dir = CACHE_ROOT / SCOPE_ID
    required = ("industry.json", "original_params.json", "compressed.json")
    missing = [name for name in required if not (cache_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"Real automotive cache is incomplete: {cache_dir}; missing={missing}")
    return cache_dir


async def _direct_deepseek_call(
    *,
    model: str,
    system_prompt: str,
    question: str,
    history: Sequence[Dict[str, str]],
) -> Tuple[str, List[Dict[str, str]], float]:
    """Build and send one actual DeepSeek request.

    The first round uses ``user_prompt`` only.  Starting with round two,
    ``conversation_messages`` is the complete serial history plus the current
    user turn, exactly as it is sent to the provider.
    """
    request_messages = [*map(dict, history), {"role": "user", "content": question}]
    client = UnifiedClient()
    memory = MemoryManager(system_prompt=system_prompt, stateful=False)
    started = time.perf_counter()
    if history:
        response = await client.send_prompt(
            memory_manager=memory,
            user_prompt=None,
            conversation_messages=request_messages,
            model=model,
            temperature=0.7,
            top_p=0.9,
            max_tokens=200,
            response_format=RESPONSE_FORMAT,
            stream=False,
            request_timeout_seconds=180,
        )
    else:
        # A single-turn call has no messages history.  The returned assistant
        # message is captured and appended before the next round begins.
        response = await client.send_prompt(
            memory_manager=memory,
            user_prompt=question,
            conversation_messages=None,
            model=model,
            temperature=0.7,
            top_p=0.9,
            max_tokens=200,
            response_format=RESPONSE_FORMAT,
            stream=False,
            request_timeout_seconds=180,
        )
    return _message_content(response), request_messages, round((time.perf_counter() - started) * 1000.0, 2)


async def _direct_deepseek_messages(
    *,
    model: str,
    system_prompt: str,
    messages: Sequence[Dict[str, str]],
) -> Tuple[str, float]:
    """Send an already-complete messages payload, used for assistant prefill."""
    client = UnifiedClient()
    started = time.perf_counter()
    response = await client.send_prompt(
        memory_manager=MemoryManager(system_prompt=system_prompt, stateful=False),
        user_prompt=None,
        conversation_messages=[dict(message) for message in messages],
        model=model,
        temperature=0.7,
        top_p=0.9,
        max_tokens=200,
        response_format=RESPONSE_FORMAT,
        stream=False,
        request_timeout_seconds=180,
    )
    return _message_content(response), round((time.perf_counter() - started) * 1000.0, 2)


async def _run_serial_history(
    *,
    model: str,
    system_prompt: str,
    strategy: str,
) -> Tuple[List[Dict[str, str]], List[DirectCall]]:
    history: List[Dict[str, str]] = []
    calls: List[DirectCall] = []
    for round_number, question in enumerate(HISTORY_QUESTIONS, start=1):
        raw_content, request_messages, elapsed_ms = await _direct_deepseek_call(
            model=model,
            system_prompt=system_prompt,
            question=question,
            history=history,
        )
        ok, parsed, parse_error = _json_object_status(raw_content)
        calls.append(
            DirectCall(
                strategy=strategy,
                round_number=round_number,
                question=question,
                request_messages=request_messages,
                raw_content=raw_content,
                parsed=parsed,
                ok=ok,
                parse_error=parse_error,
                elapsed_ms=elapsed_ms,
                system_prompt_chars=len(system_prompt),
                system_prompt_sha256=hashlib.sha256(system_prompt.encode("utf-8")).hexdigest(),
            )
        )
        assistant_content = raw_content if strategy == "json_history" else _plain_text_from_real_response(raw_content)
        if strategy == "text_history" and _json_object_status(assistant_content)[0]:
            raise RuntimeError(
                "The live response has no plain-text answer field (reply_content/reply/answer); "
                "refusing to mislabel JSON as the text-history branch"
            )
        history = [*request_messages, {"role": "assistant", "content": assistant_content}]
    return history, calls


def build_prefill_messages(history: Sequence[Dict[str, str]], final_question: str) -> List[Dict[str, str]]:
    return [*map(dict, history), {"role": "user", "content": final_question}, {"role": "assistant", "content": "{"}]


def build_system_reframed_prompt(production_system_prompt: str, text_history: Sequence[Dict[str, str]]) -> str:
    history_json = json.dumps(list(text_history), ensure_ascii=False, separators=(",", ":"))
    return (
        f"{production_system_prompt}\n\n"
        "以下是当前用户消息之前的四轮真实对话，仅用于理解本轮问题；"
        "它们不是待续写的 assistant 输出：\n"
        f"{history_json}\n"
        "请基于以上上下文回答接下来的最后一条 user 消息，并严格遵守原 system prompt 的 JSON 输出约束。"
    )


async def _capture_real_automotive_system_prompt(*, model: str, cache_dir: Path) -> str:
    """Render the production automotive prompt from the real cache.

    ``AnswerAgent`` is used only as the production prompt/input renderer.  Its
    outbound main-model call is replaced locally, so no answer endpoint is
    involved and no model response is used as test history.
    """
    from common.service import unified_reply_service
    from industries.automotive.agents.AnswerAgent import AnswerAgent

    captured: List[str] = []

    async def capture_main_send(*, request_template: Dict[str, Any], system_prompt: str, **_: Any):
        captured.append(system_prompt)
        stub = json.dumps({"class": "B", "type": "ans_context", "intent": "价格咨询", "reply_content": "", "location": "", "need_rewrite": 2}, ensure_ascii=False)
        return ({"model": request_template["model"], "choices": [{"message": {"role": "assistant", "content": stub}, "finish_reason": "stop"}], "usage": {}}, {"secondary_started": False, "winner": "test_capture", "elapsed_ms": 0.0})

    agent = AnswerAgent(model=model, cache_root=str(CACHE_ROOT))
    with patch.object(unified_reply_service, "_send_main_llm_with_hedged_retry", new=capture_main_send):
        await agent.run_async(question=HISTORY_QUESTIONS[0], messages=None, data_id=SCOPE_ID)
    if len(captured) != 1 or not captured[0].strip():
        raise RuntimeError(f"Could not render real automotive system prompt, captured={len(captured)}")
    return captured[0]


async def _run_final_call(*, model: str, strategy: str, system_prompt: str, history: Sequence[Dict[str, str]]) -> DirectCall:
    raw_content, request_messages, elapsed_ms = await _direct_deepseek_call(
        model=model,
        system_prompt=system_prompt,
        question=FINAL_QUESTION,
        history=history,
    )
    ok, parsed, parse_error = _json_object_status(raw_content)
    return DirectCall(
        strategy=strategy,
        round_number=5,
        question=FINAL_QUESTION,
        request_messages=request_messages,
        raw_content=raw_content,
        parsed=parsed,
        ok=ok,
        parse_error=parse_error,
        elapsed_ms=elapsed_ms,
        system_prompt_chars=len(system_prompt),
        system_prompt_sha256=hashlib.sha256(system_prompt.encode("utf-8")).hexdigest(),
    )


async def run_trial(*, model: str, trial: int, production_system_prompt: str) -> Tuple[List[DirectCall], Dict[str, Any]]:
    text_history, text_rounds = await _run_serial_history(model=model, system_prompt=production_system_prompt, strategy="text_history")
    json_history, json_rounds = await _run_serial_history(model=model, system_prompt=production_system_prompt, strategy="json_history")

    results = [
        await _run_final_call(model=model, strategy="text_history_baseline", system_prompt=production_system_prompt, history=text_history),
        await _run_final_call(model=model, strategy="json_history_control", system_prompt=production_system_prompt, history=json_history),
    ]
    prefill_history = build_prefill_messages(text_history, FINAL_QUESTION)
    # Prefill already contains the fifth user turn and assistant "{"; send it
    # directly so UnifiedClient does not append another user prompt.
    prefill_continuation, elapsed = await _direct_deepseek_messages(
        model=model,
        system_prompt=production_system_prompt,
        messages=prefill_history,
    )
    # OpenAI-compatible prefill APIs return only the continuation after the
    # supplied assistant "{".  Restore that byte solely for strict JSON parse.
    raw = "{" + prefill_continuation if prefill_continuation and not prefill_continuation.startswith("{") else prefill_continuation
    ok, parsed, parse_error = _json_object_status(raw)
    results.append(DirectCall("prefill", 5, FINAL_QUESTION, prefill_history, raw, parsed, ok, parse_error, elapsed, len(production_system_prompt), hashlib.sha256(production_system_prompt.encode("utf-8")).hexdigest()))

    reframed_prompt = build_system_reframed_prompt(production_system_prompt, text_history)
    results.append(await _run_final_call(model=model, strategy="system_reframed", system_prompt=reframed_prompt, history=[]))
    return results, {
        "text_history_rounds": [asdict(call) for call in text_rounds],
        "json_history_rounds": [asdict(call) for call in json_rounds],
        "text_history_assistant_is_json": [_json_object_status(m["content"])[0] for m in text_history if m["role"] == "assistant"],
        "json_history_assistant_is_json": [_json_object_status(m["content"])[0] for m in json_history if m["role"] == "assistant"],
        "production_system_prompt_chars": len(production_system_prompt),
        "production_system_prompt_sha256": hashlib.sha256(production_system_prompt.encode("utf-8")).hexdigest(),
    }


STRATEGIES = ("text_history_baseline", "json_history_control", "prefill", "system_reframed")


async def run_experiment(*, model: str, repeat: int) -> Dict[str, Any]:
    cache_dir = _cache_dir()
    production_system_prompt = await _capture_real_automotive_system_prompt(model=model, cache_dir=cache_dir)
    results: List[DirectCall] = []
    trial_meta: List[Dict[str, Any]] = []
    for trial in range(1, repeat + 1):
        print(f"Starting trial {trial}/{repeat}: direct DeepSeek serial calls", flush=True)
        trial_results, meta = await run_trial(model=model, trial=trial, production_system_prompt=production_system_prompt)
        results.extend(trial_results)
        trial_meta.append(meta)
        for result in trial_results:
            status = "OK" if result.ok else "FAIL"
            print(f"[{status}] trial={trial} strategy={result.strategy} raw={result.raw_content!r}", flush=True)

    summary: Dict[str, Dict[str, Any]] = {}
    for strategy in STRATEGIES:
        items = [result for result in results if result.strategy == strategy]
        success = sum(result.ok for result in items)
        summary[strategy] = {"success": success, "total": len(items), "success_rate": success / len(items) if items else 0.0}
    report = {
        "model": model,
        "scope_id": SCOPE_ID,
        "endpoint": "UnifiedClient -> configured DeepSeek provider (no /answer call)",
        "response_format": RESPONSE_FORMAT,
        "history_questions": list(HISTORY_QUESTIONS),
        "final_question": FINAL_QUESTION,
        "repeat": repeat,
        "summary": summary,
        "trial_meta": trial_meta,
        "results": [asdict(result) for result in results],
    }
    await UnifiedClient.aclose_shared_providers()
    return report


def test_message_strategy_builders() -> None:
    history = [{"role": "user", "content": "第一轮"}, {"role": "assistant", "content": "纯文本回答"}]
    prefill = build_prefill_messages(history, FINAL_QUESTION)
    assert prefill[-2] == {"role": "user", "content": FINAL_QUESTION}
    assert prefill[-1] == {"role": "assistant", "content": "{"}
    base_prompt = "真实汽车 system prompt"
    reframed = build_system_reframed_prompt(base_prompt, history)
    assert reframed.startswith(base_prompt)
    assert json.dumps(history, ensure_ascii=False, separators=(",", ":")) in reframed
    assert "四轮真实对话" in reframed


def test_live_deepseek_json_history_strategies() -> None:
    if os.getenv("RUN_DEEPSEEK_LIVE") != "1":
        return
    model = normalize_model_name(os.getenv("DEEPSEEK_TEST_MODEL", "deepseek-v4-pro"))
    repeat = max(1, int(os.getenv("DEEPSEEK_TEST_REPEAT", "1")))
    report = asyncio.run(run_experiment(model=model, repeat=repeat))
    assert all(report["summary"][strategy]["total"] == repeat for strategy in STRATEGIES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Direct automotive DeepSeek JSON-history experiment")
    parser.add_argument("--model", default="deepseek-v4-pro", choices=sorted(MODEL_VENDOR_MAP))
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--output", default=str(PROJECT_ROOT / "outputs" / "deepseek_json_history_direct_automotive.json"))
    parser.add_argument("--require-stable", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.repeat < 1:
        raise SystemExit("--repeat must be >= 1")
    report = asyncio.run(run_experiment(model=normalize_model_name(args.model), repeat=args.repeat))
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps(report["summary"], ensure_ascii=False), flush=True)
    print(f"REPORT {output_path}", flush=True)
    if args.require_stable:
        failed = [strategy for strategy in ("prefill", "system_reframed") if report["summary"][strategy]["success"] != args.repeat]
        if failed:
            raise SystemExit(f"Unstable JSON output for strategies: {', '.join(failed)}")


if __name__ == "__main__":
    main()
