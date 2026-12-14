import os
import time
import asyncio
import ast
import json
import re
import hashlib
import instructor
from litellm import acompletion as _litellm_acompletion
from dotenv import load_dotenv
from contextvars import ContextVar
from gads.core.tracing import traceparent
from gads.core.infra_signals import UNLOAD_SIGNS
from typing import Optional, Dict, Any

# Load environment variables from .env
load_dotenv()

LITELLM_BASE_URL = os.getenv("LITELLM_BASE_URL", "http://localhost:4000/v1")
LITELLM_MASTER_KEY = os.getenv("LITELLM_MASTER_KEY", "sk-1234")

# Global context for trace propagation (project_id, task_id, workflow_id)
# Value should be a Dict[str, Any]
trace_context: ContextVar[Optional[Dict[str, Any]]] = ContextVar("trace_context", default=None)


class CodeGenerationError(RuntimeError):
    """Raw code mode produced no usable program.

    Distinct from a code *execution* failure: nothing ran, because nothing that
    parses as Python was generated. Carries the channel sizes and whether the
    generation hit the token budget so the executor can turn it into actionable
    retry feedback instead of a misleading SyntaxError.
    """

    def __init__(self, message, content_chars=0, reasoning_chars=0, truncated=False):
        super().__init__(message)
        self.content_chars = content_chars
        self.reasoning_chars = reasoning_chars
        self.truncated = truncated

class LocalModelUnloaded(RuntimeError):
    """LM Studio holds no model: it ejected local_model mid-run. Infrastructure, not a step
    failure. Callers wait with `await_local_model()` outside any per-call timeout and retry
    the same call, spending no attempt (executor Coder loop, BaseAgent.run)."""


class LocalModelUnavailable(RuntimeError):
    """local_model did not come back within GADS_LOCAL_MODEL_WAIT_S, kept being ejected, or a
    different model came back. Halts the run; the scorecard marks it void (not model evidence)."""


# A mid-stream ejection surfaces as a dropped connection without that text (16:06, run
# ee6eba66: MidStreamFallbackError/APIConnectionError); for these, ask LM Studio.
_CONNECTION_ERRORS = ("APIConnectionError", "MidStreamFallbackError", "ServiceUnavailableError",
                      "InternalServerError")


def _exc_chain(exc: BaseException):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def _unload_text(exc: BaseException) -> bool:
    return any(s in str(e).lower() for e in _exc_chain(exc) for s in UNLOAD_SIGNS)


async def _raise_if_unloaded(model: str, exc: BaseException) -> None:
    """Re-raise a local call's failure as LocalModelUnloaded when LM Studio has ejected the
    model. Everything else (timeouts, bad output, a genuine 400) passes through untouched."""
    if "local_model" not in (model or "") or isinstance(exc, (CodeGenerationError, LocalModelUnloaded)):
        return
    if _unload_text(exc):
        raise LocalModelUnloaded(f"LM Studio ejected local_model: {str(exc)[:300]}") from exc
    if any(type(e).__name__ in _CONNECTION_ERRORS for e in _exc_chain(exc)):
        from gads.core.registry import loaded_local_models
        if await asyncio.to_thread(loaded_local_models) == []:
            raise LocalModelUnloaded(f"LM Studio ejected local_model mid-call: {str(exc)[:300]}") from exc


def _expected_engine() -> Optional[str]:
    """The weights this run started on (engine_id stamped at launch, minus the @tag)."""
    eid = str((trace_context.get() or {}).get("engine_id") or "")
    name = eid.split("@")[0]
    return name if name and name != "unknown" else None


async def await_local_model(reason: str = "") -> str:
    """Wait for LM Studio to serve local_model again; return its id. Polls the loaded list
    every GADS_LOCAL_MODEL_POLL_S (30 s) up to GADS_LOCAL_MODEL_WAIT_S (900 s). Raises
    LocalModelUnavailable on timeout, or at once if a different model comes back: the run
    must not continue on other weights under the engine stamp it started with."""
    from gads.core.registry import loaded_local_models
    wait_s = float(os.getenv("GADS_LOCAL_MODEL_WAIT_S", "900"))
    poll_s = max(1.0, float(os.getenv("GADS_LOCAL_MODEL_POLL_S", "30")))
    expected = _expected_engine()
    print(f"  [LLM] ⏸ local_model was ejected by LM Studio{f' ({reason})' if reason else ''}; "
          f"waiting up to {wait_s:.0f}s for it to be loaded again"
          f"{f' (expecting {expected})' if expected else ''}...", flush=True)
    deadline = time.monotonic() + wait_s
    while True:
        loaded = await asyncio.to_thread(loaded_local_models)
        if loaded and len(loaded) == 1:
            if expected and loaded[0] != expected:
                raise LocalModelUnavailable(
                    f"a different model came back ({loaded[0]}); the run started on {expected}")
            print(f"  [LLM] ▶ local_model is back ({loaded[0]}); retrying the call.", flush=True)
            return loaded[0]
        # None = LM Studio/proxy unreachable, [] = none loaded, >1 = alias ambiguous
        # (operator mid-swap): all mean keep waiting.
        if time.monotonic() >= deadline:
            raise LocalModelUnavailable(
                f"no model was loaded again within {wait_s:.0f}s (last seen: {loaded!r})")
        await asyncio.sleep(poll_s)


# Recoveries allowed per call site before an ejecting LM Studio counts as unavailable.
MAX_LOCAL_MODEL_RECOVERIES = 3

async def acompletion(*args, **kwargs):
    """LiteLLM's acompletion, with `sdk_max_retries` mapped to the OpenAI SDK's own
    `max_retries`. The indirection exists because instructor consumes `max_retries` for its
    own validation retries, so the SDK's cannot be set through it by that name. LiteLLM's
    default is 2 SDK retries (DEFAULT_MAX_RETRIES): a local call that timed out was sent three
    times, while LM Studio kept generating each abandoned request (run 9e8a4c89: three complete
    Synthesizer reports discarded, 32 min per call)."""
    if "sdk_max_retries" in kwargs:
        kwargs["max_retries"] = kwargs.pop("sdk_max_retries")
    return await _litellm_acompletion(*args, **kwargs)


def is_timeout(e: BaseException) -> bool:
    """A request that ran out of time (not a bad answer)."""
    for x in (e, getattr(e, "__cause__", None), getattr(e, "__context__", None)):
        if x is not None and ("Timeout" in type(x).__name__ or "timed out" in str(x).lower()):
            return True
    return False


# Configure instructor with LiteLLM async completion
client = instructor.patch(create=acompletion, mode=instructor.Mode.JSON_SCHEMA)

def _tier_of(model: str) -> Optional[str]:
    """Reverse-lookup the capability tier of a model name (T4 for local_model)."""
    try:
        from gads.core.registry import TIER_MAPPING
        for tier, models in TIER_MAPPING.items():
            if model in models:
                return tier
    except Exception:
        pass
    return None

async def _account(model: str, resp) -> None:
    """Attribute one completion's tokens/cost to the current task (core/usage.py).

    Best-effort by construction: accounting must never be able to fail a generation, so
    every extraction is guarded and a miss simply means that call goes uncounted.
    """
    try:
        from gads.core import usage as _usage
        u = getattr(resp, "usage", None)
        if u is None:
            return
        hidden = getattr(resp, "_hidden_params", None) or {}
        cost = hidden.get("response_cost")
        await _usage.record_call(model, u, response_cost=cost)
    except Exception:
        pass


async def _account_stream(model: str, usage, cost=None) -> None:
    """Streamed calls carry usage only in the final chunk (and no cost — see usage.py)."""
    try:
        if usage is None:
            return
        from gads.core import usage as _usage
        await _usage.record_call(model, usage, response_cost=cost)
    except Exception:
        pass


def _stream_usage_kwargs(kwargs: dict) -> dict:
    """Ask the proxy to append a usage chunk to a stream.

    Without this a streamed call reports nothing at all — and streaming is how every Coder
    generation runs, so the most token-hungry calls in the system would be the ones missing
    from the accounting.
    """
    out = dict(kwargs)
    opts = dict(out.get("stream_options") or {})
    opts["include_usage"] = True
    out["stream_options"] = opts
    return out


async def _client_accounted(model: str, **call_kwargs):
    """`client(...)` (instructor) returns the parsed Pydantic object, not the completion, so
    usage has to come off the raw response instructor attaches to it."""
    result = await client(model=model, **call_kwargs)
    try:
        raw = getattr(result, "_raw_response", None)
        if raw is not None:
            await _account(model, raw)
    except Exception:
        pass
    return result


def _chunk_usage(chunk, current):
    """Pick the usage object out of a stream chunk, keeping the last one seen."""
    u = getattr(chunk, "usage", None)
    return u if u is not None else current


def _prepare_llm_kwargs(model: str, messages: list, kwargs: dict):
    """Shared setup for every LiteLLM call: provider/base_url/api_key, token
    budget, trace-metadata injection, timeouts, and local-model hardening.
    Mutates `kwargs` in place; returns the metadata dict (or None) so callers
    can relabel `completion_path` on repair/fallback sub-calls."""
    # CRITICAL: We pass custom_llm_provider="openai" to allow raw model names (like 'local_model')
    # without requiring a prefix that confuses the proxy server.
    if "custom_llm_provider" not in kwargs:
        kwargs["custom_llm_provider"] = "openai"

    if "base_url" not in kwargs:
        kwargs["base_url"] = LITELLM_BASE_URL
    if "api_key" not in kwargs:
        kwargs["api_key"] = LITELLM_MASTER_KEY
    if "max_tokens" not in kwargs:
        kwargs["max_tokens"] = 8192

    # BYOK (HOSTED-2a): in a tester's run, the provider key for THIS model goes in the request
    # body, where the proxy uses it instead of its own. kwargs["api_key"] above stays the
    # proxy's virtual key. Raises (fail closed) if the run holds no key for this model.
    from gads.core import credentials
    _provider_key = credentials.provider_key_for(model)
    if _provider_key is not None:
        kwargs.setdefault("extra_body", {})
        kwargs["extra_body"]["api_key"] = _provider_key

    # Inject observability metadata from global context
    ctx = trace_context.get()
    meta = None
    # Hosted: fail closed. Only a call inside a run whose trace is exported may be logged
    # with content (approach_docs/044); locally nothing changes.
    from gads.core import tracing as _tracing
    _no_log = (not _tracing.exports_everything()) and not (ctx and ctx.get("export"))
    if ctx:
        # Hash of the rendered messages: makes "cloud success vs local failure on
        # the same prompt" an exact join instead of fuzzy matching (plan 010).
        messages_hash = hashlib.sha256(
            json.dumps(messages, sort_keys=True, default=str).encode()
        ).hexdigest()[:16]
        # The proxy's OTel callback records these on its `litellm_request` span under
        # `metadata.requester_metadata` (core/tracing.py); the span itself nests under the
        # current stage via the traceparent header below.
        meta = {
            "project_id": str(ctx.get("project_id")) if ctx.get("project_id") else None,
            "agent_name": ctx.get("agent_name"),
            "task_id": str(ctx.get("task_id")) if ctx.get("task_id") else None,
            "stage": ctx.get("stage"),
            "attempt": ctx.get("attempt"),
            "escalation_count": ctx.get("escalation_count"),
            "model_tier": _tier_of(model),
            "prompt_version": ctx.get("prompt_version"),
            # Which local weights served this generation. Without it, every
            # `local_model` trace is indistinguishable from every other, across
            # model swaps (see registry.resolve_served_model).
            "engine_id": ctx.get("engine_id"),
            "completion_path": "first_shot",
            "messages_hash": messages_hash,
            # Retention and deletion of hosted traces target one owner (approach_docs/044).
            "owner_id": ctx.get("owner_id") or None,
        }
        meta = {k: v for k, v in meta.items() if v is not None}

        if "extra_body" not in kwargs:
            kwargs["extra_body"] = {}

        kwargs["extra_body"]["metadata"] = meta

        if "extra_headers" not in kwargs:
            kwargs["extra_headers"] = {}

        _traceparent = traceparent(ctx.get("trace_id"), ctx.get("parent_span_id"))
        if _traceparent and not _no_log:
            kwargs["extra_headers"]["traceparent"] = _traceparent

        print(f"  [LLM] Injecting Trace Metadata (Headers + Body): {ctx.get('project_id')}", flush=True)

    if _no_log:
        # Hosted, not an exported run: the proxy must not record this call's messages
        # (`no-log`, verified on LiteLLM 1.105 in the 044 spikes). Its content-free timing
        # spans still exist; without a traceparent they carry a random trace id, so they
        # cannot be tied to this run (the retention job removes such orphans).
        kwargs.setdefault("extra_body", {})["no-log"] = True

    # Set a robust default timeout if none specified
    if "timeout" not in kwargs:
        kwargs["timeout"] = 60.0
    # A caller may give a long local generation more time (the Synthesizer writes a whole
    # report at ~6 tokens/s); only ever more than the local floor below, never less.
    local_timeout = kwargs.pop("local_timeout", None)

    # LOCAL MODEL HARDENING:
    # 1. Increase repetition penalty to prevent infinite loops (like standard_deviation repetition).
    # 2. Use a smaller max_tokens for safety.
    # 3. Override timeout: local models are slow (planning tasks can take 3+ minutes).
    if model == "local_model":
        if "extra_body" not in kwargs: kwargs["extra_body"] = {}
        kwargs["extra_body"].update({
            "repetition_penalty": 1.1,
            "temperature": 0.1 # Stricter output for local models
        })
        # 8192, not 4096: the old clamp truncated legitimate long generations
        # (Coder writing a full training step, Planner JSON) mid-string —
        # finish_reason='length' → unparseable JSON → fatal in local mode.
        # Runaway rambling is bounded by repetition_penalty + the 600s timeout.
        kwargs["max_tokens"] = min(kwargs.get("max_tokens", 8192), 8192)
        kwargs["timeout"] = max(600.0, float(local_timeout or 0))  # 60s default kills local planning
        # Never resend a local request: LM Studio does not stop generating when the client
        # disconnects, so a retry queues behind the abandoned generation and is slower still.
        kwargs["sdk_max_retries"] = 0

    return meta


_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)


async def get_code_completion(model: str, messages: list, stream_callback=None, **kwargs) -> str:
    """Raw-code completion; an LM Studio ejection surfaces as LocalModelUnloaded."""
    try:
        return await _get_code_completion(model, messages, stream_callback, **kwargs)
    except Exception as e:
        await _raise_if_unloaded(model, e)
        raise


async def _get_code_completion(model: str, messages: list, stream_callback=None, **kwargs) -> str:
    """Plain-text completion that returns a Python code string (RAW CODE MODE).

    Small local models degenerate when forced to escape an entire script inside
    a JSON string field — observed: gemma-4-12b burning the full 8K budget on a
    single derailed CoderOutput generation, twice in one run. Asking for fenced
    plain code removes the escaping pressure entirely; the caller wraps the
    result into its schema programmatically.
    """
    meta = _prepare_llm_kwargs(model, messages, kwargs)
    if meta is not None:
        meta["completion_path"] = "raw_code"

    # Accumulate BOTH channels: LM Studio routes gemma-style thinking into
    # reasoning_content, and depending on the generation the entire output —
    # code included — can land there while `content` stays empty. The
    # structured path already reads both; this must too.
    full_content = ""
    full_reasoning = ""
    truncated = False  # finish_reason == 'length': budget exhausted mid-generation
    _stream_usage = None
    if stream_callback:
        resp = await acompletion(model=model, messages=messages, stream=True,
                                 **_stream_usage_kwargs(kwargs))
        async for chunk in resp:
            _stream_usage = _chunk_usage(chunk, _stream_usage)
            if not chunk.choices:      # the usage-only final chunk carries no choices
                continue
            if chunk.choices[0].finish_reason == "length":
                truncated = True
            delta = chunk.choices[0].delta
            content = getattr(delta, "content", "") or ""
            reasoning = ""
            if hasattr(delta, "reasoning_content") and delta.reasoning_content:
                reasoning = delta.reasoning_content
            elif hasattr(delta, "provider_specific_fields") and delta.provider_specific_fields:
                reasoning = delta.provider_specific_fields.get("reasoning_content", "") or ""
            full_content += content
            full_reasoning += reasoning
            active = content if content else reasoning
            if active:
                await stream_callback(active)
        await _account_stream(model, _stream_usage)
    else:
        resp = await acompletion(model=model, messages=messages, **kwargs)
        await _account(model, resp)
        truncated = resp.choices[0].finish_reason == "length"
        msg = resp.choices[0].message
        full_content = msg.content or ""
        full_reasoning = getattr(msg, "reasoning_content", "") or ""
        if not full_reasoning:
            psf = getattr(msg, "provider_specific_fields", None) or {}
            full_reasoning = psf.get("reasoning_content", "") or ""

    def _fenced_code(text: str) -> Optional[str]:
        cleaned = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
        fenced = _CODE_FENCE_RE.findall(cleaned)
        if fenced:
            # Largest fenced block is the program; smaller ones are usually examples.
            return max(fenced, key=len).strip() or None
        # Unclosed fence (finish before the closing ```): take everything after
        # the last opening fence.
        m = list(re.finditer(r"```(?:python|py)?\s*\n", cleaned))
        if m:
            return cleaned[m[-1].end():].strip() or None
        return None

    # Prefer whichever channel actually contains a fence — content first, then
    # reasoning (the model sometimes puts its whole answer, code included, in
    # the reasoning channel while content stays empty or prose-only).
    for candidate in (full_content, full_reasoning):
        code = _fenced_code(candidate)
        if code:
            return code
    # No fence anywhere: the model may have followed "code only" literally, in
    # which case the longer channel IS the program. But a reasoning model that
    # never opens a fence usually leaked its deliberation instead — and returning
    # chain-of-thought prose as a program produces a SyntaxError the model cannot
    # act on ("unterminated string literal at line n"), burning every retry on a
    # false diagnosis. Only accept unfenced text that actually parses as Python.
    unfenced = max(
        (re.sub(r'<think>.*?</think>', '', t, flags=re.DOTALL).strip() for t in (full_content, full_reasoning)),
        key=len
    )
    if unfenced:
        try:
            ast.parse(unfenced)
            return unfenced
        except SyntaxError:
            pass  # deliberation prose, not a program — fall through to the raise
    # Never return a non-program: empty code "succeeds" in the sandbox and fails
    # only at the metrics probe, and prose fails with a misleading syntax error.
    # Both are far more confusing than an explicit, actionable error here.
    raise CodeGenerationError(
        "Model emitted no ```python code block; its output was deliberation prose, "
        "not a program." + (" The generation was cut off at the token budget." if truncated else ""),
        content_chars=len(full_content),
        reasoning_chars=len(full_reasoning),
        truncated=truncated,
    )


STREAM_REPAIR_PROMPT = (
    "Your previous response was malformed. Please return ONLY a valid JSON object matching "
    "the required schema. Ensure you do not include any conversational text or markdown formatting."
)


def stream_repair_messages(messages: list, full_content: str) -> list:
    """Messages for the one repair call after a streamed answer held no usable JSON.

    A non-empty answer is sent back as the assistant turn with a request to fix it. An
    empty one (a reasoning model that spent its budget thinking, or a dropped stream) is
    not: providers refuse an empty assistant message (Kimi: 400 "the message at position 2
    with role 'assistant' must not be empty", run 742b3f6c), which turned a retryable
    empty answer into a hard failure. Then the original request is simply asked again.
    """
    repair = list(messages)
    if (full_content or "").strip():
        repair.append({"role": "assistant", "content": full_content})
        repair.append({"role": "user", "content": STREAM_REPAIR_PROMPT})
    else:
        print("  [LLM] Streamed answer was empty; repeating the request without an assistant turn.", flush=True)
    return repair


async def get_structured_completion(model: str, response_model, messages: list, stream_callback=None, **kwargs):
    """Structured completion; an LM Studio ejection surfaces as LocalModelUnloaded."""
    try:
        return await _get_structured_completion(model, response_model, messages, stream_callback, **kwargs)
    except Exception as e:
        await _raise_if_unloaded(model, e)
        raise


async def _get_structured_completion(model: str, response_model, messages: list, stream_callback=None, **kwargs):
    """
    Wrapper around litellm to get validated Pydantic objects.
    Supports streaming reasoning tokens to a callback, stripping <think> tags,
    and automatic repair via `instructor` if manual extraction fails.
    Injects trace metadata + a W3C traceparent from trace_context for observability.
    """
    meta = _prepare_llm_kwargs(model, messages, kwargs)

    def _mark_path(path: str):
        # Label repair/fallback sub-calls so first-shot and repaired completions
        # are distinguishable in the trace. `meta` is the same dict referenced by
        # kwargs["extra_body"]; LiteLLM serializes it at call time.
        if meta is not None:
            meta["completion_path"] = path

    if stream_callback:
        print(f"  [LLM] Streaming enabled for {model}...", flush=True)
        try:
            resp = await acompletion(
                model=model,
                messages=messages,
                stream=True,
                **_stream_usage_kwargs(kwargs)
            )
            
            full_content = ""
            full_reasoning = ""
            _stream_usage = None
            
            async for chunk in resp:
                _stream_usage = _chunk_usage(chunk, _stream_usage)
                if not chunk.choices:      # usage-only final chunk
                    continue
                delta = chunk.choices[0].delta
                content = getattr(delta, "content", "") or ""
                
                reasoning = ""
                if hasattr(delta, "reasoning_content") and delta.reasoning_content:
                    reasoning = delta.reasoning_content
                elif hasattr(delta, "provider_specific_fields") and delta.provider_specific_fields:
                    reasoning = delta.provider_specific_fields.get("reasoning_content", "")
                
                full_content += content
                full_reasoning += reasoning
                
                active_token = reasoning if reasoning else content
                if active_token:
                    await stream_callback(active_token)

            await _account_stream(model, _stream_usage)

            cleaned_text = re.sub(r'<think>.*?</think>', '', full_content, flags=re.DOTALL)
            
            # Find all JSON-like blocks and try them from largest to smallest
            json_blocks = re.findall(r'\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}', cleaned_text, re.DOTALL)
            if not json_blocks:
                # Fallback to simple greedy regex
                json_match = re.search(r'(\{.*\})', cleaned_text, re.DOTALL)
                json_blocks = [json_match.group(0)] if json_match else []

            for block in sorted(json_blocks, key=len, reverse=True):
                try:
                    data = json.loads(block)
                    return response_model(**data)
                except Exception:
                    continue

            # Partial JSON recovery: scan backwards for last complete key-value pair
            m_start = re.search(r'\{', cleaned_text)
            if m_start:
                raw_partial = cleaned_text[m_start.start():]
                for i in range(len(raw_partial) - 1, max(0, len(raw_partial) - 512), -1):
                    if raw_partial[i] in (',', '{'):
                        try:
                            data = json.loads(raw_partial[:i] + '}')
                            result = response_model(**data)
                            print(f"  [LLM] Streaming partial JSON recovery succeeded.", flush=True)
                            return result
                        except Exception:
                            continue

            print(f"  [LLM] No valid JSON found in {len(json_blocks)} candidate blocks. Attempting Instructor repair.", flush=True)
            
            repair_messages = stream_repair_messages(messages, full_content)

            try:
                _mark_path("stream_repair")
                return await _client_accounted(
                    model,
                    response_model=response_model,
                    messages=repair_messages,
                    max_retries=1,
                    **kwargs
                )
            except Exception as e:
                # Add raw completion to the error for visibility in the Task log
                raise ValueError(f"JSON Parsing Error: {str(e)}\nRaw Output: {full_content[:500]}...")
            
        except Exception as e:
            print(f"  [LLM] Streaming failed: {e}", flush=True)
            raise e
            
    try:
        return await _client_accounted(
            model,
            response_model=response_model,
            messages=messages,
            max_retries=0, 
            **kwargs
        )
    except Exception as e:
        if model == "local_model" and is_timeout(e):
            # Out of time is not a malformed answer: the manual extraction below would ask
            # for the same long generation again and run out of time again.
            print(f"  [LLM] {model} timed out after {kwargs.get('timeout')}s; not retrying.", flush=True)
            raise
        print(f"  [LLM] Instructor parsing failed. Attempting robust manual extraction for {model}...", flush=True)

        # Partial JSON recovery: when max_tokens truncates mid-field, scan backwards for
        # the last complete key-value pair and close the JSON object there.
        try:
            cause = getattr(e, '__cause__', None) or getattr(e, '__context__', None)
            last_comp = getattr(cause, 'last_completion', None) or getattr(e, 'last_completion', None)
            if last_comp:
                raw = getattr(last_comp.choices[0].message, 'content', '') or ''
                raw = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL)
                m = re.search(r'\{', raw)
                if m:
                    raw = raw[m.start():]
                    for i in range(len(raw) - 1, max(0, len(raw) - 512), -1):
                        if raw[i] in (',', '{'):
                            try:
                                data = json.loads(raw[:i] + '}')
                                result = response_model(**data)
                                print(f"  [LLM] Partial JSON recovery succeeded.", flush=True)
                                return result
                            except Exception:
                                continue
        except Exception as recovery_ex:
            print(f"  [LLM] Partial JSON recovery failed: {recovery_ex}", flush=True)

        fallback_messages = list(messages)
        schema_str = json.dumps(response_model.model_json_schema())
        fallback_messages.append({
            "role": "user",
            "content": f"CRITICAL INSTRUCTION: Return ONLY a raw JSON object conforming EXACTLY to this schema:\n{schema_str}\n\nDo NOT include any <think> tags, reasoning blocks, or markdown formatting."
        })

        try:
            _mark_path("manual_fallback")
            raw_resp = await acompletion(
                model=model,
                messages=fallback_messages,
                **kwargs
            )
            await _account(model, raw_resp)
            
            msg = raw_resp.choices[0].message
            content = getattr(msg, "content", "") or ""
            reasoning = ""
            
            if hasattr(msg, "reasoning_content") and msg.reasoning_content:
                reasoning = msg.reasoning_content
            elif hasattr(msg, "provider_specific_fields") and msg.provider_specific_fields:
                reasoning = msg.provider_specific_fields.get("reasoning_content", "")
                
            text = content if content.strip() else reasoning
            text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
            
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if json_match:
                text = json_match.group(0)
                
            data = json.loads(text)
            return response_model(**data)
        except Exception as fallback_error:
            print(f"  [LLM] Fallback extraction failed: {fallback_error}", flush=True)
            raise e
