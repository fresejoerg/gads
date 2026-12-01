"""Regression guard for LM Studio ejecting local_model mid-run, no LLM, no DB.

1. llm._raise_if_unloaded: LM Studio's unload texts, and a dropped connection confirmed by
   an empty loaded list, become LocalModelUnloaded; cloud models, timeouts and genuine
   errors pass through untouched.
2. llm.await_local_model: waits through "none loaded" / "unreachable" / "two loaded", returns
   when the run's model is back, refuses other weights, gives up at the deadline.
3. BaseAgent.run: an ejection costs no failure, the call is retried after the wait; repeated
   ejections end in LocalModelUnavailable. The public completion wrappers raise the typed error.
4. infra_signals.is_local_model_halt: what the scorecard marks void.

The executor's Coder-loop handler is the same pattern (wait outside its wait_for, `continue`
without spending an attempt); it needs a sandbox, so it is not exercised here.

    PYTHONPATH=src uv run python scripts/test_local_model_wait.py
"""
import asyncio
import os
import sys

sys.path.insert(0, "src")
os.environ.setdefault("GADS_DATABASE_URL", "postgresql://unused/unused")  # import-time guard only
os.environ["GADS_DISTILL_CAPTURE"] = "false"
os.environ["GADS_LOCAL_MODEL_POLL_S"] = "1"

from pydantic import BaseModel  # noqa: E402

from gads.core import llm, registry  # noqa: E402
from gads.core.infra_signals import is_local_model_halt, LOCAL_MODEL_HALT  # noqa: E402
from gads.agents.base import BaseAgent  # noqa: E402

failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{('  — ' + str(detail)) if detail and not ok else ''}")
    if not ok:
        failures.append(label)


def run(coro):
    return asyncio.run(coro)


async def outcome(coro):
    try:
        return await coro
    except Exception as e:
        return e


# Stand-in for registry.loaded_local_models (llm imports it lazily, so patching works).
_loaded_seq = []


def _fake_loaded(timeout=10.0, raise_errors=False):
    return _loaded_seq.pop(0) if len(_loaded_seq) > 1 else _loaded_seq[0]


registry.loaded_local_models = _fake_loaded


class APIConnectionError(Exception):
    """Named like litellm's, which is what the detection keys on."""


print("1. _raise_if_unloaded")
for text in ("Error code: 400 - {'error': 'No models loaded. Please load a model'}",
             "OpenAIException - {'error': 'Model is unloaded.'}"):
    r = run(outcome(llm._raise_if_unloaded("local_model", RuntimeError(text))))
    check(f"unload text -> LocalModelUnloaded ({text[-28:]})", isinstance(r, llm.LocalModelUnloaded), r)
wrapped = RuntimeError("instructor retry failed")
wrapped.__cause__ = RuntimeError("No models loaded.")
check("unload text in the cause chain", isinstance(run(outcome(llm._raise_if_unloaded("local_model", wrapped))),
                                                    llm.LocalModelUnloaded))
check("cloud model passes through",
      run(outcome(llm._raise_if_unloaded("claude-sonnet-5.5", RuntimeError("No models loaded")))) is None)
check("timeout passes through", run(outcome(llm._raise_if_unloaded("local_model", asyncio.TimeoutError()))) is None)
check("context overflow passes through", run(outcome(llm._raise_if_unloaded(
    "local_model", RuntimeError("Context size has been exceeded.")))) is None)
_loaded_seq[:] = [[]]
check("dropped connection + none loaded -> unloaded",
      isinstance(run(outcome(llm._raise_if_unloaded("local_model", APIConnectionError("reset")))), llm.LocalModelUnloaded))
_loaded_seq[:] = [["thinkingmachines/inkling-2-mini"]]
check("dropped connection + model still loaded -> passes through",
      run(outcome(llm._raise_if_unloaded("local_model", APIConnectionError("reset")))) is None)
_loaded_seq[:] = [None]
check("dropped connection + LM Studio unreachable -> passes through",
      run(outcome(llm._raise_if_unloaded("local_model", APIConnectionError("reset")))) is None)


async def _code_raises(*a, **k):
    raise RuntimeError("{'error': 'No models loaded.'}")

_orig_code = llm._get_code_completion
llm._get_code_completion = _code_raises
check("get_code_completion raises the typed error",
      isinstance(run(outcome(llm.get_code_completion("local_model", []))), llm.LocalModelUnloaded))
llm._get_code_completion = _orig_code

print("2. await_local_model")
tok = llm.trace_context.set({"engine_id": "thinkingmachines/inkling-2-mini@base"})
_loaded_seq[:] = [[], None, ["a", "b"], ["thinkingmachines/inkling-2-mini"]]
r = run(outcome(llm.await_local_model("test")))
check("waits through none / unreachable / two loaded, returns the run's model",
      r == "thinkingmachines/inkling-2-mini", r)
_loaded_seq[:] = [["google/gemma-4-12b"]]
r = run(outcome(llm.await_local_model("test")))
check("different weights -> LocalModelUnavailable", isinstance(r, llm.LocalModelUnavailable) and "gemma" in str(r), r)
os.environ["GADS_LOCAL_MODEL_WAIT_S"] = "0"
_loaded_seq[:] = [[]]
r = run(outcome(llm.await_local_model("test")))
check("deadline -> LocalModelUnavailable", isinstance(r, llm.LocalModelUnavailable), r)
os.environ["GADS_LOCAL_MODEL_WAIT_S"] = "30"
llm.trace_context.reset(tok)

print("3. BaseAgent.run")


class Out(BaseModel):
    answer: int


class Agent(BaseAgent):
    def __init__(self):
        super().__init__(name="TestAgent", model="local_model", system_prompt="s", output_schema=Out)


calls = {"n": 0}


def _structured(fail_times):
    async def f(**kw):
        calls["n"] += 1
        if calls["n"] <= fail_times:
            raise llm.LocalModelUnloaded("ejected")
        return Out(answer=42)
    return f


_orig_struct = llm.get_structured_completion
_loaded_seq[:] = [["thinkingmachines/inkling-2-mini"]]
calls["n"] = 0
llm.get_structured_completion = _structured(1)
r = run(outcome(Agent().run("hi", system_prompt="s")))
check("one ejection: waits, retries, succeeds", getattr(getattr(r, "content", None), "answer", None) == 42
      and calls["n"] == 2, r)
calls["n"] = 0
llm.get_structured_completion = _structured(99)
r = run(outcome(Agent().run("hi", system_prompt="s")))
check(f"ejected more than {llm.MAX_LOCAL_MODEL_RECOVERIES} times -> LocalModelUnavailable",
      isinstance(r, llm.LocalModelUnavailable) and calls["n"] == llm.MAX_LOCAL_MODEL_RECOVERIES + 1, (r, calls))
llm.get_structured_completion = _orig_struct

print("4. is_local_model_halt")
check("explicit halt reason", is_local_model_halt(f"[HALTED] {LOCAL_MODEL_HALT}: no model was loaded again"))
check("older fatal error with LM Studio's text (runs 50c43a8d, c3eeff17)", is_local_model_halt(
    "[HALTED] Fatal system error: <failed_attempts> ... 'No models loaded. Please load a model'"))
check("other fatal error is not void", not is_local_model_halt("[HALTED] Fatal system error: KeyError: 'x'"))
check("context overflow is not void", not is_local_model_halt(
    "[HALTED] Fatal system error: ... 'Context size has been exceeded.'"))
check("not halted -> not void", not is_local_model_halt("No models loaded"))

print("\n" + "=" * 70)
if failures:
    print(f"{len(failures)} check(s) FAILED: {failures}")
    sys.exit(1)
print("All local-model-wait checks passed.")
