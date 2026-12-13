"""Regression: a slow local Synthesizer does not halt a finished run. No LLM, no DB.

1. A local call that times out is sent ONCE (LiteLLM's default resends it twice, and LM Studio
   keeps generating each abandoned request), through both the plain and the instructor path,
   against a local mock server that never answers in time.
2. local_timeout raises the local floor (never lowers it), and is never passed to a cloud call.
3. get_structured_completion does not run the manual-extraction fallback after a timeout.
4. server.py: the Synthesizer call carries SYNTH_LOCAL_TIMEOUT_S; on exhaustion it reports
   without prose instead of raising; the Synthesizer is advisory for the dial outcome and the
   stage status. (Source checks: the workflow is one function that needs the full stack.)
"""
import asyncio
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, "src")
from pydantic import BaseModel  # noqa: E402

from gads.core import llm  # noqa: E402

failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{('  — ' + str(detail)) if detail and not ok else ''}")
    if not ok:
        failures.append(label)


hits = []


class Slow(BaseHTTPRequestHandler):
    def do_POST(self):
        hits.append(time.time())
        time.sleep(2.5)
        try:
            self.send_response(500)
            self.end_headers()
        except Exception:
            pass

    def log_message(self, *a):
        pass


srv = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
threading.Thread(target=srv.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{srv.server_address[1]}/v1"
MSG = [{"role": "user", "content": "hi"}]


class O(BaseModel):
    x: int


async def count(coro):
    hits.clear()
    err = None
    try:
        await coro
    except Exception as e:  # noqa: BLE001
        err = e
    await asyncio.sleep(0.3)
    return len(hits), err

print("1. a timed-out local request is sent once")
n, e = asyncio.run(count(llm.acompletion(model="m", custom_llm_provider="openai", api_base=BASE,
                                         api_key="x", messages=MSG, timeout=1)))
check("LiteLLM default resends (the bug this guards against)", n == 3, n)
n, e = asyncio.run(count(llm.acompletion(model="m", custom_llm_provider="openai", api_base=BASE,
                                         api_key="x", messages=MSG, timeout=1, sdk_max_retries=0)))
check("sdk_max_retries=0: one request", n == 1, n)
check("is_timeout recognises it", e is not None and llm.is_timeout(e), e)
n, e = asyncio.run(count(llm.client(model="m", response_model=O, max_retries=0, custom_llm_provider="openai",
                                    api_base=BASE, api_key="x", messages=MSG, timeout=1, sdk_max_retries=0)))
check("instructor path: one request, timeout seen through its wrapper", n == 1 and llm.is_timeout(e), (n, e))
check("a parse error is not a timeout", not llm.is_timeout(ValueError("bad json")))

print("2. kwargs")
k = {"local_timeout": 1800.0}
llm._prepare_llm_kwargs("local_model", MSG, k)
check("local: timeout raised to local_timeout, SDK retries off",
      k["timeout"] == 1800.0 and k["sdk_max_retries"] == 0 and "local_timeout" not in k, k)
k = {"local_timeout": 30.0}
llm._prepare_llm_kwargs("local_model", MSG, k)
check("local_timeout never lowers the 600 s floor", k["timeout"] == 600.0, k["timeout"])
k = {"local_timeout": 1800.0, "timeout": 300.0}
llm._prepare_llm_kwargs("gemini-4-hydrogen", MSG, k)
check("cloud: local_timeout dropped, timeout and SDK retries untouched",
      k["timeout"] == 300.0 and "local_timeout" not in k and "sdk_max_retries" not in k, k)

print("3. no manual-extraction fallback after a timeout")
orig_prep = llm._prepare_llm_kwargs


def prep_to_mock(model, messages, kwargs):
    meta = orig_prep(model, messages, kwargs)
    kwargs.update(base_url=BASE, timeout=1)
    return meta


llm._prepare_llm_kwargs = prep_to_mock
n, e = asyncio.run(count(llm.get_structured_completion(model="local_model", response_model=O, messages=MSG)))
llm._prepare_llm_kwargs = orig_prep
check("one request in total, timeout raised", n == 1 and e is not None and llm.is_timeout(e), (n, e))

print("4. server wiring (source)")
src = open("src/gads/core/server.py").read()
check("Synthesizer call passes local_timeout=SYNTH_LOCAL_TIMEOUT_S",
      "), local_timeout=SYNTH_LOCAL_TIMEOUT_S)" in src and re.search(r"SYNTH_LOCAL_TIMEOUT_S = 1[0-9]{3}", src))
blk = src[src.index("_tried_synthesizer_model.add(synthesizer_model)"):]
blk = blk[:blk.index("# Generate distilled markdown preview")]
check("exhaustion reports without prose instead of raising",
      "raise" not in blk and "SYNTHESIS_UNAVAILABLE_PREFIX" in blk and "synthesis_failed = _why" in blk, blk[:300])
check("Synthesizer advisory for the dial outcome",
      '_advisory_agents = ("CompletenessVerifier", "Synthesizer")' in src)
check("Synthesizer advisory for the stage status",
      'notin_(("CompletenessVerifier", "Synthesizer"))' in src)
check("dial row records synthesis_failed", '"synthesis_failed": synthesis_failed' in src)
from gads.eval import rubrics  # noqa: E402
check("[NO NARRATIVE] is not a terminal-state marker",
      "[NO NARRATIVE]" not in open(rubrics.__file__).read())

srv.shutdown()
print()
if failures:
    print(f"{len(failures)} FAILED: {failures}")
    sys.exit(1)
print("All synthesis-resilience checks passed.")
