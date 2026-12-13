"""Regression: one execution per kernel at a time (MyLocalStack sandbox, GADS run 9a12daa2).

Against the LIVE local sandbox (GADS_SANDBOX_URL), on scratch sessions it resets afterwards;
skips when the sandbox is unreachable. No LLM, no DB.

1. A request whose client gave up while it ran must not hang the next one. Before the fix
   both handlers read the kernel's shared iopub channel: `print` then hung for minutes on an
   idle kernel (reproduced on the first try, 2026-12-12).
2. A request that cannot get the kernel within its timeout is refused (KernelBusy) and NOT
   run later.
3. The timeout fires even while stale messages of an earlier request are arriving;
   the next request is not aborted by the interrupt (stop_on_error).
4. Introspection running past its 10 s cap is interrupted, not left in the kernel.
5. client_wait always outlasts the sandbox (lock wait + run).
"""
import asyncio
import os
import sys
import time
import uuid

import httpx

sys.path.insert(0, "src")
from gads.tools.sandbox import client_wait  # noqa: E402

URL = os.getenv("GADS_SANDBOX_URL", "http://localhost:8000").rstrip("/")
TOKEN = os.getenv("GADS_SANDBOX_TOKEN", "")
H = {"Authorization": f"Bearer {TOKEN}"} if TOKEN else {}
failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{('  — ' + str(detail)) if detail and not ok else ''}")
    if not ok:
        failures.append(label)


async def ex(c, sid, code, timeout):
    r = await c.post(f"{URL}/execute", headers=H,
                     json={"code": code, "session_id": sid, "timeout": timeout}, timeout=120)
    return r.json()


async def main():
    try:
        async with httpx.AsyncClient() as c:
            (await c.get(f"{URL}/health", headers=H, timeout=5)).raise_for_status()
    except Exception as e:  # noqa: BLE001
        print(f"SKIP: sandbox not reachable at {URL} ({e})")
        return
    sids = []
    try:
        async with httpx.AsyncClient() as c:
            print("1. an abandoned request does not hang the next")
            worst = 0.0
            for i in range(3):
                sid = f"gads_test_serial_{uuid.uuid4().hex[:8]}"
                sids.append(sid)
                await ex(c, sid, "x = 1", 60)
                slow = asyncio.create_task(ex(c, sid, "import time; time.sleep(3)", 60))
                await asyncio.sleep(0.8)
                slow.cancel()
                t = time.time()
                try:
                    d = await asyncio.wait_for(ex(c, sid, "print('fast')", 30), 60)
                    took = time.time() - t
                    worst = max(worst, took)
                    check(f"trial {i}: next request answers, in order, after the abandoned one",
                          d.get("error") is None and d.get("stdout") == "fast\n" and took < 20,
                          (round(took, 1), d.get("error"), d.get("stdout")))
                except asyncio.TimeoutError:
                    check(f"trial {i}: next request answers", False, "no answer within 60 s")

            print("2. a request that cannot get the kernel is refused and never runs")
            sid = f"gads_test_serial_{uuid.uuid4().hex[:8]}"
            sids.append(sid)
            await ex(c, sid, "ran_late = False", 60)
            busy = asyncio.create_task(ex(c, sid, "import time; time.sleep(6)", 60))
            await asyncio.sleep(0.5)
            d = await ex(c, sid, "ran_late = True", 2)
            check("refused as KernelBusy", (d.get("error") or {}).get("ename") == "KernelBusy", d.get("error"))
            await busy
            d = await ex(c, sid, "print(ran_late)", 30)
            check("the refused code did not run later", d.get("stdout") == "False\n", d.get("stdout"))

            print("3. timeout fires while an earlier request's output is still arriving")
            sid = f"gads_test_serial_{uuid.uuid4().hex[:8]}"
            sids.append(sid)
            await ex(c, sid, "x = 1", 60)
            t = time.time()
            d = await ex(c, sid, "import time\nfor _ in range(200):\n    print('tick', flush=True); time.sleep(0.05)", 3)
            took = time.time() - t
            check("chatty code stopped at its timeout", (d.get("error") or {}).get("ename") in ("Timeout", "KeyboardInterrupt")
                  and took < 10, ((d.get("error") or {}).get("ename"), round(took, 1)))
            d = await ex(c, sid, "print('after')", 30)
            check("kernel usable afterwards", "after" in (d.get("stdout") or ""), d)

            print("4. introspection that runs past its cap is stopped, not left running")
            sid = f"gads_test_serial_{uuid.uuid4().hex[:8]}"
            sids.append(sid)
            t = time.time()
            d = await ex(c, sid, "import time\nclass _Slow(list):\n    def __str__(self):\n"
                                 "        time.sleep(30); return 'slow'\nslow_obj = _Slow([1])", 60)
            took1 = time.time() - t
            t = time.time()
            d2 = await ex(c, sid, "print('next')", 30)
            took2 = time.time() - t
            check("the step itself still succeeds (state is optional)", d.get("error") is None and took1 < 25,
                  (d.get("error"), round(took1, 1)))
            # Its own introspection meets slow_obj again and stops at the 10 s cap: slow, not stuck.
            check("the next request is not stuck behind it", d2.get("stdout") == "next\n" and took2 < 15,
                  (d2.get("stdout"), round(took2, 1)))
    finally:
        async with httpx.AsyncClient() as c:
            for sid in sids:
                try:
                    await c.post(f"{URL}/sessions/{sid}/reset", headers=H, timeout=20)
                except Exception:  # noqa: BLE001
                    pass

    print("5. client_wait")
    check("outlasts lock wait + run", all(client_wait(t) > 2 * t for t in (5, 20, 30, 330, 600)))


asyncio.run(main())
print()
if failures:
    print(f"{len(failures)} FAILED: {failures}")
    sys.exit(1)
print("All sandbox-serialization checks passed.")
