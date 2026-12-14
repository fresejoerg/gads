"""Regression: a missing required metric is a retry inside the executor, not a lost plan attempt.

Run 89d3e035 (local, bonsai-27b): a load step's contract required `n_samples`; the code ran but
never bound it. The only check was the server's, after run_task, whose sole recovery is
escalation, which local routing does not have, so the task failed on attempt 1 (twice, both
plan attempts). ExecutionManager._missing_metrics now runs the same test inside the retry loop.

Needs the live sandbox (GADS_SANDBOX_URL); skips without one. No LLM, no DB.
    PYTHONPATH=src uv run python scripts/test_metrics_gate.py
"""
import asyncio
import inspect
import sys
import uuid

FAILS = []


def check(name, ok, detail=""):
    print(("  PASS " if ok else "  FAIL ") + name + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def main():
    from gads.core import executor as ex
    from gads.core.executor import ExecutionManager
    from gads.tools.sandbox import make_sandbox

    src = inspect.getsource(ExecutionManager.run_task)
    check("run_task has the metrics gate", "MissingMetricsError" in src and "_missing_metrics" in src)
    check("the gate's error is not captured twice",
          '"MissingMetricsError"):  # captured above' in src)

    em = ExecutionManager.__new__(ExecutionManager)
    em.sandbox = make_sandbox()
    sid = f"metrics_gate_{uuid.uuid4().hex[:8]}"

    async def live():
        try:
            await em.sandbox.health()
        except Exception as e:
            print(f"  SKIP live checks: sandbox unreachable ({e})")
            return
        r = await em.sandbox.execute(
            "import numpy as np, pandas as pd\n"
            "n_samples = 15000\nauc = np.float64(0.91)\nflag = True\n"
            "acc_text = 'high'\nseries = pd.Series([1, 2])\nnone_val = None\n",
            project_id=sid, session_id=sid, timeout=60)
        check("setup executed", not r.error, str(r.error))
        names = ["n_samples", "auc", "flag", "acc_text", "series", "none_val", "never_bound", "bad name"]
        got = await em._missing_metrics(names, sid, sid)
        check("numeric scalars pass, the rest are missing",
              got == ["acc_text", "series", "none_val", "never_bound"], got)
        check("nothing missing -> []", await em._missing_metrics(["n_samples", "auc"], sid, sid) == [])
        check("empty contract -> []", await em._missing_metrics([], sid, sid) == [])
        try:
            await em.sandbox.reset_session(sid)
        except Exception:
            pass

    asyncio.run(live())

if __name__ == "__main__":
    main()
    if FAILS:
        print(f"\n{len(FAILS)} metrics-gate check(s) FAILED: {FAILS}")
        sys.exit(1)
    print("\nAll metrics-gate checks passed.")
