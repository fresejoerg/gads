"""Regression: a missing required metric or column is a retry inside the executor, not a lost plan attempt.

Run 89d3e035 (local, bonsai-27b): a load step's contract required `n_samples`; the code ran but
never bound it. The only check was the server's, after run_task, whose sole recovery is
escalation, which local routing does not have, so the task failed on attempt 1 (twice, both
plan attempts). ExecutionManager._missing_metrics now runs the same test inside the retry loop.

Needs the live sandbox (GADS_SANDBOX_URL); skips without one. No LLM, no DB.
    PYTHONPATH=src uv run python scripts/test_contract_gates.py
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
          '"MissingMetricsError", "ColumnContractError"):  # captured above' in src)

    # --- Structural probe (run 5657cd05): only after success, short timeout ----------------
    check("structural probe is skipped after a failed execution",
          "if exec_result.error is not None:\n                            raise _SkipProbe()" in src)
    check("structural probe has a 30 s limit",
          "structural_probe_code, project_id=project_id, session_id=session_id,\n                            timeout=30.0)" in src)

    # --- NaN never reaches a JSON column (run 321c2a02 halted on auc=nan at commit) ---------
    import json as _json
    import math as _math
    from gads.core.database import json_serializer, engine
    out = json_serializer({"m": {"auc": float("nan"), "x": [1.5, float("inf"), -float("inf")]}, "s": "NaN"})
    check("serializer writes NaN/inf as null", _json.loads(out) == {"m": {"auc": None, "x": [1.5, None, None]}, "s": "NaN"}, out)
    check("the engine uses it", engine.dialect._json_serializer is json_serializer)
    srv = open("src/gads/core/server.py").read()
    check("server metrics probe drops non-finite values",
          '_as_float == _as_float and abs(_as_float) != float("inf")' in srv)
    try:
        from sqlalchemy import text
        with engine.begin() as c:
            c.execute(text("CREATE TEMP TABLE _gads_nan_probe (j json)"))
            from sqlalchemy import table, column, JSON, insert, select
            t = table("_gads_nan_probe", column("j", JSON))
            c.execute(insert(t).values(j={"auc": float("nan")}))
            back = c.execute(select(t.c.j)).scalar()
        check("Postgres accepts a NaN-bearing JSON value through the engine", back == {"auc": None}, back)
    except Exception as e:
        check("Postgres accepts a NaN-bearing JSON value through the engine", False, f"{type(e).__name__}: {e}")

    # --- Column gate (run 70077397): same move for required_columns ---------------------
    from gads.core import execution_hub as eh
    check("run_task has the column gate",
          "ColumnContractError" in src and "_column_violation" in src)
    check("server backstop skips columns the executor checked",
          "check_columns=not res.columns_checked" in open("src/gads/core/server.py").read())
    hub_src = inspect.getsource(eh._semantic_validate_columns)
    check("the column check leaves room for reasoning (max_tokens >= 2048)",
          "max_tokens=2048" in hub_src)

    calls = []

    async def fake_semantic(cols, actual, model):
        calls.append(list(cols))
        return None if set(cols) <= set(actual) else f"Contract Violation: {cols}"

    real = eh._semantic_validate_columns
    eh._semantic_validate_columns = fake_semantic
    try:
        ks = {"df": {"type": "DataFrame", "columns": ["age", "class"]},
              "X_train": {"type": "DataFrame", "columns": ["age"]}, "model": {"type": "Pipeline"}}
        dfc = lambda cols: {"output_type": "dataframe", "required_columns": cols}
        check("a kernel variable listed as a column is skipped, no model call",
              asyncio.run(eh.column_violation(dfc(["X_train", "model"]), "", ks)) is None and not calls,
              calls)
        check("a real missing column is still a violation",
              asyncio.run(eh.column_violation(dfc(["X_train", "income_band"]), "", ks)) is not None
              and calls[-1] == ["income_band"], calls)
        check("present columns pass", asyncio.run(eh.column_violation(dfc(["age"]), "", ks)) is None)
        check("non-dataframe contract -> None",
              asyncio.run(eh.column_violation({"output_type": "model", "required_columns": ["x"]}, "", ks)) is None)
    finally:
        eh._semantic_validate_columns = real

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
            "acc_text = 'high'\nseries = pd.Series([1, 2])\nnone_val = None\n"
            "nan_auc = float('nan')\ninf_val = np.inf\n",
            project_id=sid, session_id=sid, timeout=60)
        check("setup executed", not r.error, str(r.error))
        names = ["n_samples", "auc", "flag", "acc_text", "series", "none_val", "nan_auc", "inf_val",
                 "never_bound", "bad name"]
        got = await em._missing_metrics(names, sid, sid)
        check("finite numeric scalars pass; NaN, inf and the rest are missing (run 321c2a02)",
              got == ["acc_text", "series", "none_val", "nan_auc", "inf_val", "never_bound"], got)
        check("nothing missing -> []", await em._missing_metrics(["n_samples", "auc"], sid, sid) == [])
        check("empty contract -> []", await em._missing_metrics([], sid, sid) == [])
        # A kernel whose code ignores the timeout's interrupt is restarted, not left wedged
        # (run 5657cd05: every later request queued behind it, 20 min per retry).
        wid = f"wedge_{uuid.uuid4().hex[:8]}"
        await em.sandbox.execute("x_before = 1", project_id=wid, session_id=wid, timeout=20)
        r1 = await em.sandbox.execute(
            "import signal, time\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\ntime.sleep(60)\n",
            project_id=wid, session_id=wid, timeout=4)
        check("a stuck kernel comes back as KernelRestarted",
              (r1.error or {}).get("ename") == "KernelRestarted", r1.error)
        r2 = await em.sandbox.execute("print('x_before' in globals())", project_id=wid,
                                      session_id=wid, timeout=20)
        check("the next request runs at once on a fresh kernel",
              not r2.error and r2.stdout.strip() == "False", (r2.error, r2.stdout))
        check("the executor stops retrying on KernelRestarted",
              'if ename == "KernelRestarted":' in src)
        for _s in (sid, wid):
            try:
                await em.sandbox.reset_session(_s)
            except Exception:
                pass

    asyncio.run(live())

if __name__ == "__main__":
    main()
    if FAILS:
        print(f"\n{len(FAILS)} contract-gate check(s) FAILED: {FAILS}")
        sys.exit(1)
    print("\nAll contract-gate checks passed.")
