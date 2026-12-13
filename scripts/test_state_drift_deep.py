"""Regression guard for the container-aware state-drift check (executor.protected_deep).
No LLM, no DB, no sandbox: a stub backend runs the probe in a local namespace.

Local run 90ce8855: a failed attempt de-duplicated one DataFrame inside the upstream dict
`tables` in place; the shallow signature ("dict|len=3") did not change and the native
fallback computed on the damaged data. The deep fingerprint must catch that, and must stay
quiet on legitimate work (reading, binding new names, rebinding a node's own outputs,
editing values without changing any shape).

    PYTHONPATH=src uv run python scripts/test_state_drift_deep.py
"""
import asyncio
import contextlib
import io
import sys
import types

sys.path.insert(0, "src")
import pandas as pd  # noqa: E402

from gads.core.executor import ExecutionManager  # noqa: E402

failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{('  — ' + str(detail)) if detail and not ok else ''}")
    if not ok:
        failures.append(label)


class StubSandbox:
    def __init__(self):
        self.ns = {}

    async def execute(self, code, project_id=None, session_id=None, workspace_id=None, timeout=600.0):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(code, self.ns)
        return types.SimpleNamespace(stdout=buf.getvalue(), error=None)


def fresh():
    ex = ExecutionManager.__new__(ExecutionManager)   # no model / sandbox construction
    ex.authoritative_state, ex.protected_state = {}, {}
    ex.protected_deep, ex._pending_deep = {}, []
    ex.sandbox = StubSandbox()
    ns = ex.sandbox.ns
    ns["tables"] = {"a.csv": pd.DataFrame({"k": range(10), "v": range(10)}),
                    "b.csv": pd.DataFrame({"k": [1, 1, 2, 3], "w": [5, 6, 7, 8]})}
    ns["splits"] = [pd.DataFrame({"x": range(8)}), pd.DataFrame({"x": range(2)})]
    ns["n_rows"] = 14
    ex.record_produced_state(["tables", "splits", "n_rows"])
    asyncio.run(ex.freeze_pending_state("p", "s"))
    return ex, ns


def drift(ex, own=()):
    return asyncio.run(ex.check_deep_drift(list(own), "p", "s"))


ex, ns = fresh()
check("fingerprints recorded for all frozen outputs",
      set(ex.protected_deep) == {"tables", "splits", "n_rows"}, ex.protected_deep)
check("no drift right after freezing", drift(ex) == [])

ns["tables"]["b.csv"].drop_duplicates("k", inplace=True)
d = drift(ex)
check("in-place de-duplication inside a dict is caught", len(d) == 1 and "tables" in d[0], d)

ex, ns = fresh()
ns["tables"]["a.csv"]["v2"] = 1
check("a column added inside a dict is caught", len(drift(ex)) == 1)

ex, ns = fresh()
ns["tables"].pop("a.csv")
check("a table removed from the dict is caught", len(drift(ex)) == 1)

ex, ns = fresh()
ns["splits"][1] = ns["splits"][0]
check("a frame swapped inside a list is caught", len(drift(ex)) == 1)

ex, ns = fresh()
ns["tables"] = {"b.csv": ns["tables"]["b.csv"], "a.csv": ns["tables"]["a.csv"]}
check("the same dict rebuilt in another key order is fine", drift(ex) == [])

ex, ns = fresh()
ns["tables"] = {k.replace(".csv", ""): v for k, v in ns["tables"].items()}
check("renamed keys are caught", len(drift(ex)) == 1)

ex, ns = fresh()
ns["clean"] = {k: v.copy() for k, v in ns["tables"].items()}
ns["clean"]["b.csv"].drop_duplicates("k", inplace=True)
check("work on a copy under a NEW name is fine", drift(ex) == [])

ex, ns = fresh()
ns["tables"]["a.csv"].loc[0, "v"] = 99
check("a value edit that keeps every shape is not flagged (same rule as shallow)", drift(ex) == [])

ex, ns = fresh()
ns["tables"]["b.csv"].drop_duplicates("k", inplace=True)
check("a node may change its OWN declared output", drift(ex, own=["tables"]) == [])

ex, ns = fresh()
del ns["tables"]
check("a variable gone from the kernel (reset) is not drift", drift(ex) == [])

ex, ns = fresh()
ex.sandbox.execute = None   # probe unavailable
check("fail-open when the probe cannot run", drift(ex) == [])

print(f"\n{'ALL PASS' if not failures else f'{len(failures)} FAILURE(S): ' + ', '.join(failures)}")
sys.exit(1 if failures else 0)
