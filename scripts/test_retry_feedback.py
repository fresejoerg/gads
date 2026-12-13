"""Regression: a retry is told WHERE its previous attempt failed (executor.failing_lines).

Before, the Coder's retry got only "ValueError: <message>" and had to guess which of ~90 lines
raised it (run 2c1be036, tick labels). Covers: a plain statement, an error inside a function the
step defined (call site + inner line), an error deep inside a library (library frames skipped),
SyntaxError / IndentationError (no arrow), the note format, and that a long message cannot push
the failing line and the fix out of the 1200-char cap; the failed attempt's printed output; and,
after a structure error, the variable probe (core/retry_probe.py: what the failing line's
variables hold, run e926347b). Uses the live local sandbox for real
IPython tracebacks; without it, only the offline cases run.

    PYTHONPATH=src uv run python scripts/test_retry_feedback.py
"""
import os
import sys
import uuid

import httpx

from gads.core.error_ledger import remedy_for
from gads.core.executor import (_failing_line_note, _truncate_error_msg, failing_lines, output_tail,
                                render_error_feedback, OUTPUT_TAIL_LINES, OUTPUT_TAIL_CHARS)
from gads.core import retry_probe as rp

URL = os.environ.get("GADS_SANDBOX_URL", "http://localhost:8000").rstrip("/")
failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{('  — ' + str(detail)) if detail and not ok else ''}")
    if not ok:
        failures.append(label)


print("1. offline")
check("no traceback -> nothing", failing_lines(None) == [] and _failing_line_note({}) == "")
tb = ["\x1b[31m-----\x1b[39m", "ValueError  Traceback (most recent call last)",
      "\x1b[36mCell\x1b[39m\x1b[36m \x1b[39m\x1b[32mIn[2]\x1b[39m\x1b[32m, line 6\x1b[39m\n"
      "\x1b[32m      5\x1b[39m for i in range(6):\n"
      "\x1b[32m----> \x1b[39m\x1b[32m6\x1b[39m     ax.set_xticklabels(cols[i])\n",
      "\x1b[36mFile \x1b[39m/usr/lib/python3.12/site-packages/matplotlib/axis.py:2106\n"
      "\x1b[32m-> 2106\x1b[39m     raise ValueError(\n"]
check("ANSI stripped, library frame skipped", failing_lines(tb) == ["ax.set_xticklabels(cols[i])"], failing_lines(tb))

long_msg = "Labels in y_true and y_pred should be of the same type. Got y_true=[" + "0, 1, " * 800 + "]"
fix = remedy_for("ValueError", "The number of FixedLocator locations (6), usually from a call to "
                               "set_ticks, does not match the number of labels (3).")
entry = (f"ValueError: {_truncate_error_msg(long_msg, 550)}" + _failing_line_note({"traceback": tb})
         + f"\n    FIX: {fix}")
capped = _truncate_error_msg(entry)
check("a long message cannot push the failing line out of the cap",
      "FAILING LINE: ax.set_xticklabels(cols[i])" in capped, capped[-700:])
check("...nor the fix", "single call" in capped, capped[-500:])

print("1b. printed output of the failed attempt (run e926347b)")
noisy = ("start\n" + "\r".join(f"progress {i}%" for i in range(100)) + "\n"
         "GADS_METRICS_JSON: {}\nGADS_NATIVE_SPAN: {}\n\n" + "\n".join(f"line {i}" for i in range(20)))
t = output_tail(noisy)
check("progress redraws collapsed, GADS lines and blanks dropped",
      "progress 0%" not in t and "GADS_" not in t and "\n\n" not in t, t)
check(f"at most {OUTPUT_TAIL_LINES} lines, the last ones", t.split("\n") == [f"line {i}" for i in range(12, 20)], t)
check(f"at most {OUTPUT_TAIL_CHARS} chars", len(output_tail("x" * 150 + "\n") * 1) <= OUTPUT_TAIL_CHARS + 1
      and len(output_tail("\n".join("y" * 150 for _ in range(8)))) <= OUTPUT_TAIL_CHARS + 1)
check("no output -> empty", output_tail(None) == "" and output_tail("") == "")
fb = render_error_feedback(["E1: a", "E2: b"], "trend  value\nup     3")
check("output attached to the latest attempt only",
      fb.index("Attempt 2") < fb.index("OUTPUT PRINTED BEFORE THE ERROR") and "up     3" in fb, fb)
check("no output -> no output block", "OUTPUT PRINTED" not in render_error_feedback(["E1: a"]))

print("1c. variable probe targets (look before retrying)")
check("structure errors probed", all(rp.is_structure_error(e) for e in
      ("KeyError", "AttributeError", "TypeError", "IndexError")))
check("shape ValueError probed, value ValueError not",
      rp.is_structure_error("ValueError", "Length of values (3) does not match length of index (5)")
      and not rp.is_structure_error("ValueError", "math domain error")
      and not rp.is_structure_error("ZeroDivisionError", "division by zero"))
got = rp.probe_targets(['trends = [s.get("trend", "") for s in viz["summary"].values()]'])
check("e926347b line: the subscript chain, not the loop variable or the target",
      got == ["viz['summary']", "viz"], got)
got = rp.probe_targets(["out = res['a']['b'] + res['a'] + len(rows) + pd.concat(frames)"])
check("longest chain kept, builtins and module aliases skipped",
      got == ["res['a']['b']", "res", "rows", "frames"], got)
got = rp.probe_targets(["for k, v in summary.items():"])
check("a block header parses; its loop variables are not probed", got == ["summary"], got)
got = rp.probe_targets(["x = d[key]", "w = a + b + c + e + f"])
check("non-constant subscript -> the base only; capped", got == ["d", "key", "a", "b"], got)
check("unparsable line -> nothing", rp.probe_targets(["foo(("]) == [])
note = rp.probe_note({"viz['summary']": "DataFrame shape=(2, 2)\n  a  b\n0 1  2", "viz": "dict with 1 keys"})
check("note: one entry per expression, the DataFrame head indented under it",
      "viz['summary'] = DataFrame shape=(2, 2)\n          a  b" in note and "viz = dict" in note, note)
check("note capped", len(rp.probe_note({"x": "y" * 2000})) < rp.NOTE_CHARS + 200)
fb = render_error_feedback(["E1: a"], "", note)
check("probe attached after the latest attempt", fb.index("Attempt 1") < fb.index("HOLD NOW"), fb)

print("2. live sandbox tracebacks")
try:
    httpx.get(f"{URL}/health", timeout=5).raise_for_status()
except Exception as e:  # noqa: BLE001
    print(f"  (sandbox not reachable at {URL}: {e}; skipped)")
else:
    sid = f"gads_test_retry_{uuid.uuid4().hex[:8]}"

    def tb_of(code):
        d = httpx.post(f"{URL}/execute", json={"code": code, "session_id": sid, "timeout": 60},
                       timeout=120).json()
        return d.get("error") or {}

    try:
        e = tb_of("import matplotlib\nmatplotlib.use('Agg')\nimport matplotlib.pyplot as plt\n"
                  "cols = ['a', 'b', 'c', 'd', 'e', 'f']\nfig, ax = plt.subplots()\n"
                  "ax.set_xticks(range(6))\nfor i in range(6):\n    ax.set_xticklabels(cols[i] * 3)\n")
        check("library error -> the step's own line", failing_lines(e.get("traceback")) ==
              ["ax.set_xticklabels(cols[i] * 3)"], failing_lines(e.get("traceback")))
        e = tb_of("def ratio(x):\n    return x / 0\n\ny = ratio(3)\n")
        got = failing_lines(e.get("traceback"))
        check("error in an own function -> call site and inner line",
              got == ["y = ratio(3)", "return x / 0"], got)
        check("note names both", "raised inside it at: return x / 0" in _failing_line_note(e), _failing_line_note(e))
        e = tb_of("x = 1\ny = (2,\nz = 3\n")
        check("SyntaxError -> its source line", failing_lines(e.get("traceback")) == ["y = (2,"],
              failing_lines(e.get("traceback")))
        e = tb_of("if True:\nprint(1)\n")
        check("IndentationError -> its source line", failing_lines(e.get("traceback")) == ["print(1)"],
              failing_lines(e.get("traceback")))
        d = httpx.post(f"{URL}/execute", json={"code": "import pandas as pd\nsummary = pd.DataFrame("
                       "{'series': ['s1'], 'trend': ['up']})\nprint(summary)\n"
                       "trends = [s.get('trend') for s in summary]\n", "session_id": sid, "timeout": 60},
                       timeout=120).json()
        t = output_tail(d.get("stdout"))
        check("what the step printed before failing reaches the retry",
              "trend" in t and "s1" in t and "up" in t, (t, d.get("stdout")))
        e = tb_of("import pandas as pd\ndf = pd.DataFrame({'a': [1]})\nv = df['b']\n")
        check("KeyError deep in pandas -> the step's own line", failing_lines(e.get("traceback")) ==
              ["v = df['b']"], failing_lines(e.get("traceback")))
        def probe(code):
            e = tb_of(code)
            targets = rp.probe_targets(failing_lines(e.get("traceback")))
            d = httpx.post(f"{URL}/execute", json={"code": rp.probe_code(targets), "session_id": sid,
                                                   "timeout": 15}, timeout=60).json()
            return e, targets, rp.parse_probe(d.get("stdout")), d
        e, targets, got, d = probe(
            "import pandas as pd\ns = 'stale global'\n"
            "viz = {'summary': pd.DataFrame({'series': ['s1', 's2'], 'trend': ['up', 'down']}), 'n': 2}\n"
            "trends = [s.get('trend', '') for s in viz['summary'].values()]\n")
        desc = got.get("viz['summary']", "")
        check("e926347b replay: the retry sees viz['summary'] is a DataFrame with its columns",
              desc.startswith("DataFrame shape=(2, 2)") and "'trend':object" in desc and "up" in desc,
              (e.get("ename"), targets, got, d.get("stderr")))
        check("...and viz is a dict of DataFrame and int",
              got.get("viz") == "dict with 2 keys: 'summary': DataFrame, 'n': int", got)
        check("...not the comprehension variable s (a stale global)", "s" not in got, got)
        chk = httpx.post(f"{URL}/execute", json={"code": "print('_gads_varprobe' in globals())",
                                                 "session_id": sid, "timeout": 15}, timeout=60).json()
        check("the probe leaves nothing in the kernel", chk.get("stdout", "").strip() == "False", chk)
        e, targets, got, _ = probe("res = None\nres.fit()\n")
        check("NoneType target described", got.get("res") == "NoneType: None", got)
        e, targets, got, _ = probe("import numpy as np\narr = np.zeros((3, 4))\nrow = arr[5]\n")
        check("array shape described", got.get("arr") == "ndarray shape=(3, 4) dtype=float64", got)
        e, targets, got, _ = probe("def f(local_df):\n    return local_df['x']\n\nf({'y': 1})\n")
        check("function locals skipped (not in the kernel); callables not described",
              "local_df" not in got and "f" not in got, (targets, got))
        # The executor's own wiring (fail-open, so a broken call would otherwise go unnoticed).
        import asyncio
        from gads.core.executor import ExecutionManager
        from gads.tools.sandbox import make_sandbox
        e = tb_of("import pandas as pd\nviz = {'summary': pd.DataFrame({'trend': ['up']})}\n"
                  "t = viz['summary'].get('x')['y']\n")
        em = ExecutionManager.__new__(ExecutionManager)
        em.sandbox = make_sandbox()
        note = asyncio.run(em._variable_probe(e.get("ename"), e.get("evalue"), e, sid, sid))
        check("ExecutionManager._variable_probe returns the note",
              "HOLD NOW" in note and "viz['summary'] = DataFrame shape=(1, 1)" in note, (e.get("ename"), note))
        check("...and nothing for a non-structure error",
              asyncio.run(em._variable_probe("ZeroDivisionError", "division by zero", e, sid, sid)) == "")
    finally:
        httpx.post(f"{URL}/sessions/{sid}/reset", timeout=30)

print()
if failures:
    print(f"{len(failures)} FAILED: {failures}")
    sys.exit(1)
print("All retry-feedback checks passed.")
