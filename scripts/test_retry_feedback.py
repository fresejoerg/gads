"""Regression: a retry is told WHERE its previous attempt failed (executor.failing_lines).

Before, the Coder's retry got only "ValueError: <message>" and had to guess which of ~90 lines
raised it (run 2c1be036, tick labels). Covers: a plain statement, an error inside a function the
step defined (call site + inner line), an error deep inside a library (library frames skipped),
SyntaxError / IndentationError (no arrow), the note format, and that a long message cannot push
the failing line and the fix out of the 1200-char cap. Uses the live local sandbox for real
IPython tracebacks; without it, only the offline cases run.

    PYTHONPATH=src uv run python scripts/test_retry_feedback.py
"""
import os
import sys
import uuid

import httpx

from gads.core.error_ledger import remedy_for
from gads.core.executor import _failing_line_note, _truncate_error_msg, failing_lines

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
        e = tb_of("import pandas as pd\ndf = pd.DataFrame({'a': [1]})\nv = df['b']\n")
        check("KeyError deep in pandas -> the step's own line", failing_lines(e.get("traceback")) ==
              ["v = df['b']"], failing_lines(e.get("traceback")))
    finally:
        httpx.post(f"{URL}/sessions/{sid}/reset", timeout=30)

print()
if failures:
    print(f"{len(failures)} FAILED: {failures}")
    sys.exit(1)
print("All retry-feedback checks passed.")
