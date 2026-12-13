"""Regression: the infeasibility escape hatch (approach_docs/045). No LLM, no network.

Needs GADS_DATABASE_URL like every module that imports the executor (the executor opens a
session for the task's contract; with task_id=None it reads nothing).

1. gads_follow_manifest on a 3-class target under classification.binary raises
   GadsInfeasible (still a ValueError), and the tracing wrapper prints one record tagged
   with the native as source; a 1-class target is `target_constant` / impossible.
2. infeasibility.extract / confirmed: only a wrapper record whose exception ended the run
   counts (caught-and-survived, model-raised without a record, no source: none).
3. Executor end to end with a local stand-in sandbox that runs the REAL wrapped program
   (native preamble + tracing wrapper): the model's code calls the native and hits the
   check -> one attempt, no retry, no error-ledger entry, result carries the record.
   And the 8e48d151 path: the model never calls the native, retries exhaust, the native
   fallback hits the check -> infeasible, not a plain failure.
4. Statement, narrative marker, from_tasks, Markdown and dashboard banner.
"""
import asyncio
import contextlib
import io
import json
import os
import sys
import tempfile
import types

os.environ["GADS_DISTILL_CAPTURE"] = "false"   # never write capture rows from a test
sys.path.insert(0, "src")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gads.core import infeasibility  # noqa: E402
from gads.knowledge.native import NATIVE_SOURCE, native_closure, traced  # noqa: E402

failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{('  — ' + str(detail)) if detail and not ok else ''}")
    if not ok:
        failures.append(label)


def run_program(code, ns):
    """What the sandbox does: exec, capture stdout, report ename/evalue on an exception."""
    buf = io.StringIO()
    err = None
    with contextlib.redirect_stdout(buf):
        try:
            exec(code, ns)
        except Exception as e:  # noqa: BLE001
            err = {"ename": type(e).__name__, "evalue": str(e)}
    return buf.getvalue(), err


work = tempfile.mkdtemp(prefix="gads_infeasible_")
os.chdir(work)
rng = np.random.default_rng(0)
N = 300
df = pd.DataFrame({"a": rng.normal(size=N), "b": rng.normal(size=N)})
t = (df["a"] > 0).astype(float)
t[rng.choice(N, 14, replace=False)] = -1.0
t[rng.random(N) < 0.1] = np.nan
df["t"] = t
df.to_csv("data.csv", index=False)
df.assign(t=1.0).to_csv("const.csv", index=False)

ns0 = {"gads_emit_insight": lambda *a, **k: None}
for n in native_closure("gads_write_transformation_manifest"):
    exec(NATIVE_SOURCE[n], ns0)
ns0["gads_write_transformation_manifest"]({"a": {}, "b": {}, "t": {}}, df=df, target_column="t",
                                          source_file="data.csv")
man = json.load(open("eda_transformations.meta.json"))
man_c = dict(man, files={"const.csv": (man.get("files") or {}).get("data.csv", {})})
json.dump(man_c, open("const.meta.json", "w"))

# ——— 1. the native ————————————————————————————————————————————————————————————————
print("1. gads_follow_manifest raises GadsInfeasible through the tracing wrapper")
src = "".join(traced(NATIVE_SOURCE[n]) + "\n" for n in native_closure("gads_follow_manifest"))
ns = {"gads_emit_insight": lambda *a, **k: None, "task_type": "classification.binary"}
exec(src, ns)
out, err = run_program("prep = gads_follow_manifest('eda_transformations.meta.json')", ns)
clean, rec = infeasibility.extract(out)
check("exception is GadsInfeasible", (err or {}).get("ename") == "GadsInfeasible", err)
check("message still names keep_classes (readable on its own)", "keep_classes" in (err or {}).get("evalue", ""), err)
check("record printed once, tagged with the native",
      out.count(infeasibility.PREFIX) == 1 and (rec or {}).get("source") == "gads_follow_manifest", out[-400:])
check("record: target_not_binary / needs_decision, 3 classes in evidence",
      (rec or {}).get("code") == "target_not_binary" and rec.get("kind") == "needs_decision"
      and len(rec["evidence"]["classes after dropping missing labels"]) == 3, rec)
check("options: keep two classes / multiclass / merge", len((rec or {}).get("options") or []) == 3, rec)
check("record line stripped from stdout", infeasibility.PREFIX not in clean)
try:
    exec(src, ns)
    ns["gads_follow_manifest"]("eda_transformations.meta.json")
except ValueError:
    check("still a ValueError for older callers", True)
out, err = run_program("prep = gads_follow_manifest('eda_transformations.meta.json', keep_classes=[0.0, 1.0])", ns)
check("keep_classes resolves it (no record, no error)", err is None and infeasibility.PREFIX not in out, err)
out, err = run_program("prep = gads_follow_manifest('const.meta.json')", ns)
_, rec_c = infeasibility.extract(out)
check("constant target: target_constant / impossible",
      (rec_c or {}).get("code") == "target_constant" and rec_c.get("kind") == "impossible", (rec_c, err))
ns_m = {"gads_emit_insight": lambda *a, **k: None, "task_type": "classification.multiclass"}
exec(src, ns_m)
out, err = run_program("prep = gads_follow_manifest('eda_transformations.meta.json')", ns_m)
check("multiclass task on the same data: no stop", err is None and infeasibility.PREFIX not in out, err)

# ——— 2. trust rules ——————————————————————————————————————————————————————————————
print("2. only a native's record whose exception ended the run counts")
code_swallow = ("try:\n    gads_follow_manifest('eda_transformations.meta.json')\n"
                "except ValueError:\n    pass\nx = 1\n")
out, err = run_program(code_swallow, ns)
_, r = infeasibility.extract(out)
check("caught and survived: not infeasible", r is not None and infeasibility.confirmed(err, r) is None)
code_fake = "class GadsInfeasible(Exception): pass\nraise GadsInfeasible('too hard')\n"
out, err = run_program(code_fake, {})
_, r = infeasibility.extract(out)
check("model-raised, no record: ordinary failure", err["ename"] == "GadsInfeasible"
      and infeasibility.confirmed(err, r) is None)
check("record without a source: ignored",
      infeasibility.confirmed({"ename": "GadsInfeasible"}, {"code": "x"}) is None)
check("record with another exception: ignored",
      infeasibility.confirmed({"ename": "KeyError"}, dict(rec)) is None)
check("unknown kind normalised to impossible",
      infeasibility.confirmed({"ename": "GadsInfeasible"}, {"code": "x", "source": "s", "kind": "?"})["kind"] == "impossible")

# ——— 3. executor ——————————————————————————————————————————————————————————————————
print("3. executor: stop at once, no retry, no fallback, no error ledger")
from gads.core import executor as ex  # noqa: E402
from gads.tools.sandbox import ExecutionResult  # noqa: E402


class LocalSandbox:
    def __init__(self, ns):
        self.ns, self.calls, self.programs = ns, 0, []

    async def execute(self, code, project_id=None, session_id=None, workspace_id=None, timeout=600.0):
        self.calls += 1
        self.programs.append(code)
        out, err = run_program(code, self.ns)
        return ExecutionResult(stdout=out, stderr="", error=err, execution_time_ms=1, kernel_state={})

    async def poll_logs(self, *a, **k):
        return None

    def list_workspace_files(self, *a, **k):
        return ["data.csv", "eda_transformations.meta.json"]


class StubCoder:
    model = model_str = "stub-model"
    last_render = None

    def __init__(self, code):
        self.code, self.calls = code, 0

    async def run(self, inp, stream_callback=None):
        self.calls += 1
        return types.SimpleNamespace(content=types.SimpleNamespace(code=self.code), model_used=self.model)


ledger = []
ex.record_error = lambda *a, **k: ledger.append(a)
ex.common_pitfalls = lambda *a, **k: None
ex.RuntimeOracle.estimate_runtime = staticmethod(lambda *a, **k: 1.0)
ex.RuntimeOracle.log_execution = staticmethod(lambda *a, **k: None)


def manager(model_code):
    m = object.__new__(ex.ExecutionManager)
    m.coder = StubCoder(model_code)
    m.sandbox = LocalSandbox({"task_type": "classification.binary"})
    m.authoritative_state, m.file_schemas = {}, {}
    m.protected_state, m.protected_deep, m._pending_deep = {}, {}, []
    return m


import uuid  # noqa: E402
pid = uuid.uuid4()
m = manager("prep = gads_follow_manifest('eda_transformations.meta.json')\n")
res, used = asyncio.run(m.run_task("Follow the EDA manifest", pid, fallback_native="gads_follow_manifest",
                                   fallback_call="prep = gads_follow_manifest('eda_transformations.meta.json')",
                                   fallback_mode="native"))
check("model hits the check: result carries the record", (res.infeasible or {}).get("code") == "target_not_binary", res.error)
check("one Coder attempt, no retry", m.coder.calls == 1, m.coder.calls)
check("no native fallback run", not any("_wfb.filterwarnings" in c for c in m.sandbox.programs),
      len(m.sandbox.programs))
check("no error-ledger entry", not ledger, ledger)
check("model_used is the model", used == "stub-model", used)
check("stdout has no record line", infeasibility.PREFIX not in (res.stdout or ""))

ledger.clear()
m = manager("raise KeyError('wrong column')\n")
res, used = asyncio.run(m.run_task("Follow the EDA manifest", pid, fallback_native="gads_follow_manifest",
                                   fallback_call="prep = gads_follow_manifest('eda_transformations.meta.json')",
                                   fallback_mode="native"))
check("8e48d151 path: retries exhaust, fallback finds it infeasible",
      (res.infeasible or {}).get("source") == "gads_follow_manifest" and res.error, res.error)
check("the model's own errors still retried and ledgered (2 attempts, 2 rows)",
      m.coder.calls == 2 and len(ledger) == 2, (m.coder.calls, len(ledger)))
check("fallback infeasible is not credited as a native_fallback pass", used == "stub-model", used)

m = manager("x = 1\n")
res, used = asyncio.run(m.run_task("anything", pid, fallback_native="gads_follow_manifest",
                                   fallback_call="prep = gads_follow_manifest('eda_transformations.meta.json')",
                                   run_mode="production"))
check("production native_primary infeasible: stops before the model",
      res.infeasible is not None and m.coder.calls == 0, (m.coder.calls, res.error))

# ——— 4. statement and report ———————————————————————————————————————————————————————
print("4. statement, narrative, report")
stmt = infeasibility.format_statement(rec)
check("statement: headline, asked, data, why, numbered options, source",
      stmt.startswith("**This run stopped: the target `t` has 3 classes, not 2.**")
      and "**Asked:**" in stmt and "**The data:**" in stmt and "**Why that blocks it:**" in stmt
      and "\n1. " in stmt and "\n3. " in stmt and "gads_follow_manifest" in stmt, stmt)
plain = infeasibility.format_statement(rec, markdown=False)
check("plain statement has no markdown", "**" not in plain and "_Detected" not in plain, plain)
narr = infeasibility.narrative(rec, "The synthesis.")
check("narrative starts with the marker", narr.startswith("[INFEASIBLE] the target `t` has 3 classes")
      and narr.endswith("The synthesis."), narr)
T = types.SimpleNamespace
check("from_tasks finds the failed task's record",
      infeasibility.from_tasks([T(status="completed", result_json={}),
                                T(status="failed", result_json={"infeasible": rec}, created_at=None)]) == rec)
check("from_tasks ignores a record on a non-failed task",
      infeasibility.from_tasks([T(status="completed", result_json={"infeasible": rec})]) is None)

from gads.core import reporting, report_sections  # noqa: E402
md = reporting._build_markdown("p", "narr", [], {}, [], [], None, None, rec)
check("markdown report opens with the quoted statement", "> **This run stopped:" in md
      and md.index("> **This run stopped") < md.index("## Executive Summary"), md[:300])
from jinja2 import Environment, FileSystemLoader  # noqa: E402
env = Environment(loader=FileSystemLoader(os.path.join(os.path.dirname(reporting.__file__), "..", "templates")))
evil = dict(rec, asked="<script>x</script> binary")
html = env.get_template("dashboard.html.j2").render(
    project_id="p", provenance=None, narrative="n", takeaways=[], cards=[], sections=[],
    orphan_cards=[], run_usage=None, fmt_cost=report_sections.format_cost_value,
    fmt_tokens=report_sections.format_tokens_value, key_metrics={}, followups=[], infeasible=evil)
check("dashboard banner rendered with options", 'class="infeasible"' in html
      and "This run stopped: the target t has 3 classes, not 2" in html and html.count("<li>") >= 3, "")
check("banner values escaped", "<script>x</script>" not in html and "&lt;script&gt;" in html)
html2 = env.get_template("dashboard.html.j2").render(
    project_id="p", provenance=None, narrative="n", takeaways=[], cards=[], sections=[],
    orphan_cards=[], run_usage=None, fmt_cost=report_sections.format_cost_value,
    fmt_tokens=report_sections.format_tokens_value, key_metrics={}, followups=[], infeasible=None)
check("no banner without a record", 'class="infeasible"' not in html2)

# ——— 5. spec decision and asked source ————————————————————————————————————————————
print("5. the spec's target_classes reaches the native; asked names its source")
ns_d = {"gads_emit_insight": lambda *a, **k: None, "task_type": "classification.binary",
        "target_classes": [0, 1]}
exec(src, ns_d)
out, err = run_program("prep = gads_follow_manifest('eda_transformations.meta.json')", ns_d)
check("target_classes from the spec resolves it without the model", err is None
      and "from the spec's target_classes" in out, err)
for source, phrase in (("spec", "as your spec's taxonomy states"), ("router", "GADS inferred this")):
    ns_s = {"gads_emit_insight": lambda *a, **k: None, "task_type": "classification.binary",
            "task_type_source": source}
    exec(src, ns_s)
    out, err = run_program("prep = gads_follow_manifest('eda_transformations.meta.json')", ns_s)
    _, r = infeasibility.extract(out)
    check(f"asked names the source ({source})", phrase in (r or {}).get("asked", ""), (r or {}).get("asked"))
check("option 1 names the spec line", "`target_classes: [" in rec["options"][0], rec["options"][0])
check("decisions: target_classes accepted",
      infeasibility.validate_decisions({"target_classes": [0.0, 1.0]}) == {"target_classes": [0.0, 1.0]})
for bad in ({"target_classes": [1]}, {"target_classes": "0,1"}, {"target_classes": [True, False]},
            {"drop_rows": True}):
    try:
        infeasibility.validate_decisions(bad)
        check(f"decisions: {bad} refused", False)
    except ValueError:
        check(f"decisions: {bad} refused", True)

# ——— 6. bookkeeping ———————————————————————————————————————————————————————————————
print("6. pass@model and scorecard keep infeasible apart")
from gads.core.dial import node_attribution  # noqa: E402
P = lambda node: {"recipe_node_id": node}  # noqa: E731
att = node_attribution([
    T(status="completed", result_json={"code": "x", "model_used": "m"}, postcondition_json=P("a"), description="a"),
    T(status="failed", result_json={"code": "y", "model_used": "m", "infeasible": rec},
      postcondition_json=P("b"), description="b"),
    T(status="failed", result_json=None, postcondition_json=P("c"), description="c"),
])
check("infeasible node out of the pass@model denominator",
      att["attempted_nodes"] == 1 and att["failed_nodes"] == 0 and att["infeasible_nodes"] == 1
      and att["pass_at_model"] == 1.0, att)
from gads.eval import rubrics, scorecard  # noqa: E402
rec_obj = T(main_workflow_found=True, narrative=infeasibility.narrative(rec, "s"),
            tasks=[T(status="failed", result_json={"infeasible": rec}, created_at=None, assigned_to="x",
                     description="b")])
check("terminal state infeasible", rubrics.terminal_state(rec_obj) == "infeasible", rubrics.terminal_state(rec_obj))
rec_obj.tasks = [T(status="failed", result_json={}, created_at=None, assigned_to="x", description="b")]
check("narrative marker without a task record is not enough", rubrics.terminal_state(rec_obj) != "infeasible")
check("verdict infeasible", scorecard.verdict([], "infeasible") == "infeasible")

print("\nALL PASS" if not failures else f"\n{len(failures)} FAILED: {failures}")
sys.exit(1 if failures else 0)
