"""Regression: simplified chart mode (approach_docs/046). No LLM, no network, no DB.

Needs GADS_DATABASE_URL like every module that imports the executor (its Session is
replaced by a stub here; nothing is read or written).

1. figures: validate / to_table for each kind, the errors a model gets back.
2. simplified_node: intent, produces, required_metrics, skill-free; the real recipes that
   declare `figure` all rewrite, and an unknown kind is refused when a recipe loads.
3. chart_mode setting: validation, snapshot precedence, `auto` resolved per executing model.
4. probe round trip with numpy / pandas values in a real namespace.
5. executor: a wrong shape fails with FigureDataError and is retried with that feedback;
   the corrected shape completes with result.figure set; a step without `figure` is not probed.
6. report: section table, Synthesizer text, Markdown table, dashboard (escaped).
"""
import asyncio
import contextlib
import io
import os
import sys
import types
import uuid

os.environ["GADS_DISTILL_CAPTURE"] = "false"
sys.path.insert(0, "src")

from gads.knowledge import figures  # noqa: E402

failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{('  — ' + str(detail)) if detail and not ok else ''}")
    if not ok:
        failures.append(label)


# ——— 1. kinds ——————————————————————————————————————————————————————————————————————
print("1. figure kinds")
cm, err = figures.validate("confusion_matrix", {"labels": [0, 1], "matrix": [[50, 10], [5, 35]],
                                                "threshold": 0.43})
check("confusion matrix accepted", err is None and cm["matrix"] == [[50, 10], [5, 35]], err)
t = figures.to_table("confusion_matrix", cm)
check("table has totals row and column", t["rows"][-1] == ["total", "55", "45", "100"]
      and t["headers"][-1] == "total", t)
check("binary notes: threshold, accuracy, precision/recall",
      any("0.43" in n for n in t["notes"]) and any("accuracy 0.850" in n for n in t["notes"])
      and any("precision 0.778, recall 0.875" in n for n in t["notes"]), t["notes"])
for bad, frag in (([[1, 2], [3, 4]], "expected a dict"),
                  ({"labels": [0, 1], "matrix": [[1, 2]]}, "2x2"),
                  ({"labels": [0, 1], "matrix": [[1, -2], [3, 4]]}, "non-negative integer"),
                  ({"labels": [0, 1], "matrix": [[1, 2.5], [3, 4]]}, "non-negative integer"),
                  ({"labels": [0], "matrix": [[1]]}, "2..")):
    _, e = figures.validate("confusion_matrix", bad)
    check(f"confusion matrix refused: {frag}", e and frag in e, e)
_, e = figures.validate("confusion_matrix", {"labels": ["a", "b", "c"],
                                             "matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]})
check("3-class confusion matrix accepted", e is None, e)

rk, err = figures.validate("ranking", {"age": 0.1, "income": -0.4, "zip": 0.02})
check("ranking from a dict, sorted by |value|", err is None and [r["name"] for r in rk] == ["income", "age", "zip"], rk)
rk2, _ = figures.validate("ranking", [{"name": f"f{i}", "value": i} for i in range(50)])
check("ranking capped", len(rk2) == figures.MAX_RANKING_ROWS)
_, e = figures.validate("ranking", [{"name": "x", "value": float("nan")}])
check("ranking refuses NaN", e and "finite" in e, e)

ds, err = figures.validate("distribution", {
    "age": {"n": 100, "missing": 3, "quantiles": {"min": 18, "p25": 30, "p50": 41, "p75": 55, "max": 90}},
    "sex": {"n": 100, "missing": 0, "top_values": {"F": 52, "M": 48}}})
check("distribution accepted", err is None, err)
dt = figures.to_table("distribution", ds)
check("distribution table rows", dt["rows"][0][:5] == ["age", "100", "3", "18", "30"]
      and "F (52)" in dt["rows"][1][-1], dt["rows"])
_, e = figures.validate("distribution", {"age": {"n": 100, "missing": 0}})
check("distribution needs quantiles or top_values", e and "quantiles" in e, e)
_, e = figures.validate("nope", {})
check("unknown kind", e and "unknown figure kind" in e, e)
check("to_table never raises on garbage", figures.to_table("confusion_matrix", {"labels": 1}) is None)

# ——— 2. simplified_node + recipes ——————————————————————————————————————————————————
print("2. simplified_node and the recipes")
node = {"id": "confusion_matrix_plot", "intent": "Plot it.", "produces": [],
        "required_metrics": ["n_fig"], "attached_skills": ["visualization_best_practices"],
        "figure": {"kind": "confusion_matrix", "data": "confusion"}}
s = figures.simplified_node(node)
check("produces = [data], no required metrics, skill-free",
      s["produces"] == ["confusion"] and s["required_metrics"] == [] and s["attached_skills"] == [], s)
check("generic intent: no plotting, the shape, the insight call",
      "do NOT plot" in s["intent"] and "'labels'" in s["intent"] and "gads_emit_insight('confusion'" in s["intent"]
      and "rules about saving figures" in s["intent"]
      and "Plot it." not in s["intent"], s["intent"])
check("input node unchanged", node["intent"] == "Plot it." and node["produces"] == [])
s2 = figures.simplified_node(dict(node, simplified_intent="Apply best_threshold first.",
                                  figure={"kind": "confusion_matrix", "data": "confusion",
                                          "produces": ["y_pred"]}))
check("authored intent used; figure.produces keeps data first",
      s2["intent"].startswith("Apply best_threshold first.") and s2["produces"] == ["confusion", "y_pred"], s2)

with contextlib.redirect_stdout(io.StringIO()):
    from gads.core.knowledge import KnowledgeRegistry, RecipeTask
    reg = KnowledgeRegistry("src/gads/knowledge/recipes")
declared = [(r.id, n) for r in reg.recipes.values() for n in r.dag if n.figure]
check("at least 3 recipe steps declare a figure", len(declared) >= 3, len(declared))
for rid, n in declared:
    sn = figures.simplified_node(n.model_dump())
    check(f"{rid}:{n.id} rewrites", sn["produces"][0] == n.figure["data"] and sn["attached_skills"] == [])
try:
    RecipeTask(id="x", intent="y", worker_tier="T2", figure={"kind": "pie", "data": "z"})
    check("unknown figure kind refused at recipe load", False)
except Exception as e:  # noqa: BLE001
    check("unknown figure kind refused at recipe load", "figure needs kind" in str(e), e)

# ——— 3. setting ————————————————————————————————————————————————————————————————————
print("3. chart_mode setting")
from gads.core import registry as R  # noqa: E402
check("default auto", R.global_settings()["chart_mode"] in R.VALID_CHART_MODES)
check("validate accepts SIMPLIFIED", R.validate_settings({"chart_mode": "SIMPLIFIED"}) == {"chart_mode": "simplified"})
try:
    R.validate_settings({"chart_mode": "text"})
    check("validate refuses unknown", False)
except ValueError:
    check("validate refuses unknown", True)
with R.run_settings_scope(R.effective_settings({"chart_mode": "auto"})):
    check("auto: local_model -> simplified", R.resolve_chart_mode("local_model") == "simplified")
    check("auto: cloud -> full", R.resolve_chart_mode("gemini-4-hydrogen") == "full")
with R.run_settings_scope(R.effective_settings({"chart_mode": "full"})):
    check("full overrides local", R.resolve_chart_mode("local_model") == "full")
with R.run_settings_scope(R.effective_settings({"chart_mode": "simplified"}, role="tester")):
    check("simplified overrides cloud (tester may set it)", R.resolve_chart_mode("claude-sonnet-5-5") == "simplified")

# ——— 4. probe round trip ———————————————————————————————————————————————————————————
print("4. probe round trip")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def run_program(code, ns):
    buf = io.StringIO()
    err = None
    with contextlib.redirect_stdout(buf):
        try:
            exec(code, ns)
        except Exception as e:  # noqa: BLE001
            err = {"ename": type(e).__name__, "evalue": str(e)}
    return buf.getvalue(), err


ns = {"confusion": {"labels": np.array([0.0, 1.0]), "matrix": np.array([[3, 1], [2, 4]]),
                    "threshold": np.float64(0.5)},
      "imp": pd.Series({"a": 0.3, "b": 0.1})}
out, err = run_program(figures.probe_code("confusion"), ns)
found, val = figures.parse_probe(out)
check("numpy dict serialised", err is None and found and val["matrix"] == [[3, 1], [2, 4]], (err, out[:200]))
check("validates after the round trip", figures.validate("confusion_matrix", val)[1] is None)
check("probe leaves no helper names", not any(k.startswith("_gads_fig") for k in ns))
found, val = figures.parse_probe(run_program(figures.probe_code("imp"), ns)[0])
check("pandas Series -> ranking dict", found and figures.validate("ranking", val)[1] is None, val)
found, val = figures.parse_probe(run_program(figures.probe_code("absent"), ns)[0])
check("unbound name -> null", found and val is None)
vc = pd.Series(["a", "b", "a", None]).value_counts()
ns.update(
    keyed={"labels": [0, 1], "matrix": [[1, 2], [3, 4]], "extra": {np.int64(1): 5}},
    dated={"d": {"n": 3, "missing": 0,
                 "top_values": pd.Series([1, 2], index=pd.to_datetime(["2024-01-01", "2024-01-02"])).to_dict()}},
    cats={"c": {"n": 4, "missing": 1, "top_values": vc}})
for name in ("keyed", "dated", "cats"):
    out, err = run_program(figures.probe_code(name), ns)
    found, val = figures.parse_probe(out)
    check(f"{name}: numpy / Timestamp keys serialised", err is None and found and val is not None, out[:200])
check("Timestamp-keyed distribution validates", figures.validate("distribution", figures.parse_probe(
    run_program(figures.probe_code("dated"), ns)[0])[1])[1] is None)


class Unjsonable:
    def __str__(self):
        raise RuntimeError("no str")


ns["weird"] = {"labels": Unjsonable()}
out, _ = run_program(figures.probe_code("weird"), ns)
check("unserialisable object -> error marker, not 'unbound'",
      figures.probe_error(out) and "RuntimeError" in figures.probe_error(out)
      and not figures.parse_probe(out)[0], out)
check("no helper names left after an error", not any(k.startswith("_gads_fig") or k == "_jf" for k in ns))

# ——— 5. executor ———————————————————————————————————————————————————————————————————
print("5. executor figure gate")
from gads.core import executor as ex  # noqa: E402
from gads.tools.sandbox import ExecutionResult  # noqa: E402


class LocalSandbox:
    def __init__(self):
        self.ns, self.programs = {}, []

    async def execute(self, code, project_id=None, session_id=None, workspace_id=None, timeout=600.0):
        self.programs.append(code)
        out, err = run_program(code, self.ns)
        state = {k: {"type": type(v).__name__} for k, v in self.ns.items()
                 if not k.startswith("_") and not callable(v) and not isinstance(v, types.ModuleType)}
        return ExecutionResult(stdout=out, stderr="", error=err, execution_time_ms=1, kernel_state=state)

    async def poll_logs(self, *a, **k):
        return None

    def list_workspace_files(self, *a, **k):
        return []


class SeqCoder:
    model = model_str = "local_model"
    last_render = None

    def __init__(self, codes):
        self.codes, self.calls, self.feedback = codes, 0, []

    async def run(self, inp, stream_callback=None):
        self.feedback.append(getattr(inp, "error_feedback", None) or getattr(inp, "previous_error", None))
        code = self.codes[min(self.calls, len(self.codes) - 1)]
        self.calls += 1
        return types.SimpleNamespace(content=types.SimpleNamespace(code=code), model_used=self.model)


CONTRACT = {"recipe_node_id": "confusion_matrix_plot", "required_variables": ["confusion"],
            "figure": {"kind": "confusion_matrix", "data": "confusion"}}


class FakeSession:
    contract = CONTRACT

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get(self, *a, **k):
        return types.SimpleNamespace(postcondition_json=FakeSession.contract, escalation_count=0)

    def add(self, *a, **k):
        pass

    def commit(self):
        pass


ex.Session = FakeSession
ex.record_error = lambda *a, **k: None
ex.record_resolution = lambda *a, **k: None
ex.common_pitfalls = lambda *a, **k: None
ex.RuntimeOracle.estimate_runtime = staticmethod(lambda *a, **k: 1.0)
ex.RuntimeOracle.log_execution = staticmethod(lambda *a, **k: None)


def manager(codes):
    m = object.__new__(ex.ExecutionManager)
    m.coder = SeqCoder(codes)
    m.sandbox = LocalSandbox()
    m.authoritative_state, m.file_schemas = {}, {}
    m.protected_state, m.protected_deep, m._pending_deep = {}, {}, []
    return m


pid = uuid.uuid4()
m = manager(["confusion = [[50, 10], [5, 35]]\n",
             "confusion = {'labels': [0, 1], 'matrix': [[50, 10], [5, 35]]}\n"])
with contextlib.redirect_stdout(io.StringIO()) as log:
    res, used = asyncio.run(m.run_task("Compute the confusion counts", pid, task_id=uuid.uuid4()))
check("wrong shape retried, right shape completes", res.error is None and m.coder.calls == 2,
      (res.error, m.coder.calls))
check("FigureDataError logged for attempt 1", "Figure data:" in log.getvalue() and "wrong shape" in log.getvalue())
check("result carries the validated figure",
      (res.figure or {}).get("kind") == "confusion_matrix" and res.figure["data"]["matrix"][1] == [5, 35], res.figure)
check("the shape error reached the Coder", any(f and "expected a dict" in str(f) for f in m.coder.feedback),
      m.coder.feedback)

FakeSession.contract = {"recipe_node_id": "x", "required_variables": ["y"]}
m = manager(["y = 1\n"])
with contextlib.redirect_stdout(io.StringIO()):
    res, _ = asyncio.run(m.run_task("plain step", pid, task_id=uuid.uuid4()))
check("no figure contract: not probed, no figure",
      res.error is None and res.figure is None and not any(figures.FIGURE_PREFIX in p for p in m.sandbox.programs))

# ——— 6. report ——————————————————————————————————————————————————————————————————————
print("6. report")
from gads.core import report_sections, reporting  # noqa: E402
task = types.SimpleNamespace(
    id=uuid.uuid4(), status="completed", assigned_to="local_model", error=None, description="x",
    postcondition_json={"recipe_node_id": "confusion_matrix_plot"},
    result_json={"model_used": "local_model", "stdout": "",
                 "figure": {"kind": "confusion_matrix", "data_var": "confusion",
                            "data": {"labels": ["no", "<b>yes</b>"], "matrix": [[50, 10], [5, 35]]}}})
secs = report_sections.build_sections([task], skeleton=[{"id": "confusion_matrix_plot", "title": "Confusion"}])
report_sections.finalize(secs)
sec = secs[0]
check("section carries the table and is not collapsed",
      sec["figure"] and sec["figure"]["table"]["rows"][0][0] == "no" and not sec["collapsed"], sec.get("figure"))
ptxt = report_sections.format_for_prompt(secs)
check("Synthesizer sees the numbers", "confusion matrix (`confusion`)" in ptxt and "50 | 10" in ptxt, ptxt)
md = reporting._build_markdown("p", "narr", [], {}, secs, [], None, None, None)
check("Markdown has the table", "| actual \\ predicted | no | <b>yes</b> | total |" in md, md[-600:])
from jinja2 import Environment, FileSystemLoader  # noqa: E402
env = Environment(loader=FileSystemLoader(os.path.join(os.path.dirname(reporting.__file__), "..", "templates")))
html = env.get_template("dashboard.html.j2").render(
    project_id="p", provenance=None, narrative="n", takeaways=[], cards=[], sections=secs,
    orphan_cards=[], run_usage=None, fmt_cost=report_sections.format_cost_value,
    fmt_tokens=report_sections.format_tokens_value, key_metrics={}, followups=[], infeasible=None)
check("dashboard renders the table", 'class="figure-table"' in html and "<td>35</td>" in html)
check("dashboard escapes labels", "<b>yes</b>" not in html and "&lt;b&gt;yes&lt;/b&gt;" in html)

print()
if failures:
    print(f"{len(failures)} FAILED: {failures}")
    sys.exit(1)
print("All chart-mode checks passed.")
