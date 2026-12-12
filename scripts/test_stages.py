"""Regression guard for project stages (approach_docs/042). No LLM, no sandbox.

Runs against a SCRATCH Postgres database (`gads_stages_test`, wiped each run), never the
research DB; workspaces live in a temp dir.

    docker exec litellm_db psql -U llmuser -d gads -c "create database gads_stages_test"  # once
    PYTHONPATH=src uv run python scripts/test_stages.py

Covers: stage numbering; the previous stage's run-level files archived, the root cleared for
the next stage (so stage 2 never reloads stage 1's workflow_spec.md); outputs recorded without
data or run files; earlier outputs never treated as data; the EARLIER STAGES context; task and
artifact scoping per stage (follow-ups belong to the stage they were made in); the run record
and scorecard per stage; a project from before stages becomes stage 1 with a legacy record.
"""
import json
import os
import shutil
import sys
import tempfile
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="gads_stages_"))
WS_ROOT = TMP / "workspaces"
WS_ROOT.mkdir()
_real = os.environ.get("GADS_DATABASE_URL") or dotenv_values(ROOT / ".env").get("GADS_DATABASE_URL", "")
if not _real:
    sys.exit("GADS_DATABASE_URL not found (env or .env)")
SCRATCH_URL = _real.rsplit("/", 1)[0] + "/gads_stages_test"
assert SCRATCH_URL != _real
os.environ.update({"GADS_DATABASE_URL": SCRATCH_URL, "GADS_WORKSPACE_ROOT": str(WS_ROOT),
                   "GADS_OTEL_ENDPOINT": "", "GADS_DISTILL_CAPTURE": "false"})
sys.path.insert(0, str(ROOT / "src"))

from sqlmodel import SQLModel, Session  # noqa: E402

from gads.core.database import engine, init_db  # noqa: E402
from gads.core import models  # noqa: E402,F401
from gads.core.models import Artifact, Instruction, Project, Task  # noqa: E402
from gads.core import stages  # noqa: E402

FAILS = []


def check(cond, label, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {label}{('  — ' + str(detail)) if detail and not cond else ''}")
    if not cond:
        FAILS.append(label)


assert "gads_stages_test" in str(engine.url), engine.url
SQLModel.metadata.drop_all(engine)
init_db()


def write(ws, name, text="x"):
    p = Path(ws) / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def new_project(name="p"):
    with Session(engine) as s:
        p = Project(name=name, objective="")
        s.add(p); s.commit(); s.refresh(p)
        ws = WS_ROOT / str(p.id)
        ws.mkdir()
        return p.id, ws


def add_instruction(pid, content, kind="stage", at=None):
    with Session(engine) as s:
        i = Instruction(project_id=pid, content=content, kind=kind,
                        created_at=at or datetime.now())
        s.add(i); s.commit(); s.refresh(i)
        return i.id


def add_task(pid, iid, assigned_to, status="completed", result=None, node=None, at=None):
    with Session(engine) as s:
        t = Task(project_id=pid, instruction_id=iid, description=f"{assigned_to} task",
                 assigned_to=assigned_to, status=status, result_json=result or {},
                 postcondition_json={"recipe_node_id": node} if node else None,
                 created_at=at or datetime.now())
        s.add(t); s.commit(); s.refresh(t)
        return t.id


def init_task(pid, iid):
    from gads.eval.record import INIT_TASK_PREFIX
    with Session(engine) as s:
        t = Task(project_id=pid, instruction_id=iid, description=INIT_TASK_PREFIX + " re-syncing kernel...",
                 assigned_to="System", status="completed")
        s.add(t); s.commit()


print("1. two stages on one project")
pid, ws = new_project("two stages")
write(ws, "adult.csv", "a,b\n1,2\n")
i1 = add_instruction(pid, "Do an exploratory data analysis of adult.csv")
init_task(pid, i1)
info1 = stages.begin_stage(pid, i1)
check(info1.get("stage_no") == 1, "first launch is stage 1", info1)
time.sleep(0.05)
# stage 1 works: outputs + run-level files at the root
write(ws, "eda_transformations.meta.json", '{"files": {"adult.csv": {}}}')
write(ws, "figures/target.png", "png")
for f in ("workflow_spec.md", "final_dashboard.html", "research_report.md", "workflow_execution.py"):
    write(ws, f, f"stage1 {f}")
write(ws, "metrics.json", json.dumps({"n_rows": 2}))
write(ws, "applied_recipe_tabular_eda.descriptive.standard.md", "---\nversion: 1.1.1\n---\n")
t1 = add_task(pid, i1, "local_model", node="recommend_transformations",
              result={"artifact_files": ["eda_transformations.meta.json"]})
with Session(engine) as s:
    s.add(Artifact(project_id=pid, type="plot", description="target", agent_id="c",
                   content_json={"task_id": str(t1)})); s.commit()
stages.end_stage(pid, i1, "completed", recipe_id="tabular_eda.descriptive.standard",
                 provides=[{"kind": "transformation_manifest", "file": "eda_transformations.meta.json",
                            "description": "per-column decisions + split"}])
r1 = stages.record_for_instruction(str(ws), i1)
outs = {o["file"]: o for o in r1["outputs"]}
check(set(outs) == {"eda_transformations.meta.json", "figures/target.png"},
      "stage 1 outputs = the files it wrote, no data, no run files", sorted(outs))
check(outs["eda_transformations.meta.json"]["kind"] == "transformation_manifest"
      and outs["eda_transformations.meta.json"].get("produced_by") == "recommend_transformations",
      "output kind and producing step recorded", outs.get("eda_transformations.meta.json"))
check(r1["metrics"] == {"n_rows": 2} and r1["recipe_id"] == "tabular_eda.descriptive.standard",
      "metrics and recipe recorded")
check((ws / r1["dir"] / "final_dashboard.html").exists() and (ws / "final_dashboard.html").exists(),
      "run files copied into the stage dir, still at the root for the UI")

# a follow-up while stage 1 is the latest
time.sleep(0.05)
fu1 = add_instruction(pid, "plot age histogram", kind="followup")
tf1 = add_task(pid, fu1, "FollowUp", result={"mode": "followup", "code": "x=1"})
time.sleep(0.05)

i2 = add_instruction(pid, "Train a classification model for the income class")
init_task(pid, i2)
info2 = stages.begin_stage(pid, i2)
check(info2.get("stage_no") == 2, "second launch is stage 2", info2)
check(not (ws / "workflow_spec.md").exists() and not (ws / "metrics.json").exists()
      and not list(ws.glob("applied_recipe_*.md")),
      "root cleared of stage 1's run files (stage 2 drafts its own spec)")
r1 = stages.record_for_instruction(str(ws), i1)
check(r1.get("archived") and (ws / r1["dir"] / "workflow_spec.md").read_text() == "stage1 workflow_spec.md",
      "stage 1 archived with its own spec")
check((ws / "adult.csv").exists() and (ws / "eda_transformations.meta.json").exists(),
      "data and stage 1's outputs stay in the workspace")
eo = stages.earlier_outputs(str(ws), 2)
check("eda_transformations.meta.json" in eo and "adult.csv" not in eo,
      "earlier outputs are not data; the dataset is", sorted(eo))
ctx = stages.earlier_stages_context(str(ws), 2)
check("Stage 1" in ctx and "eda_transformations.meta.json [transformation_manifest]" in ctx
      and "per-column decisions" in ctx and "n_rows=2" in ctx,
      "EARLIER STAGES context lists stage 1, its outputs and metrics", ctx[:400])
check(stages.earlier_stages_context(str(ws), 1) == "", "no context for stage 1")

time.sleep(0.05)
t2 = add_task(pid, i2, "local_model", node="train", result={"code": "fit()"})
with Session(engine) as s:
    s.add(Artifact(project_id=pid, type="plot", description="roc", agent_id="c",
                   content_json={"task_id": str(t2)})); s.commit()
write(ws, "metrics.json", json.dumps({"roc_auc": 0.9}))
write(ws, "final_dashboard.html", "stage2 dashboard")
write(ws, "model.joblib", "m")
stages.end_stage(pid, i2, "completed", recipe_id="binary_classification.tabular.standard")
r2 = stages.record_for_instruction(str(ws), i2)
check({o["file"] for o in r2["outputs"]} == {"model.joblib"}, "stage 2 outputs only its own",
      [o["file"] for o in r2["outputs"]])

print("\n2. task and artifact scoping")
with Session(engine) as s:
    st1 = {str(t.id) for t in stages.stage_tasks(s, pid, i1)}
    st2 = {str(t.id) for t in stages.stage_tasks(s, pid, i2)}
    latest = {str(t.id) for t in stages.stage_tasks(s, pid)}
    a1 = stages.stage_artifacts(s, pid, stages.stage_tasks(s, pid, i1), i1)
    a2 = stages.stage_artifacts(s, pid, stages.stage_tasks(s, pid, i2), i2)
check(str(t1) in st1 and str(tf1) in st1 and str(t2) not in st1,
      "stage 1 = its tasks + the follow-up made during it")
check(str(t2) in st2 and str(t1) not in st2 and str(tf1) not in st2, "stage 2 = its own tasks")
check(latest == st2, "no instruction given = the latest stage")
check([a.description for a in a1] == ["target"] and [a.description for a in a2] == ["roc"],
      "artifacts follow their task's stage")

print("\n3. run record and scorecard per stage")
from gads.eval.record import load_run  # noqa: E402
from gads.eval.scorecard import scorecard_name  # noqa: E402
rec1, rec2 = load_run(pid, stage=1), load_run(pid, stage=2)
check(rec1.stage_no == 1 and rec2.stage_no == 2 and rec2.n_stages == 2, "stage numbers on the record")
check(rec1.metrics_json() == {"n_rows": 2} and rec2.metrics_json() == {"roc_auc": 0.9},
      "metrics.json read from the right stage", (rec1.metrics_json(), rec2.metrics_json()))
check(rec1.applied_recipe_version() == "1.1.1", "stage 1's applied recipe found in its dir")
check(rec1.workspace_file("adult.csv") is not None, "data still read from the root")
check({t.task_id if hasattr(t, "task_id") else t.id for t in rec2.tasks}.isdisjoint(
      {t.task_id if hasattr(t, "task_id") else t.id for t in rec1.tasks}), "tasks do not overlap")
check(scorecard_name("P", 1) == "P.json" and scorecard_name("P", 2) == "P__s2.json"
      and scorecard_name("P", None) == "P.json", "scorecard file per stage")

print("\n4. a project from before stages")
pid3, ws3 = new_project("legacy")
write(ws3, "data.csv", "a\n1\n")
with Session(engine) as s:
    old = Instruction(project_id=pid3, content="old objective", created_at=datetime.now() - timedelta(days=1))
    s.add(old); s.commit(); s.refresh(old)
    oid = old.id
init_task(pid3, oid)
add_task(pid3, oid, "local_model", result={"artifact_files": ["plot.png"]})
write(ws3, "plot.png", "png")
write(ws3, "final_dashboard.html", "old dashboard")
write(ws3, "workflow_spec.md", "old spec")
n3 = add_instruction(pid3, "now model it")
init_task(pid3, n3)
info3 = stages.begin_stage(pid3, n3)
check(info3.get("stage_no") == 2, "a launch on a pre-stage project is stage 2", info3)
lr = stages.record_for_instruction(str(ws3), oid)
check(lr and lr.get("legacy") and [o["file"] for o in lr["outputs"]] == ["plot.png"],
      "legacy stage 1 recorded from its tasks' artifact files", lr)
check(lr and (ws3 / lr["dir"] / "workflow_spec.md").exists() and not (ws3 / "workflow_spec.md").exists(),
      "legacy run files moved into stage 1's dir")
check("plot.png" in stages.earlier_outputs(str(ws3), 2) and "data.csv" not in stages.earlier_outputs(str(ws3), 2),
      "legacy outputs vs data")

print("\n5. following an earlier stage (recipe provides/consumes)")
from gads.core.knowledge import KnowledgeRegistry, apply_consumes  # noqa: E402
kinds = stages.available_kinds(str(ws), 2)
check(kinds.get("transformation_manifest", {}).get("file") == "eda_transformations.meta.json"
      and kinds["transformation_manifest"]["stage_no"] == 1, "stage 1's manifest is available to stage 2", kinds)
check(stages.available_kinds(str(ws), 1) == {}, "nothing is available to stage 1")
reg = KnowledgeRegistry(str(ROOT / "src/gads/knowledge/recipes"))
eda = reg.get_recipe("tabular_eda.descriptive.standard")
check("transformation_manifest" in [x.kind for x in eda.provides], "the EDA recipe provides a manifest")
for rid, replaced in (("binary_classification.tabular.standard", ["preprocessing_pipeline", "stratified_split"]),
                      ("tabular_supervised.selection.classification", ["load_prepared_data"])):
    rec = reg.get_recipe(rid)
    new, applied = apply_consumes(rec, kinds)
    ids = [t.id for t in new.dag]
    produced_before = {v for t in rec.dag if t.id in replaced for v in t.produces}
    node = next(t for t in new.dag if t.id == "follow_eda_manifest")
    check(applied and applied[0]["replaced"] == sorted(replaced) and not set(replaced) & set(ids)
          and produced_before <= set(node.produces), f"{rid}: follows the manifest", applied)
    check(all(d in ids for t in new.dag for d in t.depends_on), f"{rid}: no dangling dependency")
    check("eda_transformations.meta.json" in node.intent and "{file}" not in (node.fallback_call or ""),
          f"{rid}: the node names the manifest file")
    check([t.id for t in rec.dag] != ids and apply_consumes(rec, {})[0] is rec,
          f"{rid}: the registry's recipe is untouched; no earlier stage = unchanged")

print("\n5b. choosing among recipes that satisfy the objective")
from gads.core.knowledge import choose_recipe  # noqa: E402
ag, sel, basic = (reg.get_recipe(i) for i in ("tabular_automl.autogluon.standard",
                                               "tabular_supervised.selection.classification",
                                               "binary_classification.tabular.standard"))
check(basic.complexity == "basic" and ag.complexity == "advanced" and sel.complexity == "advanced",
      "classification recipes declare their complexity")
pick = choose_recipe([ag, sel, basic], ag.id)
check(pick["chosen"].id == basic.id and "most basic" in pick["rule"], "the most basic satisfying recipe wins", pick["rule"])
pick = choose_recipe([ag, sel], ag.id)
check(pick["chosen"].id == ag.id, "equally basic: the Router's choice stands", pick["rule"])
pick = choose_recipe([ag, sel], ag.id, {"transformation_manifest": {"file": "m", "stage_no": 1}})
check(pick["chosen"].id == sel.id and "follows" in pick["rule"], "a later stage prefers the recipe that follows", pick["rule"])
pick = choose_recipe([ag], ag.id, {"transformation_manifest": {}})
check(pick["chosen"].id == ag.id and pick["rule"].startswith("only"), "a single candidate is kept")
from gads.agents.router import RouterOutput  # noqa: E402
check("satisfying_recipe_ids" in RouterOutput.model_json_schema()["properties"], "Router lists satisfying recipes")
from gads.core.reporting import _choice_for_reader  # noqa: E402
rd = _choice_for_reader({"recipe_id": basic.id, "rule": "r", "router_choice": ag.id, "reasoning": "why",
                         "candidates": [{"id": ag.id, "complexity": "advanced"}, {"id": basic.id}]}, basic.id)
check(rd and rd["router_choice"] == ag.id and rd["others"] == [f"{ag.id} (advanced)"] and rd["reasoning"] == "why",
      "the report states the rule, the Router's proposal and the alternatives")
check(_choice_for_reader({"recipe_id": "x"}, "y") is None, "a choice for another recipe is not shown")

print("\n6. stage list for the API")
lst = stages.stage_list(pid)
check([x["stage_no"] for x in lst] == [1, 2] and lst[0]["status"] == "completed"
      and lst[0]["recipe_id"] == "tabular_eda.descriptive.standard", "stage list", lst)

print("\n7. re-running stage 2 in a new project")
ds = TMP / "datasets"; ds.mkdir()
(ds / "real.csv").write_text("a\n1\n")
os.symlink(ds / "real.csv", ws / "linked.csv")
with Session(engine) as s:
    p = s.get(Project, pid); p.last_state_json = {"__schemas__": {"adult.csv": {}, "linked.csv": {}}}
    s.add(p); s.commit()
pid_b, ws_b = new_project("re-run")
with Session(engine) as s:
    prep = stages.prepare_rerun(pid, 2, pid_b, s)
    ins_b = Instruction(project_id=pid_b, content="Train a classification model (edited)", kind="stage")
    s.add(ins_b); s.flush()
    stages.link_rerun(s, s.get(Instruction, prep["source_instruction"].id), pid, 2, ins_b, pid_b)
    s.commit()
    ib = ins_b.id
check(sorted(prep["data"]) == ["adult.csv", "linked.csv"] and prep["inherited"] == [1],
      "data = profiled files + dataset links, no outputs; stage 1 inherited", prep)
check(sorted(stages.data_files(str(ws), {})) == ["adult.csv", "linked.csv"],
      "without a profile: dataset-type files no stage produced count as data (lost __schemas__)",
      stages.data_files(str(ws), {}))
check((ws_b / "linked.csv").is_symlink() and os.path.realpath(ws_b / "linked.csv") == str(ds / "real.csv")
      and (ws_b / "adult.csv").is_file() and not (ws_b / "adult.csv").is_symlink(),
      "dataset links stay links to the source, other data copied")
check((ws_b / "eda_transformations.meta.json").is_file() and not (ws_b / "eda_transformations.meta.json").is_symlink()
      and not (ws_b / "model.joblib").exists(), "stage 1 outputs copied, stage 2's not")
init_task(pid_b, ib)
info_b = stages.begin_stage(pid_b, ib)
check(info_b.get("stage_no") == 2, "the re-run is stage 2 of the new project", info_b)
check("transformation_manifest" in stages.available_kinds(str(ws_b), 2),
      "the re-run can follow the inherited manifest")
lst_b = stages.stage_list(pid_b)
check(lst_b[0].get("inherited_from", {}).get("project_id") == str(pid)
      and lst_b[1]["links"].get("rerun_of", {}).get("stage_no") == 2,
      "inherited stage and rerun_of link shown", lst_b)
lst_a = stages.stage_list(pid)
check([r["project_id"] for r in lst_a[1]["links"].get("reruns", [])] == [str(pid_b)],
      "the source stage lists its re-run", lst_a[1]["links"])
check(not (ws / "stages" / lst_b[0]["dir"].split("/")[-1] / "x").exists()
      and stages.record_for_instruction(str(ws), i1).get("instruction_id") == str(i1),
      "the source project's records are untouched")

# --- latest_stage_model: the admin follow-up's default model ----------------------------
from types import SimpleNamespace as _N  # noqa: E402
_t0 = datetime(2026, 12, 8)


def _T(i, who, used=None, status="completed"):
    return _N(created_at=_t0 + timedelta(minutes=i), assigned_to=who, status=status,
              result_json={"model_used": used} if used else {})


_real_stage_tasks = stages.stage_tasks
for _name, _tasks, _want in [
    ("cloud coder, then pipeline agents", [_T(1, "m-cloud", "m-cloud"), _T(2, "Synthesizer", "x"), _T(3, "System")], "m-cloud"),
    ("a native step is skipped", [_T(1, "local_model", "local_model"), _T(2, "local_model", "native_fallback:gads_x")], "local_model"),
    ("cloud fallback counts as its cloud model", [_T(1, "local_model", "cloud_fallback:m-c")], "m-c"),
    ("failed step skipped", [_T(1, "m-a", "m-a"), _T(2, "m-b", status="failed")], "m-a"),
    ("only pipeline agents: None", [_T(1, "Planner", "none (deterministic)")], None),
]:
    stages.stage_tasks = lambda s, p, include_followups=True, _t=_tasks: _t
    _got = stages.latest_stage_model(None, None)
    check(_got == _want, f"latest_stage_model: {_name}", _got)
stages.stage_tasks = _real_stage_tasks

shutil.rmtree(TMP, ignore_errors=True)
print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILURE(S): ' + ', '.join(FAILS)}")
sys.exit(1 if FAILS else 0)
