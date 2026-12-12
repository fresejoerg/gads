"""Project stages (approach_docs/042).

A project can run several full workflows one after another on the same workspace: an EDA,
then a classification model on the same data, then something else. Each launch is a STAGE:

- it has its own instruction (`Instruction.kind == "stage"`, `stage_no` 1, 2, ...);
- its run-level files (spec, dashboard, report, notebook, applied recipe, metrics.json) are
  kept in `stages/<NN>_<slug>/`, so a later stage never overwrites or merges into them;
- it leaves a record, `stages/<NN>_<slug>/stage.json`: instruction, recipe, outcome, the files
  it produced (with kind and producing step), its metrics. Later stages read these records as
  context ("EARLIER STAGES") and, where a recipe declares it, consume their outputs;
- it starts with a fresh kernel: files are the only interface between stages.

The workspace root keeps the data and every file a step writes; during stage n it also holds
stage n's run-level files, as before stages existed (the UI, downloads and the follow-up lane
keep working on the root). A single-stage project looks exactly as it always did, plus
`stages/01_<slug>/`.

Everything here is fail-open: a problem with the stage bookkeeping is logged and never stops a
workflow.
"""
import json
import os
import re
import shutil
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

STAGES_DIR = "stages"
RECORD = "stage.json"
# Files a workflow writes once per launch, at the workspace root.
RUN_FILES = ("workflow_spec.md", "final_dashboard.html", "research_report.md",
             "workflow_execution.py", "workflow_execution.ipynb", "metrics.json")
RUN_FILE_PATTERN = re.compile(r"^applied_recipe_.*\.md$")
# Never part of a stage's outputs or of the data: the stages themselves, upstream links.
_SKIP_DIRS = (STAGES_DIR, "upstream", ".ipynb_checkpoints", "__pycache__")
# The file types a dataset can arrive as (the upload allow-list, server.UPLOAD_EXTENSIONS).
DATA_EXTENSIONS = (".csv", ".parquet", ".xlsx", ".json", ".txt")

# Output kinds, from the file name. Recipes may declare more specific kinds (`provides`).
_KNOWN = {
    "eda_transformations.meta.json": "transformation_manifest",
    "eda_summary.md": "eda_summary",
}
_EXT_KIND = {
    (".csv", ".tsv", ".parquet", ".feather", ".xlsx", ".xls"): "table",
    (".png", ".jpg", ".jpeg", ".svg"): "figure",
    (".html",): "report",
    (".md", ".txt"): "text",
    (".joblib", ".pkl", ".pickle", ".pt", ".onnx", ".cbm", ".ubj"): "model",
    (".json",): "json",
}


def is_run_file(name: str) -> bool:
    base = os.path.basename(name)
    return name in RUN_FILES or bool(RUN_FILE_PATTERN.match(base) and "/" not in name)


def output_kind(name: str) -> str:
    base = os.path.basename(name)
    if base in _KNOWN:
        return _KNOWN[base]
    if base.startswith("transformed_") and base.endswith(".parquet"):
        return "prepared_partition"
    low = base.lower()
    for exts, kind in _EXT_KIND.items():
        if low.endswith(exts):
            return kind
    return "file"


def slugify(text: str, max_words: int = 6, max_len: int = 40) -> str:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())[:max_words]
    slug = "_".join(words)[:max_len].strip("_")
    return slug or "stage"


def stage_dirname(stage_no: int, slug: str) -> str:
    return f"{stage_no:02d}_{slug}"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def listing(workspace: str) -> Dict[str, List[float]]:
    """{relative path: [size, mtime]} of the workspace, without stages/ and upstream/."""
    out: Dict[str, List[float]] = {}
    if not os.path.isdir(workspace):
        return out
    for root, dirs, files in os.walk(workspace):
        rel_root = os.path.relpath(root, workspace)
        if rel_root == ".":
            dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        else:
            dirs[:] = [d for d in dirs if d not in ("__pycache__", ".ipynb_checkpoints")]
        for f in files:
            full = os.path.join(root, f)
            rel = os.path.relpath(full, workspace)
            try:
                st = os.stat(full)
                out[rel] = [float(st.st_size), float(st.st_mtime)]
            except OSError:
                continue
    return out


# ——— records on disk ————————————————————————————————————————————————————————————

def stage_dirs(workspace: str) -> List[str]:
    """Stage directory names in order (01_..., 02_...)."""
    root = os.path.join(workspace, STAGES_DIR)
    if not os.path.isdir(root):
        return []
    return sorted(d for d in os.listdir(root)
                  if re.match(r"^\d{2,}_", d) and os.path.isdir(os.path.join(root, d)))


def read_record(workspace: str, dirname: str) -> Optional[Dict[str, Any]]:
    try:
        with open(os.path.join(workspace, STAGES_DIR, dirname, RECORD)) as f:
            rec = json.load(f)
        rec.setdefault("dir", f"{STAGES_DIR}/{dirname}")
        return rec
    except Exception:
        return None


def records(workspace: str) -> List[Dict[str, Any]]:
    return [r for r in (read_record(workspace, d) for d in stage_dirs(workspace)) if r]


def _write_record(workspace: str, dirname: str, rec: Dict[str, Any]) -> None:
    d = os.path.join(workspace, STAGES_DIR, dirname)
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, RECORD + ".tmp")
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=2, default=str)
    os.replace(tmp, os.path.join(d, RECORD))


def record_for_instruction(workspace: str, instruction_id: Any) -> Optional[Dict[str, Any]]:
    for r in records(workspace):
        if str(r.get("instruction_id")) == str(instruction_id):
            return r
    return None


def earlier_outputs(workspace: str, before_stage: int) -> set:
    """Files produced by stages before `before_stage` (never data for a later stage)."""
    out = set()
    for r in records(workspace):
        if int(r.get("stage_no") or 0) < before_stage:
            out.update(o["file"] for o in r.get("outputs") or [] if o.get("file"))
    return out


def run_files_dir(workspace: str, instruction_id: Any) -> str:
    """Where a stage's run-level files are: its stage directory once archived, else the root."""
    rec = record_for_instruction(workspace, instruction_id)
    if rec and rec.get("archived"):
        return os.path.join(workspace, rec["dir"])
    return workspace


# ——— DB side ————————————————————————————————————————————————————————————————————

def _stage_instructions(session, project_id) -> List[Any]:
    """The project's stage instructions in order. Rows from before stages (kind NULL) count
    as a stage when a System init task carries them (that is what a workflow launch writes)."""
    from sqlmodel import select
    from gads.core.models import Instruction, Task
    rows = session.exec(select(Instruction).where(Instruction.project_id == project_id)
                        .order_by(Instruction.created_at.asc())).all()
    legacy = [r for r in rows if r.kind is None]
    launched = set()
    if legacy:
        for t in session.exec(select(Task).where(Task.project_id == project_id,
                                                 Task.assigned_to == "System")).all():
            if t.instruction_id is not None:
                launched.add(t.instruction_id)
    return [r for r in rows if r.kind == "stage" or (r.kind is None and r.id in launched)]


def stage_list(project_id) -> List[Dict[str, Any]]:
    """Stages of a project for the API/UI: number, instruction, links, record summary."""
    from sqlmodel import Session
    from gads.core.database import engine
    from gads.core.config import workspace_root
    ws = os.path.join(workspace_root(), str(project_id))
    recs = {str(r.get("instruction_id")): r for r in records(ws)}
    out = []
    with Session(engine) as s:
        rows = _stage_instructions(s, project_id)
        for i, ins in enumerate(rows, start=1):
            rec = recs.get(str(ins.id)) or {}
            # The latest stage's report is the root dashboard (follow-ups rebuild it there);
            # an earlier stage's is its archived copy.
            dash = None
            if i == len(rows) and os.path.isfile(os.path.join(ws, "final_dashboard.html")):
                dash = "final_dashboard.html"
            elif rec.get("dir") and os.path.isfile(os.path.join(ws, rec["dir"], "final_dashboard.html")):
                dash = f"{rec['dir']}/final_dashboard.html"
            out.append({
                "stage_no": ins.stage_no or i,
                "instruction_id": str(ins.id),
                "instruction": ins.content,
                "created_at": ins.created_at.isoformat() if ins.created_at else None,
                "links": ins.links_json or {},
                "dir": rec.get("dir"),
                "status": rec.get("status"),
                "recipe_id": rec.get("recipe_id"),
                "archived": bool(rec.get("archived")),
                "inherited_from": rec.get("inherited_from"),
                "n_outputs": len(rec.get("outputs") or []),
                "follows": rec.get("follows") or [],
                "recipe_choice": rec.get("recipe_choice"),
                "dashboard": dash,
                "latest": i == len(rows),
            })
    return out


# ——— lifecycle ——————————————————————————————————————————————————————————————————

def _archive_root_run_files(workspace: str, dirname: str, move: bool) -> List[str]:
    """Copy (or move) the root's run-level files into stages/<dirname>/."""
    dest = os.path.join(workspace, STAGES_DIR, dirname)
    os.makedirs(dest, exist_ok=True)
    done = []
    for name in sorted(os.listdir(workspace)):
        full = os.path.join(workspace, name)
        if not os.path.isfile(full) or not is_run_file(name):
            continue
        target = os.path.join(dest, name)
        if move:
            shutil.move(full, target)
        else:
            shutil.copy2(full, target)
        done.append(name)
    return done


def _outputs_from_tasks(session, project_id, instruction_id) -> Dict[str, str]:
    """{file: producing step} from the tasks' recorded artifact files."""
    from sqlmodel import select
    from gads.core.models import Task
    q = select(Task).where(Task.project_id == project_id)
    if instruction_id is not None:
        q = q.where(Task.instruction_id == instruction_id)
    out: Dict[str, str] = {}
    for t in session.exec(q.order_by(Task.created_at)).all():
        rj = t.result_json or {}
        node = ((t.postcondition_json or {}).get("recipe_node_id")
                or (t.description or "").split("\n")[0][:80])
        for f in rj.get("artifact_files") or []:
            name = f if isinstance(f, str) else (f.get("name") or f.get("path") if isinstance(f, dict) else None)
            if name:
                out.setdefault(str(name), node)
    return out


def _legacy_record(session, project_id, ins, stage_no: int, workspace: str) -> Dict[str, Any]:
    """Record for a stage that ran before stages existed: outputs from the tasks' artifact
    files, run-level files moved into its directory."""
    from gads.core.models import Project
    proj = session.get(Project, project_id)
    produced = _outputs_from_tasks(session, project_id, ins.id)
    slug = slugify(ins.content or (proj.name if proj else ""))
    dirname = stage_dirname(stage_no, slug)
    present = listing(workspace)
    outputs = [{"file": f, "kind": output_kind(f), "produced_by": step}
               for f, step in sorted(produced.items()) if f in present and not is_run_file(f)]
    rec = {"schema": 1, "stage_no": stage_no, "slug": slug, "instruction_id": str(ins.id),
           "instruction": ins.content, "status": "completed", "legacy": True,
           "outputs": outputs, "dir": f"{STAGES_DIR}/{dirname}"}
    return rec


def begin_stage(project_id, instruction_id) -> Dict[str, Any]:
    """Number the stage, archive the previous one's run-level files, write the running record.

    Returns {stage_no, dir, slug, earlier: [records]}; {} when bookkeeping fails."""
    from sqlmodel import Session
    from gads.core.database import engine
    from gads.core.config import workspace_root
    from gads.core.models import Instruction
    ws = os.path.join(workspace_root(), str(project_id))
    try:
        with Session(engine) as s:
            stages = _stage_instructions(s, project_id)
            ids = [r.id for r in stages]
            if instruction_id not in ids:
                ins = s.get(Instruction, instruction_id)
                if ins is None:
                    return {}
                ins.kind = "stage"
                stages.append(ins)
                ids.append(ins.id)
            stage_no = ids.index(instruction_id) + 1
            ins = stages[stage_no - 1]
            if ins.stage_no != stage_no or ins.kind != "stage":
                ins.stage_no, ins.kind = stage_no, "stage"
                s.add(ins)
                s.commit()
            existing = {str(r.get("instruction_id")): r for r in records(ws)}
            # Earlier stages: make sure each has a record and its run files are archived.
            for n, prev in enumerate(stages[:stage_no - 1], start=1):
                rec = existing.get(str(prev.id))
                if rec is None:
                    rec = _legacy_record(s, project_id, prev, n, ws)
                    dirname = os.path.basename(rec["dir"])
                    _archive_root_run_files(ws, dirname, move=(n == stage_no - 1))
                    rec["archived"] = True
                    _write_record(ws, dirname, rec)
                    existing[str(prev.id)] = rec
                elif not rec.get("archived"):
                    dirname = os.path.basename(rec["dir"])
                    _archive_root_run_files(ws, dirname, move=(n == stage_no - 1))
                    rec["archived"] = True
                    if rec.get("status") == "running":
                        rec["status"] = "interrupted"
                    _write_record(ws, dirname, rec)
            # The previous stage's run files were copied at its end; clear the root for this one.
            if stage_no > 1:
                for name in os.listdir(ws):
                    full = os.path.join(ws, name)
                    if os.path.isfile(full) and is_run_file(name):
                        os.remove(full)
            rec = existing.get(str(instruction_id))
            if rec is not None:          # a re-launch of the same instruction: keep its dir
                dirname = os.path.basename(rec["dir"])
                slug = rec.get("slug") or slugify(ins.content)
            else:
                slug = slugify(ins.content)
                dirname = stage_dirname(stage_no, slug)
            rec = {"schema": 1, "stage_no": stage_no, "slug": slug,
                   "instruction_id": str(instruction_id), "instruction": ins.content,
                   "status": "running", "started_at": _now(), "files_before": listing(ws),
                   "links": ins.links_json or {}, "dir": f"{STAGES_DIR}/{dirname}",
                   "archived": False}
            _write_record(ws, dirname, rec)
            earlier = [r for r in records(ws) if int(r.get("stage_no") or 0) < stage_no]
            print(f"  [Stages] Stage {stage_no} begins ({dirname}); "
                  f"{len(earlier)} earlier stage(s).", flush=True)
            return {"stage_no": stage_no, "dir": rec["dir"], "slug": slug, "earlier": earlier}
    except Exception as e:  # noqa: BLE001
        print(f"  [Stages] begin_stage failed (continuing without stage bookkeeping): "
              f"{type(e).__name__}: {e}", flush=True)
        return {}


def end_stage(project_id, instruction_id, status: str, recipe_id: Optional[str] = None,
              provides: Optional[List[Dict[str, Any]]] = None) -> None:
    """Finish the stage record: outputs, metrics, recipe, outcome; copy its run-level files."""
    from sqlmodel import Session
    from gads.core.database import engine
    from gads.core.config import workspace_root
    ws = os.path.join(workspace_root(), str(project_id))
    try:
        rec = record_for_instruction(ws, instruction_id)
        if rec is None:
            return
        dirname = os.path.basename(rec["dir"])
        before = rec.get("files_before") or {}
        now = listing(ws)
        with Session(engine) as s:
            produced = _outputs_from_tasks(s, project_id, uuid.UUID(str(instruction_id)))
        outputs = []
        for f, (size, mtime) in sorted(now.items()):
            if is_run_file(f):
                continue
            old = before.get(f)
            if old is not None and old[0] == size and abs(old[1] - mtime) < 1e-6:
                continue
            outputs.append({"file": f, "kind": output_kind(f),
                            "produced_by": produced.get(f) or produced.get(os.path.basename(f)),
                            "size_bytes": int(size), "changed": old is not None})
        kinds = {p.get("kind"): p for p in (provides or [])}
        for o in outputs:
            decl = next((p for p in (provides or []) if p.get("file") == os.path.basename(o["file"])), None)
            if decl:
                o["kind"] = decl.get("kind") or o["kind"]
                if decl.get("description"):
                    o["description"] = decl["description"]
        metrics = {}
        try:
            with open(os.path.join(ws, "metrics.json")) as f:
                metrics = json.load(f)
        except Exception:
            pass
        # The project row's narrative and kernel snapshot are overwritten by the next stage;
        # the record keeps this stage's own (the scorecard of an archived stage reads them).
        narrative, takeaways, kernel_vars = None, None, {}
        try:
            from gads.core.models import Project
            with Session(engine) as s:
                p = s.get(Project, uuid.UUID(str(project_id)))
                if p is not None:
                    narrative, takeaways = p.narrative, p.takeaways
                    kernel_vars = {k: v for k, v in (p.last_state_json or {}).items()
                                   if isinstance(v, dict) and "type" in v}
        except Exception:
            pass
        copied = _archive_root_run_files(ws, dirname, move=False)
        rec.update({"status": status, "finished_at": _now(), "recipe_id": recipe_id,
                    "outputs": outputs, "metrics": metrics, "run_files": copied,
                    "provides": sorted(k for k in kinds if k),
                    "narrative": narrative, "takeaways": takeaways,
                    "kernel_vars": kernel_vars})
        rec.pop("files_before", None)
        _write_record(ws, dirname, rec)
        print(f"  [Stages] Stage {rec.get('stage_no')} recorded: {status}, "
              f"{len(outputs)} output file(s).", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"  [Stages] end_stage failed: {type(e).__name__}: {e}", flush=True)


# ——— context for a later stage ——————————————————————————————————————————————————

def earlier_stages_context(workspace: str, stage_no: int, max_outputs: int = 25) -> str:
    """The EARLIER STAGES block for stage `stage_no` (empty for stage 1)."""
    if not stage_no or stage_no < 2:
        return ""
    recs = [r for r in records(workspace) if int(r.get("stage_no") or 0) < stage_no]
    if not recs:
        return ""
    lines = ["### EARLIER STAGES IN THIS PROJECT",
             "This is a NEW stage of an existing project. Earlier stages ran on the same "
             "workspace; their outputs are files you can read (paths relative to the "
             "workspace). Do the new instruction; do not redo an earlier stage's work, and do "
             "not modify its files — write new files under new names."]
    for r in recs:
        head = f"- Stage {r.get('stage_no')}: {str(r.get('instruction') or '').strip()[:300]}"
        meta = [f"status {r.get('status')}"]
        if r.get("recipe_id"):
            meta.append(f"recipe {r['recipe_id']}")
        if r.get("inherited_from"):
            meta.append(f"inherited from project {r['inherited_from'].get('project_id')}")
        lines.append(head + f" ({', '.join(meta)})")
        outs = r.get("outputs") or []
        for o in outs[:max_outputs]:
            desc = f" — {o['description']}" if o.get("description") else ""
            by = f" (from step {o['produced_by']})" if o.get("produced_by") else ""
            lines.append(f"    {o['file']} [{o.get('kind')}]{by}{desc}")
        if len(outs) > max_outputs:
            lines.append(f"    … {len(outs) - max_outputs} more file(s)")
        m = {k: v for k, v in (r.get("metrics") or {}).items() if isinstance(v, (int, float))}
        if m:
            shown = ", ".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}"
                              for k, v in list(m.items())[:15])
            lines.append(f"    metrics: {shown}")
        if r.get("dir"):
            lines.append(f"    its report and spec: {r['dir']}/")
    return "\n".join(lines)


# ——— which tasks and artifacts belong to a stage ———————————————————————————————————

def stage_window(session, project_id, instruction_id=None):
    """(stage instruction, start, end) for a stage; the latest stage when instruction_id is
    None. end is the next stage's start (None for the latest). (None, None, None) when the
    project has no stage instructions (legacy rows without ids)."""
    rows = _stage_instructions(session, project_id)
    if not rows:
        return None, None, None
    if instruction_id is None:
        idx = len(rows) - 1
    else:
        ids = [str(r.id) for r in rows]
        if str(instruction_id) not in ids:
            return None, None, None
        idx = ids.index(str(instruction_id))
    start = rows[idx].created_at
    end = rows[idx + 1].created_at if idx + 1 < len(rows) else None
    return rows[idx], start, end


def stage_tasks(session, project_id, instruction_id=None, include_followups: bool = True):
    """The tasks of one stage: its own workflow tasks plus, optionally, the follow-up tasks
    made while it was the latest stage. A project without stage instructions returns every
    task (the behaviour from before stages)."""
    from sqlmodel import select
    from gads.core.models import Instruction, Task
    ins, start, end = stage_window(session, project_id, instruction_id)
    q = select(Task).where(Task.project_id == project_id).order_by(Task.created_at)
    tasks = session.exec(q).all()
    if ins is None:
        return tasks
    fu_ids = set()
    if include_followups:
        for i in session.exec(select(Instruction).where(Instruction.project_id == project_id)).all():
            if i.kind == "followup" and i.created_at and i.created_at >= start and (end is None or i.created_at < end):
                fu_ids.add(i.id)
    return [t for t in tasks if t.instruction_id == ins.id or t.instruction_id in fu_ids]


# Workflow tasks that are pipeline agents, not the stage's own work.
_PIPELINE_AGENTS = {"System", "DataAnalyzer", "DataSampler", "SpecDrafter", "Router", "Planner",
                    "PlanCritique", "CompletenessVerifier", "Synthesizer", "Critique"}


def latest_stage_model(session, project_id) -> Optional[str]:
    """The model that most recently did the latest stage's actual work: its last completed
    execution step (not a pipeline agent, not a follow-up). A cloud-fallback step counts as
    the cloud model it escalated to; a native step (no model) is skipped. None when the
    stage has no such step."""
    tasks = stage_tasks(session, project_id, include_followups=False)
    for t in sorted(tasks, key=lambda x: x.created_at or datetime.min, reverse=True):
        if t.status != "completed" or (t.assigned_to or "") in _PIPELINE_AGENTS:
            continue
        used = str((t.result_json or {}).get("model_used") or t.assigned_to or "")
        if used.startswith("cloud_fallback:"):
            used = used.split(":", 1)[1]
        if not used or used.startswith("native") or used.startswith("none"):
            continue
        return used
    return None


def stage_artifacts(session, project_id, tasks, instruction_id=None):
    """Artifacts of a stage: those stamped with one of its tasks, plus unstamped ones created
    during it (artifacts from before the provenance stamp)."""
    from sqlmodel import select
    from gads.core.models import Artifact
    arts = session.exec(select(Artifact).where(Artifact.project_id == project_id)
                        .order_by(Artifact.created_at)).all()
    ins, start, end = stage_window(session, project_id, instruction_id)
    if ins is None:
        return arts
    task_ids = {str(t.id) for t in tasks}
    out = []
    for a in arts:
        tid = (a.content_json or {}).get("task_id")
        if tid:
            if str(tid) in task_ids:
                out.append(a)
        elif a.created_at and a.created_at >= start and (end is None or a.created_at < end):
            out.append(a)
    return out


def update_record(workspace: str, instruction_id: Any, **fields) -> None:
    """Merge fields into a stage's record (fail-open)."""
    try:
        rec = record_for_instruction(workspace, instruction_id)
        if rec is None:
            return
        rec.update(fields)
        _write_record(workspace, os.path.basename(rec["dir"]), rec)
    except Exception as e:  # noqa: BLE001
        print(f"  [Stages] could not update record: {e}", flush=True)


def available_kinds(workspace: str, stage_no: int) -> Dict[str, Dict[str, Any]]:
    """Output kinds earlier stages left that still exist: {kind: {file, stage_no}}. The
    latest stage that provided a kind wins."""
    out: Dict[str, Dict[str, Any]] = {}
    for r in records(workspace):
        n = int(r.get("stage_no") or 0)
        if n >= stage_no or r.get("status") not in ("completed", None):
            continue
        for o in r.get("outputs") or []:
            k, f = o.get("kind"), o.get("file")
            if k and f and os.path.exists(os.path.join(workspace, f)):
                if k not in out or out[k]["stage_no"] <= n:
                    out[k] = {"file": f, "stage_no": n}
    return out


# ——— re-running a stage in a new project (approach_docs/042 phase D) ————————————————

def data_files(workspace: str, schemas: Optional[Dict[str, Any]] = None) -> List[str]:
    """The project's DATA at the workspace root: dataset links and profiled files that no
    stage recorded as an output and that are not run files.

    Without a profile (`schemas` empty: before 2026-12-10 `__schemas__` was never saved,
    the probes changed the JSON column in place), a plain file of a dataset type counts
    as data only in a staged project, where stage records name every step output."""
    recs = records(workspace)
    outs = set()
    for r in recs:
        outs |= {o.get("file") for o in r.get("outputs") or []}
    by_type = not schemas and bool(recs)
    names = []
    for name in sorted(os.listdir(workspace)) if os.path.isdir(workspace) else []:
        full = os.path.join(workspace, name)
        if name in _SKIP_DIRS or name in outs or is_run_file(name) or name.startswith("."):
            continue
        if os.path.islink(full):
            names.append(name)
        elif os.path.isfile(full) and (name in (schemas or {})
                                       or (by_type and name.lower().endswith(DATA_EXTENSIONS))):
            names.append(name)
    return names


def prepare_rerun(src_pid, stage_no: int, new_pid, session) -> Dict[str, Any]:
    """Fill a NEW project's workspace and DB for re-running stage `stage_no` of `src_pid`.

    The new project gets the source's data (links stay links, other files are copied) and
    its stages 1..stage_no-1 as INHERITED stages: their outputs and stage directories are
    copied (never linked, so the new project cannot write into the old one) and each gets
    a `stage` instruction marked inherited. Returns {inherited: [n…], data: [files],
    source_instruction} for the caller, which creates and launches the re-run instruction.
    Raises ValueError for an unknown stage."""
    from gads.core.config import workspace_root
    from gads.core.models import Instruction, Project
    src_ws = os.path.join(workspace_root(), str(src_pid))
    dst_ws = os.path.join(workspace_root(), str(new_pid))
    os.makedirs(dst_ws, exist_ok=True)
    rows = _stage_instructions(session, src_pid)
    if not 1 <= stage_no <= len(rows):
        raise ValueError(f"project has {len(rows)} stage(s); no stage {stage_no}")
    src = session.get(Project, src_pid)
    schemas = ((src.last_state_json or {}).get("__schemas__") or {}) if src else {}

    data = data_files(src_ws, schemas)
    for name in data:
        s_full, d_full = os.path.join(src_ws, name), os.path.join(dst_ws, name)
        if os.path.lexists(d_full):
            continue
        if os.path.islink(s_full):
            os.symlink(os.path.realpath(s_full), d_full)   # same read-only dataset source
        else:
            shutil.copy2(s_full, d_full)
    if os.path.isdir(os.path.join(src_ws, "upstream")) and not os.path.exists(os.path.join(dst_ws, "upstream")):
        # artifacts_from links are relative to the workspaces root: valid at the same depth.
        shutil.copytree(os.path.join(src_ws, "upstream"), os.path.join(dst_ws, "upstream"), symlinks=True)

    recs = {str(r.get("instruction_id")): r for r in records(src_ws)}
    inherited = []
    base = datetime.now()
    for n, ins in enumerate(rows[:stage_no - 1], start=1):
        rec = dict(recs.get(str(ins.id)) or {})
        new_ins = Instruction(project_id=new_pid, content=ins.content, kind="stage", stage_no=n,
                              created_at=base.replace(microsecond=0) - timedelta(seconds=stage_no - n),
                              links_json={"inherited_from": {"project_id": str(src_pid), "stage_no": n,
                                                             "instruction_id": str(ins.id)}})
        session.add(new_ins)
        session.flush()
        for o in rec.get("outputs") or []:
            f = o.get("file")
            s_full, d_full = os.path.join(src_ws, f), os.path.join(dst_ws, f)
            if f and os.path.isfile(s_full) and not os.path.lexists(d_full):
                os.makedirs(os.path.dirname(d_full), exist_ok=True)
                shutil.copy2(s_full, d_full)
        if rec.get("dir") and os.path.isdir(os.path.join(src_ws, rec["dir"])):
            shutil.copytree(os.path.join(src_ws, rec["dir"]), os.path.join(dst_ws, rec["dir"]),
                            dirs_exist_ok=True)
        if rec:
            rec.update({"instruction_id": str(new_ins.id), "archived": True,
                        "inherited_from": {"project_id": str(src_pid), "stage_no": n,
                                           "instruction_id": str(ins.id)}})
            rec.pop("files_before", None)
            _write_record(dst_ws, os.path.basename(rec["dir"]), rec)
        inherited.append(n)
    return {"inherited": inherited, "data": data, "source_instruction": rows[stage_no - 1]}


def link_rerun(session, src_ins, src_pid, stage_no: int, new_ins, new_pid) -> None:
    """Record the re-run both ways: `rerun_of` on the new stage, `reruns` on the source."""
    new_ins.links_json = {**(new_ins.links_json or {}),
                          "rerun_of": {"project_id": str(src_pid), "stage_no": stage_no,
                                       "instruction_id": str(src_ins.id)}}
    links = dict(src_ins.links_json or {})
    links["reruns"] = list(links.get("reruns") or []) + [
        {"project_id": str(new_pid), "stage_no": stage_no, "instruction_id": str(new_ins.id),
         "at": _now()}]
    src_ins.links_json = links
    session.add(new_ins)
    session.add(src_ins)
