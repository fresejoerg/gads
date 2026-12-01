"""Regression guard for the final Critique's typed verdict and ledger (approach_docs/040), no LLM, no DB.

1. CritiqueOutput: approval derived from findings, near-miss labels coerced, junk dropped,
   computed fields in model_dump() but absent from the schema the model fills.
2. critique_ledger: RUN FACTS and the attempt-scoped task log from stand-in task rows; the
   verdict record; ledger append/read on a temp path.
3. scripts/critique_report.py: clustering, candidate thresholds (model capability is never a
   candidate), calibration against a temp scorecard dir.

    PYTHONPATH=src uv run python scripts/test_critique.py
"""
import json
import os
import sys
import tempfile
import uuid
from datetime import datetime, timedelta
from types import SimpleNamespace

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
os.environ.setdefault("GADS_DATABASE_URL", "postgresql://unused/unused")  # import-time guard only

from gads.agents.workers.critique import CritiqueOutput  # noqa: E402
from gads.core import critique_ledger  # noqa: E402
import critique_report  # noqa: E402

failures = []


def check(label, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{('  — ' + str(detail)) if detail and not ok else ''}")
    if not ok:
        failures.append(label)


print("1. CritiqueOutput")
schema = json.dumps(CritiqueOutput.model_json_schema())
check("is_approved / critique_feedback not in the model's schema",
      "is_approved" not in schema and "critique_feedback" not in schema)
empty = CritiqueOutput()
check("no findings -> approved", empty.is_approved is True)
o = CritiqueOutput(findings=[
    {"severity": "BLOCKER", "category": "objective gap", "finding": "missing plot", "addressable_by": "Execution"},
    {"severity": "meh", "category": "nonsense", "finding": "odd"},
    "",
    {"severity": "warning", "finding": ""},
], redundant_artifacts="dup.png")
check("blocker -> not approved", o.is_approved is False)
check("near-miss labels coerced", (o.findings[0].severity, o.findings[0].category, o.findings[0].addressable_by)
      == ("blocker", "objective_gap", "execution"), o.findings[0])
check("unknown labels -> warning/other", (o.findings[1].severity, o.findings[1].category) == ("warning", "other"))
check("junk entries dropped", len(o.findings) == 2, len(o.findings))
check("redundant_artifacts string -> list", o.redundant_artifacts == ["dup.png"])
d = o.model_dump()
check("computed fields serialized", d["is_approved"] is False and d["critique_feedback"].startswith("BLOCKER"))
legacy = CritiqueOutput(**{"is_approved": False, "critique_feedback": "The plot is missing."})
check("legacy rejection keeps its meaning (blocker)", legacy.is_approved is False
      and legacy.findings[0].severity == "blocker", legacy.model_dump())
check("legacy 'Looks good' approval -> no findings",
      CritiqueOutput(**{"is_approved": True, "critique_feedback": "Looks good"}).findings == [])
check("legacy approval with a WARNING keeps it as a finding",
      CritiqueOutput(**{"is_approved": True, "critique_feedback": "WARNING: clutter"}).findings[0].severity == "warning")
s_out = CritiqueOutput(findings="BLOCKER: the report claims a model was trained")
check("findings as a plain string -> blocker by its words", s_out.is_approved is False, s_out.model_dump())
check("findings as a JSON string parsed", len(CritiqueOutput(findings='[{"severity":"warning","finding":"x"}]').findings) == 1)
alt = CritiqueOutput(findings=[{"severity": "critical", "issue": "numbers disagree"},
                               {"severity": "minor", "description": "typo"}])
check("alternate text keys kept", [f.finding for f in alt.findings] == ["numbers disagree", "typo"], alt.model_dump())
check("severity synonyms (critical->blocker, minor->suggestion)",
      [f.severity for f in alt.findings] == ["blocker", "suggestion"])
check("section clamped to a reference", CritiqueOutput(findings=[{"severity": "warning", "finding": "x",
      "section": "bakeoff, shortlist_candidates (missing comparison)"}]).findings[0].section == "bakeoff")
check("verbatim duplicate findings collapsed", len(CritiqueOutput(findings=[
      {"severity": "blocker", "finding": "Same  thing."}, {"severity": "blocker", "finding": "same thing."}]).findings) == 1)
check("single finding dict accepted", len(CritiqueOutput(findings={"severity": "blocker", "finding": "x"}).findings) == 1)

print("2. critique_ledger")
t0 = datetime(2026, 11, 15, 10, 0)
iid, other_iid = uuid.uuid4(), uuid.uuid4()


def task(agent, status, minutes, desc="", node=None, error=None, model=None, instr=iid):
    return SimpleNamespace(id=uuid.uuid4(), assigned_to=agent, status=status, description=desc or agent,
                           created_at=t0 + timedelta(minutes=minutes), instruction_id=instr, error=error,
                           postcondition_json={"recipe_node_id": node} if node else {},
                           result_json={"model_used": model, "orchestrator_summary": f"{agent} summary"})


router = task("Router", "completed", 0)
plan1 = task("Planner", "completed", 1)
old_fail = task("CodeGenerator", "failed", 2, node="profile", error="Traceback\nKeyError: x", model="local_model")
plan2 = task("Planner", "completed", 3)
n1 = task("CodeGenerator", "completed", 4, node="profile", model="local_model")
n2 = task("CodeGenerator", "failed", 5, node="train", error="\nValueError: Input contains NaN\nmore", model="local_model")
n3 = task("CodeGenerator", "pending", 6, node="report")
fu = task("CodeGenerator", "failed", 7, node="followup", instr=other_iid)
everything = [router, plan1, old_fail, plan2, n1, n2, n3, fu]
attempt = [n1, n2, n3]

facts = critique_ledger.build_run_facts(attempt)
check("facts: failure headline", facts.startswith("EXECUTION FAILED: 1 step(s) failed and 1 never ran"), facts)
check("facts: first error line", "train (model: local_model): ValueError: Input contains NaN" in facts, facts)
check("facts: never-ran node named", "NEVER RAN: report" in facts)
cleaned = task("CodeGenerator", "failed", 6, node="report",
               error="Workflow exhausted max planning attempts; task never ran.")
check("facts: cleanup-marked task counts as never ran",
      "NEVER RAN: report" in critique_ledger.build_run_facts([n1, cleaned])
      and "0 step(s) failed and 1 never ran" in critique_ledger.build_run_facts([n1, cleaned]))
ok_facts = critique_ledger.build_run_facts([n1])
check("facts: success headline", ok_facts.startswith("EXECUTION SUCCEEDED: all 1"), ok_facts)

log = critique_ledger.scoped_task_log(everything, [t.id for t in attempt], iid)
check("log: pre-plan stage kept", "Task: Router" in log)
check("log: current attempt kept", log.count("Task: CodeGenerator") == 3, log.count("Task: CodeGenerator"))
check("log: superseded attempt and follow-up lane dropped", "KeyError" not in log and log.count("FAILED") == 1)

# Synthesizer variant: long recipe intents become short step labels (run 9d4a82be overflowed
# a 55k local context on 3 attempts x 10 full intents).
long_n = task("CodeGenerator", "completed", 4, node="train", model="local_model")
long_n.description = "Train the model on X_train.\n" + "Detailed instructions. " * 300
slog = critique_ledger.scoped_task_log([router, plan2, long_n], [long_n.id], iid, description_cap=60)
check("short log: node id label + first line", "Task: [train] Train the model on X_train." in slog, slog)
check("short log: intent body dropped", "Detailed instructions" not in slog and len(slog) < 400, len(slog))
check("short log: result summary kept", "Result: CodeGenerator summary" in slog, slog)
check("short log: uncapped call unchanged", "Detailed instructions" in critique_ledger.scoped_task_log(
    [router, plan2, long_n], [long_n.id], iid))

rec = critique_ledger.verdict_record(o)
check("verdict record", rec["approved"] is False and rec["n_blockers"] == 1 and rec["n_warnings"] == 1
      and rec["critique_policy"] == critique_ledger.CRITIQUE_POLICY, rec)

with tempfile.TemporaryDirectory() as tmp:
    lp = os.path.join(tmp, "sub", "critique_ledger.jsonl")
    critique_ledger.append({"project_id": "p1", **rec}, path=lp)
    critique_ledger.append({"project_id": "p2", **critique_ledger.verdict_record(empty)}, path=lp)
    with open(lp, "a") as f:
        f.write("not json\n")
    rows = critique_ledger.read(lp)
    check("ledger: append + read, bad line skipped", [r["project_id"] for r in rows] == ["p1", "p2"], rows)
    check("ledger: ts stamped", all("ts" in r for r in rows))
    critique_ledger.append({"x": 1}, path="/proc/definitely/not/writable.jsonl")  # must not raise
    check("ledger: write failure is swallowed", True)

print("3. critique_report")


def row(pid, spec, engine, findings, approved=None, run_failed=False, ts=0):
    fs = [{"severity": s, "category": c, "section": sec, "finding": f"{c} in {sec}"} for s, c, sec in findings]
    return {"project_id": pid, "spec": spec, "exec_models": [engine], "recipe_id": "r", "critique_model": "m",
            "critique_policy": 2, "findings": fs, "run_failed": run_failed, "ts": ts,
            "approved": (not any(s == "blocker" for s, _, _ in findings)) if approved is None else approved}


rows = [
    row("a1", "s1", "e1", [("blocker", "objective_gap", "plot")]),
    row("a2", "s2", "e1", [("warning", "objective_gap", "plot")]),
    row("a3", "s1", "e2", [("blocker", "objective_gap", "plot")]),
    row("b1", "s1", "e1", [("warning", "presentation", "intro")]),
    row("b2", "s1", "e1", [("warning", "presentation", "intro")]),
    row("b3", "s1", "e1", [("warning", "presentation", "intro")]),
    row("c1", "s3", "e3", []),
]
cl = {(c["section"], c["category"]): c for c in critique_report.clusters(rows)}
check("clusters keyed by (recipe, section, category)", set(cl) == {("plot", "objective_gap"), ("intro", "presentation")}, set(cl))
check("cluster counts runs/specs/engines", len(cl[("plot", "objective_gap")]["runs"]) == 3
      and len(cl[("plot", "objective_gap")]["specs"]) == 2 and len(cl[("plot", "objective_gap")]["engines"]) == 2)
check("recurring across specs -> CANDIDATE", critique_report.classify(cl[("plot", "objective_gap")], 3) == "CANDIDATE")
check("one spec, one engine -> single engine", critique_report.classify(cl[("intro", "presentation")], 3) == "single engine")
two_spec_one_engine = {"category": "objective_gap", "runs": ["x", "y", "z"], "specs": ["s1", "s2"], "engines": ["e1"]}
check("two specs, one engine -> single engine, not a candidate",
      critique_report.classify(two_spec_one_engine, 3) == "single engine")
check("engine key resolves local_model to its weights",
      critique_report._engine({"exec_models": ["local_model", "gemini"], "engine_id": "qwen-27b"})
      == "gemini,local_model:qwen-27b")
check("below min runs", critique_report.classify(cl[("plot", "objective_gap")], 4) == "below threshold")

with tempfile.TemporaryDirectory() as tmp:
    for pid, v in (("a1", "pass"), ("a2", "pass"), ("c1", "fail")):
        with open(os.path.join(tmp, f"{pid}.json"), "w") as f:
            json.dump({"verdict": v}, f)
    cal = critique_report.calibration(rows + [row("a1", "s1", "e1", [], ts=1)], tmp)
    check("calibration: latest verdict per project wins", "a1" not in cal["flagged"]["rejected_on_pass"], cal["flagged"])
    check("calibration: approved on a FAIL run flagged", cal["flagged"]["approved_on_fail"] == ["c1"], cal["flagged"])
    check("calibration: blocker rate on code-clean runs", abs(cal["blocker_rate_on_code_clean_runs"] - 1 / 7) < 1e-9,
          cal["blocker_rate_on_code_clean_runs"])
    check("calibration: unscored projects counted", cal["table"].get("approved / scorecard unscored", 0) == 3
          and cal["table"].get("rejected / scorecard unscored", 0) == 1, cal["table"])

print("\n" + "=" * 70)
print(f"FAILED ({len(failures)})" if failures else "All critique checks passed.")
sys.exit(1 if failures else 0)
