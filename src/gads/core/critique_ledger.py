"""Critique ledger (approach_docs/040 phase 3).

One row per final-Critique verdict, clean approvals included (that is the denominator), in
`research/critique_ledger.jsonl` (tracked, like the error and dial ledgers). The findings are
aggregated across runs by `scripts/critique_report.py` and promoted by a human into
deterministic changes; they never steer the run they judge.

Also builds the Critique's deterministic RUN FACTS block and its attempt-scoped task log, so
the Critique judges the report instead of re-deriving execution outcomes.
"""
import json
import os
import time
from typing import Any, Dict, Iterable, List, Optional

LEDGER_PATH = os.getenv("GADS_CRITIQUE_LEDGER", "research/critique_ledger.jsonl")

# Version of the Critique's role. 1 (implicit, no field) = a rejection replanned and approval
# was the model's own flag; 2 = rejection is final, approval derived from typed findings, the
# Critique is given deterministic run facts. The dial ledger's `outcome` needs approval, so it
# is only comparable within one policy.
CRITIQUE_POLICY = 2

_PRE_PLAN_STAGES = {"System", "DataAnalyzer", "SpecDrafter", "Router", "DataSampler"}


def _first_line(text: Optional[str], cap: int = 200) -> str:
    for line in (text or "").splitlines():
        line = line.strip()
        if line:
            return line[:cap]
    return ""


def _node_id(t: Any) -> Optional[str]:
    return ((getattr(t, "postcondition_json", None) or {}).get("recipe_node_id")) or None


def model_used(t: Any) -> Optional[str]:
    return (getattr(t, "result_json", None) or {}).get("model_used") or getattr(t, "assigned_to", None)


def build_run_facts(attempt_tasks: Iterable[Any]) -> str:
    """Execution facts of the current attempt, from Postgres rows, no LLM. Every node that
    failed or never ran is named, so the Critique has no reason to report it again."""
    lines: List[str] = []
    n_ok = n_failed = n_pending = 0
    for t in attempt_tasks:
        status = (getattr(t, "status", "") or "").lower()
        label = _node_id(t) or (getattr(t, "description", "") or "")[:80]
        if status == "completed":
            n_ok += 1
            lines.append(f"- COMPLETED: {label} (model: {model_used(t)})")
        elif status == "failed" and "never ran" in (getattr(t, "error", "") or ""):
            # Marked failed by the max-attempts cleanup (or a replay after it): never executed.
            n_pending += 1
            lines.append(f"- NEVER RAN: {label}")
        elif status == "failed":
            n_failed += 1
            lines.append(f"- FAILED: {label} (model: {model_used(t)}): {_first_line(t.error)}")
        else:
            n_pending += 1
            lines.append(f"- NEVER RAN: {label}")
    if n_failed or n_pending:
        head = (f"EXECUTION FAILED: {n_failed} step(s) failed and {n_pending} never ran "
                f"({n_ok} completed). The report must say so; judge whether it does, and do "
                f"not list these failures as findings.")
    else:
        head = f"EXECUTION SUCCEEDED: all {n_ok} step(s) completed."
    return head + ("\n" + "\n".join(lines) if lines else "")


def _short_description(t: Any, cap: int) -> str:
    """A step label for a prompt: the recipe node id plus the description's first line, capped.
    A recipe node's description is its whole intent (up to ~5.5k chars); a reader of the log
    needs which step it was and what it produced, not the instructions it was given."""
    desc = getattr(t, "description", None) or ""
    first = _first_line(desc, cap)
    label = first + ("…" if len(desc.strip()) > len(first) else "")
    node = _node_id(t)
    return f"[{node}] {label}" if node else label


def scoped_task_log(all_tasks: Iterable[Any], attempt_task_ids: Iterable[Any],
                    instruction_id: Any = None, description_cap: Optional[int] = None) -> str:
    """The task log for the Critique and the Synthesizer: pre-plan stages of the main workflow
    plus the current attempt's execution tasks. Superseded attempts and the follow-up lane are
    left out, so the log doesn't contradict RUN FACTS with old FAILED rows, and its size doesn't
    grow with every replan (resume re-creates all nodes each attempt; three attempts of a
    10-node recipe overflowed a 55k local context, run 9d4a82be). `description_cap` replaces
    each description with a short step label (`_short_description`)."""
    ids = {str(i) for i in attempt_task_ids}
    tasks = sorted(all_tasks, key=lambda t: (getattr(t, "created_at", None) is None,
                                             getattr(t, "created_at", None) or 0))
    first_planner = next((t for t in tasks if t.assigned_to == "Planner"), None)
    out = []
    for t in tasks:
        if instruction_id is not None and str(t.instruction_id) != str(instruction_id):
            continue
        pre_plan = (first_planner is None or (t.created_at and first_planner.created_at
                                              and t.created_at < first_planner.created_at))
        if str(t.id) in ids or (pre_plan and t.assigned_to in _PRE_PLAN_STAGES):
            summary = (t.result_json or {}).get("orchestrator_summary", "No summary available.")
            desc = t.description if description_cap is None else _short_description(t, description_cap)
            out.append(f"- Task: {desc}\n  Status: {t.status.upper()}\n  Result: {summary}")
    return "### TASK EXECUTION LOG (current attempt)\n" + "\n\n".join(out)


def verdict_record(critique: Any) -> Dict[str, Any]:
    """What is persisted on the Critique task's result_json (and in the ledger row)."""
    d = critique.model_dump()
    return {
        "critique_policy": CRITIQUE_POLICY,
        "approved": bool(d.get("is_approved")),
        "findings": d.get("findings") or [],
        "redundant_artifacts": d.get("redundant_artifacts") or [],
        "n_blockers": sum(f.get("severity") == "blocker" for f in d.get("findings") or []),
        "n_warnings": sum(f.get("severity") == "warning" for f in d.get("findings") or []),
    }


def append(row: Dict[str, Any], path: Optional[str] = None) -> None:
    """Best-effort; a ledger problem never affects the run."""
    target = path or LEDGER_PATH
    try:
        d = os.path.dirname(target)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(target, "a") as f:
            f.write(json.dumps({"ts": time.time(), **row}, default=str) + "\n")
    except Exception:
        pass


def read(path: Optional[str] = None) -> List[Dict[str, Any]]:
    target = path or LEDGER_PATH
    rows: List[Dict[str, Any]] = []
    if not os.path.exists(target):
        return rows
    with open(target) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows
