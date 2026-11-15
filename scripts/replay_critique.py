#!/usr/bin/env python3
"""Replay captured final-Critique calls through the policy-2 prompt and schema (approach_docs/040 §6).

For each captured policy-1 Critique call, the objective, synthesis and dashboard preview are
taken from the captured prompt; the task log and RUN FACTS are rebuilt from Postgres for the
attempt that call judged. The new typed verdict is printed next to the old one. LLM calls go
through the LiteLLM proxy (needs .env); distillation capture is off for the replay.

    set -a; . ./.env; set +a
    PYTHONPATH=src uv run python scripts/replay_critique.py [--model gemini-4-hydrogen] [--only fea39645,da63a9f0] [--limit N]
"""
import argparse
import asyncio
import glob
import json
import os
import sys

os.environ["GADS_DISTILL_CAPTURE"] = "false"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sqlmodel import Session, select  # noqa: E402

from gads.agents.workers.critique import CritiqueAgent, CritiqueInput  # noqa: E402
from gads.core import critique_ledger  # noqa: E402
from gads.core.database import engine  # noqa: E402
from gads.core.models import Task  # noqa: E402
from gads.eval.record import STAGE_AGENTS  # noqa: E402

H_OBJ, H_SYN, H_TAKE = "USER OBJECTIVE: ", "AGENT SYNTHESIS:\nNarrative: ", "\nTakeaways: "
H_CTX, H_DASH = "\n\nTASK OUTPUTS AND RAW ARTIFACTS:\n", "\n\nFINAL DASHBOARD HTML (Draft):\n"
H_ART = "\n\n### GENERATED ARTIFACTS (THE BLACKBOARD)\n"


def captured_calls():
    for path in sorted(glob.glob("research/finetune/capture/calls-*.jsonl")):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                out = r.get("output") or {}
                if (r.get("stage_name") == "Critique" and r.get("project_id") and r.get("task_id")
                        and isinstance(out, dict) and "is_approved" in out and "findings" not in out):
                    yield r


def parse(user: str):
    obj = user[len(H_OBJ):user.index("\n\nAGENT SYNTHESIS:")]
    narrative = user[user.index(H_SYN) + len(H_SYN):user.index(H_TAKE)]
    takeaways_raw = user[user.index(H_TAKE) + len(H_TAKE):user.index(H_CTX)]
    ctx = user[user.index(H_CTX) + len(H_CTX):user.index(H_DASH)]
    dash = user[user.index(H_DASH) + len(H_DASH):]
    try:
        import ast
        takeaways = list(ast.literal_eval(takeaways_raw.strip()))
    except Exception:
        takeaways = [takeaways_raw.strip()]
    return obj, narrative, takeaways, ctx, dash


def attempt_rows(task_id: str):
    """All project tasks, and the execution tasks of the attempt the Critique task judged."""
    with Session(engine) as s:
        crit = s.get(Task, __import__("uuid").UUID(task_id))
        rows = s.exec(select(Task).where(Task.project_id == crit.project_id)
                      .order_by(Task.created_at)).all()
        for r in rows:
            s.expunge(r)
    main = [r for r in rows if str(r.instruction_id) == str(crit.instruction_id)]
    before = [r for r in main if r.created_at <= crit.created_at]
    planner = [r for r in before if r.assigned_to == "Planner"]
    start = planner[-1].created_at if planner else None
    attempt = [r for r in before if r.assigned_to not in STAGE_AGENTS
               and (start is None or r.created_at > start)]
    return rows, attempt, crit.instruction_id


async def replay_one(r, model):
    obj, narrative, takeaways, ctx, dash = parse(r["messages"][-1]["content"])
    rows, attempt, iid = attempt_rows(r["task_id"])
    facts = critique_ledger.build_run_facts(attempt)
    log = critique_ledger.scoped_task_log(rows, [t.id for t in attempt], iid)
    context = log + (ctx[ctx.index(H_ART):] if H_ART in ctx else "")
    res = await CritiqueAgent(model=model).run(CritiqueInput(
        objective=obj, context_artifacts=context, synthesis_narrative=narrative,
        synthesis_takeaways=takeaways, dashboard_html=dash, run_facts=facts))
    return facts, res.content


async def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-4-hydrogen")
    ap.add_argument("--only", default="", help="comma-separated project id prefixes")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="", help="write JSONL results here")
    a = ap.parse_args(argv)
    only = [p for p in a.only.split(",") if p]
    calls = [r for r in captured_calls() if not only or any(r["project_id"].startswith(p) for p in only)]
    if a.limit:
        calls = calls[:a.limit]
    results = []
    for r in calls:
        pid = r["project_id"][:8]
        old = r["output"]
        try:
            facts, new = await replay_one(r, a.model)
        except Exception as e:
            print(f"{pid}  ERROR {type(e).__name__}: {str(e)[:200]}")
            results.append({"project_id": r["project_id"], "error": str(e)})
            continue
        print(f"\n{pid}  {r.get('spec')}  old: {'approved' if old.get('is_approved') else 'REJECTED'}"
              f"  new: {'approved' if new.is_approved else 'REJECTED'}  [{facts.splitlines()[0][:60]}]")
        for f in new.findings:
            print(f"    {f.severity:10s} {f.category:24s} {f.section or '-'}: {f.finding[:150]}")
        if new.redundant_artifacts:
            print(f"    redundant: {new.redundant_artifacts}")
        results.append({"project_id": r["project_id"], "spec": r.get("spec"), "model": a.model,
                        "old_approved": old.get("is_approved"), "run_facts": facts, **new.model_dump()})
    if a.out:
        with open(a.out, "w") as f:
            for x in results:
                f.write(json.dumps(x) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
