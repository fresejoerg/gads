"""Retention of hosted traces (approach_docs/044 phase C).

Hosted only, and only the deployment's own experiment (GADS_MLFLOW_EXPERIMENT_ID). A trace is
classified by its id against the GADS database, never by what is inside it: GADS's trace id is
a project UUID (stage 1) or an instruction UUID (stage >= 2), so

- an id that matches a project or a stage -> that project's owner decides:
  the admin's traces are kept; a tester's are deleted after GADS_TRACE_RETENTION_DAYS (30);
- an id that matches nothing -> deleted after GADS_TRACE_ORPHAN_HOURS (24). These are the
  proxy's content-free timing traces of calls that were not exported (random ids), and traces of
  projects that were deleted while MLflow was unreachable.

Deleting a project deletes its traces at once (delete_project_traces); the sweep is the
backstop. Locally this module refuses to run: the home MLflow holds research traces.

    python -m gads.core.trace_retention [--dry-run]     # inside the hosted backend container
"""
import asyncio
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Tuple

import httpx

from gads.core import config

DELETE_BATCH = 100
SEARCH_PAGE = 500


def retention_days() -> float:
    return float(os.getenv("GADS_TRACE_RETENTION_DAYS") or 30)


def orphan_hours() -> float:
    return float(os.getenv("GADS_TRACE_ORPHAN_HOURS") or 24)


def sweep_interval_s() -> float:
    return float(os.getenv("GADS_TRACE_SWEEP_INTERVAL_H") or 6) * 3600


def experiment_id() -> str:
    return (os.getenv("GADS_MLFLOW_EXPERIMENT_ID") or "").strip()


def enabled() -> Tuple[bool, str]:
    """(on, reason). On only for a hosted deployment that exports traces to its own MLflow."""
    if config.deployment() != "hosted":
        return False, "not a hosted deployment (the local MLflow is never swept)"
    if not config.otel_endpoint():
        return False, "tracing is off (GADS_HOSTED_TRACING)"
    if not config.mlflow_url():
        return False, "no MLflow URL"
    if not experiment_id():
        return False, "GADS_MLFLOW_EXPERIMENT_ID unset"
    return True, ""


# ——— MLflow ————————————————————————————————————————————————————————————————————————————————

def _client(timeout: float = 30.0) -> httpx.Client:
    return httpx.Client(base_url=config.mlflow_url(), timeout=timeout)


def _ms(iso: Optional[str]) -> Optional[int]:
    if not iso:
        return None
    try:
        return int(datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp() * 1000)
    except ValueError:
        return None


def search_older_than(cutoff_ms: int, client: Optional[httpx.Client] = None) -> List[Tuple[str, Optional[int]]]:
    """(trace_id, start ms) of every trace in the experiment that started before cutoff_ms."""
    out: List[Tuple[str, Optional[int]]] = []
    token = None
    c = client or _client()
    try:
        while True:
            body = {"locations": [{"type": "MLFLOW_EXPERIMENT",
                                   "mlflow_experiment": {"experiment_id": experiment_id()}}],
                    "max_results": SEARCH_PAGE, "filter": f"trace.timestamp_ms < {int(cutoff_ms)}"}
            if token:
                body["page_token"] = token
            r = c.post("/api/3.0/mlflow/traces/search", json=body)
            r.raise_for_status()
            data = r.json() or {}
            for t in data.get("traces") or []:
                if t.get("trace_id"):
                    out.append((t["trace_id"], _ms(t.get("request_time"))))
            token = data.get("next_page_token")
            if not token:
                return out
    finally:
        if client is None:
            c.close()


def delete_traces(trace_ids: Iterable[str], client: Optional[httpx.Client] = None) -> int:
    ids = list(dict.fromkeys(trace_ids))
    n = 0
    c = client or _client()
    try:
        for i in range(0, len(ids), DELETE_BATCH):
            r = c.post("/api/2.0/mlflow/traces/delete-traces",
                       json={"experiment_id": experiment_id(), "request_ids": ids[i:i + DELETE_BATCH]})
            r.raise_for_status()
            n += int((r.json() or {}).get("traces_deleted") or 0)
    finally:
        if client is None:
            c.close()
    return n


def trace_id_of(u: uuid.UUID) -> str:
    return "tr-" + u.hex


def _uuid_of(trace_id: str) -> Optional[uuid.UUID]:
    try:
        return uuid.UUID(hex=trace_id.removeprefix("tr-"))
    except ValueError:
        return None


# ——— classification against the GADS database ——————————————————————————————————————————

def owner_roles(ids: List[uuid.UUID]) -> Dict[uuid.UUID, str]:
    """{trace uuid: owner role} for the ids that are a project or an instruction. Missing = no
    such project/stage. A project without owner belongs to the admin (database.migrate_tenancy)."""
    if not ids:
        return {}
    from sqlmodel import Session, select
    from gads.core.database import engine
    from gads.core.models import Instruction, Project, User
    out: Dict[uuid.UUID, str] = {}
    with Session(engine) as s:
        proj_of: Dict[uuid.UUID, uuid.UUID] = {}
        for p in s.exec(select(Project.id).where(Project.id.in_(ids))).all():
            proj_of[p] = p
        rest = [i for i in ids if i not in proj_of]
        if rest:
            for iid, pid in s.exec(select(Instruction.id, Instruction.project_id)
                                   .where(Instruction.id.in_(rest))).all():
                proj_of[iid] = pid
        pids = set(proj_of.values())
        owners = dict(s.exec(select(Project.id, Project.owner_id).where(Project.id.in_(pids))).all()) if pids else {}
        uids = {o for o in owners.values() if o is not None}
        roles = dict(s.exec(select(User.id, User.role).where(User.id.in_(uids))).all()) if uids else {}
        for tid, pid in proj_of.items():
            if pid not in owners:
                continue   # instruction of a project that is gone: an orphan
            oid = owners[pid]
            out[tid] = "admin" if oid is None else (roles.get(oid) or "admin")
    return out


def plan(traces: List[Tuple[str, Optional[int]]], roles: Dict[uuid.UUID, str], now_ms: int) -> Dict[str, List[str]]:
    """Which traces to delete, by reason. Pure: the unit tests drive it directly."""
    orphan_cut = now_ms - orphan_hours() * 3600_000
    tester_cut = now_ms - retention_days() * 86400_000
    out: Dict[str, List[str]] = {"orphan": [], "tester_expired": [], "kept": []}
    for tid, start in traces:
        u = _uuid_of(tid)
        role = roles.get(u) if u else None
        if start is None:
            out["kept"].append(tid)          # cannot tell its age: never delete blind
        elif role is None:
            (out["orphan"] if start < orphan_cut else out["kept"]).append(tid)
        elif role == "admin":
            out["kept"].append(tid)
        else:
            (out["tester_expired"] if start < tester_cut else out["kept"]).append(tid)
    return out


def sweep(dry_run: bool = False, now_ms: Optional[int] = None) -> Dict[str, object]:
    """One retention pass. Returns counts (and the ids on a dry run). Raises on MLflow errors;
    the loop catches them."""
    on, why = enabled()
    if not on:
        return {"skipped": why}
    now_ms = now_ms or int(time.time() * 1000)
    cutoff = now_ms - min(orphan_hours() * 3600_000, retention_days() * 86400_000)
    with _client() as c:
        traces = search_older_than(int(cutoff), client=c)
        uuids = [u for u in (_uuid_of(t) for t, _ in traces) if u]
        p = plan(traces, owner_roles(uuids), now_ms)
        result: Dict[str, object] = {"examined": len(traces), "orphan": len(p["orphan"]),
                                     "tester_expired": len(p["tester_expired"]), "kept": len(p["kept"])}
        doomed = p["orphan"] + p["tester_expired"]
        if dry_run:
            result["would_delete"] = doomed
        else:
            result["deleted"] = delete_traces(doomed, client=c) if doomed else 0
    return result


def delete_project_traces(project_id: uuid.UUID, instruction_ids: Iterable[uuid.UUID]) -> Optional[int]:
    """Delete a deleted project's traces (stage 1 = project id, later stages = instruction ids).
    Fail-open (None): the sweep removes them a day later, as their ids no longer match."""
    if not enabled()[0]:
        return None
    try:
        return delete_traces([trace_id_of(project_id)] + [trace_id_of(i) for i in instruction_ids])
    except Exception as e:
        print(f"  [TraceRetention] could not delete traces of {project_id} now "
              f"({type(e).__name__}); the next sweep will", flush=True)
        return None


async def retention_loop(first_delay_s: float = 600.0):
    """Backend background task: a sweep shortly after start, then every
    GADS_TRACE_SWEEP_INTERVAL_H (6 h). Does nothing on a deployment where enabled() is False."""
    on, why = enabled()
    if not on:
        print(f"  [TraceRetention] off: {why}", flush=True)
        return
    await asyncio.sleep(first_delay_s)
    while True:
        try:
            res = await asyncio.to_thread(sweep)
            print(f"  [TraceRetention] {json.dumps(res)}", flush=True)
        except Exception as e:
            print(f"  [TraceRetention] sweep failed ({type(e).__name__}: {str(e)[:200]}); "
                  "retrying next interval", flush=True)
        await asyncio.sleep(sweep_interval_s())


if __name__ == "__main__":
    dry = "--dry-run" in sys.argv[1:]
    on, why = enabled()
    if not on:
        sys.exit(f"trace retention is off here: {why}")
    print(json.dumps(sweep(dry_run=dry), indent=1))
