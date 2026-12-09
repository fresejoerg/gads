"""One run's end-to-end trace, assembled for a human reader (the UI's RUN TRACE view).

A GADS run is recorded in several places, none of which is complete on its own:

  Postgres      the backbone: every stage and node as a Task row, its contract
                (postcondition_json) and what it did (result_json: code, stdout, metrics,
                insights, files, usage). Always present for a run that started.
  MLflow        timing (span nanos), the model calls under each stage (tokens, cost,
                latency, prompt + response), Scope Guard verdicts and native invocations.
                Can be absent (tracing off, pre-2026-09-30 runs) or partial (spans lost).
  Eval          research/evals/<pid>.json, the code-only scorecard: verdict, per-node checks,
                pass@model. Missing for unscored runs: then computed in memory, never written
                from here (the directory is in git).
  Capture       research/finetune/capture/attempts-*.jsonl (optional, gitignored): one line
                per Coder generation with its outcome and error. The only source of
                per-attempt failure reasons; reported as absent when capture is disabled.

`build_trace` joins them on task_id (every source carries it) into steps grouped by phase:
preparation, one group per workflow attempt (split exactly as the scorecard splits them,
`eval.record.partition_attempts`), and tasks outside the scored execution. It never raises
for a missing or broken secondary source: each source reports its own state, so the view
can say "MLflow has no trace" instead of silently drawing an empty timeline.

Read-only. Message bodies are not in the payload (they run to tens of KB per call); the UI
fetches one call's messages on demand via `call_messages`.
"""
from __future__ import annotations

import ast
import base64
import glob
import json
import os
import threading
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from gads.core import config

# Proxy plumbing under each litellm_request: hidden from the view (51 of 83 spans on a
# typical run carry nothing a reader needs).
_PROXY_SPANS = frozenset({
    "auth", "Received Proxy Server Request", "postgres", "raw_gen_ai_request",
    "proxy_pre_call", "router", "self", "batch_write_to_db",
})

_TEXT_CAP = 20_000        # stdout / code per step
_GEN_CODE_CAP = 8_000     # code per generation

_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_TTL_S = 20.0


# ----------------------------------------------------------------------------- helpers
def _cap(s: Any, n: int = _TEXT_CAP) -> Optional[str]:
    if s is None:
        return None
    s = str(s)
    return s if len(s) <= n else s[:n] + f"\n… [{len(s) - n} more characters truncated]"


def _epoch(dt: Optional[datetime]) -> Optional[float]:
    """Postgres stores naive LOCAL datetimes (datetime.now()); MLflow is UTC nanos.
    Everything in the payload is epoch seconds so the two line up."""
    if dt is None:
        return None
    if isinstance(dt, str):
        try:
            dt = datetime.fromisoformat(dt)
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.astimezone()          # interpret as this host's local time
    return dt.timestamp()


def _b64_to_hex(s: Optional[str]) -> Optional[str]:
    if not s:
        return None
    try:
        return base64.b64decode(s).hex()
    except Exception:
        return s


def _any_value(v: Dict[str, Any]) -> Any:
    """Decode an OTLP AnyValue as MLflow's REST API returns it."""
    if not v:
        return None
    if "string_value" in v:
        return v["string_value"]
    if "bool_value" in v:
        return bool(v["bool_value"])
    if "int_value" in v:
        try:
            return int(v["int_value"])
        except (TypeError, ValueError):
            return v["int_value"]
    if "double_value" in v:
        return float(v["double_value"])
    if "array_value" in v:
        return [_any_value(x) for x in (v["array_value"] or {}).get("values", [])]
    if "kvlist_value" in v:
        return {kv["key"]: _any_value(kv.get("value") or {})
                for kv in (v["kvlist_value"] or {}).get("values", [])}
    return None


def _attrs(span: Dict[str, Any]) -> Dict[str, Any]:
    return {a["key"]: _any_value(a.get("value") or {}) for a in span.get("attributes", [])}


def _maybe_struct(v: Any) -> Any:
    """Attribute values arrive as JSON, as a Python repr (LiteLLM's requester_metadata) or
    already decoded. Never raises."""
    if not isinstance(v, str):
        return v
    s = v.strip()
    if not s or s[0] not in "[{":
        return v
    try:
        return json.loads(s)
    except Exception:
        pass
    try:
        return ast.literal_eval(s)
    except Exception:
        return v


def _first_line(s: Optional[str], n: int = 240) -> str:
    if not s:
        return ""
    lines = [ln.strip() for ln in str(s).strip().splitlines() if ln.strip()]
    # Tracebacks: the last line is the exception; elsewhere the first line says it.
    line = lines[-1] if lines and lines[0].startswith("Traceback") else (lines[0] if lines else "")
    return line if len(line) <= n else line[: n - 1] + "…"


def _invocation(model_used: Optional[str]) -> str:
    m = model_used or ""
    for p in ("native_fallback", "cloud_fallback", "native_primary"):
        if m.startswith(p):
            return p
    return "model" if m else ""


# ----------------------------------------------------------------------------- MLflow
def _fetch_mlflow(project_id: str) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    base = config.mlflow_url()
    if not base:
        return {"state": "not_configured",
                "detail": "No MLflow configured (GADS_OTEL_ENDPOINT / GADS_MLFLOW_URL unset)."}, None
    trace_id = "tr-" + uuid.UUID(project_id).hex
    exp = os.getenv("GADS_MLFLOW_EXPERIMENT_ID", "")
    # The link is for a browser: the public URL, never the internal one (hosted:
    # http://mlflow:5000 would be broken). None = no link. The route drops it for non-admins.
    pub = config.mlflow_public_url()
    link = (f"{pub}/#/experiments/{exp}/traces?selectedTraceId={trace_id}" if exp else pub) if pub else None
    import httpx
    try:
        with httpx.Client(timeout=30.0) as c:
            r = c.get(f"{base}/api/3.0/mlflow/traces/get", params={"trace_id": trace_id})
        if r.status_code == 404:
            return {"state": "missing", "trace_id": trace_id, "url": link,
                    "detail": "MLflow has no trace for this run (tracing was off, or it predates "
                              "the MLflow switch on 2026-09-30)."}, None
        r.raise_for_status()
        trace = r.json().get("trace") or {}
    except Exception as e:
        return {"state": "error", "trace_id": trace_id, "url": link,
                "detail": f"MLflow unreachable: {e}"}, None
    return {"state": "ok", "trace_id": trace_id, "url": link}, trace


def _normalize_spans(trace: Dict[str, Any]) -> Dict[str, Any]:
    """Raw MLflow spans -> stage spans, model calls, guard/native events, all keyed by task."""
    raw = trace.get("spans") or []
    by_id = {s.get("span_id"): s for s in raw}
    info = trace.get("trace_info") or {}

    def kept_parent(s):
        """Nearest ancestor that is not proxy plumbing."""
        p = by_id.get(s.get("parent_span_id"))
        while p is not None and p.get("name") in _PROXY_SPANS:
            p = by_id.get(p.get("parent_span_id"))
        return p

    stages, calls, guards, natives = [], [], [], []
    root = None
    for s in raw:
        name = s.get("name") or ""
        if name in _PROXY_SPANS:
            continue
        a = _attrs(s)
        start = int(s.get("start_time_unix_nano") or 0) / 1e9
        end = int(s.get("end_time_unix_nano") or 0) / 1e9 or None
        st = (s.get("status") or {})
        status = "error" if st.get("code") == "STATUS_CODE_ERROR" else "ok"
        parent = kept_parent(s)
        base = {"span_id": _b64_to_hex(s.get("span_id")), "name": name, "start": start,
                "end": end, "duration_s": (end - start) if end else None, "status": status,
                "status_message": st.get("message"),
                "parent_name": parent.get("name") if parent else None,
                "parent_span_id": _b64_to_hex(parent.get("span_id")) if parent else None}
        if name == "Project Workflow" and not s.get("parent_span_id"):
            root = {**base, "outcome": a.get("gads.outcome"),
                    "total_escalations": a.get("gads.total_escalations")}
        elif name == "litellm_request":
            meta = _maybe_struct(a.get("metadata.requester_metadata")) or {}
            if not isinstance(meta, dict):
                meta = {}
            usage = _maybe_struct(a.get("metadata.usage_object")) or {}
            details = (usage.get("completion_tokens_details") or {}) if isinstance(usage, dict) else {}
            finish = _maybe_struct(a.get("gen_ai.response.finish_reasons"))
            calls.append({
                **base,
                "task_id": meta.get("task_id"), "agent": meta.get("agent_name"),
                "stage": meta.get("stage"), "attempt": meta.get("attempt"),
                "model_tier": meta.get("model_tier"), "prompt_version": meta.get("prompt_version"),
                "model": a.get("litellm.model_group") or a.get("gen_ai.request.model"),
                "provider_model": a.get("litellm.provider.model"),
                "input_tokens": a.get("gen_ai.usage.input_tokens"),
                "output_tokens": a.get("gen_ai.usage.output_tokens"),
                "reasoning_tokens": details.get("reasoning_tokens") if isinstance(details, dict) else None,
                "cost_usd": a.get("gen_ai.cost.total_cost"),
                "streaming": a.get("llm.is_streaming"),
                "finish_reason": (finish[0] if isinstance(finish, list) and finish else finish),
            })
        elif name == "Scope Guard":
            guards.append({**base, "task_id": a.get("gads.task_id"), "attempt": a.get("gads.attempt"),
                           "verdict": a.get("gads.verdict"),
                           "violations": _maybe_struct(a.get("gads.violations")) or []})
        elif name.startswith("Native: "):
            natives.append({**base, "task_id": a.get("gads.task_id"), "attempt": a.get("gads.attempt"),
                            "native": a.get("gads.native") or name[8:],
                            "invocation": a.get("gads.invocation"), "ok": a.get("gads.ok"),
                            "output": _cap(json.dumps(_maybe_struct(a.get("mlflow.spanOutputs")),
                                                      default=str, indent=1), 4000)})
        else:
            stages.append({**base, "task_id": a.get("gads.task_id"),
                           "deterministic": a.get("gads.deterministic")})

    # Stage spans without gads.task_id (Synthesis / Critique) inherit it from their model call.
    for sp in stages:
        if not sp.get("task_id"):
            for c in calls:
                if c.get("parent_span_id") == sp["span_id"] and c.get("task_id"):
                    sp["task_id"] = c["task_id"]
                    break
    calls.sort(key=lambda c: c["start"])
    token_meta = _maybe_struct((info.get("trace_metadata") or {}).get("mlflow.trace.tokenUsage")) or {}
    return {"root": root, "stages": stages, "calls": calls, "guards": guards, "natives": natives,
            "raw_span_count": len(raw), "state": info.get("state"),
            "token_usage": token_meta if isinstance(token_meta, dict) else {}}


def _mlflow_trace(project_id: str, fresh: bool) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """(source status, normalized spans, raw trace), cached briefly: the UI re-renders often
    and a long run's trace is several MB."""
    now = time.time()
    with _CACHE_LOCK:
        hit = _CACHE.get(project_id)
    if hit and not fresh and now - hit[0] < _CACHE_TTL_S:
        return hit[1]["status"], hit[1]["norm"], hit[1]["raw"]
    status, raw = _fetch_mlflow(project_id)
    norm = _normalize_spans(raw) if raw else None
    if norm:
        status["span_count"] = norm["raw_span_count"]
        status["call_count"] = len(norm["calls"])
    with _CACHE_LOCK:
        for k in [k for k, (ts, _) in _CACHE.items() if now - ts > _CACHE_TTL_S * 3]:
            del _CACHE[k]
        while len(_CACHE) >= 8:                       # raw traces run to MBs each
            del _CACHE[min(_CACHE, key=lambda k: _CACHE[k][0])]
        _CACHE[project_id] = (now, {"status": status, "norm": norm, "raw": raw})
    return status, norm, raw


def trace_key(project_id: str, stage: Optional[int] = None) -> str:
    """The id a run's MLflow trace is derived from: the project for stage 1 (and every run
    from before stages), the stage's instruction for a later stage (approach_docs/042)."""
    if not stage or stage <= 1:
        return str(project_id)
    from sqlmodel import Session
    from gads.core.database import engine
    from gads.core import stages as _stages
    with Session(engine) as s:
        rows = _stages._stage_instructions(s, uuid.UUID(str(project_id)))
    if stage > len(rows):
        raise LookupError(f"no stage {stage}")
    return str(rows[stage - 1].id)


def call_messages(project_id: str, span_id: str, stage: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """Prompt + response of one model call (litellm_request span), for the on-demand viewer."""
    _, _, raw = _mlflow_trace(trace_key(project_id, stage), fresh=False)
    if not raw:
        return None
    for s in raw.get("spans") or []:
        if s.get("name") == "litellm_request" and _b64_to_hex(s.get("span_id")) == span_id:
            a = _attrs(s)

            def msgs(key):
                v = _maybe_struct(a.get(key))
                out = []
                for m in v if isinstance(v, list) else []:
                    if not isinstance(m, dict):
                        continue
                    parts = m.get("parts") or []
                    text = "\n".join(str(p.get("content", "")) for p in parts
                                     if isinstance(p, dict) and p.get("content") is not None)
                    if not parts and m.get("content") is not None:
                        text = str(m["content"])
                    out.append({"role": m.get("role", "?"), "content": text})
                return out

            return {"span_id": span_id, "input": msgs("gen_ai.input.messages"),
                    "output": msgs("gen_ai.output.messages")}
    return None


# ----------------------------------------------------------------------------- capture
def _capture_generations(project_id: str, created: Optional[float], updated: Optional[float]) -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, Any]]]]:
    from gads.core import distill_capture
    cdir = distill_capture.CAPTURE_DIR
    files = sorted(glob.glob(os.path.join(cdir, "attempts-*.jsonl")))
    if not files:
        state = "disabled" if not distill_capture.enabled() else "none"
        return {"state": state, "detail": "No attempt capture files (GADS_DISTILL_CAPTURE)."}, {}
    # Months from the run's creation onward (a relaunch or follow-up can write later;
    # project.updated_at is not reliably bumped, so it cannot bound the scan).
    if created:
        first = datetime.fromtimestamp(created).strftime("%Y-%m")
        files = [f for f in files if os.path.basename(f)[len("attempts-"):-len(".jsonl")] >= first]
    by_task: Dict[str, List[Dict[str, Any]]] = {}
    n = 0
    for f in files:
        try:
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    if project_id not in line:      # cheap prefilter before json
                        continue
                    try:
                        d = json.loads(line)
                    except Exception:
                        continue
                    if d.get("project_id") != project_id:
                        continue
                    n += 1
                    by_task.setdefault(str(d.get("task_id")), []).append({
                        "ts": float(d["ts"]) if d.get("ts") else None,
                        "attempt": d.get("attempt"), "model": d.get("model"),
                        "outcome": d.get("outcome"),
                        "error": None if d.get("error") in (None, "None") else d.get("error"),
                        "code": _cap(d.get("executed_code") or d.get("raw_output"), _GEN_CODE_CAP),
                        "sha": d.get("executed_sha"),
                    })
        except OSError:
            continue
    for gens in by_task.values():
        gens.sort(key=lambda g: (g["ts"] or 0))
    return ({"state": "ok" if n else "none", "generations": n,
             "detail": None if n else "No captured Coder generations for this run."}, by_task)


# ----------------------------------------------------------------------------- eval
def _eval(project_id: str, stage: Optional[int] = None) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    from gads.eval import scorecard
    path = Path(scorecard.EVALS_DIR) / scorecard.scorecard_name(project_id, stage)
    if path.exists():
        try:
            ev = json.loads(path.read_text())
            sc = ev.get("scored") or {}
            return {"state": "stored", "path": str(path), "scored_at": sc.get("at"),
                    "commit": sc.get("commit"), "rubric_version": ev.get("rubric_version")}, ev
        except Exception as e:
            return {"state": "error", "detail": f"scorecard unreadable: {e}"}, None
    try:
        ev = scorecard.evaluate_run(project_id, stage=stage)   # in memory; never written from here
        return {"state": "computed", "rubric_version": ev.get("rubric_version"),
                "detail": "No stored scorecard; computed now and not saved "
                          "(scripts/eval_run.py writes it)."}, ev
    except Exception as e:
        return {"state": "error", "detail": f"scoring failed: {e}"}, None


# ----------------------------------------------------------------------------- steps
_STAGE_TITLES = {
    "System": "System", "DataAnalyzer": "Data profile", "SpecDrafter": "Spec drafting",
    "Router": "Routing", "DataSampler": "Sampling", "Planner": "Planning",
    "PlanCritique": "Plan critique", "CompletenessVerifier": "Completeness check",
    "Synthesizer": "Synthesis", "Critique": "Critique",
}


def _step(t, *, ordinal: int, node_title: Optional[str], spans_by_task, calls_by_task,
          guards_by_task, natives_by_task, gens_by_task, eval_node, eval_checks) -> Dict[str, Any]:
    from gads.eval.record import STAGE_AGENTS
    tid = str(t.id)
    rj = t.result_json or {}
    pc = t.postcondition_json or {}
    is_stage = t.assigned_to in STAGE_AGENTS
    spans = spans_by_task.get(tid, [])
    calls = calls_by_task.get(tid, [])
    gens = gens_by_task.get(tid, [])

    # Timing: the MLflow span is authoritative; else generation timestamps; else nothing.
    # (Postgres created_at is plan time for every node of one attempt, not start time.)
    start = end = None
    timing = None
    if spans:
        start = min(s["start"] for s in spans)
        ends = [s["end"] for s in spans if s.get("end")]
        end = max(ends) if ends else None
        timing = "mlflow"
    elif calls:
        start = calls[0]["start"]
        end = max((c["end"] or c["start"]) for c in calls)
        timing = "model calls"
    elif gens and gens[0]["ts"]:
        start, end = gens[0]["ts"], gens[-1]["ts"]
        timing = "approx"

    if t.assigned_to == "System":
        title = "Publish report" if "Publishing" in (t.description or "") else "Initialise session"
    elif is_stage:
        title = _STAGE_TITLES.get(t.assigned_to, t.assigned_to)
    else:
        title = node_title or pc.get("recipe_node_id") or _first_line(t.description, 70)

    usage = rj.get("usage") or {}
    n_gen = max(len(gens), len({c.get("attempt") for c in calls if c.get("agent") == "CodeGenerator"}))
    model_used = rj.get("model_used")
    step = {
        "task_id": tid, "ordinal": ordinal, "kind": "stage" if is_stage else "node",
        "agent": t.assigned_to, "title": title,
        "node_id": pc.get("recipe_node_id"),
        "status": t.status, "description": t.description, "error": t.error,
        "error_line": _first_line(t.error),
        "assigned_to": t.assigned_to, "model_used": model_used,
        "invocation": _invocation(model_used) if not is_stage else "",
        "resumed": bool(rj.get("resumed_from_prior_attempt")),
        "created": _epoch(t.created_at), "start": start, "end": end,
        "duration_s": (end - start) if (start and end) else None, "timing_source": timing,
        "generations_count": n_gen if not is_stage else None,
        "usage": usage, "cost_usd": usage.get("cost_usd"),
        "contract": pc or None,
        "attached_skills": t.attached_skills or [],
        "result": {
            "code": _cap(rj.get("code")), "stdout": _cap(rj.get("stdout")),
            "stderr": _cap(rj.get("stderr")),
            "summary": rj.get("orchestrator_summary"),
            "metrics": rj.get("metrics_captured"),
            "insights": rj.get("semantic_insights"),
            "files": rj.get("artifact_files"),
            # stage-specific
            "narrative": rj.get("narrative"), "takeaways": rj.get("takeaways"),
            "section_notes": rj.get("section_notes"),
            "recipe_id": rj.get("recipe_id"), "recipe_sections": rj.get("recipe_sections"),
            # Typed Critique verdict (approach_docs/040); absent on older runs.
            "critique": ({k: rj.get(k) for k in ("approved", "critique_policy", "findings",
                                                  "redundant_artifacts")}
                         if "approved" in rj else None),
        },
        "generations": gens,
        "calls": [c["span_id"] for c in calls],
        "scope_guard": [{k: g[k] for k in ("attempt", "verdict", "violations")} for g in guards_by_task.get(tid, [])],
        "natives": [{k: n[k] for k in ("native", "invocation", "ok", "attempt", "duration_s", "output")}
                    for n in natives_by_task.get(tid, [])],
        "span_names": [s["name"] for s in spans],
        "eval": ({"rollup": eval_node.get("checks"), "checks": eval_checks,
                  "contract_source": eval_node.get("contract_source")} if eval_node else None),
    }
    return step


def _derive_status(project, steps: List[Dict[str, Any]], ev: Optional[Dict[str, Any]], active: bool) -> str:
    """`active` = a task heartbeat in the last 2 minutes (the server's own is_running rule):
    stale pending/running rows left by a crashed backend must not read as a live run."""
    if (project.narrative or "").startswith("[CANCELLED]"):
        return "cancelled"
    if active:
        return "running"
    ts = ((ev or {}).get("run") or {}).get("terminal_state")
    if ts:
        return ts
    return "failed" if any(s["status"] == "failed" for s in steps) else "completed"


def _attention(steps, groups, ev, sources, totals) -> List[Dict[str, Any]]:
    """What a reviewer should look at first, most severe first. Every item names the step."""
    out: List[Dict[str, Any]] = []
    final = next((g for g in groups if g.get("scored")), None)
    final_ids = set(final["step_ids"]) if final else set()
    by_id = {s["task_id"]: s for s in steps}

    # Final-attempt failures: one line per node that ran and failed; nodes that never ran
    # (the run stopped before them) collapse into a single line.
    never = []
    for sid in (final["step_ids"] if final else []):
        s = by_id[sid]
        if s["status"] != "failed":
            continue
        if s["kind"] == "node" and not s["generations_count"] and "never ran" in (s["error"] or ""):
            never.append(s["title"])
            continue
        out.append({"severity": "critical", "task_id": sid,
                    "text": f"{s['title']} failed: {s['error_line'] or 'no error recorded'}"})
    if never:
        out.append({"severity": "critical", "task_id": None,
                    "text": f"{len(never)} node(s) never ran: {', '.join(never)}"})
    if ev:
        # node.executed duplicates the failure lines above; every other critical check stays.
        for c in ev.get("checks", []):
            if c.get("status") == "fail" and c.get("critical") and c.get("id") != "node.executed":
                out.append({"severity": "critical", "task_id": None, "node": c.get("node"),
                            "text": f"Critical check failed: {c['id']}"
                                    + (f" on {c['node']}" if c.get("node") else "")
                                    + (f" ({c.get('detail')})" if c.get("detail") else "")})
    # Per-node churn: the scored attempt only (superseded attempts are summarised by the
    # "Replanned" line and stay inspectable in their own group).
    for s in steps:
        if s["kind"] != "node" or (final_ids and s["task_id"] not in final_ids):
            continue
        errs = [g for g in s["generations"] if g["outcome"] != "executed"]
        if (s["generations_count"] or 0) > 1:
            reasons = "; ".join(dict.fromkeys(_first_line(g["error"], 90) or g["outcome"] for g in errs))
            out.append({"severity": "warning", "task_id": s["task_id"],
                        "text": f"{s['title']} needed {s['generations_count']} generations"
                                + (f": {reasons}" if reasons else "")})
        if s["invocation"] in ("native_fallback", "cloud_fallback"):
            out.append({"severity": "warning", "task_id": s["task_id"],
                        "text": f"{s['title']} was completed by {s['invocation'].replace('_', ' ')}, "
                                f"not by the model ({s['model_used']})"})
        for g in s["scope_guard"]:
            if g.get("verdict") not in (None, "pass"):
                out.append({"severity": "warning", "task_id": s["task_id"],
                            "text": f"Scope Guard rejected attempt {g.get('attempt')} of {s['title']}: "
                                    f"bound {', '.join(map(str, g.get('violations') or []))}"})
        for n in s["natives"]:
            if n.get("ok") is False:
                out.append({"severity": "warning", "task_id": s["task_id"],
                            "text": f"Native {n['native']} raised inside {s['title']}"})
    replans = [g for g in groups if g.get("kind") == "attempt" and not g.get("scored")]
    if replans:
        why = []
        for g in replans:
            failed = [by_id[i] for i in g["step_ids"] if by_id[i]["status"] == "failed"]
            if failed:
                why.append(f"attempt {g['index']}: {failed[0]['title']} ({failed[0]['error_line'][:80]})")
        out.append({"severity": "warning", "task_id": None,
                    "text": f"Replanned {len(replans)}×" + (" — " + "; ".join(why) if why else "")})
    if ev:
        crit = (ev.get("llm_judgments") or {}).get("critique_attempts")
        typed = [s for s in steps if s.get("agent") == "Critique" and (s.get("result") or {}).get("critique")]
        if typed:
            cs = typed[-1]
            for f in cs["result"]["critique"].get("findings") or []:
                if f.get("severity") not in ("blocker", "warning"):
                    continue
                where = f" [{f['section']}]" if f.get("section") else ""
                out.append({"severity": "warning" if f["severity"] == "blocker" else "info",
                            "task_id": cs["task_id"],
                            "text": f"Critique {f['severity']} ({f.get('category')}){where}: {f.get('finding')}"})
        elif crit and crit > 1:
            # Policy-1 runs: a rejection replanned; the count includes failed model escalations.
            out.append({"severity": "info", "task_id": None,
                        "text": f"Critique ran {crit}× (rejections or model escalations)"})
        for c in ev.get("checks", []):
            if c.get("status") == "fail" and not c.get("critical"):
                out.append({"severity": "info", "task_id": None, "node": c.get("node"),
                            "text": f"Check failed: {c['id']}"
                                    + (f" on {c['node']}" if c.get("node") else "")
                                    + (f" ({c.get('detail')})" if c.get("detail") else "")})
    # Source health
    ml = sources["mlflow"]
    if ml["state"] == "ok":
        outside = {i for g in groups if g.get("kind") == "outside" for i in g["step_ids"]}
        untimed = [s for s in steps if s["timing_source"] is None and s["status"] in ("completed", "failed")
                   and s["agent"] != "System" and s["task_id"] not in outside
                   and "never ran" not in (s["error"] or "")]
        if untimed:
            out.append({"severity": "info", "task_id": None,
                        "text": f"MLflow trace is partial: {len(untimed)} step(s) have no span "
                                f"({', '.join(s['title'] for s in untimed[:4])}{'…' if len(untimed) > 4 else ''})"})
    pg, mlc = totals.get("cost_postgres"), totals.get("cost_mlflow")
    if pg and mlc and abs(pg - mlc) > max(0.002, 0.05 * max(pg, mlc)):
        out.append({"severity": "info", "task_id": None,
                    "text": f"Sources disagree on cost: Postgres ${pg:.4f} vs MLflow ${mlc:.4f}"})
    for what in ("calls", "tokens"):
        a, b = totals.get(f"{what}_postgres"), totals.get(f"{what}_mlflow")
        if a and b and abs(a - b) > max(1, 0.05 * max(a, b)):
            out.append({"severity": "info", "task_id": None,
                        "text": f"Sources disagree on {what}: Postgres {a:,} vs MLflow {b:,}"
                                + (" (MLflow trace is missing calls)" if b < a else "")})
    rank = {"critical": 0, "warning": 1, "info": 2}
    out.sort(key=lambda x: rank[x["severity"]])
    return out


def build_trace(project_id: str | uuid.UUID, fresh: bool = False,
                stage: Optional[int] = None) -> Dict[str, Any]:
    from sqlmodel import Session, select
    from gads.core.database import engine
    from gads.core.models import Artifact, Instruction, Project, Task
    from gads.eval.record import INIT_TASK_PREFIX, partition_attempts, _view

    pid = str(uuid.UUID(str(project_id)))
    with Session(engine) as s:
        project = s.get(Project, uuid.UUID(pid))
        if project is None:
            raise LookupError(pid)
        rows = s.exec(select(Task).where(Task.project_id == project.id).order_by(Task.created_at)).all()
        n_artifacts = len(s.exec(select(Artifact.id).where(Artifact.project_id == project.id)).all())
        instructions = s.exec(select(Instruction).where(Instruction.project_id == project.id)
                              .order_by(Instruction.created_at)).all()
        s.expunge_all()

    # Same main-workflow selection as eval.record.load_run (latest execution, or a stage).
    inits = [r for r in rows if r.assigned_to == "System" and (r.description or "").startswith(INIT_TASK_PREFIX)]
    init = inits[-1] if inits else None
    if stage:
        want = uuid.UUID(trace_key(pid, stage)) if stage > 1 else None
        if want is None:
            from gads.core import stages as _stages
            with Session(engine) as s2:
                _rows = _stages._stage_instructions(s2, uuid.UUID(pid))
            want = _rows[0].id if _rows else None
        init = next((r for r in reversed(inits) if r.instruction_id == want), init)
    main = [r for r in rows if r.instruction_id == init.instruction_id] if init else []
    main_ids = {str(r.id) for r in main}
    hb_cut = datetime.now() - timedelta(minutes=2)
    active = any(r.status == "running" and r.heartbeat and r.heartbeat > hb_cut for r in rows)
    outside = [r for r in rows if str(r.id) not in main_ids]

    created, updated = _epoch(project.created_at), _epoch(project.updated_at)
    ml_status, norm, _ = _mlflow_trace(trace_key(pid, stage), fresh)
    ev_status, ev = _eval(pid, stage)
    cap_status, gens_by_task = _capture_generations(pid, created, updated)

    def index(items):
        d: Dict[str, List[Dict[str, Any]]] = {}
        for it in items or []:
            if it.get("task_id"):
                d.setdefault(str(it["task_id"]), []).append(it)
        return d

    spans_by_task = index(norm["stages"] if norm else [])
    calls_by_task = index(norm["calls"] if norm else [])
    guards_by_task = index(norm["guards"] if norm else [])
    natives_by_task = index(norm["natives"] if norm else [])

    eval_nodes = {n.get("task_id"): n for n in (ev or {}).get("nodes", []) if n.get("task_id")}
    checks_by_node: Dict[str, List[Dict[str, Any]]] = {}
    for c in (ev or {}).get("checks", []):
        if c.get("node"):
            checks_by_node.setdefault(c["node"], []).append(c)

    steps: List[Dict[str, Any]] = []
    by_row: Dict[str, Dict[str, Any]] = {}

    def add(r):
        tid = str(r.id)
        en = eval_nodes.get(tid)
        st = _step(r, ordinal=len(steps) + 1,
                   node_title=(r.postcondition_json or {}).get("recipe_node_id"),
                   spans_by_task=spans_by_task, calls_by_task=calls_by_task,
                   guards_by_task=guards_by_task, natives_by_task=natives_by_task,
                   gens_by_task=gens_by_task, eval_node=en,
                   eval_checks=checks_by_node.get(en["node"], []) if en else [])
        steps.append(st)
        by_row[tid] = st
        return tid

    views = [_view(r) for r in main]
    attempts = partition_attempts(views)
    row_by_id = {str(r.id): r for r in main}
    in_attempt = {t.id for a in attempts for t in ([a.planner] if a.planner else []) + a.tasks}

    groups: List[Dict[str, Any]] = []
    prep = [r for r in main if str(r.id) not in in_attempt]
    if prep:
        groups.append({"kind": "prep", "title": "Preparation", "scored": False,
                       "step_ids": [add(r) for r in prep]})
    for a in attempts:
        ids = [add(row_by_id[a.planner.id])] if a.planner else []
        ids += [add(row_by_id[t.id]) for t in a.tasks]
        last = a.index == len(attempts)
        groups.append({"kind": "attempt", "index": a.index, "of": len(attempts), "scored": last,
                       "title": (f"Workflow attempt {a.index} of {len(attempts)}" if len(attempts) > 1
                                 else "Workflow") + (" · scored" if last else " · superseded"),
                       "step_ids": ids})
    if outside:
        groups.append({"kind": "outside", "title": "Outside the scored execution "
                       "(follow-up lane / earlier launches)", "scored": False,
                       "step_ids": [add(r) for r in outside]})
    if not groups and rows:
        groups.append({"kind": "outside", "title": "Tasks", "scored": False,
                       "step_ids": [add(r) for r in rows]})

    # Calls MLflow attributes to a task Postgres does not know (or to none at all).
    known = set(by_row)
    orphan_calls = [c["span_id"] for c in (norm["calls"] if norm else [])
                    if str(c.get("task_id")) not in known]

    # ---- totals, each with its source --------------------------------------
    main_steps = [by_row[i] for g in groups if g["kind"] != "outside" for i in g["step_ids"]]
    pg_cost = sum((s["usage"] or {}).get("cost_usd") or 0 for s in main_steps)
    pg_tokens = sum((s["usage"] or {}).get("total_tokens") or 0 for s in main_steps)
    pg_calls = sum((s["usage"] or {}).get("calls") or 0 for s in main_steps)
    ml_calls = [c for c in (norm["calls"] if norm else []) if str(c.get("task_id")) in
                {s["task_id"] for s in main_steps}]
    ml_cost = sum(c.get("cost_usd") or 0 for c in ml_calls) if norm else None
    root = (norm or {}).get("root")
    starts = [s["start"] for s in steps if s["start"]] + [s["created"] for s in main_steps if s["created"]]
    t0 = (root or {}).get("start") or (min(starts) if starts else created)
    ends = [s["end"] for s in main_steps if s.get("end")]
    t_end = (root or {}).get("end") or (max(ends) if ends else None)
    # Last resort without spans: first to last task creation (a lower bound; the last step's
    # own runtime is not in Postgres), or the project row's created -> updated if longer.
    tc = [s["created"] for s in main_steps if s.get("created")]
    approx_dur = max([d for d in ((max(tc) - min(tc)) if tc else None,
                                  (updated - created) if (created and updated) else None) if d] or [0]) or None
    totals = {
        "t0": t0, "t_end": t_end,
        "duration_s": (t_end - t0) if (t0 and t_end) else approx_dur,
        "duration_source": "mlflow" if root and root.get("end") else (
            "steps" if ends else ("postgres task timestamps (lower bound)" if approx_dur else None)),
        "cost_postgres": pg_cost or None, "cost_mlflow": ml_cost if ml_cost else None,
        "tokens_postgres": pg_tokens or None,
        "tokens_mlflow": sum((c.get("input_tokens") or 0) + (c.get("output_tokens") or 0)
                             for c in ml_calls) or None,
        "calls_postgres": pg_calls or None, "calls_mlflow": len(ml_calls) if norm else None,
        "artifacts": n_artifacts,
    }

    nodes = [s for s in main_steps if s["kind"] == "node"]
    final = next((g for g in groups if g.get("scored")), None)
    final_nodes = [by_row[i] for i in (final["step_ids"] if final else []) if by_row[i]["kind"] == "node"]
    ls = project.last_state_json or {}
    sources = {
        "postgres": {"state": "ok", "tasks": len(rows), "main_tasks": len(main),
                     "outside_tasks": len(outside), "executions": len(inits)},
        "mlflow": ml_status, "eval": ev_status, "capture": cap_status,
    }
    run = {
        "project_id": pid, "name": project.name, "objective": project.objective,
        "first_instruction": instructions[0].content if instructions else None,
        "created": created, "updated": updated,
        "status": _derive_status(project, main_steps or steps, ev, active),
        "narrative": project.narrative, "takeaways": project.takeaways,
        "spec": ls.get("spec_filename"), "sandbox_backend": project.sandbox_backend,
        "fingerprint": (ev or {}).get("fingerprint") or {},
        "verdict": (ev or {}).get("verdict"), "critical": (ev or {}).get("critical"),
        "attribution": (ev or {}).get("attribution"),
        "benchmark": (ev or {}).get("benchmark"),
        "workflow_attempts": len(attempts),
        "nodes_final": len(final_nodes),
        "nodes_final_completed": sum(1 for s in final_nodes if s["status"] == "completed"),
        "nodes_total": len(nodes),
        "models": sorted({s["model_used"] for s in main_steps if s.get("model_used")
                          and s["model_used"] not in _STAGE_TITLES
                          and not s["model_used"].startswith(("none", "deterministic"))}),
    }
    return {
        "schema": "gads.run_trace/1", "generated_at": time.time(),
        "run": run, "sources": sources, "totals": totals,
        "groups": groups, "steps": steps,
        "calls": norm["calls"] if norm else [],
        "orphan_calls": orphan_calls,
        "attention": _attention(steps, groups, ev, sources, totals),
        "eval": ({k: ev.get(k) for k in ("verdict", "critical", "dimensions", "benchmark", "run",
                                         "fingerprint", "attribution", "usage", "nodes",
                                         "prior_attempts", "llm_judgments", "checks", "scored",
                                         "rubric_version")} if ev else None),
    }
