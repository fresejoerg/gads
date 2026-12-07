"""RUN TRACE view: one GADS run end to end, for a human reviewer.

Everything comes from one backend call, `GET /projects/{id}/trace` (core/run_trace.py),
which joins Postgres, MLflow, the eval scorecard and the attempt capture per step. Model-call
bodies are fetched on demand (`/trace/calls/{span_id}`). The page reads top-down the way a
reviewer works:

  1. Which run, and is each source present?          (selector + source strip)
  2. Did it work, what did it cost?                   (header: verdict, status, KPIs, fingerprint)
  3. What should I look at?                           (Needs attention, most severe first)
  4. Where did the time go?                           (Timeline)
  5. What exactly happened at step N?                 (Steps: contract vs evidence, code, output,
                                                       every generation, model calls)
  6. Raw material                                     (Model calls, Scorecard, Raw sources)
"""
from __future__ import annotations

import difflib
import html
import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import httpx
import streamlit as st

# Server-side calls and the caller identity go through ui/api.py (token forwarding, cache keys).
from gads.ui.api import BACKEND_URL, caller_key, client as _client, project_stages  # noqa: E402

# Shared tokens (status palette, icons, badge) live in ui/theme.py so the Workspace and
# this view read as one system. Text never gets a fixed colour; see theme.py.
from gads.ui.theme import CRIT, DIM, GOOD, INFO, INK, MUTED, WARN  # noqa: E402,F401
from gads.ui.theme import STATUS_ICON as _STATUS_ICON  # noqa: E402
from gads.ui.theme import badge as _badge  # noqa: E402

_CHECK_ICON = {"pass": "✓", "fail": "✗", "not_evaluable": "–"}
_SEV_ICON = {"critical": ":red[:material/error:] :red[**CRITICAL**]",
             "warning": ":orange[:material/warning:] :orange[**WARNING**]",
             "info": ":blue[:material/info:]"}
_SOURCE_LABEL = {"postgres": "Postgres", "mlflow": "MLflow", "eval": "Eval", "capture": "Attempt capture"}


# ----------------------------------------------------------------------------- data
def _get(path: str, params: Optional[dict] = None, timeout: float = 60.0):
    try:
        with _client(timeout) as c:
            r = c.get(f"{BACKEND_URL}{path}", params=params)
            if r.status_code >= 400:
                return None, f"{r.status_code}: {r.text[:300]}"
            return r.json(), None
    except Exception as e:
        return None, str(e)


# Every cached fetch takes `who` (api.caller_key): st.cache_data is shared by all sessions.
@st.cache_data(ttl=30, show_spinner=False)
def _fetch_trace(project_id: str, nonce: int, who: str, stage: Optional[int] = None):
    params = {"fresh": "true" if nonce else "false"}
    if stage:
        params["stage"] = stage
    return _get(f"/projects/{project_id}/trace", params)


@st.cache_data(ttl=300, show_spinner=False)
def _fetch_call(project_id: str, span_id: str, who: str, stage: Optional[int] = None):
    return _get(f"/projects/{project_id}/trace/calls/{span_id}", {"stage": stage} if stage else None)


@st.cache_data(ttl=20, show_spinner=False)
def _fetch_projects(who: str):
    data, _ = _get("/projects", timeout=20.0)
    return data or []


# ----------------------------------------------------------------------------- format
def _dur(s: Optional[float]) -> str:
    if s is None:
        return "—"
    if s < 0.1:
        return "<0.1s"
    if s < 60:
        return f"{s:.1f}s"
    m, sec = divmod(int(round(s)), 60)
    if m < 60:
        return f"{m}m {sec:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m"


def _usd(v: Optional[float]) -> str:
    if v is None:
        return "—"
    return f"${v:.4f}" if v < 1 else f"${v:.2f}"


def _num(v: Optional[float]) -> str:
    if v is None:
        return "—"
    return f"{v / 1000:.1f}k" if v >= 10_000 else f"{int(v):,}"


def _when(ts: Optional[float]) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M") if ts else "—"


def _model_label(step: Dict[str, Any]) -> str:
    m = step.get("model_used") or ""
    if m.startswith("none") or m.startswith("deterministic"):
        return "deterministic"
    return m or ("" if step["kind"] == "stage" else step.get("assigned_to") or "")


def _md(text: Any) -> str:
    """Escape Markdown so error text like `__init__` or `*args` renders literally."""
    out = str(text or "")
    for ch in "\\`*_[]<>#|~$":
        out = out.replace(ch, "\\" + ch)
    return out


def _never_ran(s: Dict[str, Any]) -> bool:
    return s["status"] == "failed" and not s.get("generations_count") and "never ran" in (s.get("error") or "")


def _step_icon(s: Dict[str, Any]) -> str:
    if _never_ran(s):
        return ":gray[:material/block:]"
    if s["status"] == "completed":
        if s.get("resumed"):
            return ":gray[:material/history:]"
        if s.get("invocation") in ("native_fallback", "cloud_fallback") or (s.get("generations_count") or 0) > 1:
            return ":orange[:material/warning:]"
    return _STATUS_ICON.get(s["status"], ":gray[:material/circle:]")


def _step_color(s: Dict[str, Any]) -> str:
    if _never_ran(s):
        return MUTED
    if s["status"] == "failed":
        return CRIT
    if s["status"] in ("running", "pending"):
        return INFO
    if s.get("resumed") or _model_label(s) == "deterministic" or s["status"] == "bypassed":
        return MUTED
    if s.get("invocation") in ("native_fallback", "cloud_fallback") or (s.get("generations_count") or 0) > 1:
        return WARN
    return GOOD


_LEGEND = [(GOOD, "completed first try"), (WARN, "completed after retries / by fallback"),
           (CRIT, "failed"), (MUTED, "deterministic, resumed or skipped"), (INFO, "running")]


# ----------------------------------------------------------------------------- page
def render_trace_view(current_project_id: Optional[str]) -> None:
    st.markdown("### Run trace")
    projects = _fetch_projects(caller_key())
    if not projects:
        st.info("No runs yet, or the backend is unreachable.")
        return
    pid = _run_selector(projects, current_project_id)
    if pid is None:
        return
    nonce_key = f"trace_nonce_{pid}"
    stage = _stage_selector(pid)

    with st.spinner("Assembling trace from Postgres, MLflow and the scorecard…"):
        data, err = _fetch_trace(pid, st.session_state.get(nonce_key, 0), caller_key(), stage)
    if err or not data:
        st.error(f"Could not load the trace: {err}")
        return

    _source_strip(data)
    _header(data)
    _attention(data)

    t_timeline, t_steps, t_calls, t_score, t_raw = st.tabs(
        ["Timeline", "Steps", f"Model calls ({len(data['calls'])})", "Scorecard", "Raw sources"])
    with t_timeline:
        _timeline(data)
    with t_steps:
        _steps(data, pid)
    with t_calls:
        _calls_tab(data, pid)
    with t_score:
        _scorecard(data)
    with t_raw:
        _raw(data, pid)


def _stage_selector(pid: str) -> Optional[int]:
    """A project with several stages (approach_docs/042) has one trace per stage; pick one.
    None for a single-stage project (the backend's default is the latest stage)."""
    stages = project_stages(pid)
    key = f"trace_stage_{pid}"
    if len(stages) < 2:
        st.session_state[key] = None
        return None
    nums = [x["stage_no"] for x in stages]
    labels = {x["stage_no"]: f"Stage {x['stage_no']}: {(x.get('instruction') or '')[:70]}"
              + (f" · {x['recipe_id']}" if x.get("recipe_id") else "") for x in stages}
    if st.session_state.get(key) not in nums:
        st.session_state[key] = nums[-1]
    return st.selectbox("Stage", nums, key=key, format_func=labels.get)


_SORTS = {
    "Newest first": (lambda p: str(p.get("created_at") or ""), True),
    "Oldest first": (lambda p: str(p.get("created_at") or ""), False),
    "Name A–Z": (lambda p: ((p.get("name") or "").casefold(), str(p.get("created_at") or "")), False),
    "Name Z–A": (lambda p: ((p.get("name") or "").casefold(), str(p.get("created_at") or "")), True),
}


def _haystack(p: Dict[str, Any]) -> str:
    """What the search box matches: name, id, spec file, sandbox backend, objective / first
    instruction. Every whitespace-separated term must match (AND)."""
    ls = p.get("last_state_json") or {}
    return " ".join(str(x or "") for x in (
        p.get("name"), p.get("id"), ls.get("spec_filename"), p.get("sandbox_backend"),
        p.get("objective"), p.get("first_instruction"))).casefold()


def _run_selector(projects: List[Dict[str, Any]], current_project_id: Optional[str]) -> Optional[str]:
    """Search + sort + pick. Returns the selected project id, or None when nothing matches."""
    by_id = {str(p["id"]): p for p in projects}
    # A jump requested on the previous run (the "Active project" button) is applied here,
    # BEFORE the selectbox exists: Streamlit forbids writing a widget's key after it renders.
    if st.session_state.pop("trace_jump", None):
        st.session_state.trace_q = ""
        st.session_state.trace_pid = str(current_project_id)

    c_q, c_sort, c_ref, c_act = st.columns([4.2, 1.6, 1, 1.4])
    q = c_q.text_input("Search runs", key="trace_q", placeholder="Search name, id, spec, sandbox or objective (all words must match)…",
                       label_visibility="collapsed").strip().casefold()
    sort = c_sort.selectbox("Sort", list(_SORTS), key="trace_sort", label_visibility="collapsed")

    terms = q.split()
    matches = [p for p in projects if all(t in _haystack(p) for t in terms)]
    key_fn, rev = _SORTS[sort]
    matches.sort(key=key_fn, reverse=rev)
    ids = [str(p["id"]) for p in matches]

    if not ids:
        st.warning(f"No run matches “{q}”.")
        return None
    # Keep the current pick while it still matches; otherwise take the top match.
    if st.session_state.get("trace_pid") not in ids:
        cur = str(current_project_id) if current_project_id else None
        st.session_state.trace_pid = cur if (cur in ids and not terms) else ids[0]

    def label(i: str) -> str:
        p = by_id[i]
        # Only "running": /projects' has_failed_tasks counts follow-up-lane failures too, so it
        # would flag runs whose scored execution passed.
        flag = " · running" if p.get("is_running") else ""
        return (f"{(p.get('name') or 'untitled')[:70]} · {i[:8]} · "
                f"{str(p.get('created_at', ''))[:16].replace('T', ' ')}{flag}")

    pid = st.selectbox(f"Run · {len(ids)} of {len(projects)}" + (" matching" if terms else ""),
                       ids, key="trace_pid", format_func=label)
    if c_ref.button("Refresh", key="trace_refresh", width="stretch",
                    help="Re-read all sources (bypasses the 20–30 s caches)"):
        nk = f"trace_nonce_{pid}"
        st.session_state[nk] = st.session_state.get(nk, 0) + 1
        _fetch_projects.clear()
    if current_project_id and str(current_project_id) in by_id and str(current_project_id) != pid:
        if c_act.button("Active project", key="trace_active", width="stretch",
                        help="Jump to the project open in the Workspace view (clears the search)"):
            st.session_state.trace_jump = True
            st.rerun()
    return pid


def _source_strip(data: Dict[str, Any]) -> None:
    src = data["sources"]
    chips = []
    for key in ("postgres", "mlflow", "eval", "capture"):
        s = src.get(key) or {}
        state = s.get("state", "?")
        color = {"ok": GOOD, "stored": GOOD, "computed": WARN, "missing": WARN, "none": MUTED,
                 "disabled": MUTED, "not_configured": MUTED, "error": CRIT}.get(state, MUTED)
        if key == "postgres":
            detail = f"{s.get('main_tasks')} tasks" + (f" (+{s['outside_tasks']} outside)" if s.get("outside_tasks") else "")
        elif key == "mlflow":
            detail = (f"{s.get('span_count')} spans · {s.get('call_count')} model calls" if state == "ok"
                      else state.replace("_", " "))
            if s.get("url"):
                detail += (f" · <a href='{s['url']}' target='_blank'>open ↗</a>"
                           f" <code style='font-size:0.72rem'>{s.get('trace_id', '')}</code>")
        elif key == "eval":
            detail = {"stored": f"scored {str(s.get('scored_at') or '')[:16].replace('T', ' ')} @ {s.get('commit') or '?'}",
                      "computed": "not stored, computed now"}.get(state, state)
        else:
            detail = f"{s.get('generations')} generations" if state == "ok" else state
        tip = html.escape(s.get("detail") or "", quote=True)
        chips.append(f"<span title='{tip}' style='display:inline-flex;align-items:center;gap:6px;margin-right:18px;"
                     f"font-size:0.8rem;color:inherit'><span style='width:8px;height:8px;border-radius:50%;"
                     f"background:{color};display:inline-block'></span><b>{_SOURCE_LABEL[key]}</b> {detail}</span>")
    st.markdown("<div style='margin:0.2rem 0 0.8rem 0'>" + "".join(chips) + "</div>", unsafe_allow_html=True)


def _header(data: Dict[str, Any]) -> None:
    run, tot = data["run"], data["totals"]
    status = run["status"]
    # The status says how far the run got, not whether it worked (that is the verdict), so a
    # finished run is neutral ink, never green: a 0/4 run that reached its report is not a success.
    s_color = {"failed": CRIT, "halted": CRIT, "running": INFO}.get(status, INK)
    status = {"completed": "reached report"}.get(status, status)
    verdict = run.get("verdict")
    v_color = {"pass": GOOD, "fail": CRIT}.get(verdict or "", MUTED)
    badges = _badge(status.upper(), s_color)
    if verdict:
        badges += _badge(f"EVAL {verdict.upper().replace('_', ' ')}", v_color)
    bench = run.get("benchmark") or {}
    if bench.get("benchmark_id"):
        badges += _badge(f"BENCHMARK {bench.get('passed')}/{bench.get('total')}",
                         GOOD if bench.get("verdict") == "pass" else CRIT)
    st.markdown(f"<div style='margin-bottom:0.3rem'>{badges}</div>"
                f"<div style='font-size:1.35rem;font-weight:600;margin-bottom:0.1rem'>{html.escape(run['name'] or '')}</div>"
                f"<div style='font-size:0.8rem;{DIM}'><code>{run['project_id']}</code> · started "
                f"{_when(run.get('created'))}</div>", unsafe_allow_html=True)

    att = run.get("attribution") or {}
    cost = tot.get("cost_mlflow") if tot.get("cost_mlflow") is not None else tot.get("cost_postgres")
    # One source per tile: MLflow when it has the calls, else Postgres, never a mix.
    if tot.get("calls_mlflow"):
        calls, tokens, cs_src = tot.get("calls_mlflow"), tot.get("tokens_mlflow"), "MLflow"
    else:
        calls, tokens, cs_src = tot.get("calls_postgres"), tot.get("tokens_postgres"), "Postgres"
    m = st.columns(6)
    m[0].metric("Duration", _dur(tot.get("duration_s")), help=f"Source: {tot.get('duration_source') or 'n/a'}")
    m[1].metric("Nodes done", f"{run['nodes_final_completed']}/{run['nodes_final']}",
                help="Execution nodes of the scored (final) workflow attempt that completed.")
    m[2].metric("pass@model", f"{att['pass_at_model']:.2f}" if att.get("pass_at_model") is not None else "—",
                help=(f"model_pass {att.get('model_pass')} / attempted {att.get('attempted_nodes')}; "
                      f"fallback_pass {att.get('fallback_pass')} (kept separate)") if att else "No scorecard.")
    m[3].metric("Workflow attempts", run["workflow_attempts"])
    m[4].metric("Model calls · tokens", f"{calls if calls is not None else '—'} · {_num(tokens)}",
                help=f"Shown: {cs_src}. MLflow {tot.get('calls_mlflow')} calls / {tot.get('tokens_mlflow')} tokens; "
                     f"Postgres {tot.get('calls_postgres')} calls / {tot.get('tokens_postgres')} tokens.")
    unpriced = cost is None and calls and run.get("models") and all(m_ == "local_model" for m_ in run["models"])
    m[5].metric("Cost", "unpriced" if unpriced else _usd(cost),
                help=f"MLflow {_usd(tot.get('cost_mlflow'))} · Postgres {_usd(tot.get('cost_postgres'))}. "
                     "local_model is unpriced.")

    fp = run.get("fingerprint") or {}
    parts = [f"recipe **{fp.get('recipe_id')}**" + (f" v{fp['recipe_version']}" if fp.get("recipe_version") else "")
             if fp.get("recipe_id") else "drafted plan",
             f"rung {fp['rung']}" if fp.get("rung") else None,
             f"routing {fp['routing_mode']}" if fp.get("routing_mode") else None,
             f"{fp['run_mode']} mode" if fp.get("run_mode") else None,
             "models " + ", ".join(run["models"]) if run.get("models") else None,
             f"engine {fp['engine_id']}" if fp.get("engine_id") else None,
             f"sandbox {fp.get('sandbox_backend') or run.get('sandbox_backend')}"
             if (fp.get("sandbox_backend") or run.get("sandbox_backend")) else None,
             f"spec `{run['spec']}`" if run.get("spec") else None]
    st.caption(" · ".join(p for p in parts if p))
    with st.expander("Objective" + (" & outcome narrative" if run.get("narrative") else ""), expanded=False):
        st.markdown(run.get("objective") or "_none_")
        if run.get("narrative"):
            st.markdown("---\n**Narrative**")
            st.markdown(run["narrative"])
        for t in run.get("takeaways") or []:
            st.markdown(f"- {t}")


def _attention(data: Dict[str, Any]) -> None:
    items = data.get("attention") or []
    serious = [i for i in items if i["severity"] in ("critical", "warning")]
    with st.container(border=True):
        if not serious:
            run = data["run"]
            st.markdown(f"✅ **Nothing needs attention.** {run['nodes_final_completed']}/{run['nodes_final']} "
                        f"nodes completed on the first generation, no replans, no fallbacks.")
        else:
            st.markdown(f"**Needs attention** · {sum(i['severity'] == 'critical' for i in items)} critical, "
                        f"{sum(i['severity'] == 'warning' for i in items)} warnings")
        notes = [i for i in items if i["severity"] == "info"]
        for i in serious:
            st.markdown(f"{_SEV_ICON[i['severity']]} {_md(i['text'])}")
        if notes:
            if serious:
                st.caption("Notes")
            for i in notes:
                st.markdown(f"{_SEV_ICON['info']} :gray[{_md(i['text'])}]")


# ----------------------------------------------------------------------------- timeline
def _timeline(data: Dict[str, Any]) -> None:
    import plotly.graph_objects as go

    steps = {s["task_id"]: s for s in data["steps"]}
    t0 = data["totals"].get("t0")
    rows, bands = [], []
    for gi, g in enumerate(data["groups"]):
        members = [steps[i] for i in g["step_ids"] if steps[i].get("start")]
        if not members:
            continue
        prefix = {"prep": "Prep", "attempt": f"A{g.get('index')}", "outside": "Lane"}[g["kind"]]
        first = len(rows)
        for s in members:
            rows.append((f"{prefix} · {s['ordinal']:02d} {s['title'][:42]}", s))
        bands.append((first, len(rows) - 1, g["title"]))
    if not rows or t0 is None:
        st.info("No timing available: the run has no MLflow trace and no captured generations. "
                "Steps are still listed under **Steps**.")
        return
    untimed = sum(1 for s in data["steps"] if not s.get("start"))
    span = max((s["end"] or s["start"]) - t0 for _, s in rows) or 1.0
    min_w = span * 0.004

    fig = go.Figure()
    y = [r[0] for r in rows]
    # One bar trace per status class so the legend names each colour (never colour alone).
    for color, name in _LEGEND:
        sel = [(lbl, s) for lbl, s in rows if _step_color(s) == color]
        if not sel:
            continue
        fig.add_trace(go.Bar(
            orientation="h", name=name, y=[l for l, _ in sel],
            base=[s["start"] - t0 for _, s in sel],
            x=[max((s["duration_s"] or 0), min_w) for _, s in sel],
            marker=dict(color=color, line=dict(width=0)), width=0.62,
            customdata=[[s["title"], s["status"], _model_label(s) or "—", _dur(s["duration_s"]),
                         s.get("generations_count") or "—", _usd(s.get("cost_usd")),
                         s.get("timing_source") or "—"] for _, s in sel],
            hovertemplate=("<b>%{customdata[0]}</b><br>%{customdata[1]} · %{customdata[2]}<br>"
                           "duration %{customdata[3]} · generations %{customdata[4]} · cost %{customdata[5]}"
                           "<br>timing: %{customdata[6]}<extra></extra>"),
        ))
    # Model calls as markers on their step's row.
    row_of = {s["task_id"]: lbl for lbl, s in rows}
    cx, cy, cd = [], [], []
    for c in data["calls"]:
        lbl = row_of.get(str(c.get("task_id")))
        if not lbl:
            continue
        cx.append(c["start"] - t0)
        cy.append(lbl)
        cd.append([c.get("model"), c.get("agent"), c.get("attempt"), _dur(c.get("duration_s")),
                   _num(c.get("input_tokens")), _num(c.get("output_tokens")), _usd(c.get("cost_usd"))])
    if cx:
        fig.add_trace(go.Scatter(
            x=cx, y=cy, mode="markers", name="model call",
            marker=dict(symbol="line-ns", size=12, color=INK, line=dict(width=2, color=INK)),
            customdata=cd,
            hovertemplate=("<b>model call</b> · %{customdata[0]}<br>%{customdata[1]} · attempt %{customdata[2]}<br>"
                           "latency %{customdata[3]} · in %{customdata[4]} / out %{customdata[5]} · %{customdata[6]}"
                           "<extra></extra>"),
        ))
    # Rows are drawn top-down, so on the (reversed) category axis row i sits at n-1-i.
    n = len(rows)
    for i, (a, b, title) in enumerate(bands):
        top, bottom = n - 1 - a, n - 1 - b
        if i % 2 == 1:
            fig.add_shape(type="rect", xref="paper", yref="y", x0=0, x1=1, y0=bottom - 0.5, y1=top + 0.5,
                          fillcolor="rgba(128,128,128,0.10)", line=dict(width=0), layer="below")
        fig.add_annotation(xref="paper", yref="y", x=1.0, y=top + 0.45, text=title, showarrow=False,
                           xanchor="right", yanchor="top", font=dict(size=10, color="#8a8a86"))
    fig.update_layout(
        barmode="overlay", height=max(260, 26 * len(rows) + 120), margin=dict(l=10, r=10, t=40, b=40),
        # Backgrounds and text colour come from Streamlit's theme (light or dark); only the
        # hover box is pinned, white with near-black text, which reads on either.
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", bargap=0.3,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(size=11)),
        # Explicit ink + border: Streamlit's plotly theme otherwise gives the hover label a
        # light-grey font, unreadable on the white box.
        hoverlabel=dict(bgcolor="#ffffff", bordercolor="#8a8a86", align="left",
                        font=dict(family="Inter, sans-serif", size=13, color="#1a1a19")),
        font=dict(family="Inter, sans-serif", size=12),
    )
    fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(y)), showgrid=False,
                     tickfont=dict(family="IBM Plex Mono, monospace", size=11))
    fig.update_xaxes(title_text="seconds since run start", gridcolor="rgba(128,128,128,0.25)", zeroline=False,
                     ticksuffix="s")
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
    if untimed:
        st.caption(f"{untimed} step(s) have no timing (no MLflow span, no captured generation) and are "
                   "not drawn; they are listed under **Steps**.")


# ----------------------------------------------------------------------------- steps
def _steps(data: Dict[str, Any], pid: str) -> None:
    steps = {s["task_id"]: s for s in data["steps"]}
    calls = {c["span_id"]: c for c in data["calls"]}
    c1, c2 = st.columns([3, 2])
    mode = c1.radio("Show", ["All steps", "Execution nodes", "Problems only"], horizontal=True,
                    key=f"trace_steps_mode_{pid}", label_visibility="collapsed")
    show_super = c2.toggle("Superseded attempts", value=True, key=f"trace_super_{pid}")

    def problem(s):
        return (s["status"] in ("failed",) or (s.get("generations_count") or 0) > 1
                or s.get("invocation") in ("native_fallback", "cloud_fallback")
                or any(c.get("status") == "fail" for c in ((s.get("eval") or {}).get("checks") or [])))

    scored = next((g for g in data["groups"] if g.get("scored")), None)
    first_fail = next((i for i in (scored or {}).get("step_ids", []) if steps[i]["status"] == "failed"), None)
    shown_any = False
    for g in data["groups"]:
        if g["kind"] == "attempt" and not g["scored"] and not show_super:
            continue
        members = [steps[i] for i in g["step_ids"]]
        if mode == "Execution nodes":
            members = [s for s in members if s["kind"] == "node"]
        elif mode == "Problems only":
            members = [s for s in members if problem(s)]
        if not members:
            continue
        shown_any = True
        st.markdown(f"<div style='margin-top:1rem;font-weight:600;font-size:0.95rem'>{g['title']}</div>",
                    unsafe_allow_html=True)
        if g["kind"] == "attempt" and not g["scored"]:
            st.caption("Superseded by a replan; not scored by the eval.")
        elif g["kind"] == "outside":
            st.caption("Follow-up lane or earlier launches on this project; not part of the scored execution.")
        for s in members:
            _step_card(s, pid, calls, expanded=(s["task_id"] == first_fail))
    if not shown_any:
        st.info("Nothing matches this filter.")


def _step_label(s: Dict[str, Any]) -> str:
    bits = [f"{_step_icon(s)} {s['ordinal']:02d} · **{_md(s['title'])}**"]
    if _never_ran(s):
        return bits[0] + "  —  :gray[never ran]"
    meta = []
    ml = _model_label(s)
    if ml:
        meta.append(ml)
    if s.get("invocation") and s["invocation"] != "model":
        meta.append(s["invocation"].replace("_", " "))
    if s.get("resumed"):
        meta.append("resumed from prior attempt")
    if s.get("duration_s") is not None:
        meta.append(_dur(s["duration_s"]))
    if s["kind"] == "node" and s.get("generations_count"):
        meta.append(f"{s['generations_count']} gen")
    if s.get("cost_usd"):
        meta.append(_usd(s["cost_usd"]))
    roll = (s.get("eval") or {}).get("rollup")
    if roll:
        meta.append(f"checks {roll.get('pass', 0)}✓ {roll.get('fail', 0)}✗"
                    + (f" {roll['not_evaluable']}–" if roll.get("not_evaluable") else ""))
    return bits[0] + ("  —  " + " · ".join(meta) if meta else "")


def _step_card(s: Dict[str, Any], pid: str, calls: Dict[str, Any], expanded: bool) -> None:
    with st.expander(_step_label(s), expanded=expanded):
        if s.get("error"):
            _error_box(s["error"])
        if s.get("description"):
            if len(s["description"]) > 600:
                with st.container(height=160):
                    st.markdown(s["description"])
            else:
                st.markdown(f":gray[{_md(s['description'])}]")
        meta = [f"task `{s['task_id'][:8]}`", f"assigned **{s['assigned_to']}**"]
        if s.get("model_used") and s["model_used"] != s["assigned_to"]:
            meta.append(f"used **{s['model_used']}**")
        if s.get("timing_source"):
            meta.append(f"timing from {s['timing_source']}")
        if s.get("attached_skills"):
            meta.append("skills " + ", ".join(f"`{k}`" for k in s["attached_skills"]))
        st.caption(" · ".join(meta))

        if s["kind"] == "node":
            _node_body(s, pid, calls)
        else:
            _stage_body(s, pid, calls)


def _error_box(err: str) -> None:
    """Errors are tracebacks and repr()s: markdown would eat `__init__` and tags like
    `<failed_attempts>`. Headline escaped, full text verbatim."""
    lines = [ln for ln in str(err).strip().splitlines() if ln.strip()]
    head = lines[-1] if lines and lines[0].startswith("Traceback") else (lines[0] if lines else "")
    st.error(_md(head[:400]))
    if len(lines) > 1 or len(head) > 400:
        st.code(str(err)[:6000], language="text")


def _contract_vs_evidence(s: Dict[str, Any]) -> None:
    pc = s.get("contract") or {}
    res = s["result"]
    left, right = st.columns(2)
    with left:
        st.markdown(f"**Contract** <span style='{DIM};font-size:0.8rem'>(postcondition)</span>",
                    unsafe_allow_html=True)
        shown = False
        for key, label in (("required_metrics", "metrics"), ("required_variables", "variables"),
                           ("required_insights", "insights"), ("required_columns", "columns")):
            v = pc.get(key)
            if v:
                shown = True
                st.markdown(f"<span style='font-size:0.85rem'>{label}: "
                            + ", ".join(f"<code>{html.escape(str(x))}</code>" for x in v) + "</span>",
                            unsafe_allow_html=True)
        for key in ("output_type", "fallback_native"):
            if pc.get(key):
                shown = True
                st.markdown(f"<span style='font-size:0.85rem'>{key.replace('_', ' ')}: <code>{html.escape(str(pc[key]))}</code></span>",
                            unsafe_allow_html=True)
        if not shown:
            st.caption("No declared postconditions.")
    with right:
        st.markdown("**Evidence**", unsafe_allow_html=True)
        metrics = res.get("metrics") or {}
        if metrics:
            rows = [{"metric": k, "value": (f"{v:.4g}" if isinstance(v, float) else str(v))}
                    for k, v in metrics.items()]
            st.dataframe(rows, hide_index=True, width="stretch", height=min(36 * len(rows) + 38, 220))
        checks = (s.get("eval") or {}).get("checks") or []
        for c in sorted(checks, key=lambda c: {"fail": 0, "not_evaluable": 1, "pass": 2}.get(c["status"], 3)):
            color = {"pass": GOOD, "fail": CRIT}.get(c["status"], MUTED)
            st.markdown(f"<span style='font-size:0.82rem'><b style='color:{color}'>{_CHECK_ICON.get(c['status'], '?')}</b> "
                        f"<code>{html.escape(str(c['id']))}</code>{' ★' if c.get('critical') else ''} "
                        f"<span style='{DIM}'>{html.escape(str(c.get('detail') or ''))}</span></span>",
                        unsafe_allow_html=True)
        if not metrics and not checks:
            st.caption("No captured metrics or scored checks for this step.")
        elif checks:
            st.caption("★ critical check")


def _node_body(s: Dict[str, Any], pid: str, calls: Dict[str, Any]) -> None:
    _contract_vs_evidence(s)
    res = s["result"]
    if res.get("summary"):
        st.markdown(f"**Summary** · {_md(res['summary'])}")
    gens = s.get("generations") or []
    tabs = st.tabs(["Final code", "Output", f"Generations ({len(gens)})", "Insights & files",
                    f"Model calls ({len(s['calls'])})", "Guards & natives"])
    with tabs[0]:
        st.code(res.get("code") or "# no code recorded", language="python")
    with tabs[1]:
        _output(res)
    with tabs[2]:
        _generations(s)
    with tabs[3]:
        _insights(res)
    with tabs[4]:
        _step_calls(s, pid, calls)
    with tabs[5]:
        _guards(s)


def _stage_body(s: Dict[str, Any], pid: str, calls: Dict[str, Any]) -> None:
    res = s["result"]
    tabs = ["Output"]
    if res.get("recipe_sections"):
        tabs.append("Plan")
    if res.get("narrative") or res.get("takeaways"):
        tabs.append("Narrative")
    if s["calls"]:
        tabs.append(f"Model calls ({len(s['calls'])})")
    if s.get("eval"):
        tabs.append("Checks")
    handles = dict(zip(tabs, st.tabs(tabs)))
    with handles["Output"]:
        _output(res)
    if "Plan" in handles:
        with handles["Plan"]:
            st.caption(f"Recipe `{res.get('recipe_id')}` compiled into these sections, in execution order.")
            rows = [{"#": i + 1, "node": sec.get("id") or sec.get("node_id"),
                     "produces": ", ".join(sec.get("produces") or []),
                     "intent": (sec.get("intent") or "")[:220]}
                    for i, sec in enumerate(res["recipe_sections"]) if isinstance(sec, dict)]
            st.dataframe(rows, hide_index=True, width="stretch",
                         column_config={"intent": st.column_config.TextColumn(width="large")})
    if "Narrative" in handles:
        with handles["Narrative"]:
            if res.get("narrative"):
                st.markdown(res["narrative"])
            for t in res.get("takeaways") or []:
                st.markdown(f"- {t}")
            for n in res.get("section_notes") or []:
                if isinstance(n, dict):
                    st.markdown(f"**{n.get('node_id') or ''}** · {n.get('text') or n.get('note') or ''}")
    for k, h in handles.items():
        if k.startswith("Model calls"):
            with h:
                _step_calls(s, pid, calls)
        if k == "Checks":
            with h:
                _contract_vs_evidence(s)


def _output(res: Dict[str, Any]) -> None:
    out = (res.get("stdout") or "").strip()
    if out:
        st.code(out, language="text", wrap_lines=True)
    else:
        st.caption("No stdout.")
    if (res.get("stderr") or "").strip():
        st.markdown("**stderr**")
        st.code(res["stderr"], language="text")


def _generations(s: Dict[str, Any]) -> None:
    gens = s.get("generations") or []
    if not gens:
        st.caption("No captured generations (attempt capture off, or this node was resumed / native).")
        return
    t_first = gens[0].get("ts")
    opts = list(range(len(gens)))

    def fmt(i):
        g = gens[i]
        return f"#{i + 1} {'✓' if g['outcome'] == 'executed' else '✗'}"

    pick = st.radio("Generation", opts, index=len(gens) - 1, format_func=fmt, horizontal=True,
                    key=f"gen_{s['task_id']}", label_visibility="collapsed")
    g = gens[pick]
    meta = [f"attempt {g.get('attempt')}", g.get("model") or "", g.get("outcome") or ""]
    if g.get("ts") and t_first:
        meta.append(f"+{_dur(g['ts'] - t_first)} after first generation")
    st.caption(" · ".join(m for m in meta if m))
    if g.get("error"):
        _error_box(g["error"])
    as_diff = pick > 0 and st.toggle("Show as diff against the previous generation", value=False,
                                     key=f"gendiff_{s['task_id']}")
    if as_diff:
        prev = (gens[pick - 1].get("code") or "").splitlines()
        cur = (g.get("code") or "").splitlines()
        diff = "\n".join(difflib.unified_diff(prev, cur, f"#{pick}", f"#{pick + 1}", lineterm=""))
        st.code(diff or "(identical)", language="diff")
    else:
        st.code(g.get("code") or "# no code", language="python")


def _insights(res: Dict[str, Any]) -> None:
    ins = res.get("insights") or []
    if not ins:
        st.caption("No gads_emit_insight() payloads.")
    for i in ins:
        if isinstance(i, dict):
            floor = f" <span style='{DIM};font-size:0.78rem'>(structural probe)</span>" if i.get("is_floor") else ""
            st.markdown(f"<b>{html.escape(str(i.get('insight') or i.get('title') or 'insight'))}</b>{floor}"
                        + (f" <span style='{DIM}'>· <code>{html.escape(str(i['artifact']))}</code></span>"
                           if i.get("artifact") else ""), unsafe_allow_html=True)
            if i.get("evidence"):
                st.code(str(i["evidence"]), language="text")
        else:
            st.markdown(f"- {i}")
    files = res.get("files") or []
    if files:
        st.markdown("**Files written**")
        st.markdown(" ".join(f"`{f}`" for f in files))


def _guards(s: Dict[str, Any]) -> None:
    if not s["scope_guard"] and not s["natives"]:
        st.caption("No Scope Guard or native spans in the MLflow trace for this step.")
    for g in s["scope_guard"]:
        ok = g.get("verdict") == "pass"
        st.markdown(f"{'✓' if ok else '✗'} **Scope Guard** attempt {g.get('attempt')}: {g.get('verdict')}"
                    + (f" — bound {_md(', '.join(map(str, g.get('violations'))))}" if g.get("violations") else ""))
    for n in s["natives"]:
        st.markdown(f"{'✓' if n.get('ok') else '✗'} **{n['native']}** · {n.get('invocation')} · "
                    f"attempt {n.get('attempt')} · {_dur(n.get('duration_s'))}")
        if n.get("output"):
            st.code(n["output"], language="json")


def _step_calls(s: Dict[str, Any], pid: str, calls: Dict[str, Any]) -> None:
    mine = [calls[c] for c in s["calls"] if c in calls]
    if not mine:
        st.caption("No model calls in the MLflow trace for this step.")
        return
    st.dataframe([_call_row(c) for c in mine], hide_index=True, width="stretch")
    pick = st.selectbox("Inspect call", list(range(len(mine))), key=f"stepcall_{s['task_id']}",
                        format_func=lambda i: f"#{i + 1} · {mine[i].get('agent')} · attempt {mine[i].get('attempt')}")
    if st.button("Load prompt & response", key=f"stepcall_btn_{s['task_id']}"):
        st.session_state[f"stepcall_open_{s['task_id']}"] = mine[pick]["span_id"]
    sid = st.session_state.get(f"stepcall_open_{s['task_id']}")
    if sid:
        _call_body(pid, sid, inline=True)


# ----------------------------------------------------------------------------- calls tab
def _call_row(c: Dict[str, Any], t0: Optional[float] = None, titles: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    row = {}
    if t0 is not None:
        row["t+"] = _dur(c["start"] - t0)
    if titles is not None:
        row["step"] = titles.get(str(c.get("task_id")), "— (unknown task)")
    row.update({"agent": c.get("agent"), "attempt": c.get("attempt"), "model": c.get("model"),
                "in": c.get("input_tokens"), "out": c.get("output_tokens"),
                "reasoning": c.get("reasoning_tokens"),
                "cost": _usd(c.get("cost_usd")), "latency": _dur(c.get("duration_s")),
                "finish": c.get("finish_reason"), "ok": "✓" if c.get("status") == "ok" else "✗"})
    return row


def _calls_tab(data: Dict[str, Any], pid: str) -> None:
    calls = data["calls"]
    if not calls:
        st.info(data["sources"]["mlflow"].get("detail") or "No model calls in the MLflow trace.")
        return
    titles = {s["task_id"]: f"{s['ordinal']:02d} {s['title']}" for s in data["steps"]}
    t0 = data["totals"].get("t0") or calls[0]["start"]
    tot_in = sum(c.get("input_tokens") or 0 for c in calls)
    tot_out = sum(c.get("output_tokens") or 0 for c in calls)
    st.caption(f"{len(calls)} calls · {_num(tot_in)} in / {_num(tot_out)} out tokens · "
               f"{_usd(sum(c.get('cost_usd') or 0 for c in calls))} · from the MLflow trace "
               "(LiteLLM proxy spans). Select a row to read the prompt and response.")
    if data.get("orphan_calls"):
        st.warning(f"{len(data['orphan_calls'])} call(s) carry a task id Postgres does not know for this run.")
    ev = st.dataframe([_call_row(c, t0, titles) for c in calls], hide_index=True, width="stretch",
                      on_select="rerun", selection_mode="single-row", key=f"calls_df_{pid}",
                      height=min(36 * len(calls) + 38, 420))
    sel = (ev.selection.rows if ev and hasattr(ev, "selection") else []) or []
    if sel:
        _call_body(pid, calls[sel[0]]["span_id"])


def _call_body(pid: str, span_id: str, inline: bool = False) -> None:
    with st.spinner("Loading prompt and response from MLflow…"):
        body, err = _fetch_call(pid, span_id, caller_key(), st.session_state.get(f"trace_stage_{pid}"))
    if err or not body:
        st.error(f"Could not load the call: {err}")
        return
    for m in body.get("input") or []:
        role, content = m["role"], m["content"] or ""
        if role == "system" and not inline:
            with st.expander(f"system prompt · {len(content):,} chars", expanded=False):
                st.code(content, language="markdown", wrap_lines=True)
        else:
            st.markdown(f"**{role}** <span style='{DIM};font-size:0.8rem'>{len(content):,} chars</span>",
                        unsafe_allow_html=True)
            st.code(content if len(content) < 60_000 else content[:60_000] + "\n… [truncated]",
                    language="markdown", wrap_lines=True)
    for m in body.get("output") or []:
        st.markdown("**response**")
        content = m["content"] or ""
        parsed = None
        try:
            parsed = json.loads(content)
        except Exception:
            pass
        if isinstance(parsed, dict) and isinstance(parsed.get("code"), str):
            st.code(parsed["code"], language="python")
            rest = {k: v for k, v in parsed.items() if k != "code"}
            if rest:
                st.json(rest, expanded=False)
        elif parsed is not None:
            st.json(parsed, expanded=2)
        else:
            st.code(content, language="markdown")


# ----------------------------------------------------------------------------- scorecard
def _scorecard(data: Dict[str, Any]) -> None:
    ev = data.get("eval")
    src = data["sources"]["eval"]
    if not ev:
        st.info(src.get("detail") or "No scorecard.")
        return
    if src.get("state") == "computed":
        st.warning(src.get("detail"))
    v = ev.get("verdict") or "?"
    color = {"pass": GOOD, "fail": CRIT}.get(v, MUTED)
    crit = ev.get("critical") or {}
    st.markdown(_badge(f"VERDICT {v.upper().replace('_', ' ')}", color)
                + f"<span style='font-size:0.85rem;{DIM}'>critical checks {crit.get('pass', 0)} pass · "
                  f"{crit.get('fail', 0)} fail · {crit.get('not_evaluable', 0)} n/a · rubric "
                  f"{ev.get('rubric_version')}</span>", unsafe_allow_html=True)
    st.caption("PASS iff every critical check passes. Code-only rubrics; LLM judgments below are metadata, "
               "never rubrics.")

    dims = ev.get("dimensions") or {}
    if dims:
        st.dataframe([{"dimension": k, "pass": d.get("pass", 0), "fail": d.get("fail", 0),
                       "n/a": d.get("not_evaluable", 0)} for k, d in dims.items()],
                     hide_index=True, width="content")
    only = st.toggle("Only failures and n/a", value=(v != "pass"), key=f"sc_only_{data['run']['project_id']}")
    checks = ev.get("checks") or []
    if only:
        checks = [c for c in checks if c.get("status") != "pass"]
    order = {"fail": 0, "not_evaluable": 1, "pass": 2}
    checks = sorted(checks, key=lambda c: (order.get(c.get("status"), 3), not c.get("critical")))
    st.dataframe([{"": _CHECK_ICON.get(c.get("status"), "?"), "critical": "★" if c.get("critical") else "",
                   "dimension": c.get("dimension"), "node": c.get("node") or "run",
                   "check": c.get("id"), "detail": c.get("detail")} for c in checks],
                 hide_index=True, width="stretch", height=min(36 * len(checks) + 38, 460))

    a, b = st.columns(2)
    with a:
        att = ev.get("attribution") or {}
        st.markdown("**Who did the work** (pass@model)")
        st.markdown(f"model_pass **{att.get('model_pass')}** of attempted **{att.get('attempted_nodes')}** "
                    f"(failed {att.get('failed_nodes')}); fallback_pass {att.get('fallback_pass')} "
                    f"(native {att.get('native_fallback')}, cloud {att.get('cloud_fallback')}); native_primary "
                    f"{att.get('native_primary')} excluded from the denominator.")
        if ev.get("llm_judgments"):
            st.markdown("**LLM judgments** (metadata)")
            st.json(ev["llm_judgments"], expanded=True)
    with b:
        pa = ev.get("prior_attempts") or []
        if pa:
            st.markdown("**Superseded attempts**")
            for p in pa:
                failed = "; ".join(f"{f.get('node')}: {f.get('error')}" for f in p.get("failed") or [])
                st.markdown(f"- attempt {p.get('attempt')}: {p.get('completed')}/{p.get('exec_nodes')} completed"
                            + (f" — {_md(failed)}" if failed else ""))
        bench = ev.get("benchmark")
        if bench:
            st.markdown("**Benchmark**")
            st.json(bench, expanded=False)


# ----------------------------------------------------------------------------- raw
def _raw(data: Dict[str, Any], pid: str) -> None:
    st.caption("The joined payload as the backend returned it, per source. Message bodies are fetched per call.")
    part = st.radio("Section", ["sources", "run", "totals", "groups", "steps", "calls", "eval", "attention"],
                    horizontal=True, key=f"raw_part_{pid}", label_visibility="collapsed")
    st.json(data.get(part), expanded=part in ("sources", "run", "totals"))
    st.download_button("Download full trace JSON", json.dumps(data, indent=1, default=str),
                       file_name=f"gads_trace_{pid[:8]}.json", mime="application/json")
