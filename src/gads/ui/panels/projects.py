"""Sidebar project navigator (replaces the old ARCHIVE column).

One compact row per project: status icon + name (click to load), relative time and the
objective on a dimmed line, and a ⋮ menu for the rarer actions (open in Run Trace, delete
with confirmation). The search box matches name, id, spec, sandbox and objective, the same
haystack the Run Trace selector uses.
"""
import html

import streamlit as st

from gads.ui.api import api_delete, api_get
from gads.ui.theme import project_status, rel_time
from gads.ui.trace_view import _haystack

PAGE = 40


def new_project() -> None:
    s = st.session_state
    s.current_project_id = None
    s.fast_mode = False
    s.disable_recipes = False
    s.last_synced_project_id = None


@st.dialog("Delete project?")
def _confirm_delete(p):
    st.write(f"Delete **{p.get('name') or 'Project'}** and its workspace? This cannot be undone.")
    st.caption(f"ID `{p['id']}`")
    c1, c2 = st.columns(2)
    if c1.button("Cancel", key="del_cancel", width="stretch"):
        st.rerun()
    if c2.button("Delete", key="del_confirm", type="primary", width="stretch"):
        api_delete(f"/projects/{p['id']}")
        if st.session_state.current_project_id == p["id"]:
            st.session_state.current_project_id = None
        st.toast(f"Deleted {p.get('name') or p['id']}")
        st.rerun()


def _row(p, active: bool) -> None:
    p_id = p["id"]
    icon, label, _ = project_status(p)
    name = (p.get("name") or "Project").replace("[", "(").replace("]", ")")
    with st.container(key=f"projrow_active_{p_id}" if active else f"projrow_{p_id}", gap=None):
        c_main, c_menu = st.columns([0.88, 0.12], vertical_alignment="center", gap="xxsmall")
        if c_main.button(f"{icon} {name}", key=f"load_{p_id}", type="tertiary",
                         help=f"{label} · load this project"):
            st.session_state.current_project_id = p_id
            st.rerun()
        with c_menu.popover("", icon=":material/more_vert:", type="tertiary", key=f"menu_{p_id}"):
            st.caption(f"ID `{p_id}`")
            if st.button("Open in Run Trace", key=f"trace_{p_id}", icon=":material/timeline:",
                         width="stretch"):
                st.session_state.current_project_id = p_id
                st.session_state.goto_view = "Run Trace"
                st.rerun()
            if st.button("Delete…", key=f"del_{p_id}", icon=":material/delete:",
                         width="stretch"):
                _confirm_delete(p)
        # Objectives are multi-line Markdown (lists, blank lines): collapse to one line and
        # render via st.html, so nothing after a blank line falls back to Markdown parsing.
        obj = " ".join((p.get("first_instruction") or "").split())
        meta = f"{rel_time(p.get('created_at'))} · {label}"
        st.html(
            f"<div class='gads-meta'>{html.escape(meta)}</div>"
            + (f"<div class='gads-obj' title='{html.escape(obj[:400], quote=True)}'>{html.escape(obj[:160])}</div>"
               if obj else "")
        )


def render_project_navigator() -> None:
    if st.button("New project", key="btn_new", type="primary", icon=":material/add:",
                 width="stretch", help="Clear the workspace to start a new project from scratch."):
        new_project()
        st.rerun()

    q = st.text_input("Search projects", key="proj_filter", placeholder="Search name, id, objective…",
                      label_visibility="collapsed", icon=":material/search:").strip().casefold()

    projects = api_get("/projects") or []
    terms = q.split()
    matches = [p for p in projects if all(t in _haystack(p) for t in terms)] if terms else projects

    st.html(f"<div class='gads-section'>Projects · {len(matches)}"
            + (f" of {len(projects)}" if terms else "") + "</div>")
    if not projects:
        st.caption("No projects yet.")
        return
    if not matches:
        st.caption(f"No project matches “{q}”.")
        return

    limit = st.session_state.get("proj_limit", PAGE)
    cur = st.session_state.current_project_id
    with st.container(height=640, border=False):
        for p in matches[:limit]:
            _row(p, active=(p["id"] == cur))
        if len(matches) > limit:
            if st.button(f"Show more ({len(matches) - limit})", key="proj_more", type="tertiary"):
                st.session_state.proj_limit = limit + PAGE
                st.rerun()
