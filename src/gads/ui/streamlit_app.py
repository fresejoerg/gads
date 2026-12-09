"""GADS Streamlit UI: page shell, top bar and view routing.

Layout (laptop-first, 1440–1600 px):
  sidebar   project navigator (new, search, list)            panels/projects.py
  top bar   view switch · settings popover                   panels/settings.py
  main      header → composer → run status + activity log    panels/run_view.py
  inspector data · session · notes · kernel snapshot         panels/inspector.py
Knowledge (recipe/skill/prompt editors) and Run Trace are separate full-width views.
Design tokens: .streamlit/config.toml [theme] + ui/theme.py.
"""
import os

import streamlit as st

from gads.core import config  # stdlib + dotenv only; no DB import

st.set_page_config(page_title="GADS Workspace", layout="wide", initial_sidebar_state="expanded")

from gads.ui.panels.inspector import render_inspector  # noqa: E402
from gads.ui.panels.knowledge import render_knowledge_panel  # noqa: E402
from gads.ui.panels.projects import render_project_navigator  # noqa: E402
from gads.ui.panels.run_view import (  # noqa: E402
    load_project_context, render_composer, render_project_header, render_run_view)
from gads.ui.panels.settings import render_settings_popover, sync_initial_config  # noqa: E402
from gads.ui.theme import inject_css  # noqa: E402

inject_css()

# --- SESSION STATE ---
if "current_project_id" not in st.session_state:
    st.session_state.current_project_id = None
if "routing_mode" not in st.session_state:
    st.session_state.routing_mode = "cloud"
if "run_mode" not in st.session_state:
    st.session_state.run_mode = "research"
if "pinned_model" not in st.session_state:
    st.session_state.pinned_model = None
sync_initial_config()

# --- SIDEBAR: brand + project navigator ---
_img = config.header_image()
if os.path.exists(_img):
    st.logo(_img, size="large")
with st.sidebar:
    if not os.path.exists(_img):
        st.html("<div class='gads-brand'>GADS</div>"
                "<div class='gads-brand-sub'>Generative-Augmented Data Science</div>")
    render_project_navigator()

# --- TOP BAR ---
# A view switch rather than st.tabs: tabs execute every body on each rerun, so the
# workspace's auto-refreshing fragments would keep running (and refetching) behind the
# other views. Only the selected view renders.
# A radio, not st.segmented_control: clicking the active segment deselects it.
# A jump requested elsewhere (e.g. "Open in Run Trace" in the sidebar) is applied here,
# BEFORE the radio exists: Streamlit forbids writing a widget's key after it renders.
_goto = st.session_state.pop("goto_view", None)
if _goto:
    st.session_state.main_view = _goto
    if _goto == "Run Trace":
        st.session_state.trace_jump = True

with st.container(horizontal=True, vertical_alignment="center"):
    _view = st.radio("View", ["Workspace", "Run Trace", "Knowledge"], horizontal=True,
                     key="main_view", label_visibility="collapsed")
    st.space("stretch")
    if config.home_url():
        st.link_button(config.home_url().split("://", 1)[-1].rstrip("/"), config.home_url(),
                       type="tertiary", icon=":material/home:", help="Back to the homepage")
    render_settings_popover()

if _view == "Run Trace":
    from gads.ui.trace_view import render_trace_view
    render_trace_view(st.session_state.current_project_id)
elif _view == "Knowledge":
    render_knowledge_panel()
else:
    details = load_project_context()
    col_main, col_side = st.columns([0.68, 0.32], gap="medium")
    with col_main:
        render_project_header(details)
        render_composer(details)
        render_run_view(details)
    with col_side:
        render_inspector()
