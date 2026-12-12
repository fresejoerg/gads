"""SYSTEM settings popover (top bar ⚙): routing, run mode, sandbox, and the danger zone.

These are global `/config` values that apply to NEW launches; a running workflow keeps its
frozen snapshot. The widgets render inside a popover, which still executes every rerun, so
the change-only sync below behaves exactly as it did when they lived in the main column.
"""
import streamlit as st

from gads.ui.api import api_get, api_post, api_put

_MODE_OPTIONS = ["cloud", "local", "hybrid", "cloud_pinned"]
MODE_LABELS = {
    "cloud": "Cloud (tiered)",
    "local": "Local only",
    "hybrid": "Hybrid (cloud plan/report, local exec)",
    "cloud_pinned": "Cloud pinned (single model)",
}
_RUN_MODE_OPTS = ["research", "production"]
RUN_MODE_LABELS = {"research": "Research (model-first)", "production": "Production (native-first)"}
_CHART_MODE_OPTS = ["auto", "full", "simplified"]
CHART_MODE_LABELS = {"auto": "Auto (local: numbers, cloud: charts)",
                     "full": "Always draw charts", "simplified": "Numbers, not charts"}
SANDBOX_LABELS = {"local_docker": "Local (Docker)", "modal": "Modal (cloud, per project)"}


def _snapshot():
    s = st.session_state
    return (s.routing_mode, s.get("pinned_model"), s.random_routing_mode, s.run_mode,
            s.get("sandbox_backend"), s.get("chart_mode", "auto"))


def sync_initial_config() -> None:
    """Read the backend's /config once per session."""
    if "initial_config_synced" in st.session_state:
        return
    cfg = api_get("/config")
    s = st.session_state
    if cfg:
        s.routing_mode = cfg.get("routing_mode", "cloud")
        s.run_mode = cfg.get("run_mode", "research")
        s.chart_mode = cfg.get("chart_mode", "auto")
        s.pinned_model = cfg.get("pinned_model")
        s.available_models = cfg.get("available_models", [])
        s.random_routing_mode = cfg.get("random_routing", False)
        s.sandbox_backend = cfg.get("sandbox_backend", "local_docker")
        s.modal_available = cfg.get("modal_available", False)
        s.modal_unavailable_reason = cfg.get("modal_unavailable_reason", "")
        s.initial_config_synced = True
    else:
        s.routing_mode = "cloud"
        s.run_mode = "research"
        s.chart_mode = "auto"
        s.pinned_model = None
        s.available_models = []
        s.random_routing_mode = False
        s.sandbox_backend = "local_docker"
        s.modal_available = False
        s.modal_unavailable_reason = "backend unreachable"
    # Snapshot of the backend's current config: POST only when the user actually changes
    # something. All synced fields, so a first render never POSTs (it used to compare
    # a 3-tuple with a 5-tuple and post once on every page load).
    s.last_synced_config = _snapshot()


@st.dialog("Kill all workflows?")
def _confirm_kill_all():
    st.write("Forcefully terminate **every** active workflow system-wide, not just this project's.")
    c1, c2 = st.columns(2)
    if c1.button("Cancel", key="kill_all_cancel", width="stretch"):
        st.rerun()
    if c2.button("Kill all", key="kill_all_confirm", type="primary", width="stretch"):
        res = api_post("/system/cancel-all")
        if res and res.get("status") == "ok":
            st.toast(f"Terminated {res.get('cancelled_count', 0)} workflows.")
        else:
            st.toast("Failed to kill workflows.")
        st.rerun()


def _render_my_tracing() -> None:
    """A tester's opt-in to having their runs traced (approach_docs/044). The admin's runs are
    always traced, so the admin sees nothing here."""
    s = st.session_state
    if "me_settings" not in s:
        me = api_get("/me") or {}
        mine = api_get("/me/settings") or {}
        s.me_role = me.get("role", "admin")
        s.me_settings = (mine.get("overrides") or {})
    if s.get("me_role") == "admin":
        return
    st.markdown("#### My runs")
    cur = bool(s.me_settings.get("trace_export"))
    val = st.toggle("Share traces of my runs with the operator", value=cur, key="me_trace_export",
                    help="Traces hold the prompts of your runs, which include profiles of your data "
                         "(column names, statistics). They are kept for 30 days and only the operator "
                         "can open them. Off by default.")
    if val != cur:
        res, err = api_put("/me/settings", {"trace_export": val})
        if res:
            s.me_settings = res.get("overrides") or {}
            st.toast("Traces of your new runs will be shared." if val else "Your new runs are not traced.")
        else:
            st.warning(f"Could not save: {err}")
    st.divider()


def render_settings_popover() -> None:
    s = st.session_state
    with st.popover("Settings", icon=":material/tune:", help="System configuration for new launches"):
        _render_my_tracing()
        st.markdown("#### System configuration")
        st.caption("Applies to new launches. A running workflow keeps the settings it started with.")

        _current_mode = s.get("routing_mode", "cloud")
        s.routing_mode = st.selectbox(
            "Routing Mode",
            options=_MODE_OPTIONS,
            index=_MODE_OPTIONS.index(_current_mode) if _current_mode in _MODE_OPTIONS else 0,
            format_func=lambda m: MODE_LABELS.get(m, m),
            help=(
                "cloud: tiered hierarchy with the T3→T2→T1 escalation ladder. "
                "local: every stage on local_model. "
                "hybrid: plan construction + report writing on cloud, execution on local_model. "
                "cloud_pinned: one cloud model for all steps, no escalation ladder."
            ),
        )
        if s.routing_mode == "cloud_pinned":
            _models = s.get("available_models") or []
            _pin = s.get("pinned_model")
            s.pinned_model = st.selectbox(
                "Pinned Model",
                options=_models,
                index=_models.index(_pin) if _pin in _models else 0,
                help="Used for every workflow step. Failures retry on this model or fail — no escalation.",
            ) if _models else st.text_input("Pinned Model", value=_pin or "", help="LiteLLM model id")
        else:
            s.random_routing_mode = st.checkbox(
                "Random Routing",
                value=s.random_routing_mode,
                help="Shuffle intra-tier model order (for testing).",
            )

        _cur_run_mode = s.get("run_mode", "research")
        s.run_mode = st.selectbox(
            "Run Mode",
            options=_RUN_MODE_OPTS,
            index=_RUN_MODE_OPTS.index(_cur_run_mode) if _cur_run_mode in _RUN_MODE_OPTS else 0,
            format_func=lambda m: RUN_MODE_LABELS.get(m, m),
            help=(
                "research: the model attempts every node itself; a node's native is only a "
                "post-exhaustion safety net. Keeps pass@model meaningful — that metric is "
                "undefined if the native runs first. Costs tokens and carries the "
                "failed-attempt risks.\n\n"
                "production: a node that declares a native uses it directly and the model is "
                "never asked — deterministic and cheaper on nodes with one defensible "
                "answer. Judgment nodes with no native stay model-generated either way."
            ),
        )

        _cur_cm = s.get("chart_mode", "auto")
        s.chart_mode = st.selectbox(
            "Charts",
            options=_CHART_MODE_OPTS,
            index=_CHART_MODE_OPTS.index(_cur_cm) if _cur_cm in _CHART_MODE_OPTS else 0,
            format_func=lambda m: CHART_MODE_LABELS.get(m, m),
            help=(
                "Recipe steps that declare the chart they draw (a confusion matrix, "
                "distributions) can instead compute only its numbers; the report shows them "
                "as a table. Less to get wrong for a small model.\n\n"
                "auto: numbers for steps run by local_model, charts for cloud models. "
                "pass@model is comparable only within one chart mode."
            ),
        )

        _sb_opts = ["local_docker", "modal"] if s.get("modal_available") else ["local_docker"]
        _cur_sb = s.get("sandbox_backend", "local_docker")
        if _cur_sb not in _sb_opts:
            _sb_opts = _sb_opts + [_cur_sb]
        s.sandbox_backend = st.selectbox(
            "Sandbox",
            options=_sb_opts,
            index=_sb_opts.index(_cur_sb),
            format_func=lambda m: SANDBOX_LABELS.get(m, m),
            help=(
                "Where task code of NEW runs executes. A project stays on the sandbox its run "
                "started on (follow-ups, cancel, kernel check), whatever this says later.\n\n"
                "Modal: one sandbox per project, billed per second, stopped after 30 min idle "
                "(its kernel state is then lost). Task code cannot reach local_model from there."
            ),
        )
        if not s.get("modal_available"):
            st.caption(f"Modal unavailable: {s.get('modal_unavailable_reason') or 'unknown'}")
        elif s.sandbox_backend == "modal":
            st.caption("New runs start a Modal sandbox (~5 s). Billed per second; idle stop after 30 min.")

        st.divider()
        st.markdown("##### Danger zone")
        if st.button("Kill all workflows", key="kill_all_btn", icon=":material/dangerous:",
                     help="Forcefully terminate all active workflows system-wide."):
            _confirm_kill_all()

    # Sync backend settings ONLY when something actually changed in this session.
    desired = _snapshot()
    if desired != s.get("last_synced_config"):
        resp = api_post("/config", {
            "routing_mode": s.routing_mode,
            "pinned_model": s.get("pinned_model"),
            "random_routing": s.random_routing_mode,
            "run_mode": s.run_mode,
            "sandbox_backend": s.get("sandbox_backend"),
            "chart_mode": s.get("chart_mode", "auto"),
        })
        if resp:
            s.last_synced_config = desired
            st.toast(f"Routing: {s.routing_mode} · Run mode: {s.run_mode} · Sandbox: {s.get('sandbox_backend')}")
        else:
            st.warning("Failed to update backend config — check that the routing mode/pinned model is valid.")
