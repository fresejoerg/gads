"""Main work surface: project header, composer, live run status and activity log.

Order follows the analyst's loop: what is this project → ask / launch → is it working →
what happened. The run status (KPI strip, summary, log) lives in ONE polling fragment
(`run_every=2`): a fragment cannot draw into containers created outside it, so everything
that must refresh while a run is live has to be inside it.
"""
import hashlib
import html
from datetime import datetime

import streamlit as st
from streamlit_ace import st_ace

from gads.ui.api import (PUBLIC_BACKEND_URL, api_get, api_post, project_details, project_stages,
                         workspace_entries, workspace_files)
from gads.ui.theme import STATUS_ICON, chip, elapsed

ORCHESTRATOR_ROLES = {"System", "DataAnalyzer", "SpecDrafter", "Router", "Planner", "PlanCritique",
                      "Synthesizer", "Critique", "CompletenessVerifier", "DataSampler"}
_STAGE_ICON = {"Router": ":material/alt_route:", "Planner": ":material/checklist:",
               "DataSampler": ":material/content_cut:", "DataAnalyzer": ":material/table_view:"}
_TRUNC = 5000


# ----------------------------------------------------------------------------- project context
def load_project_context():
    """GET the loaded project once per full rerun; sync per-project run options on switch."""
    s = st.session_state
    details = None
    if s.current_project_id:
        details = api_get(f"/projects/{s.current_project_id}")
        if details:
            last_state = details.get("project", {}).get("last_state_json") or {}
            if s.get("last_synced_project_id") != s.current_project_id:
                s.fast_mode = last_state.get("fast_mode", False)
                s.disable_recipes = last_state.get("disable_recipes", False)
                s.last_synced_project_id = s.current_project_id
    if "fast_mode" not in s:
        s.fast_mode = False
    if "disable_recipes" not in s:
        s.disable_recipes = False
    return details


def render_project_header(details) -> None:
    pid = st.session_state.current_project_id
    if not pid:
        st.markdown("## New project")
        st.caption("Describe an objective (or start from a spec), add data in the panel on the right, then launch.")
        return
    proj = (details or {}).get("project") or {}
    last_state = proj.get("last_state_json") or {}
    st.markdown(f"## {html.escape(proj.get('name') or 'Project')}")
    chips = [f"<span class='gads-meta'>ID <code>{pid}</code></span>&nbsp;&nbsp;"]
    if last_state.get("spec_filename"):
        chips.append(chip(f"spec: {last_state['spec_filename']}"))
    dial = last_state.get("dial") or {}
    if dial.get("rung"):
        chips.append(chip(f"dial {dial['rung']}"))
    if dial.get("recipe_id"):
        chips.append(chip(f"recipe: {dial['recipe_id']}"))
    chips.append(chip(f"sandbox: {proj.get('sandbox_backend') or 'local_docker'}"))
    if last_state.get("fast_mode"):
        chips.append(chip("fast mode"))
    if last_state.get("disable_recipes"):
        chips.append(chip("no recipes"))
    st.markdown("".join(chips), unsafe_allow_html=True)
    _stage_strip(pid)


_STAGE_STATUS_ICON = {"completed": ":green[:material/check_circle:]", "failed": ":red[:material/error:]",
                      "halted": ":orange[:material/pause_circle:]", "cancelled": ":gray[:material/cancel:]",
                      "running": ":blue[:material/progress_activity:]"}


def _stage_strip(pid: str) -> None:
    """The project's stages (approach_docs/042), shown once there are two or more."""
    stages = project_stages(pid)
    linked = any((x.get("links") or {}).get(k) for x in stages for k in ("rerun_of", "reruns"))
    if len(stages) < 2 and not linked:
        return
    label = f"{len(stages)} stages" if len(stages) > 1 else "Stage"
    with st.expander(label, expanded=False, icon=":material/stacks:"):
        for x in stages:
            icon = _STAGE_STATUS_ICON.get(x.get("status") or "", ":gray[:material/radio_button_unchecked:]")
            line = f"{icon} **Stage {x['stage_no']}** · {html.escape((x.get('instruction') or '')[:120])}"
            meta = []
            if x.get("recipe_id"):
                rule = (x.get("recipe_choice") or {}).get("rule")
                meta.append(f"recipe `{x['recipe_id']}`" + (f" ({rule})" if rule else ""))
            if x.get("n_outputs"):
                meta.append(f"{x['n_outputs']} output file(s)")
            for f in x.get("follows") or []:
                meta.append(f"follows stage {f.get('stage_no')}'s {f.get('kind', '').replace('_', ' ')}")
            links = x.get("links") or {}
            if links.get("rerun_of"):
                r = links["rerun_of"]
                meta.append(f"re-run of project `{str(r.get('project_id', ''))[:8]}` stage {r.get('stage_no')}")
            for r in links.get("reruns") or []:
                meta.append(f"re-run in project `{str(r.get('project_id', ''))[:8]}` stage {r.get('stage_no')}")
            if x.get("inherited_from"):
                meta.append(f"inherited from project `{str(x['inherited_from'].get('project_id', ''))[:8]}`")
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown(line + ("  \n" + " · ".join(meta) if meta else ""), width="stretch")
                if x.get("status") in ("completed", "failed", "halted", "cancelled") and not x.get("inherited_from"):
                    if st.button("Re-run", key=f"rerun_{pid}_{x['stage_no']}", type="tertiary",
                                 icon=":material/replay:",
                                 help="Re-run this stage in a new project that inherits the data "
                                      "and the earlier stages."):
                        _rerun_dialog(pid, x)


@st.dialog("Re-run a stage in a new project")
def _rerun_dialog(pid: str, x: dict) -> None:
    n = x["stage_no"]
    st.write(f"A new project gets this project's data"
             + (f" and stages 1–{n - 1} (copied, shown as inherited)" if n > 2 else
                " and stage 1 (copied, shown as inherited)" if n == 2 else "")
             + f", then runs stage {n} again. Both stages link to each other; this project is not changed.")
    text = st.text_area("Instruction", value=x.get("instruction") or "", height=120)
    if st.button("Start re-run", type="primary", icon=":material/replay:"):
        res = api_post(f"/projects/{pid}/stages/{n}/rerun", {"objective": text.strip()})
        if res and res.get("project_id"):
            st.session_state.current_project_id = res["project_id"]
            st.toast(f"Re-run of stage {n} started in a new project.")
            st.rerun()
        else:
            st.error((res or {}).get("detail") if isinstance(res, dict) else "Re-run failed to start.")


# ----------------------------------------------------------------------------- composer
def _launch(objective: str) -> None:
    s = st.session_state
    payload = {
        "name": f"Project {datetime.now().strftime('%m-%d %H:%M')}",
        "objective": objective,
        "existing_project_id": s.current_project_id,
        "fast_mode": s.fast_mode,
        "disable_recipes": s.disable_recipes,
    }
    res = api_post("/projects", payload)
    if res:
        s.current_project_id = res["project"]["id"]
        st.rerun()
    else:
        st.error("Launch failed — check the backend log (missing model keys, invalid config).")


@st.dialog("Pre-flight check: empty workspace")
def _confirm_empty_launch(objective: str):
    st.warning("No datasets are mounted in this workspace.")
    st.write("Most research objectives require a dataset. If you proceed, the agents will likely fail or halt.")
    c1, c2 = st.columns(2)
    if c1.button("Add data first", width="stretch"):
        st.rerun()
    if c2.button("Proceed anyway", type="primary", width="stretch"):
        _launch(objective)


def _spec_action(filename: str, launch: bool) -> None:
    s = st.session_state
    with st.spinner("Launching..." if launch else "Loading..."):
        res = api_post("/projects/from-spec", {"filename": filename, "launch_workflow": launch,
                                               "fast_mode": s.fast_mode, "disable_recipes": s.disable_recipes})
    if res and "project" in res:
        st.toast("Spec launched." if launch else "Spec loaded.")
        s.current_project_id = res["project"]["id"]
        st.rerun()
    else:
        st.error((res or {}).get("detail", "Failed to reach the backend.") if res else "Failed to reach the backend.")


@st.dialog("Start from a spec", width="large")
def _spec_picker():
    specs = api_get("/specs")
    if not specs:
        st.info("No `.md` spec documents found in the `specs/` directory.")
        return
    import pandas as pd

    def _to_dt(iso):
        # Real datetimes (not formatted strings) so column sorting is chronological.
        if not iso:
            return pd.NaT
        try:
            return pd.to_datetime(iso)
        except Exception:
            return pd.NaT

    spec_df = pd.DataFrame([{"Spec": s["filename"], "Created": _to_dt(s.get("created_at")),
                             "Last Used": _to_dt(s.get("last_used_at"))} for s in specs])
    _dt_cfg = st.column_config.DatetimeColumn(format="MMM DD YYYY HH:mm")
    st.caption("Click a row to select a spec. Fast mode / Disable recipes from the composer apply.")
    sel = st.dataframe(spec_df, column_config={"Created": _dt_cfg, "Last Used": _dt_cfg},
                       width="stretch", hide_index=True, on_select="rerun",
                       selection_mode="single-row", height=420, key="spec_table")
    rows = sel.selection.rows if sel and sel.selection else []
    selected_spec = specs[rows[0]]["filename"] if rows else None
    with st.container(horizontal=True, horizontal_alignment="right"):
        st.markdown(f"Selected: **{selected_spec}**" if selected_spec else "No spec selected",
                    width="stretch")
        if st.button("View / edit", key="btn_view_spec", disabled=not selected_spec):
            st.session_state.view_spec = selected_spec
            st.rerun()
        if st.button("Load", key="btn_load_spec", disabled=not selected_spec,
                     help="Create the project without starting the workflow."):
            _spec_action(selected_spec, launch=False)
        if st.button("Launch", key="btn_launch_spec", type="primary", disabled=not selected_spec):
            _spec_action(selected_spec, launch=True)


def _render_spec_editor() -> None:
    if not st.session_state.get("view_spec"):
        return

    def _dismiss():
        # Closing with X / Esc must clear the state too, or the dialog would reopen on the
        # next rerun and collide with any other dialog opened in that run.
        for _k in ("spec_buffer", "spec_yaml", "spec_md"):
            st.session_state.pop(_k, None)
        st.session_state.view_spec = None

    @st.dialog(f"Edit spec: {st.session_state.view_spec}", width="large", on_dismiss=_dismiss)
    def show_spec():
        if "spec_buffer" not in st.session_state:
            spec_data = api_get(f"/specs/{st.session_state.view_spec}")
            raw = spec_data.get("content", "") if spec_data else ""
            # Split YAML frontmatter from markdown body
            parts = raw.split("---", 2)
            if len(parts) >= 3:
                st.session_state.spec_yaml = parts[1].strip()
                st.session_state.spec_md = parts[2].strip()
            else:
                st.session_state.spec_yaml = ""
                st.session_state.spec_md = raw.strip()
            st.session_state.spec_buffer = raw

        spec_key = hashlib.md5(st.session_state.view_spec.encode()).hexdigest()[:8]
        st.markdown("##### Frontmatter (YAML)")
        new_yaml = st_ace(value=st.session_state.spec_yaml, language="yaml", theme="monokai",
                          height=160, key=f"ace_spec_yaml_{spec_key}")
        st.session_state.spec_yaml = new_yaml

        st.markdown("##### Objective")
        if st.toggle("Preview", key=f"spec_preview_{spec_key}", value=False):
            with st.container(border=True, height=340):
                st.markdown(st.session_state.spec_md)
            new_md = st.session_state.spec_md
        else:
            new_md = st_ace(value=st.session_state.spec_md, language="plain_text", theme="monokai",
                            height=340, wrap=True, key=f"ace_spec_md_{spec_key}")
            st.session_state.spec_md = new_md

        new_content = f"---\n{new_yaml}\n---\n{new_md}\n"
        st.session_state.spec_buffer = new_content

        def _close():
            for _k in ("spec_buffer", "spec_yaml", "spec_md"):
                st.session_state.pop(_k, None)
            st.session_state.view_spec = None

        c1, c2 = st.columns(2)
        if c1.button("Close", width="stretch"):
            _close()
            st.rerun()
        if c2.button("Save changes", width="stretch", type="primary"):
            res = api_post(f"/specs/{st.session_state.view_spec}", {"content": new_content})
            if res and res.get("status") == "success":
                st.toast("Spec saved.")
                _close()
                st.rerun()
            else:
                st.error("Failed to save spec.")

    show_spec()


def _large_dataset_rows(details) -> int:
    if not details:
        return 0
    last_state = details.get("project", {}).get("last_state_json") or {}
    if last_state.get("sample_rows"):
        return 0
    schemas = last_state.get("__schemas__", {}) or {}
    return max((s.get("row_count", 0) or 0 for s in schemas.values()), default=0)


def _add_stage_form(details) -> None:
    s = st.session_state
    pid = s.current_project_id
    running = bool(((details or {}).get("project") or {}).get("is_running"))
    stages = project_stages(pid)
    n_next = (max((x["stage_no"] for x in stages), default=1) + 1) if stages else 2
    text = st.text_area("Stage instruction", height=110, key="stage_text", label_visibility="collapsed",
                        placeholder="What should the next stage do? e.g. train a classification model "
                                    "for the income class")
    st.info(f"GADS will start a new task (stage {n_next}) based on these instructions, considering the "
            "current state of the workspace: the data and everything the earlier stages produced. "
            "It picks the recipe for the new instruction and follows earlier results where that recipe "
            "supports it. The earlier stages' reports stay available.", icon=":material/stacks:")
    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(horizontal=True, vertical_alignment="center", width="content",
                          gap="medium", key="stage_opts"):
            s.fast_mode = st.toggle("Fast mode", value=s.fast_mode, key="stage_fast",
                                    help="Subsample large datasets to 50K rows to prevent execution timeouts.")
            s.disable_recipes = st.toggle("Disable recipes", value=s.disable_recipes, key="stage_norecipe",
                                          help="Run the raw instruction without a recipe.")
        st.space("stretch")
        if st.button("Add stage", key="btn_add_stage", type="primary", icon=":material/playlist_add:",
                     disabled=running, help="Wait for the current run to finish." if running else None):
            if not (text or "").strip():
                st.warning("Enter an instruction for the new stage first.")
            else:
                _launch(text.strip())


def render_composer(details) -> None:
    s = st.session_state
    pid = s.current_project_id
    has_results = bool(pid and details and details["project"].get("narrative"))

    with st.container(border=True):
        # Follow-up lane (approach_docs/020) is distinct from a launch on purpose: a launch
        # re-runs the full pipeline; a follow-up runs ONE instruction against the live kernel
        # and appends its output to the dashboard. Only offered once there are results.
        # On a project with results, a new launch is a new STAGE (approach_docs/042): it
        # routes to the recipe for its own instruction and sees the workspace as it is now.
        mode = "New run"
        with st.container(horizontal=True, vertical_alignment="center"):
            if has_results:
                mode = st.radio("Composer mode", ["Add stage", "Follow-up"], horizontal=True,
                                key="composer_mode", label_visibility="collapsed")
            else:
                st.markdown("**New run**")
            st.space("stretch")
            if mode == "New run" and st.button("From spec…", key="btn_from_spec", type="tertiary",
                                               icon=":material/description:",
                                               help="Pick a spec document to load or launch."):
                _spec_picker()

        if mode == "Add stage":
            _add_stage_form(details)
        elif mode == "Follow-up":
            fu_text = st.text_area(
                "Follow-up instruction",
                placeholder="Ask a question about these results, e.g. do error analysis on the "
                            "false negatives; plot recall against tumour grade",
                height=110, key="followup_text", label_visibility="collapsed",
            )
            with st.container(horizontal=True, vertical_alignment="center"):
                fu_rehydrate = st.toggle("Rehydrate", value=True, key="fu_rehydrate",
                                         help="Restore prior kernel state (replays the run's code if the session went cold).")
                st.caption("Output is appended to the dashboard as its own section; the original findings are not changed.",
                           width="stretch")
                if st.button("Run follow-up", key="btn_followup", type="primary", icon=":material/send:"):
                    if not (fu_text or "").strip():
                        st.warning("Enter an instruction first.")
                    else:
                        res = api_post(f"/projects/{pid}/followup",
                                       {"objective": fu_text.strip(), "rehydrate": fu_rehydrate})
                        if res and res.get("task_id"):
                            st.toast("Follow-up started.")
                            st.rerun()
                        else:
                            detail = res.get("detail") if isinstance(res, dict) else None
                            st.error(f"Follow-up failed to start: {detail or 'backend error'}")
        else:
            objective = st.text_area("Research Objective",
                                     placeholder="Describe your data science goal…",
                                     height=110, label_visibility="collapsed")
            with st.container(horizontal=True, vertical_alignment="center"):
                with st.container(horizontal=True, vertical_alignment="center", width="content",
                                  gap="medium", key="run_opts"):
                    s.fast_mode = st.toggle("Fast mode", value=s.fast_mode,
                                            help="Subsample large datasets to 50K rows to prevent execution timeouts.")
                    s.disable_recipes = st.toggle("Disable recipes", value=s.disable_recipes,
                                                  help="Bypass Standard Operating Procedures (recipes) to run the raw "
                                                       "objective. Useful for side-by-side comparison.")
                st.space("stretch")
                if st.button("Launch run", key="btn_launch", type="primary", icon=":material/play_arrow:",
                             help="Start the multi-agent analysis workflow."):
                    if not objective and not pid:
                        st.warning("Objective required.")
                    elif not workspace_files(pid):
                        _confirm_empty_launch(objective)
                    else:
                        _launch(objective)

            rows = _large_dataset_rows(details)
            if rows > 50000 and not s.fast_mode:
                st.caption(f":orange[:material/warning:] Dataset has {rows:,} rows — enable "
                           "**Fast mode** to speed up training and avoid sandbox timeouts.")

    _render_spec_editor()


# ----------------------------------------------------------------------------- run status + log
def _is_stage(t) -> bool:
    return t.get("assigned_to") in ORCHESTRATOR_ROLES


def _run_status(proj, tasks):
    """(label, material icon, badge colour)."""
    if (proj.get("narrative") or "").startswith("[CANCELLED]"):
        return "Cancelled", ":material/block:", "gray"
    if proj.get("is_running"):
        return "Running", ":material/pending:", "blue"
    # `tasks` is the current attempt only, so a failed step here means the run's final
    # attempt failed, even though a report was still written.
    if any(t["status"] == "failed" for t in tasks if not _is_stage(t)):
        return "Failed", ":material/cancel:", "red"
    if proj.get("has_report") and proj.get("has_dashboard"):
        return "Completed", ":material/check_circle:", "green"
    if not tasks:
        return "Not started", ":material/radio_button_unchecked:", "gray"
    return "Idle", ":material/schedule:", "gray"


def _current_attempt(tasks):
    """The tasks the KPI strip describes: the latest instruction (the main workflow, or the
    newest follow-up), cut at its last Planner task so a superseded attempt's failures don't
    count against a replan that passed (same split as eval.record.partition_attempts)."""
    tasks = sorted(tasks, key=lambda x: x.get("created_at", ""))
    if not tasks:
        return [], []
    last_iid = tasks[-1].get("instruction_id")
    scope = [t for t in tasks if t.get("instruction_id") == last_iid]
    planners = [i for i, t in enumerate(scope) if t["assigned_to"] == "Planner"]
    return scope, (scope[planners[-1]:] if planners else scope)


def _kpis(proj, tasks, pid) -> bool:
    """Render the KPI strip; return whether the run is live. `is_running` is the backend's
    heartbeat-aware flag; a task left at status "running" by a dead worker is not live."""
    scope, attempt = _current_attempt(tasks)
    steps = [t for t in attempt if not _is_stage(t)]
    done = sum(t["status"] in ("completed", "bypassed") for t in steps)
    failed = sum(t["status"] == "failed" for t in steps)
    live = bool(proj.get("is_running"))
    stage = "–"
    running = [t for t in attempt if t["status"] == "running"] if live else []
    if running:
        r = running[-1]
        stage = r["assigned_to"] if _is_stage(r) else f"Step {steps.index(r) + 1}"
    times = [t["created_at"] for t in scope if t.get("created_at")]
    ends = [e for e in (t.get("heartbeat") or t.get("created_at") for t in scope) if e]
    dur = elapsed(min(times), None if live else max(ends)) if times else "–"

    with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
        label, icon, color = _run_status(proj, attempt)
        with st.container(width="content", gap="xxsmall"):
            st.caption("Status")
            st.badge(label, icon=icon, color=color)
        st.metric("Steps", f"{done}/{len(steps)}" if steps else "–", width="content",
                  help="Execution steps of the current attempt (the latest instruction, after its last replan).")
        st.metric("Failed", failed, width="content")
        st.metric("Elapsed", dur, width="content")
        st.metric("Current stage", stage, width="content")
        if live:
            st.space("stretch")
            if st.button("Cancel run", key="btn_cancel", icon=":material/stop_circle:",
                         help="Interrupt and cancel the currently running workflow."):
                api_post(f"/projects/{pid}/cancel")
                st.toast("Cancellation requested.")
    if steps and live:
        st.progress(done / len(steps))
    return live


def _stream(t) -> None:
    stream_data = api_get(f"/tasks/{t['id']}/stream")
    if not stream_data:
        st.caption("Initializing…")
        return
    reasoning, stdout = stream_data.get("reasoning", ""), stream_data.get("stdout", "")
    if reasoning:
        if len(reasoning) > _TRUNC:
            reasoning = "... [truncated] ...\n" + reasoning[-_TRUNC:]
        st.markdown("**Reasoning**")
        st.code(reasoning, language="markdown")
    else:
        st.caption("Agent is thinking…")
    if stdout:
        if len(stdout) > _TRUNC:
            stdout = "... [truncated] ...\n" + stdout[-_TRUNC:]
        st.markdown("**Sandbox output**")
        st.code(stdout, language="text")
    elif t["assigned_to"] not in ("Router", "Planner"):
        # No stdout yet: usually the model is still writing the step's code. Not a sandbox probe.
        st.caption("No sandbox output yet: waiting for the model's code…")


def _task_body(t, is_step: bool) -> None:
    res = t.get("result_json") or {}
    model_name = res.get("model_used")
    role = t["assigned_to"]
    if is_step:
        st.markdown(t["description"])
        meta = f"Coder · assigned `{role}`"
        if model_name and model_name != role:
            meta += f" · executed `{model_name}`"
    elif role == "System":
        meta = "System task"
    else:
        meta = f"{role} · `{model_name or 'n/a'}`"
    st.caption(meta)

    if t["status"] == "running":
        _stream(t)

    if res.get("stdout"):
        if role == "Router" and "Decision Reasoning:" in res["stdout"]:
            parts = res["stdout"].split("--- KNOWLEDGE BASE ---")
            st.markdown(parts[0])
            if len(parts) > 1:
                st.markdown("**Knowledge retrieval**")
                st.markdown(parts[1])
        elif is_step:
            # Raw sandbox output renders as code, matching the live view: st.markdown mangles
            # it (underscores italicise, `#` becomes a heading, backticks eat text).
            out = res["stdout"]
            if len(out) > _TRUNC:
                out = "... [truncated] ...\n" + out[-_TRUNC:]
            st.markdown("**Sandbox output**")
            st.code(out, language="text")
        else:
            st.markdown(res["stdout"])
    if t.get("error"):
        st.error(t["error"])


def _icon(t) -> str:
    if t["status"] in STATUS_ICON and t["status"] != "completed":
        return STATUS_ICON[t["status"]]
    if t["assigned_to"] in _STAGE_ICON and t["status"] == "completed":
        return f":gray[{_STAGE_ICON[t['assigned_to']]}]"
    return STATUS_ICON.get(t["status"], ":gray[:material/circle:]")


def _short(desc: str, n: int = 90) -> str:
    desc = " ".join((desc or "").split())
    return desc[:n].rstrip() + ("…" if len(desc) > n else "")


def _activity(details) -> None:
    tasks = sorted(details["tasks"], key=lambda x: x.get("created_at", ""))
    if not tasks:
        st.caption("Preparing agent swarm…")
        return
    instr_map = {i["id"]: i for i in details.get("instructions", [])}

    # Consecutive orchestration stages collapse into one group (Planning, Reporting, …);
    # execution steps stay individual, numbered rows. Chronology and replans are preserved.
    segments, last_instr = [], None
    for t in tasks:
        iid = t.get("instruction_id")
        if iid and iid != last_instr:
            segments.append(("instr", iid))
            last_instr = iid
        if _is_stage(t):
            if segments and segments[-1][0] == "stages":
                segments[-1][1].append(t)
            else:
                segments.append(("stages", [t]))
        else:
            segments.append(("step", t))

    step_num = 0
    for kind, item in segments:
        if kind == "instr":
            instr = instr_map.get(item)
            if instr:
                st.chat_message("user").markdown(f"**Instruction:** {instr['content']}")
        elif kind == "stages":
            names = list(dict.fromkeys(t["assigned_to"] for t in item))
            active = any(t["status"] in ("running", "failed") for t in item)
            worst = next((t for t in item if t["status"] in ("failed", "running")), item[-1])
            with st.expander(f"{_icon(worst)} Orchestration · {', '.join(names)}", expanded=active):
                for t in item:
                    with st.expander(f"{_icon(t)} {t['assigned_to']} — {_short(t['description'], 70)}",
                                     expanded=t["status"] in ("running", "failed")):
                        _task_body(t, is_step=False)
        else:
            step_num += 1
            t = item
            with st.expander(f"{_icon(t)} **#{step_num}** {_short(t['description'])}",
                             expanded=t["status"] == "running"):
                _task_body(t, is_step=True)


DASHBOARD = "final_dashboard.html"


def _report_stage_path(pid: str):
    """(dashboard path, label) for the stage chosen in the report; the root dashboard for a
    single-stage project or the latest stage."""
    stages = [x for x in project_stages(pid) if x.get("dashboard")]
    if len(stages) < 2:
        return DASHBOARD
    nums = [x["stage_no"] for x in stages]
    key = f"report_stage_{pid}"
    if st.session_state.get(key) not in nums:
        st.session_state[key] = nums[-1]
    by = {x["stage_no"]: x for x in stages}
    n = st.segmented_control("Stage", nums, key=key, format_func=lambda k: f"Stage {k}",
                             label_visibility="collapsed")
    return by[n or nums[-1]]["dashboard"]


def _report(pid: str) -> None:
    """The run's final_dashboard.html, embedded.

    An iframe pointed at the backend's file endpoint, not the HTML inlined via srcdoc:
    dashboards with inline Plotly data reach 100 MB, which must not travel through the
    Streamlit websocket. The browser fetches it directly, the same way the inspector's
    download links work. The size goes into the URL so a rebuilt dashboard (follow-up,
    rebuild_dashboard) reloads instead of showing a cached copy.
    """
    path = _report_stage_path(pid)
    if path == DASHBOARD:
        entry = next((f for f in workspace_entries(pid) if f["name"] == DASHBOARD), None)
    else:  # an earlier stage's archived report: it no longer changes
        entry = {"size_mb": 0.0}
    if not entry:
        st.caption("No dashboard yet: it is written when the run reaches reporting.")
        return
    url = f"{PUBLIC_BACKEND_URL}/projects/{pid}/files/{path}"
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(f"{path}" + (f" · {entry['size_mb']:.1f} MB" if entry["size_mb"] else ""), width="stretch")
        height = st.select_slider("Height", options=[600, 800, 1000, 1400], value=st.session_state.get("report_h", 1000),
                                  key="report_h", label_visibility="collapsed", width=220,
                                  format_func=lambda h: f"{h}px")
        st.link_button("Open in new tab", url, icon=":material/open_in_new:", type="tertiary")
        st.link_button("Download", f"{url}?download=true", icon=":material/download:", type="tertiary")
    st.iframe(f"{url}?v={entry['size_mb']:.6f}", height=height)


def render_run_view(details=None) -> None:
    pid = st.session_state.current_project_id
    proj = (details or {}).get("project") or {}
    has_report = bool(pid and proj.get("has_dashboard"))
    mode = "Activity"
    if has_report:
        # A switch, not st.tabs: tabs would run the hidden polling log too.
        if st.session_state.get("result_view_pid") != pid:
            st.session_state.result_view = "Report" if not proj.get("is_running") else "Activity"
            st.session_state.result_view_pid = pid

    @st.fragment(run_every=2)
    def _status(show_summary: bool):
        if not pid:
            return
        d = project_details(pid)
        if not d:
            return
        p = d["project"]
        live = _kpis(p, d["tasks"], pid)
        # Everything outside this fragment (header chips, composer's Follow-up mode, report
        # switch, sidebar status, inspector) is drawn by full reruns only: refresh it once
        # when a run ends.
        was = st.session_state.get("run_live")
        st.session_state.run_live = (pid, live)
        if was == (pid, True) and not live:
            st.rerun(scope="app")
        if show_summary and p.get("narrative"):
            with st.expander("Executive summary", expanded=True, icon=":material/summarize:"):
                st.markdown(p["narrative"])

    @st.fragment(run_every=2)
    def _log():
        d = project_details(pid)
        if d:
            with st.container(height=640, border=True):
                _activity(d)

    if has_report:
        mode = st.session_state.get("result_view", "Report")
    _status(show_summary=(mode != "Report"))
    if not pid:
        return

    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown("#### Report" if mode == "Report" else "#### Activity")
        st.space("stretch")
        if has_report:
            mode = st.radio("Result view", ["Report", "Activity"], horizontal=True, key="result_view",
                            label_visibility="collapsed")
    if mode == "Report":
        _report(pid)
    else:
        _log()
