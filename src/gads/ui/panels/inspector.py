"""Right-hand inspector: data, session, notes, kernel snapshot.

The kernel probe and rehydrate run sandbox code, so they stay OUTSIDE any auto-refreshing
fragment (on demand only). The file list and the saved kernel snapshot poll every 3 s in
their own fragments, which each own their whole region.
"""
import os
from datetime import datetime

import streamlit as st

from gads.core import config
from gads.ui.api import (PUBLIC_BACKEND_URL, api_get, api_get_long, api_post, api_post_long, api_upload,
                         project_details, workspace_files)


def _details(pid: str):
    return project_details(pid)


def _ensure_project() -> bool:
    """Auto-create a draft project if none is loaded (datasets need a workspace to land in)."""
    if not st.session_state.current_project_id:
        res = api_post("/projects", {"name": f"Draft {datetime.now().strftime('%m-%d %H:%M')}", "objective": ""})
        if res and "project" in res:
            st.session_state.current_project_id = res["project"]["id"]
        else:
            detail = res.get("detail", "Unknown error") if isinstance(res, dict) else "Connection failed"
            st.error(f"Failed to create project session. Backend returned: {detail}")
    return bool(st.session_state.current_project_id)


def _add_data() -> None:
    host_datasets_root = config.DATASETS_ROOT
    if config.DEPLOYMENT == "hosted":
        # Hosted: the browser uploads; the server's dataset folder is not browsable (032 §5).
        up = st.file_uploader("Upload a dataset", type=["csv", "parquet", "xlsx", "json", "txt"],
                              label_visibility="collapsed", key="dataset_upload")
        if up is not None and st.button("Upload", key="btn_upload", icon=":material/upload:",
                                        width="stretch"):
            if _ensure_project():
                res, err = api_upload(f"/projects/{st.session_state.current_project_id}/datasets",
                                      up.name, up.getvalue())
                if err:
                    st.error(f"Upload failed: {err}")
                else:
                    st.toast(f"Uploaded {res['filename']}")
                    st.rerun()
    elif os.path.exists(host_datasets_root):
        files = sorted(f for f in os.listdir(host_datasets_root)
                       if os.path.isfile(os.path.join(host_datasets_root, f)))
        selected = st.selectbox("Mount a dataset", options=files, index=None,
                                placeholder="Choose a dataset to mount…", label_visibility="collapsed",
                                key="mount_select")
        if selected:
            if st.button("Mount", key="btn_mount", icon=":material/link:", width="stretch",
                         help="Link the selected external dataset into the current project workspace."):
                if _ensure_project():
                    api_post(f"/projects/{st.session_state.current_project_id}/register-external",
                             {"path": os.path.join(host_datasets_root, selected)})
                    st.toast(f"Mounted {selected}")
                    st.rerun()


@st.fragment(run_every=3)
def _files() -> None:
    pid = st.session_state.current_project_id
    if not pid:
        st.caption("No project yet — adding data creates a draft.")
        return
    details = _details(pid)
    files = workspace_files(pid)
    schemas = ((details or {}).get("project", {}).get("last_state_json") or {}).get("__schemas__") or {}
    if not files:
        st.caption("No files yet.")
    for f in files:
        url = f"{PUBLIC_BACKEND_URL}/projects/{pid}/files/{f}"
        sch = schemas.get(f)
        if sch:
            rc = sch.get("row_count")
            with st.expander(f":material/table_view: {f}" + (f" · {rc:,} rows" if isinstance(rc, int) else "")):
                st.markdown(f"[Download]({url})")
                if "schema" in sch and "sample" in sch:
                    st.markdown("**Schema**")
                    st.json(sch["schema"], expanded=False)
                    st.markdown("**Sample (first 5 rows)**")
                    st.dataframe(sch["sample"])
                else:
                    st.json(sch, expanded=False)
        else:
            st.markdown(f":material/draft: [`{f}`]({url})")


@st.fragment(run_every=3)
def _kernel_snapshot() -> None:
    details = _details(st.session_state.current_project_id)
    if not details:
        return
    mem = dict(details["project"].get("last_state_json") or {})
    mem.pop("__schemas__", None)
    if mem:
        st.json(mem, expanded=False)
    else:
        st.caption("Memory empty.")


def _session(pid: str) -> None:
    if st.session_state.get("kernel_info_pid") != pid:
        st.session_state.kernel_info = None
        st.session_state.kernel_info_pid = pid

    k = st.session_state.get("kernel_info")
    if k:
        status = k.get("status", "unknown")
        badge = {"live": ":green[:material/circle:] live", "cold": ":gray[:material/circle:] cold"}.get(status, status)
        st.markdown(f"Kernel {badge} · {k.get('variable_count', 0)} variable(s)"
                    + (" · pinned" if k.get("pinned") else ""))
        if k.get("variables"):
            with st.expander("Live variables"):
                st.json(k["variables"])
        if status == "cold" and k.get("workspace_replay_available"):
            st.caption("Prior state can be replayed from this run's saved code.")
    else:
        st.caption("Kernel not checked.")

    with st.container(horizontal=True, gap="small"):
        if st.button("Check", key="btn_kernel_check", icon=":material/monitor_heart:",
                     help="Probe the sandbox session for live variables."):
            with st.spinner("Probing session..."):
                st.session_state.kernel_info = api_get_long(f"/projects/{pid}/kernel")
            st.rerun()
        if st.button("Rehydrate", key="btn_rehydrate", icon=":material/restore:",
                     help="Restore this project's kernel state by replaying its completed code. "
                          "Safe to repeat; may take a while."):
            with st.spinner("Replaying prior task code..."):
                res = api_post_long(f"/projects/{pid}/rehydrate", {})
            if res:
                st.session_state.kernel_info = {
                    "status": res.get("status"), "variables": res.get("variables", {}),
                    "variable_count": len(res.get("variables", {})),
                    "pinned": res.get("pinned"), "workspace_replay_available": True,
                }
                st.toast(f"Kernel {res.get('status')} "
                         f"({len(res.get('variables', {}))} vars, {res.get('seconds', 0)}s)")
            else:
                st.error("Rehydration failed.")
            st.rerun()
        with st.popover("", icon=":material/more_vert:", type="tertiary", key="session_more"):
            if st.button("Finish session", key="btn_finish", icon=":material/power_settings_new:",
                         help="End the interactive session and release the kernel. "
                              "Artifacts and the dashboard are kept."):
                res = api_post(f"/projects/{pid}/finish")
                if res and res.get("finished"):
                    st.session_state.kernel_info = None
                    st.toast("Project finished; kernel released.")
                    st.rerun()
                else:
                    detail = res.get("detail") if isinstance(res, dict) else None
                    st.error(f"Could not finish: {detail or 'backend error'}")


def _notes(pid: str) -> None:
    if st.session_state.get("notes_pid") != pid:
        fetched = api_get(f"/projects/{pid}/notes") or {}
        st.session_state.notes_text = fetched.get("notes", "")
        st.session_state.notes_pid = pid
    notes_val = st.text_area(
        "Project notes", value=st.session_state.get("notes_text", ""), height=110,
        key="notes_area", label_visibility="collapsed", placeholder="Your context for this project…",
        help="Saved to user_notes.txt in the workspace and given to the Synthesizer when the report is written.",
    )
    if st.button("Save notes", key="btn_save_notes", icon=":material/save:"):
        if api_post(f"/projects/{pid}/notes", {"notes": notes_val}) is not None:
            st.session_state.notes_text = notes_val
            st.toast("Notes saved.")
        else:
            st.error("Could not save notes.")


def render_inspector() -> None:
    pid = st.session_state.current_project_id
    with st.container(border=True):
        st.markdown("#### Data")
        _add_data()
        _files()

    if not pid:
        return

    with st.container(border=True):
        st.markdown("#### Session")
        _session(pid)

    with st.container(border=True):
        st.markdown("#### Notes")
        _notes(pid)

    with st.expander("Kernel snapshot (saved state)", icon=":material/data_object:"):
        _kernel_snapshot()
