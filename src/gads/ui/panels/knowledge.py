"""KNOWLEDGE view: recipe, skill and prompt editors plus the read-only model tiers.

Its own view (not a Workspace column) so the Ace editors get the full page width. Ace
renders in an iframe that injected CSS cannot reach, so size it via `st_ace(height=...)`.
"""
import re

import streamlit as st
from streamlit_ace import st_ace

from gads.ui.api import api_delete, api_get, api_post
from gads.ui.theme import chip


def render_knowledge_panel():
    st.markdown("### Knowledge base")
    st.caption("Recipes, skills and agent prompts the pipeline draws on, and the live model tiers.")
    with st.container():
        k_type = st.radio("Type", ["Recipes", "Skills", "Prompts", "Tiers"], horizontal=True, label_visibility="collapsed")
        
        if k_type == "Tiers":
            # --- MODEL TIER DISPLAY (READ ONLY) ---
            hierarchy = api_get("/hierarchy") or {}
            for tier in ["T1", "T2", "T3", "T4"]:
                if tier in hierarchy:
                    data = hierarchy[tier]
                    st.markdown(f"**{tier} - {data['description']}**")
                    st.markdown("".join(chip(m) for m in data["models"]), unsafe_allow_html=True)
                    st.markdown("<div style='margin-bottom: 10px;'></div>", unsafe_allow_html=True)
            return

        if k_type == "Prompts":
            # --- SYSTEM PROMPT EDITOR ---
            prompts = api_get("/prompts") or []
            agent_options = [p["agent_name"] for p in prompts]
            
            sel_key = "prompts_sel"
            if sel_key not in st.session_state: st.session_state[sel_key] = agent_options[0] if agent_options else None
            
            selected_agent = st.selectbox("Select Agent", options=agent_options, index=agent_options.index(st.session_state[sel_key]) if st.session_state[sel_key] in agent_options else 0)
            
            if selected_agent != st.session_state[sel_key]:
                st.session_state[sel_key] = selected_agent
                if "prompts_buffer" in st.session_state: del st.session_state.prompts_buffer
                st.rerun()

            p_meta = next((p for p in prompts if p["agent_name"] == selected_agent), None)
            if p_meta:
                if "prompts_buffer" not in st.session_state:
                    st.session_state.prompts_buffer = p_meta["content"]
                
                status_color = "green" if not p_meta["is_override"] else "orange"
                status_label = "factory default" if not p_meta["is_override"] else "user override"
                st.markdown(f"Status: :{status_color}[{status_label}]")
                
                if p_meta["required_vars"]:
                    st.caption(f"Required variables: {', '.join([f'{{{v}}}' for v in p_meta['required_vars']])}")

                new_content = st_ace(
                    value=st.session_state.prompts_buffer, 
                    language="markdown", 
                    theme="monokai", 
                    height=560, 
                    wrap=True, 
                    key=f"ace_prompt_{selected_agent}"
                )
                st.session_state.prompts_buffer = new_content
                
                col1, col2 = st.columns(2)
                if col1.button("Save override", width="stretch", type="primary"):
                    res = api_post(f"/prompts/{selected_agent}", {"content": new_content})
                    if res and res.get("status") == "ok":
                        st.toast("Override saved.")
                        st.rerun()
                    else:
                        st.error(res.get("detail", "Save failed."))
                
                if p_meta["is_override"]:
                    if col2.button("Restore default", width="stretch"):
                        api_delete(f"/prompts/{selected_agent}")
                        if "prompts_buffer" in st.session_state: del st.session_state.prompts_buffer
                        st.rerun()
            return

        base_path = "/recipes" if k_type == "Recipes" else "/skills"
        
        items = api_get(base_path) or []
        new_label = f"-- New {k_type[:-1]} --"
        options = [new_label] + items
        
        # Track selection in session state
        sel_key = f"{k_type.lower()}_sel"
        if sel_key not in st.session_state:
            st.session_state[sel_key] = options[0]
            
        selected = st.selectbox(f"Select {k_type[:-1]}", options=options, index=options.index(st.session_state[sel_key]) if st.session_state[sel_key] in options else 0)
        
        if selected != st.session_state[sel_key]:
            st.session_state[sel_key] = selected
            # Clear buffered content when switching
            for buf in ["yaml", "md", "skill"]:
                b_key = f"{k_type.lower()}_buffer_{buf}"
                if b_key in st.session_state: del st.session_state[b_key]
            st.rerun()

        filename = ""
        if k_type == "Recipes":
            # --- RECIPE EDITOR (SPLIT: YAML + plain-text body with preview) ---
            if selected == new_label:
                filename = st.text_input("Filename", placeholder="e.g. classification.md", key="new_recipe_name")
                initial_yaml = "id: \nversion: 1.0.0\nauthor: \napplies_when:\n  task_type: []\n  data_modality: []\nrequires:\n  variables: []\n  capabilities: []\ndag: []\n"
                initial_md = "# Title\n\n## Rationale\n"
            else:
                filename = selected
                if "recipes_buffer_yaml" not in st.session_state or "recipes_buffer_md" not in st.session_state:
                    res = api_get(f"/recipes/{selected}")
                    content = res.get("content", "") if res else ""
                    match = re.search(r"^---\s*\n(.*?)\n---\s*\n(.*)", content, re.DOTALL)
                    if match:
                        st.session_state.recipes_buffer_yaml = match.group(1)
                        st.session_state.recipes_buffer_md = match.group(2)
                    else:
                        st.session_state.recipes_buffer_yaml = ""
                        st.session_state.recipes_buffer_md = content
                initial_yaml = st.session_state.recipes_buffer_yaml
                initial_md = st.session_state.recipes_buffer_md

            st.markdown("##### Metadata (YAML)")
            new_yaml = st_ace(value=initial_yaml, language="yaml", theme="monokai", height=200, key=f"ace_yaml_{selected}")
            st.session_state.recipes_buffer_yaml = new_yaml

            st.markdown("##### Content (Markdown)")
            recipe_preview = st.toggle("Preview", key=f"recipe_preview_{selected}", value=False)
            if recipe_preview:
                with st.container(border=True, height=300):
                    st.markdown(st.session_state.get("recipes_buffer_md") or initial_md)
                new_md = st.session_state.get("recipes_buffer_md") or initial_md
            else:
                new_md = st_ace(value=initial_md, language="plain_text", theme="monokai", height=300, wrap=True, key=f"ace_md_{selected}")
                st.session_state.recipes_buffer_md = new_md
            full_content = f"---\n{new_yaml}\n---\n{new_md}"
        else:
            # --- SKILL EDITOR (SPLIT: YAML metadata + plain-text body with preview) ---
            if selected == new_label:
                filename = st.text_input("Filename", placeholder="e.g. visualization.md", key="new_skill_name")
                initial_skill_yaml = "id: \ndescription: \"\"\ntriggers: []"
                initial_skill_md = "# Skill Description\n"
            else:
                filename = selected
                if "skills_buffer_yaml" not in st.session_state or "skills_buffer_md" not in st.session_state:
                    res = api_get(f"/skills/{selected}")
                    raw_skill = res.get("content", "") if res else ""
                    match = re.search(r"^---\s*\n(.*?)\n---\s*\n(.*)", raw_skill, re.DOTALL)
                    if match:
                        st.session_state.skills_buffer_yaml = match.group(1)
                        st.session_state.skills_buffer_md = match.group(2).strip()
                    else:
                        st.session_state.skills_buffer_yaml = ""
                        st.session_state.skills_buffer_md = raw_skill
                initial_skill_yaml = st.session_state.skills_buffer_yaml
                initial_skill_md = st.session_state.skills_buffer_md

            st.markdown("##### Metadata (YAML)")
            new_skill_yaml = st_ace(value=initial_skill_yaml, language="yaml", theme="monokai", height=120, key=f"ace_skill_yaml_{selected}")
            st.session_state.skills_buffer_yaml = new_skill_yaml

            st.markdown("##### Guidance (Markdown)")
            skill_preview = st.toggle("Preview", key=f"skill_preview_{selected}", value=False)
            if skill_preview:
                with st.container(border=True, height=360):
                    st.markdown(st.session_state.get("skills_buffer_md") or initial_skill_md)
                new_skill_md = st.session_state.get("skills_buffer_md") or initial_skill_md
            else:
                new_skill_md = st_ace(value=initial_skill_md, language="plain_text", theme="monokai", height=360, wrap=True, key=f"ace_skill_md_{selected}")
                st.session_state.skills_buffer_md = new_skill_md
            full_content = f"---\n{new_skill_yaml}\n---\n{new_skill_md}\n"

        if st.button(f"Save {k_type[:-1].lower()}", width="stretch", type="primary"):
            if not filename:
                st.error("Filename required.")
            else:
                res = api_post(f"{base_path}/{filename}", {"content": full_content})
                if res and res.get("status") == "success":
                    st.success(f"Saved {filename}")
                    st.session_state[sel_key] = filename
                    for buf in ["yaml", "md", "skill"]:
                        b_key = f"{k_type.lower()}_buffer_{buf}"
                        if b_key in st.session_state: del st.session_state[b_key]
                    st.rerun()
                else:
                    detail = res.get("detail", "Validation failed") if res else "Error"
                    st.error(detail)
