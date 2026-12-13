import asyncio
import contextlib
import uuid
import traceback
import json
import textwrap
import base64
import os
import re
import yaml
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Any
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, BackgroundTasks, HTTPException, Body, Depends, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import uuid
from gads.core.bus import bus, dispatcher_loop
from gads.core.execution_hub import watchdog_loop, ExecutionHub
from gads.core.database import init_db, engine
from gads.core.models import Project, Task, Artifact, Instruction
from gads.agents.planner import DataSciencePlanner, PlannerInput, PlannerOutput, PlannerTask, ReconciliationReport, FileMetadata
from gads.agents.base import AgentResponse
from gads.agents.router import DataScienceRouter, RouterInput, RouterOutput
from gads.agents.plan_critique import PlanCritiqueAgent, PlanCritiqueInput, PlanCritiqueOutput
from gads.agents.spec_drafter import SpecDrafterAgent, SpecDraftInput
from gads.agents.workers.synthesizer import SynthesizerAgent, SynthesizerInput, SynthesizerOutput
from gads.agents.workers.critique import CritiqueAgent, CritiqueInput
from gads.core import critique_ledger
from gads.core import targeted_rerun as _targeted_rerun
from gads.core import infeasibility
from gads.knowledge.figures import simplified_node as simplified_figure_node
from gads.agents.workers.completeness_verifier import CompletenessVerifierAgent, CompletenessVerifierInput
from gads.core.executor import ExecutionManager
from gads.tools.sandbox import make_sandbox, bind_project, project_backend, client_wait
from gads.core import config
from gads.core import tenancy
from gads.core.tenancy import Caller, current_user
from gads.core.registry import (
    get_model_hierarchy, get_local_only, set_local_only, get_random_routing,
    set_random_routing, get_next_model_dynamic, get_routing_mode, set_routing_mode,
    get_pinned_model, resolve_stage_model, get_available_models, VALID_ROUTING_MODES,
    get_local_fallback, set_local_fallback, VALID_LOCAL_FALLBACKS,
    get_run_mode, set_run_mode, VALID_RUN_MODES,
    get_chart_mode, set_chart_mode, VALID_CHART_MODES, resolve_chart_mode,
    get_recipe_confidence_threshold, set_recipe_confidence_threshold,
    effective_settings, run_settings_scope, validate_settings, RUN_SETTING_KEYS,
    set_sandbox_backend, get_sandbox_backend, VALID_SANDBOX_BACKENDS,
    get_engine_id,
)
from gads.core.knowledge import KnowledgeRegistry
from gads.core.dial import (compiled_plan_dial, advisory_plan_dial, drafted_plan_dial,
                            append_ledger, append_routing_ledger, node_attribution)
from gads.core.reporting import create_master_reports
from gads.core.usage import snapshot as usage_snapshot
from gads.core.report_sections import (build_sections as build_report_sections,
                                       format_for_prompt as format_sections_for_prompt,
                                       apply_section_notes as apply_report_section_notes)
from gads.core.notebook_exporter import export_python_script, export_notebook, copy_applied_recipe
from gads.core.introspection import summarize_artifact, looks_like_plotly_figure
from gads.core.distiller import distill_dashboard_to_markdown
from gads.core.history_renderer import HistoryRenderer
from gads.core.prompts import prompt_registry
from gads.core import tracing
from sqlmodel import select, Session, func
from dotenv import load_dotenv

load_dotenv()


ACTIVE_WORKFLOWS: set[uuid.UUID] = set()

# Projects whose sandbox session is pinned for interactive follow-up work: their kernel holds
# rehydrated state and must survive another project's stale-session sweep (approach_docs/020).
# In-process only, like ACTIVE_WORKFLOWS — a backend restart clears it (and the kernels too).
PINNED_SESSIONS: set[uuid.UUID] = set()

def run_credentials_for(project_id: uuid.UUID):
    """The owner's BYOK credentials snapshot (None for the admin = gateway keys), HOSTED-2a."""
    from gads.core import credentials
    return credentials.run_credentials_for_owner(tenancy.owner_of_project(project_id))


def require_model_keys(owner: Caller) -> None:
    """Model work on a tester-owned project needs at least one of the OWNER's provider keys.

    A run always uses its project owner's settings and keys, whoever launches it (HOSTED-2a):
    an admin resuming or following up a tester's project spends the tester's key, never the
    gateway's. So this checks the owner, not the caller.
    """
    if owner.is_admin:
        return
    from gads.core import credentials
    if not credentials.list_keys(owner.id):
        raise HTTPException(status_code=400, detail="Add a model key first (PUT /me/keys/{provider})")


async def require_home_model(owner: Caller, always_local: bool = False) -> None:
    """Hosted: refuse a launch that needs local_model while LM Studio at home is unreachable
    (032 §8). Otherwise the run would wait out the ejection guard and then halt. Applies when
    the owner's routing mode puts work on local_model (local, hybrid), or `always_local`
    (the admin's follow-up lane always codes on local_model). Local deployments never block."""
    if config.deployment() != "hosted":
        return
    if not always_local and effective_settings(owner.settings, role=owner.role).get(
            "routing_mode") not in ("local", "hybrid"):
        return
    from gads.core.registry import home_model_online
    if not await asyncio.to_thread(home_model_online):
        raise HTTPException(status_code=503, detail="Home model offline: local_model (LM Studio at "
                            "home, over the tunnel) is not reachable. Use a cloud routing mode, "
                            "or start it and try again.")


def run_settings_for(project_id: uuid.UUID) -> Dict[str, Any]:
    """The frozen settings snapshot a run of this project uses: owner's settings over the
    global /config layer (registry.effective_settings), resolved once at launch (HOSTED-1)."""
    owner = tenancy.owner_of_project(project_id)
    return effective_settings(owner.settings, role=owner.role)


async def run_agent_workflow_wrapper(project_id: uuid.UUID, objective: str, instruction_id: Optional[uuid.UUID] = None):
    """Wrapper to manage the ACTIVE_WORKFLOWS lock; runs under the owner's settings snapshot."""
    try:
        from gads.core.credentials import credentials_scope
        try:
            settings, creds = run_settings_for(project_id), run_credentials_for(project_id)
        except Exception as e:
            # Proxy down, GADS_SECRET_KEY missing, ...: fail the launch visibly instead of a
            # 200 followed by nothing.
            with Session(engine) as session:
                _mark_workflow_failed(session, project_id, f"Could not resolve run credentials: {e}")
            return
        try:
            # Bind BEFORE the first sandbox call (stale-session cleanup, grounding health check).
            await bind_project(project_id, settings.get("sandbox_backend") or config.sandbox_backend())
        except Exception as e:
            with Session(engine) as session:
                _mark_workflow_failed(session, project_id, f"Could not bind the sandbox backend: {e}")
            return
        with run_settings_scope(settings, owner_id=tenancy.owner_of_project(project_id).id), \
                credentials_scope(creds):
            await run_agent_workflow(project_id, objective, instruction_id)
    finally:
        if project_id in ACTIVE_WORKFLOWS:
            ACTIVE_WORKFLOWS.remove(project_id)

# Refuse to start with an identity mode that cannot be trusted on this deployment
# (GADS_DEPLOYMENT=hosted + single_user/dev_header). Raises at import, i.e. at boot.
config.auth_mode()

# Every route passes the tenancy policy (core/tenancy.py, default deny): identity per GADS_AUTH,
# then public / read / admin / owner / self per tenancy.ROUTE_POLICY.
# /docs, /redoc and /openapi.json are FastAPI's own routes and bypass the route policy,
# so a hosted deployment does not serve them (config.api_docs_enabled).
_docs = config.api_docs_enabled()
app = FastAPI(title="GADS Core API", dependencies=[Depends(tenancy.enforce_route_policy)],
              docs_url="/docs" if _docs else None, redoc_url="/redoc" if _docs else None,
              openapi_url="/openapi.json" if _docs else None)

# The Knowledge Studio SPA is served from its own origin (Vite dev server on :5173,
# or a static bundle). Allow local origins so it can call the Knowledge API directly.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def catch_exceptions_middleware(request, call_next):
    try:
        return await call_next(request)
    except Exception as e:
        import traceback
        try:
            with open("crash_debug.log", "a") as f:
                f.write(f"\n\n--- CRASH AT {datetime.now()} ---\n")
                f.write(f"URL: {request.url}\n")
                f.write(traceback.format_exc())
        except OSError:
            # Read-only app dir (the hosted image): the container log has it instead.
            print(f"--- CRASH AT {datetime.now()} --- URL: {request.url}\n{traceback.format_exc()}", flush=True)
        raise e

registry = KnowledgeRegistry("src/gads/knowledge/recipes")
WORKSPACE_ROOT = config.WORKSPACE_ROOT  # GADS_WORKSPACE_ROOT (core/config.py)
# Synthesizer task log: each step is labelled by its node id + this many chars of description.
SYNTH_TASK_LABEL_CHARS = 200
# A local Synthesizer writes ~4k tokens (narrative, takeaways, one note per step) at ~6
# tokens/s on the home GPU: ~11 min, past the 600 s local floor (run 9e8a4c89). Its call
# gets this much instead; cloud calls are unaffected.
SYNTH_LOCAL_TIMEOUT_S = 1800.0
# Opens the narrative of a run whose Synthesizer failed on every model: the report is
# written without prose (the run is not halted). Not a terminal-state marker.
SYNTHESIS_UNAVAILABLE_PREFIX = "[NO NARRATIVE]"

# Stdout phrases that mean the task code gave up on the real data (defined in
# core/stdout_clean.py so offline evaluators can import it without the app).
from gads.core.stdout_clean import HALLUCINATION_TOKENS  # noqa: E402
# Source-dataset root, bind mounted READ-ONLY into the sandbox at the identical path.
# Datasets under this root are symlinked into workspaces rather than copied (see
# _mount_external_dataset); the read-only mount is what makes that safe.
DATASETS_ROOT = config.DATASETS_ROOT  # GADS_DATASETS_ROOT (core/config.py)

LIVE_STREAMS: Dict[str, Dict[str, str]] = {}

@app.get("/tasks/{task_id}/stream")
def get_task_stream(task_id: str):
    return LIVE_STREAMS.get(task_id, {"reasoning": "", "stdout": ""})

# --- RESPONSE MODELS ---
class ProjectRead(BaseModel):
    id: uuid.UUID
    name: str
    objective: str
    first_instruction: Optional[str] = None
    narrative: Optional[str] = None
    takeaways: Optional[List[str]] = None
    last_state_json: Optional[Dict[str, Any]] = None
    sandbox_backend: Optional[str] = None
    created_at: datetime
    has_dashboard: bool = False
    has_report: bool = False
    has_failed_tasks: bool = False
    is_running: bool = False

    class Config:
        from_attributes = True

class InstructionRead(BaseModel):
    id: uuid.UUID
    project_id: uuid.UUID
    content: str
    created_at: datetime
    kind: Optional[str] = None      # stage | followup (approach_docs/042); None = legacy
    stage_no: Optional[int] = None

    class Config:
        from_attributes = True

class ProjectResponse(BaseModel):
    project: ProjectRead
    files: List[str] = []
    instructions: List[InstructionRead] = []

class ConfigUpdate(BaseModel):
    # Legacy toggle (old clients): true ≡ mode "local", false ≡ mode "cloud".
    # Ignored when routing_mode is provided.
    local_only: Optional[bool] = None
    random_routing: bool = False
    # New-style routing: cloud | local | hybrid | cloud_pinned
    routing_mode: Optional[str] = None
    pinned_model: Optional[str] = None
    # Local retry-exhaustion fallback: none | native | cloud | native_then_cloud
    local_fallback: Optional[str] = None
    # What the run is for: research (model-first) | production (native-first)
    run_mode: Optional[str] = None
    # Who draws a recipe step's chart: auto | full | simplified (approach_docs/046)
    chart_mode: Optional[str] = None
    # Where NEW runs execute task code: local_docker | modal (None = unchanged)
    sandbox_backend: Optional[str] = None
    # Router confidence (0.0-1.0) at/above which a matched recipe compiles deterministically;
    # below it, the recipe is advisory context for the Planner instead. Default 0.7.
    recipe_confidence_threshold: Optional[float] = None

class NotesRequest(BaseModel):
    notes: str = ""


class FollowUpRequest(BaseModel):
    objective: str                       # the user's instruction, used verbatim as the task
    rehydrate: bool = True               # restore prior kernel state before running
    # "auto"/"none" = no recipe guidance; "recipe_id#node_id" injects ONE node's intent.
    use_recipe: str = "auto"


class RehydrateRequest(BaseModel):
    # Only replay if these variables are missing; None = replay when the session is empty.
    required_vars: Optional[List[str]] = None
    force: bool = False          # replay even if the session already looks live
    timeout: float = 900.0       # replay re-runs the original computation; allow for fits


class FileUpload(BaseModel):
    name: str
    content_base64: str

class ProjectCreateRequest(BaseModel):
    name: str
    objective: str
    files: List[FileUpload] = []
    existing_project_id: Optional[str] = None
    fast_mode: bool = False
    disable_recipes: bool = False

class FilesUploadRequest(BaseModel):
    files: List[FileUpload]

class ExternalPathRequest(BaseModel):
    path: str

class RecipeContent(BaseModel):
    content: str

class PromptUpdate(BaseModel):
    content: str

class KnowledgeValidateRequest(BaseModel):
    type: str          # recipe | skill | native
    content: str
    filename: Optional[str] = None

class ProjectSpecMetadata(BaseModel):
    name: Optional[str] = None
    datasets: List[str] = Field(default_factory=list)
    recipes: List[str] = Field(default_factory=list)
    target_column: Optional[str] = None
    feature_columns: List[str] = Field(default_factory=list)
    filters: Optional[str] = None
    domain: Optional[str] = None
    save_model: bool = False
    # Reuse a finished project's outputs: its artifacts are linked into `upstream/`
    # (approach_docs/021 §6). The value is that project's UUID.
    artifacts_from: Optional[str] = None
    # Force the drafted-plan lane (no recipe pin, no Router match) — used by
    # delegation-dial D0/D1 specs so the rung doesn't depend on a launch flag.
    disable_recipes: bool = False

@app.on_event("startup")
async def startup_event():
    init_db()
    asyncio.create_task(dispatcher_loop())
    asyncio.create_task(watchdog_loop())
    # Hosted trace retention (approach_docs/044 phase C); returns at once elsewhere.
    from gads.core.trace_retention import retention_loop
    asyncio.create_task(retention_loop())
    # # asyncio.create_task(archive_cleanup_loop())

@app.get("/recipes", response_model=List[str])
def list_recipes_files():
    return registry.list_recipe_files()

@app.get("/recipes/{filename}")
def get_recipe_raw(filename: str):
    try:
        return {"content": registry.get_raw_recipe(filename)}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.post("/recipes/{filename}")
def save_recipe_raw(filename: str, req: RecipeContent):
    try:
        registry.save_raw_recipe(filename, req.content)
        return {"status": "success"}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/knowledge/validate")
def knowledge_validate(req: KnowledgeValidateRequest):
    """Dry-run deep validation of a knowledge item (recipe|skill|native) without
    writing it — powers inline errors/warnings in the Knowledge Studio
    (approach_docs/017 §3). Never mutates state."""
    from gads.core.knowledge_validation import validate
    result = validate(req.type, req.content, registry=registry, filename=req.filename)
    return {"valid": not result["errors"], **result}

@app.get("/knowledge/items")
def knowledge_items(type: Optional[str] = None):
    """Unified library listing (recipes + skills + native) with metadata + provenance
    (shipped | overlay | overridden) — one call for the studio library view."""
    return registry.list_items(type)

@app.post("/knowledge/{item_type}/{filename}/reset")
def knowledge_reset(item_type: str, filename: str):
    """Revert an overridden item to its shipped version by deleting the overlay copy."""
    if item_type not in ("recipes", "skills", "native"):
        raise HTTPException(status_code=400, detail="item_type must be recipes|skills|native")
    try:
        registry.reset_to_shipped(item_type, filename)
        return {"status": "reset", "provenance": "shipped"}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.get("/native", response_model=List[str])
def list_native_files():
    return registry.list_native_files()

@app.get("/native/{filename}")
def get_native_raw(filename: str):
    try:
        return {"content": registry.get_raw_native(filename)}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.post("/native/{filename}")
def save_native_raw(filename: str, req: RecipeContent):
    """Deep-validate (AST + hazard scan) and save a native module to the overlay. The
    executor does not yet load overlay native modules — write-only for now (017 §4)."""
    try:
        registry.save_raw_native(filename, req.content)
        return {"status": "success"}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

# --- Knowledge Studio insight endpoints (read-only; approach_docs/017 §2) ------ #
@app.get("/knowledge/graph")
def knowledge_graph():
    """recipe→skill (attached) + recipe→native (mechanized) dependency graph."""
    from gads.core import knowledge_insights as ki
    return ki.build_graph(registry)

@app.get("/knowledge/coverage")
def knowledge_coverage():
    """task_type × dial-rung matrix over the recipe library, plus orphan analysis."""
    from gads.core import knowledge_insights as ki
    return ki.build_coverage(registry)

@app.get("/knowledge/{item_type}/{item_id}/history")
def knowledge_history(item_type: str, item_id: str, limit: int = 50):
    """Git commit history for a shipped item's file (overlay is git-ignored)."""
    from gads.core import knowledge_insights as ki
    if registry.norm_type(item_type) is None:
        raise HTTPException(status_code=400, detail="item_type must be recipe(s)|skill(s)|native")
    try:
        return ki.item_history(registry, item_type, item_id, limit=limit)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.get("/knowledge/{item_type}/{item_id}/diff")
def knowledge_diff(item_type: str, item_id: str,
                   from_ref: Optional[str] = None, to_ref: Optional[str] = None):
    """Diff a shipped item across commits (from_ref/to_ref) or vs working tree."""
    from gads.core import knowledge_insights as ki
    if registry.norm_type(item_type) is None:
        raise HTTPException(status_code=400, detail="item_type must be recipe(s)|skill(s)|native")
    try:
        return ki.item_diff(registry, item_type, item_id, from_ref=from_ref, to_ref=to_ref)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.get("/knowledge/{item_type}/{item_id}/impact")
def knowledge_impact(item_type: str, item_id: str):
    """What references this id — specs that pin a recipe, recipes that attach a skill
    or mechanize a native module (rename/deprecate guard)."""
    from gads.core import knowledge_insights as ki
    if registry.norm_type(item_type) is None:
        raise HTTPException(status_code=400, detail="item_type must be recipe(s)|skill(s)|native")
    return ki.item_impact(registry, item_type, item_id)

@app.get("/knowledge/{item_type}/{item_id}/evidence")
def knowledge_evidence(item_type: str, item_id: str):
    """Per-engine benchmark pass rate from the dial ledger (recipes only)."""
    from gads.core import knowledge_insights as ki
    if registry.norm_type(item_type) != "recipes":
        raise HTTPException(status_code=400, detail="evidence is available for recipes only")
    return ki.item_evidence(registry, item_id)

@app.get("/knowledge/{item_type}/{item_id}")
def knowledge_item_detail(item_type: str, item_id: str):
    """Raw content + parsed frontmatter + provenance for one item (studio read view)."""
    if registry.norm_type(item_type) is None:
        raise HTTPException(status_code=400, detail="item_type must be recipe(s)|skill(s)|native")
    try:
        return registry.get_item_detail(item_type, item_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

# --- Project taxonomy (approach_docs/018) -------------------------------------- #
@app.get("/taxonomy")
def taxonomy_vocab():
    """The controlled vocabularies (facets, schema, crosswalk) — Studio tag pickers."""
    from gads.core import taxonomy as tx
    return tx.load_vocab()

@app.post("/taxonomy/validate")
def taxonomy_validate(block: Dict[str, Any] = Body(...)):
    """Validate a spec's taxonomy block against the vocabulary. Never mutates state."""
    from gads.core import taxonomy as tx
    result = tx.validate_tags(block)
    return {"valid": not result["errors"], **result}

@app.get("/taxonomy/coverage")
def taxonomy_coverage():
    """Intent × task-family matrix over the tagged spec library, plus per-axis
    distributions and populated cells — the coverage map (018 §6)."""
    from gads.core import taxonomy as tx
    return tx.coverage()

@app.get("/taxonomy/specs")
def taxonomy_specs():
    """Per-spec taxonomy tags (untagged specs included so gaps are visible)."""
    from gads.core import taxonomy as tx
    return tx.spec_index()

@app.get("/taxonomy/recipes")
def taxonomy_recipes():
    """Recipe library projected onto the taxonomy — intent × task-family matrix +
    per-axis distributions, derived from each recipe's applies_when via the crosswalk.
    `unmapped` flags recipes whose declared task_type the crosswalk doesn't cover."""
    from gads.core import taxonomy as tx
    return tx.recipe_coverage(registry)

@app.get("/taxonomy/runs")
def taxonomy_runs(limit: int = 100, caller: Caller = Depends(current_user)):
    """Per-run taxonomy classification (every launched project that has been routed),
    newest first — the classification for any run, ad-hoc included (018). Own runs only
    for a non-admin."""
    with Session(engine) as session:
        q = select(Project).order_by(Project.created_at.desc())
        if not caller.is_admin:
            q = q.where(Project.owner_id == caller.id)
        projects = session.exec(q.limit(limit)).all()
        out = []
        for p in projects:
            tax = (p.last_state_json or {}).get("taxonomy")
            if not tax:
                continue
            out.append({
                "project_id": str(p.id),
                "name": p.name,
                "created_at": p.created_at.isoformat() if p.created_at else None,
                "source": (p.last_state_json or {}).get("taxonomy_source"),
                "taxonomy": tax,
            })
        return out

@app.get("/prompts")
def list_prompts():
    return prompt_registry.list_prompts()

@app.get("/hierarchy")
async def get_hierarchy():
    return await get_model_hierarchy()

@app.post("/prompts/{agent_name}")
def update_prompt(agent_name: str, req: PromptUpdate):
    error = prompt_registry.save_override(agent_name, req.content)
    if error:
        raise HTTPException(status_code=400, detail=error)
    return {"status": "ok"}

@app.delete("/prompts/{agent_name}")
def reset_prompt(agent_name: str):
    success = prompt_registry.delete_override(agent_name)
    if not success:
        raise HTTPException(status_code=404, detail="Override not found")
    return {"status": "ok"}

@app.get("/skills", response_model=List[str])
def list_skills_files():
    return registry.list_skill_files()

@app.get("/skills/match")
def match_skills(query: str):
    """Debug: show how a task description would rank against the skill library
    with both matchers (keyword triggers + semantic embeddings)."""
    return {
        "query": query[:300],
        "matches": [
            {"skill": s.id, "source": src, "score": round(score, 4)}
            for s, src, score in registry.find_skills_combined(query)
        ],
    }

@app.get("/skills/{filename}")
def get_skill_raw(filename: str):
    try:
        return {"content": registry.get_raw_skill(filename)}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.post("/skills/{filename}")
def save_skill_raw(filename: str, req: RecipeContent):
    try:
        registry.save_raw_skill(filename, req.content)
        return {"status": "success"}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

def _config_payload() -> Dict[str, Any]:
    return {
        "local_only": get_local_only(),
        "random_routing": get_random_routing(),
        "routing_mode": get_routing_mode(),
        "pinned_model": get_pinned_model(),
        "valid_routing_modes": list(VALID_ROUTING_MODES),
        "local_fallback": get_local_fallback(),
        "valid_local_fallbacks": list(VALID_LOCAL_FALLBACKS),
        "run_mode": get_run_mode(),
        "valid_run_modes": list(VALID_RUN_MODES),
        "chart_mode": get_chart_mode(),
        "valid_chart_modes": list(VALID_CHART_MODES),
        "recipe_confidence_threshold": get_recipe_confidence_threshold(),
        "sandbox_backend": get_sandbox_backend(),
        "valid_sandbox_backends": list(VALID_SANDBOX_BACKENDS),
        "modal_available": modal_available()[0],
        "modal_unavailable_reason": modal_available()[1],
    }


def modal_available() -> tuple:
    """(ok, reason): can a run use the Modal sandbox? Checked without calling Modal."""
    import importlib.util
    if importlib.util.find_spec("modal") is None:
        return False, "the modal package is not installed"
    if not config.modal_image_id():
        return False, "GADS_MODAL_IMAGE_ID is not set"
    if not config.secret_key():
        return False, "GADS_SECRET_KEY is not set"
    if not (os.getenv("MODAL_TOKEN_ID") or os.path.exists(os.path.expanduser("~/.modal.toml"))):
        return False, "no Modal credentials (modal token new)"
    return True, ""

@app.get("/config")
async def get_config():
    payload = _config_payload()
    # Best-effort model list for the UI's pinned-model picker.
    try:
        payload["available_models"] = [m for m in await get_available_models() if m != "local_model"]
    except Exception:
        payload["available_models"] = []
    return payload

@app.post("/config")
def update_config(req: ConfigUpdate):
    try:
        if req.routing_mode is not None:
            set_routing_mode(req.routing_mode, pinned_model=req.pinned_model)
        elif req.local_only is not None:
            set_local_only(req.local_only)
        if req.local_fallback is not None:
            set_local_fallback(req.local_fallback)
        if req.run_mode is not None:
            set_run_mode(req.run_mode)
        if req.chart_mode is not None:
            set_chart_mode(req.chart_mode)
        if req.sandbox_backend is not None:
            if req.sandbox_backend == "modal" and not modal_available()[0]:
                raise ValueError(f"Modal sandbox not available: {modal_available()[1]}")
            set_sandbox_backend(req.sandbox_backend)
        if req.recipe_confidence_threshold is not None:
            set_recipe_confidence_threshold(req.recipe_confidence_threshold)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    set_random_routing(req.random_routing)
    return {"status": "success", **_config_payload()}

async def archive_cleanup_loop():
    """Background task to delete project artifacts older than 30 days."""
    while True:
        try:
            print("  [Maintenance] Starting automated archive cleanup...", flush=True)
            count = await perform_cleanup()
            print(f"  [Maintenance] Cleanup complete. Removed {count} old projects.", flush=True)
        except Exception as e:
            print(f"  [Maintenance] Error during cleanup: {e}", flush=True)
        
        await asyncio.sleep(86400) # Run every 24 hours

async def perform_cleanup() -> int:
    """Logic to identify and delete projects older than 30 days."""
    import shutil
    from datetime import datetime, timedelta
    
    threshold = datetime.now() - timedelta(days=30)
    removed_count = 0
    
    with Session(engine) as session:
        # Find old projects
        old_projects = session.exec(select(Project).where(Project.created_at < threshold)).all()
        
        for p in old_projects:
            # 1. Delete workspace on disk
            workspace_dir = f"{WORKSPACE_ROOT}/{p.id}"
            if os.path.exists(workspace_dir):
                shutil.rmtree(workspace_dir)
            
            # 2. Delete project from DB (cascading will handle tasks/artifacts)
            session.delete(p)
            removed_count += 1
            
        session.commit()
    return removed_count

@app.post("/maintenance/cleanup")
async def manual_cleanup():
    """Manually trigger project archive cleanup."""
    count = await perform_cleanup()
    return {"status": "success", "removed_projects": count}

@app.get("/projects/{project_id}/trace")
def get_run_trace(project_id: uuid.UUID, fresh: bool = False, stage: Optional[int] = None,
                  caller: Caller = Depends(current_user)):
    """One run's end-to-end trace (Postgres + MLflow + scorecard + attempt capture), joined
    per step for the UI's RUN TRACE view. Read-only; a sync handler, so FastAPI runs it in
    the threadpool and the MLflow fetch never blocks the event loop."""
    from gads.core import run_trace
    try:
        out = run_trace.build_trace(project_id, fresh=fresh, stage=stage)
    except LookupError:
        raise HTTPException(status_code=404, detail="Project not found")
    # MLflow itself is the admin's (no tenancy, approach_docs/044): others get no link to it.
    if not caller.is_admin:
        _src = (out or {}).get("sources") or {}
        if isinstance(_src.get("mlflow"), dict):   # a copy: the status may be cached
            _src["mlflow"] = {k: v for k, v in _src["mlflow"].items() if k != "url"}
    return out


@app.get("/projects/{project_id}/trace/calls/{span_id}")
def get_run_trace_call(project_id: uuid.UUID, span_id: str, stage: Optional[int] = None):
    """Prompt + response of one model call in the run's MLflow trace (loaded on demand)."""
    from gads.core import run_trace
    msg = run_trace.call_messages(str(project_id), span_id, stage=stage)
    if msg is None:
        raise HTTPException(status_code=404, detail="Call not found in the run's MLflow trace")
    return msg


@app.get("/projects/{project_id}/stages")
def get_project_stages(project_id: uuid.UUID):
    """The project's stages (approach_docs/042): number, instruction, status, recipe, links."""
    from gads.core import stages as _stages
    with Session(engine) as s:
        if s.get(Project, project_id) is None:
            raise HTTPException(status_code=404, detail="Project not found")
    return {"stages": _stages.stage_list(project_id)}


class StageRerunRequest(BaseModel):
    objective: Optional[str] = None   # default: the stage's own instruction
    name: Optional[str] = None
    launch: bool = True
    # The user's answer to a needs_decision stop (approach_docs/045 §8), e.g.
    # {"target_classes": [0.0, 1.0]}. Wins over the drafted spec; see infeasibility.DECISION_KEYS.
    decisions: Optional[Dict[str, Any]] = None


@app.post("/projects/{project_id}/stages/{stage_no}/rerun")
async def rerun_stage(project_id: uuid.UUID, stage_no: int, req: StageRerunRequest,
                      background_tasks: BackgroundTasks, caller: Caller = Depends(current_user)):
    """Re-run stage n of a project in a NEW project (approach_docs/042 phase D).

    The new project inherits the data and stages 1..n-1 (copied, read as history), runs
    stage n with the same (or an edited) instruction, and both stages point at each other
    (`rerun_of` / `reruns` in Instruction.links_json)."""
    from gads.core import stages as _stages
    with Session(engine) as s:
        src = s.get(Project, project_id)
        if src is None:
            raise HTTPException(status_code=404, detail="Project not found")
        rows = _stages._stage_instructions(s, project_id)
        if not 1 <= stage_no <= len(rows):
            raise HTTPException(status_code=404, detail=f"Project has no stage {stage_no}")
        if s.exec(select(Task).where(Task.project_id == project_id,
                                     Task.status.in_(["pending", "running"]))).first():
            raise HTTPException(status_code=409, detail="The project has work in flight; re-run when it is finished")
        objective = (req.objective or rows[stage_no - 1].content or "").strip()
        if not objective:
            raise HTTPException(status_code=400, detail="The stage has no instruction; pass objective")
        try:
            decisions = infeasibility.validate_decisions(req.decisions)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        owner_id = src.owner_id
        src_state = src.last_state_json or {}
        src_name = src.name
    owner = tenancy.owner_of_project(project_id)
    if req.launch:
        require_model_keys(owner)
        await require_home_model(owner)
    with Session(engine) as s:
        new = Project(name=req.name or f"{src_name} · re-run of stage {stage_no}", objective=objective,
                      owner_id=owner_id,
                      last_state_json={**{k: src_state[k] for k in ("fast_mode", "disable_recipes", "__schemas__")
                                          if k in src_state},
                                       **({"decisions": decisions} if decisions else {})})
        s.add(new)
        s.commit()
        s.refresh(new)
        try:
            prep = _stages.prepare_rerun(project_id, stage_no, new.id, s)
        except ValueError as e:
            raise HTTPException(status_code=404, detail=str(e))
        ins = Instruction(project_id=new.id, content=objective, kind="stage", stage_no=stage_no)
        s.add(ins)
        s.flush()
        src_ins = s.get(Instruction, prep["source_instruction"].id)
        _stages.link_rerun(s, src_ins, project_id, stage_no, ins, new.id)
        s.commit()
        new_id, ins_id = new.id, ins.id
    print(f"  [Stages] Project {new_id} re-runs stage {stage_no} of {project_id} "
          f"(inherits stage(s) {prep['inherited'] or 'none'}, {len(prep['data'])} data file(s)).", flush=True)
    if req.launch:
        ACTIVE_WORKFLOWS.add(new_id)
        background_tasks.add_task(run_agent_workflow_wrapper, new_id, objective, ins_id)
    return {"project_id": str(new_id), "instruction_id": str(ins_id), "stage_no": stage_no,
            "inherited": prep["inherited"], "data": prep["data"], "launched": req.launch}


@app.get("/projects/{project_id}/kernel")
async def get_project_kernel(project_id: uuid.UUID):
    """Live namespace of a project's sandbox session (no side effects).

    `status` is 'live' when variables are present, 'cold' when the session is empty or
    unreachable — i.e. whether follow-up work can build on prior state as-is.
    """
    workspace_dir = f"{WORKSPACE_ROOT}/{project_id}"
    with Session(engine) as session:
        known = session.get(Project, project_id) is not None
    if not known and not os.path.isdir(workspace_dir):
        raise HTTPException(status_code=404, detail="Project not found")
    from gads.core.kernel_state import (snapshot_kernel, replayable_tasks,
                                        replay_code_from_workspace, meaningful_variables)
    variables = meaningful_variables(await snapshot_kernel(make_sandbox(), project_id))
    n_db = len(replayable_tasks(project_id))
    return {
        "project_id": str(project_id),
        "status": "live" if variables else "cold",
        "variables": variables or {},
        "variable_count": len(variables or {}),
        "replayable_tasks": n_db,
        # Replay can also be recovered from the workspace export when DB rows are gone.
        "workspace_replay_available": bool(replay_code_from_workspace(workspace_dir)) if not n_db else True,
        "in_database": known,
        "pinned": project_id in PINNED_SESSIONS,
    }


@app.post("/projects/{project_id}/rehydrate")
async def rehydrate_project(project_id: uuid.UUID, req: Optional[RehydrateRequest] = None):
    """Restore a completed project's kernel state so follow-up work can build on it.

    Idempotent: if the session already holds the state this is a no-op probe. Otherwise the
    project's COMPLETED task code is replayed into the session. Fail-soft — a failed replay
    returns status 'cold' with the error rather than raising, so callers can proceed against
    workspace files instead.

    Note the returned state is *replayed*, not restored: re-running the original code can
    rebuild subtly different objects where a step was not fully deterministic.
    """
    req = req or RehydrateRequest()
    workspace_dir = f"{WORKSPACE_ROOT}/{project_id}"
    with Session(engine) as session:
        known = session.get(Project, project_id) is not None
    # A workspace with no DB row is still rehydratable (archive recovery), so accept either.
    if not known and not os.path.isdir(workspace_dir):
        raise HTTPException(status_code=404, detail="Project not found")
    if project_id in ACTIVE_WORKFLOWS:
        raise HTTPException(status_code=409,
                            detail="A workflow is currently running for this project; "
                                   "rehydration would race its kernel.")
    from gads.core.kernel_state import ensure_kernel_state
    # Pin BEFORE replaying so a concurrent run's sweep cannot wipe the work in progress.
    PINNED_SESSIONS.add(project_id)
    result = await ensure_kernel_state(
        make_sandbox(), project_id,
        required_vars=req.required_vars, force=req.force, timeout=req.timeout,
        workspace_dir=workspace_dir,
    )
    if result["status"] in ("cold", "empty") and not result.get("variables"):
        PINNED_SESSIONS.discard(project_id)   # nothing worth protecting
    result["pinned"] = project_id in PINNED_SESSIONS
    return result


@app.post("/projects/{project_id}/followup")
async def create_followup(project_id: uuid.UUID, req: FollowUpRequest,
                          background_tasks: BackgroundTasks,
                          caller: Caller = Depends(current_user)):
    """Run ONE user-directed instruction against a completed project's live kernel.

    The short lane (approach_docs/020): instruction → one task → rehydrate → Coder → execute
    → artifacts. Skips SpecDrafter/Router/Planner/PlanCritique/CompletenessVerifier/Critique —
    the user is the planner and the critic. Use `POST /projects` (with `existing_project_id`)
    when a full autonomous re-plan is actually wanted.

    Returns immediately with the task id; stream progress from `GET /tasks/{id}/stream`.
    """
    objective = (req.objective or "").strip()
    if not objective:
        raise HTTPException(status_code=400, detail="objective is required")
    _fu_owner = tenancy.owner_of_project(project_id)
    require_model_keys(_fu_owner)
    # The admin's follow-up runs on the model that most recently did the latest stage's
    # actual work (e.g. the cloud Coder of a cloud stage), still served by the proxy;
    # local_model only when that was local or nothing qualifies. Testers keep their own
    # key-filtered default below.
    _stage_model = None
    if _fu_owner.is_admin:
        from gads.core import stages as _stages_mod
        with Session(engine) as _s:
            _stage_model = _stages_mod.latest_stage_model(_s, project_id)
        if _stage_model and _stage_model != "local_model":
            try:
                with run_settings_scope(run_settings_for(project_id)):
                    _h = await get_model_hierarchy(force_cloud=True)
                _served = {m for t in _h.values() for m in (t.get("models") or [])}
            except Exception:
                _served = set()
            if _stage_model not in _served:
                print(f"  [FollowUp] stage model {_stage_model} is not served now; "
                      f"using the default.", flush=True)
                _stage_model = None
        if (_stage_model or "local_model") == "local_model":
            await require_home_model(_fu_owner, always_local=True)
    else:
        await require_home_model(_fu_owner)

    workspace_dir = f"{WORKSPACE_ROOT}/{project_id}"
    with Session(engine) as session:
        project = session.get(Project, project_id)
        if not project and not os.path.isdir(workspace_dir):
            raise HTTPException(status_code=404, detail="Project not found")
        if project_id in ACTIVE_WORKFLOWS:
            raise HTTPException(status_code=409,
                                detail="This project already has work in flight.")
        busy = session.exec(select(Task).where(Task.project_id == project_id,
                                               Task.status.in_(["pending", "running"]))).first()
        if busy:
            raise HTTPException(status_code=409,
                                detail="This project has a running task; wait for it to finish.")

        # A workspace recovered from disk (no DB row) still needs a Project to hang the
        # instruction/task off — recreate a minimal shell rather than refusing the request.
        if not project:
            project = Project(id=project_id, name=f"Recovered {str(project_id)[:8]}",
                              objective="(recovered from workspace)", owner_id=caller.id)
            session.add(project)
            session.commit()

        instruction = Instruction(project_id=project_id, content=objective, kind="followup")
        session.add(instruction)
        session.commit()
        session.refresh(instruction)

        tier_default = "local_model"
        if not caller.is_admin:
            # A tester's follow-up runs on THEIR keys: default to the Coder tier of their
            # key-filtered hierarchy, never local_model (which they cannot use).
            from gads.core.credentials import credentials_scope
            try:
                with run_settings_scope(run_settings_for(project_id)), \
                        credentials_scope(run_credentials_for(project_id)):
                    _h = await get_model_hierarchy()
            except RuntimeError as e:  # e.g. pinned to a model the owner holds no key for
                raise HTTPException(status_code=400, detail=str(e))
            tier_default = next((_h[t]["models"][0] for t in ("T2", "T3", "T1")
                                 if _h.get(t, {}).get("models")), tier_default)
        if _stage_model:
            # Deliberately not passed through resolve_stage_model: the current routing
            # settings may differ from the ones the stage ran under, and the follow-up
            # continues that stage's work.
            model = _stage_model
        else:
            with run_settings_scope(run_settings_for(project_id)):
                model = resolve_stage_model("Coder", tier_default)
        task = Task(project_id=project_id, instruction_id=instruction.id,
                    description=objective, assigned_to=model,
                    status="pending", heartbeat=datetime.now())
        session.add(task)
        session.commit()
        session.refresh(task)
        instruction_id, task_id = instruction.id, task.id

    ACTIVE_WORKFLOWS.add(project_id)
    from gads.core.followup import run_followup_wrapper
    background_tasks.add_task(run_followup_wrapper, project_id, instruction_id, task_id,
                              objective, req.rehydrate, req.use_recipe)
    return {"project_id": str(project_id), "instruction_id": str(instruction_id),
            "task_id": str(task_id), "status": "started",
            "stream": f"/tasks/{task_id}/stream"}


NOTES_FILENAME = "user_notes.txt"


@app.get("/projects/{project_id}/notes")
async def get_project_notes(project_id: uuid.UUID):
    """Analyst notes for a project (free text, stored in the workspace)."""
    path = os.path.join(f"{WORKSPACE_ROOT}/{project_id}", NOTES_FILENAME)
    notes = ""
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                notes = f.read()
        except Exception:
            pass
    return {"project_id": str(project_id), "notes": notes}


@app.post("/projects/{project_id}/notes")
async def save_project_notes(project_id: uuid.UUID, req: NotesRequest):
    """Persist analyst notes to the workspace.

    Kept as a workspace file rather than a DB column: it survives the archive (and the DB
    losses that motivated approach_docs/020), travels with the exported bundle, and is
    surfaced to the Synthesizer so the analyst's own context reaches the report.
    """
    workspace_dir = f"{WORKSPACE_ROOT}/{project_id}"
    os.makedirs(workspace_dir, exist_ok=True)
    path = os.path.join(workspace_dir, NOTES_FILENAME)
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(req.notes or "")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not save notes: {e}")
    return {"project_id": str(project_id), "saved": True, "chars": len(req.notes or "")}


def _read_project_notes(workspace_dir: str) -> str:
    path = os.path.join(workspace_dir, NOTES_FILENAME)
    if not os.path.exists(path):
        return ""
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        return ""


@app.post("/projects/{project_id}/finish")
async def finish_project(project_id: uuid.UUID):
    """End a project's interactive session and release its kernel.

    A project stays *active* (kernel pinned, state warm, follow-ups cheap) until the analyst
    explicitly finishes it — the user-driven lifecycle from #14. Finishing unpins the session
    so normal cleanup can reclaim it and resets the kernel to free sandbox memory. The
    workspace, artifacts, dashboard and DB records are untouched; the project can still be
    reopened and rehydrated (#18).
    """
    with Session(engine) as session:
        project = session.get(Project, project_id)
        if not project and not os.path.isdir(f"{WORKSPACE_ROOT}/{project_id}"):
            raise HTTPException(status_code=404, detail="Project not found")
        if project_id in ACTIVE_WORKFLOWS:
            raise HTTPException(status_code=409,
                                detail="Work is still in flight; cancel or wait before finishing.")
        if project:
            state = dict(project.last_state_json or {})
            state["finished_at"] = datetime.now().isoformat(timespec="seconds")
            project.last_state_json = state
            session.add(project)
            session.commit()

    PINNED_SESSIONS.discard(project_id)
    released = False
    try:
        await make_sandbox().reset_session(str(project_id))
        released = True
    except Exception as e:
        print(f"  [Finish] Warning: could not reset session: {e}", flush=True)
    print(f"  [Finish] Project {project_id} finished; kernel released={released}.", flush=True)
    return {"project_id": str(project_id), "finished": True, "kernel_released": released}


@app.post("/projects/{project_id}/unpin")
async def unpin_project_session(project_id: uuid.UUID):
    """Release a pinned session so normal stale-session cleanup can reclaim its kernel."""
    was = project_id in PINNED_SESSIONS
    PINNED_SESSIONS.discard(project_id)
    return {"project_id": str(project_id), "was_pinned": was, "pinned": False}


@app.post("/projects/{project_id}/cancel")
async def cancel_project(project_id: uuid.UUID):
    """Mark a project for cancellation."""
    with Session(engine) as session:
        project = session.get(Project, project_id)
        if not project: raise HTTPException(status_code=404, detail="Project not found")

        # Mark narrative with cancelled status
        project.narrative = "[CANCELLED] User requested termination."
        session.add(project)

        # Mark all pending/running tasks as failed
        tasks = session.exec(select(Task).where(Task.project_id == project_id, Task.status.in_(["pending", "running"]))).all()
        for t in tasks:
            t.status = "failed"
            t.error = "Workflow terminated by user."
            session.add(t)

        session.commit()

        # IMMEDIATELY reset sandbox to stop any running local models
        await make_sandbox().reset_session(str(project_id))

        hub = ExecutionHub(session)
        hub.create_outbox_event("WORKFLOW_CANCELLED", {"project_id": str(project_id)})
        session.commit()

    return {"status": "cancelled"}

@app.delete("/projects/{project_id}")
async def delete_project(project_id: uuid.UUID):
    """Delete a project and all its artifacts."""
    import shutil
    with Session(engine) as session:
        project = session.get(Project, project_id)
        if not project: raise HTTPException(status_code=404, detail="Project not found")
        
        # 1. Delete workspace on disk
        workspace_dir = f"{WORKSPACE_ROOT}/{project_id}"
        if os.path.exists(workspace_dir):
            shutil.rmtree(workspace_dir)
            
        # 2. Delete from DB (manually handle cascading to avoid FK constraints)
        tasks = session.exec(select(Task).where(Task.project_id == project_id)).all()
        for t in tasks: session.delete(t)
        
        artifacts = session.exec(select(Artifact).where(Artifact.project_id == project_id)).all()
        for a in artifacts: session.delete(a)
            
        instructions = session.exec(select(Instruction).where(Instruction.project_id == project_id)).all()
        instruction_ids = [i.id for i in instructions]
        for i in instructions: session.delete(i)
        
        session.delete(project)
        session.commit()

    # Its traces go with it (hosted; fail-open: the retention sweep removes them a day later).
    from gads.core import trace_retention
    await asyncio.to_thread(trace_retention.delete_project_traces, project_id, instruction_ids)
    return {"status": "success"}

async def _cleanup_stale_sessions(sandbox, current_project_id: uuid.UUID, reset_current: bool = True):
    """Reset sandbox sessions for all projects that have no active (pending/running) tasks.

    Session IDs are str(project_id), so we can enumerate them via the DB without
    needing a sandbox list-sessions endpoint. Called at the start of each execution
    phase so stale kernels from previous runs don't accumulate.

    `reset_current=False` PRESERVES this project's kernel — used on a replan of a
    deterministic recipe plan so completed upstream nodes' state survives and the
    resume-from-failed-node path can skip re-running them (see the execution loop).
    """
    try:
        with Session(engine) as db:
            all_projects = db.exec(select(Project)).all()
        reset_count = 0
        for project in all_projects:
            if project.id == current_project_id:
                continue
            # Kernel-state pin: a project with a live/rehydrated session for interactive
            # follow-up work must not be wiped by another project's run (approach_docs/020).
            if project.id in PINNED_SESSIONS:
                continue
            with Session(engine) as db:
                active = db.exec(
                    select(Task).where(
                        Task.project_id == project.id,
                        Task.status.in_(["pending", "running"])
                    )
                ).first()
            if active is None:
                try:
                    await sandbox.reset_session(str(project.id))
                    reset_count += 1
                except Exception:
                    pass
        if reset_count:
            print(f"  [SessionCleanup] Reset {reset_count} stale sandbox session(s).", flush=True)
    except Exception as e:
        print(f"  [SessionCleanup] Warning: cleanup failed: {e}", flush=True)

    # Reset the current project's session for a clean kernel slate — unless the caller
    # asked to preserve it (resume-from-failed-node on a deterministic replan).
    if reset_current:
        try:
            await sandbox.reset_session(str(current_project_id))
            print(f"  [SessionCleanup] Reset current session {current_project_id}.", flush=True)
        except Exception as e:
            print(f"  [SessionCleanup] Warning: could not reset current session: {e}", flush=True)
    else:
        print(f"  [SessionCleanup] Preserving current session {current_project_id} (resume mode).", flush=True)


def _resolve_cloud_fallback_model(hierarchy: Dict[str, Any]) -> Optional[str]:
    """Pick a cloud model for the local retry-exhaustion cloud fallback (approach_docs/019).

    Prefers the cheapest tier first (T3 → T2 → T1) and never returns local_model. Used only
    when the operator opted into cloud fallback and the local model has exhausted its retries.
    """
    for tier in ("T3", "T2", "T1"):
        for m in ((hierarchy.get(tier, {}) or {}).get("models", []) or []):
            if m and m != "local_model":
                return m
    return None


async def _probe_kernel_for_metrics(sandbox, project_id: uuid.UUID, session_id: str, required_metrics: List[str]) -> Dict[str, Any]:
    """Probe the IPython kernel for named scalar metric variables. Returns found {name: value} pairs."""
    probe_code = f"""
import json as _json_m
_metrics_found = {{}}
for _m_name in {json.dumps(required_metrics)}:
    _m_val = globals().get(_m_name)
    if _m_val is not None:
        try:
            _as_float = float(_m_val)
            _metrics_found[_m_name] = _as_float
        except (TypeError, ValueError):
            pass  # Not a numeric scalar — do not record; task will be retried
print("GADS_METRICS_JSON:" + _json_m.dumps(_metrics_found))
"""
    try:
        result = await sandbox.execute(probe_code, project_id=project_id, session_id=session_id)
        if "GADS_METRICS_JSON:" in result.stdout:
            raw = result.stdout.split("GADS_METRICS_JSON:")[1].strip().split("\n")[0]
            return json.loads(raw)
    except Exception as e:
        print(f"  [Metrics] Kernel probe failed: {e}")
    return {}

def _merge_metrics_json(workspace_dir: str, new_metrics: Dict[str, Any]):
    """Merge new scalar metrics into workspace metrics.json (creates if absent)."""
    metrics_path = os.path.join(workspace_dir, "metrics.json")
    existing: Dict[str, Any] = {}
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path) as f:
                existing = json.load(f)
        except Exception:
            pass
    existing.update(new_metrics)
    with open(metrics_path, "w") as f:
        json.dump(existing, f, indent=2)

async def _drop_stale_run_files(executor, project_id: uuid.UUID, workspace_dir: str) -> None:
    """Remove an earlier stage's run-level files from the SANDBOX's copy of the workspace
    (approach_docs/042). begin_stage moves them out of the canonical workspace, but an
    isolated sandbox (Modal, isolated_http) keeps its copy because the sync does not
    propagate deletions, so stage-n code could read stage n-1's metrics.json or spec.
    Only files absent from the canonical workspace are removed, so on a shared disk this is
    a no-op and never touches the current stage's own files. Best-effort."""
    from gads.core import stages as _st
    try:
        gone = [f for f in _st.RUN_FILES if not os.path.exists(os.path.join(workspace_dir, f))]
        code = (
            "import os as _o, glob as _g, fnmatch as _fn\n"
            f"_gone = {gone!r}\n"
            f"_keep = {sorted(os.listdir(workspace_dir))!r}\n"
            "_n = 0\n"
            "for _f in _gone + [x for x in _g.glob('applied_recipe_*.md') if x not in _keep]:\n"
            "    if _o.path.isfile(_f) and not _o.path.islink(_f):\n"
            "        _o.remove(_f); _n += 1\n"
            "print(f'[Stages] removed {_n} stale run file(s) from the sandbox copy')\n"
            "del _o, _g, _fn, _gone, _keep, _n\n"
        )
        res = await asyncio.wait_for(
            executor.sandbox.execute(code, project_id=project_id, session_id=str(project_id),
                                     timeout=45.0),
            timeout=client_wait(45.0))
        line = next((l for l in (res.stdout or "").splitlines() if l.startswith("[Stages]")), "")
        if line and not line.startswith("[Stages] removed 0"):
            print(f"  {line}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"  [Stages] could not clean the sandbox copy: {type(e).__name__}: {e}", flush=True)


def _fail_open_stage_timeout(model: Optional[str]) -> float:
    """Outer timeout of a fail-open stage call (SpecDrafter, CompletenessVerifier).

    A flat 120 s cut off local_model, whose calls get 600 s of their own (llm.py): on
    2026-12-12 the SpecDrafter on inkling-2-mini was cancelled after 127 s, the run fell
    back to a minimal spec without `target_column`, and the native fallback of
    follow_eda_manifest could not find the target (run 0c86461f). Slightly above the call's
    own timeout for local models, so that one fires first."""
    return 660.0 if "local_model" in str(model or "") else 120.0


def _run_task_type(spec_hints: Dict[str, Any], intent: Any,
                   intent_from_pin: bool = False) -> Optional[str]:
    """The run's canonical task label for natives (`task_type` in the kernel): the spec's own
    `taxonomy.task` first, else the Router's label. None when the only label is a pinned
    multi-task recipe's FIRST one (`intent_from_pin`): one recipe covers binary and
    multiclass, and a guessed "binary" would make gads_follow_manifest steer a multiclass
    target into two classes."""
    from gads.core import taxonomy as _tx
    tx = spec_hints.get("taxonomy") if isinstance(spec_hints.get("taxonomy"), dict) else {}
    declared = tx.get("task")
    if isinstance(declared, list):
        declared = declared[0] if len(declared) == 1 else None   # several: ambiguous, skip
    label = declared or (None if intent_from_pin else getattr(intent, "task_type", None))
    try:
        return _tx.canonical_task(label) if label else None
    except Exception:
        return None


async def _bind_spec_hints_in_kernel(executor, project_id, spec_hints: Dict[str, Any],
                                     task_type: Optional[str] = None) -> None:
    """Bind the spec's data constraints as real kernel variables.

    These constraints reach the MODEL as prose — the compiler appends "SAMPLING CONSTRAINT:
    apply df.sample(20000...)" to the first node's description — and reach NATIVES as
    `globals().get('sample_rows')`. Nothing ever bound that name, so the natives silently
    saw None.

    Harmless while a model was always in the loop to read the sentence and write the code.
    Fatal in production mode, where there is no model: run e64f1c50 (2026-08-20) trained on
    39,073 rows under a `sample_rows: 20000` spec, because the only thing enforcing the cap
    was a sentence nobody read. `target_column`, `feature_columns` and `filters` share the
    hole. Binding them makes the constraint independent of who executes the node.

    Best-effort: a failure here must not take down the run.
    """
    binds = {}
    # `target_classes`: the user's decision which target labels to keep (approach_docs/045),
    # read by gads_follow_manifest as its keep_classes default, so it holds without a model.
    for key in ("target_column", "sample_rows", "feature_columns", "filters", "domain",
                "target_classes"):
        val = spec_hints.get(key)
        if val is not None:
            binds[key] = val
    # The canonical task (e.g. classification.binary): gads_follow_manifest checks the
    # target's class count against it. `task_type_source` says who set it (the spec's
    # taxonomy, or GADS's own routing), so an infeasibility statement never tells the user
    # they asked for something only the Router inferred.
    if task_type:
        binds["task_type"] = task_type
        _tx = spec_hints.get("taxonomy") if isinstance(spec_hints.get("taxonomy"), dict) else {}
        binds["task_type_source"] = "spec" if _tx.get("task") else "router"
    if not binds:
        return
    code = "\n".join(f"{k} = {v!r}" for k, v in binds.items())
    code += ("\nprint('[SpecHints] bound: ' + ', '.join(["
             + ", ".join(f"'{k}'" for k in binds) + "]))")
    try:
        await asyncio.wait_for(
            executor.sandbox.execute(code, project_id=project_id, session_id=str(project_id),
                                     timeout=45.0),
            timeout=client_wait(45.0))
        print(f"  [Workflow] Spec hints bound in kernel: {', '.join(binds)}", flush=True)
    except Exception as e:
        print(f"  [Workflow] Warning: could not bind spec hints ({e}); natives will fall "
              f"back to their own defaults.", flush=True)


def _artifact_origin(task_obj) -> Dict[str, Any]:
    """Provenance stamped onto every artifact: which task made it, and which recipe node
    that task was. The dashboard groups artifacts under their recipe section from this —
    the alternative (regexing filenames out of the orchestrator summary, which is what the
    'Figure N' matching in reporting.py still does for legacy projects) guesses, and guesses
    wrong whenever two nodes touch the same file."""
    if task_obj is None:
        return {}
    origin: Dict[str, Any] = {"task_id": str(task_obj.id)}
    node_id = (task_obj.postcondition_json or {}).get("recipe_node_id")
    if node_id:
        origin["node_id"] = node_id
    return origin


def _get_recursive_files(workspace_dir: str) -> List[Dict[str, Any]]:
    """Helper to list all files in workspace recursively with size metadata as JSON-serializable dicts."""
    all_files = []
    if not os.path.exists(workspace_dir):
        return []
    for root, _, files in os.walk(workspace_dir):
        for f in files:
            full_path = os.path.join(root, f)
            rel_path = os.path.relpath(full_path, workspace_dir)
            try:
                size_mb = os.path.getsize(full_path) / (1024 * 1024)
            except Exception:
                size_mb = 0.0
            all_files.append({"name": rel_path, "size_mb": size_mb})
    return sorted(all_files, key=lambda x: x["name"])

def _compute_prompt_version() -> str:
    """SHA-256 over effective prompts + recipe/skill files.

    Labels every trace/generation with the prompt regime that produced it, so
    traces collected under superseded prompts can be excluded from training and
    eval pools (telemetry plan 010, Phase 1c).
    """
    import hashlib
    from gads.core.prompts import FACTORY_DEFAULTS
    h = hashlib.sha256()
    for agent_name in sorted(FACTORY_DEFAULTS.keys()):
        h.update(agent_name.encode())
        h.update(prompt_registry.get_prompt(agent_name).encode())
    knowledge_dir = Path(__file__).resolve().parent.parent / "knowledge"
    for sub in ("recipes", "skills"):
        d = knowledge_dir / sub
        if d.is_dir():
            for f in sorted(d.glob("*.md")):
                h.update(f.name.encode())
                h.update(f.read_bytes())
    return h.hexdigest()[:12]

def _finalize_workflow_trace(trace, project_id: uuid.UUID, prompt_version: str, recipe_id: Optional[str] = None,
                             instruction_id: Optional[uuid.UUID] = None):
    """Write outcome labels at the single workflow exit point (telemetry plan 010, Phase 1d).

    Runs in the workflow's `finally` block so success, failure (_mark_workflow_failed)
    and cancellation all get labeled through one code path.
    """
    with Session(engine) as s:
        proj = s.get(Project, project_id)
        _q = select(Task).where(Task.project_id == project_id)
        if instruction_id:
            _q = _q.where(Task.instruction_id == instruction_id)
        tasks = s.exec(_q).all()

    outcome = "completed"
    if proj and proj.narrative:
        if "[CANCELLED]" in proj.narrative:
            outcome = "cancelled"
        elif proj.narrative.startswith("[HALTED]"):
            outcome = "failed"
        elif proj.narrative.startswith(infeasibility.NARRATIVE_PREFIX):
            outcome = "infeasible"
    status_counts: Dict[str, int] = {}
    for t in tasks:
        status_counts[t.status] = status_counts.get(t.status, 0) + 1
    if outcome == "completed" and not status_counts.get("completed"):
        outcome = "failed"

    tags = [f"outcome:{outcome}", f"local_only:{get_local_only()}", f"routing_mode:{get_routing_mode()}"]
    if recipe_id:
        tags.append(f"recipe:{recipe_id}")
    trace.update(
        tags=tags,
        metadata={
            "outcome": outcome,
            "prompt_version": prompt_version,
            "recipe_id": recipe_id,
            "task_status_counts": status_counts,
            "task_models": sorted({t.assigned_to for t in tasks if t.assigned_to}),
            "total_escalations": sum(t.escalation_count or 0 for t in tasks),
        },
    )
    print(f"  [Telemetry] Trace labeled outcome:{outcome} ({len(tasks)} tasks)", flush=True)

async def run_agent_workflow(project_id: uuid.UUID, objective: str, instruction_id: Optional[uuid.UUID] = None):
    from gads.core.llm import trace_context

    prompt_version = _compute_prompt_version()
    # Which weights are actually serving `local_model` (registry.resolve_served_model).
    # Off-thread: the probe is a real completion call, and it must not block the loop.
    # Cached process-wide, so only the first workflow after a restart pays for it.
    engine_id = await asyncio.to_thread(get_engine_id, True)

    # 0. STAGE (approach_docs/042): number this launch within the project, archive the
    # previous stage's run-level files, and start its record. Fail-open ({} on any problem).
    from gads.core import stages as _stages
    stage_info = (await asyncio.to_thread(_stages.begin_stage, project_id, instruction_id)
                  if instruction_id else {})
    stage_no = int(stage_info.get("stage_no") or 1)
    # Every task query below is scoped to THIS launch: a project can hold several stages
    # (and follow-ups), and their tasks must never mix into this run's plan, report, dial
    # record or failure count. Launches without an instruction (legacy callers) see all tasks.
    from sqlalchemy import true as _sa_true
    _wf_scope = (Task.instruction_id == instruction_id) if instruction_id else _sa_true()

    # 1. Create the run's root span (core/tracing.py). Its trace id is the project UUID for
    # stage 1 (so every run from before stages still joins) and the instruction UUID for a
    # later stage, so two stages never share one trace.
    # Export (approach_docs/044): locally always; hosted per owner, fail-closed
    # (tracing.run_exports). The same decision gates the proxy's message capture (llm.py).
    try:
        _owner = tenancy.owner_of_project(project_id)
        _owner_role, _owner_id = getattr(_owner, "role", None), str(getattr(_owner, "id", "") or "")
    except Exception:
        _owner_role, _owner_id = None, ""
    from gads.core.registry import current_run_settings as _crs
    _export = tracing.run_exports(_owner_role, _crs())
    trace = tracing.start_trace(
        project_id if stage_no <= 1 else instruction_id,
        "Project Workflow",
        metadata={"objective": objective, "prompt_version": prompt_version,
                  "engine_id": engine_id, "project_id": str(project_id),
                  "stage_no": stage_no, "owner_id": _owner_id,
                  **({"instruction_id": str(instruction_id)} if instruction_id else {})},
        export=_export,
    )

    # Stamp the engine on the PROJECT row immediately. The dial ledger also records it,
    # but only on completion — so a run that halts (context overflow, exhausted replans)
    # was previously unattributable to an engine even though it was known at launch, which
    # is exactly the population a consistency experiment most needs to classify.
    try:
        with Session(engine) as _s:
            _p = _s.get(Project, project_id)
            if _p is not None:
                _st = dict(_p.last_state_json or {})
                _st["engine_id"] = engine_id
                _p.last_state_json = _st
                _s.add(_p)
                _s.commit()
    except Exception as _e:
        print(f"  [Telemetry] could not stamp engine on project: {type(_e).__name__}", flush=True)

    ctx_token = trace_context.set({
        "project_id": str(project_id),
        "workflow_id": str(project_id),
        "user_id": "default_user",
        "trace_id": trace.trace_id,
        # Stages overwrite this with their own span; until then calls nest under the root.
        "parent_span_id": trace.id,
        "prompt_version": prompt_version,
        "engine_id": engine_id,
        "owner_id": _owner_id,
        # Whether this run's traces may be exported; llm.py asks the proxy not to log
        # message content (and sends no traceparent) when False on a hosted deployment.
        "export": _export,
    })

    try:
        """Orchestrates the multi-agent workflow with Full Gemini Priority Strategy."""
        print(f"\n--- 🚀 Starting expert workflow for Project {project_id} ---", flush=True)

        async def is_cancelled():
            with Session(engine) as s:
                p = s.get(Project, project_id)
                return p and p.narrative and "[CANCELLED]" in p.narrative

        # 0. IMMEDIATELY CREATE AN ORCHESTRATOR TASK TO BLOCK DUPLICATES
        with Session(engine) as session:
            init_task = Task(
                project_id=project_id,
                instruction_id=instruction_id,
                description="System is grounding session state and re-syncing kernel...",
                assigned_to="System",
                status="running",
                heartbeat=datetime.now()
            )
            session.add(init_task)
            session.commit()
            init_task_id = init_task.id

        executor = ExecutionManager()
        with Session(engine) as session:
            p_obj = session.get(Project, project_id)
            if p_obj and p_obj.last_state_json and "__schemas__" in p_obj.last_state_json:
                executor.file_schemas = p_obj.last_state_json["__schemas__"]
                print(f"  [Workflow] Loaded {len(executor.file_schemas)} cached file schemas from Project state.")
        hierarchy = await get_model_hierarchy()


        # Check cancellation before start
        if await is_cancelled(): return

        # 0. SYNC GROUND TRUTH
        print(f"  [Workflow] Grounding session state...", flush=True)
        workspace_dir = f"{WORKSPACE_ROOT}/{project_id}"
        # Everything in the workspace now: the BASELINE for "files this step created" (the
        # post-step scan registers only names not in it). It must keep earlier stages'
        # outputs, or stage n re-registers stage n-1's figures as its own (approach_docs/042).
        current_files_meta = _get_recursive_files(workspace_dir)
        # The workflow's view of the DATA: never the stage records, and from stage 2 on
        # never an earlier stage's outputs (those reach this stage as context, below).
        data_files_meta = [f for f in current_files_meta
                           if not f["name"].startswith(_stages.STAGES_DIR + "/")]
        earlier_stages_ctx = ""
        if stage_no > 1:
            _earlier_out = _stages.earlier_outputs(workspace_dir, stage_no)
            data_files_meta = [f for f in data_files_meta
                               if f["name"] not in _earlier_out and not _stages.is_run_file(f["name"])]
            earlier_stages_ctx = _stages.earlier_stages_context(workspace_dir, stage_no)

        def _follow_earlier_stages(_r):
            """FOLLOW where the recipe supports it (approach_docs/042): swap in the nodes that
            consume an earlier stage's output (recipe `consumes`). Otherwise unchanged."""
            if _r is None or stage_no <= 1 or not getattr(_r, "consumes", None):
                return _r
            try:
                from gads.core.knowledge import apply_consumes
                _r2, _applied = apply_consumes(_r, _stages.available_kinds(workspace_dir, stage_no))
                for _a in _applied:
                    print(f"  [Stages] Recipe '{_r.id}' follows stage {_a['stage_no']}'s "
                          f"{_a['kind']} ({_a['file']}): {', '.join(_a['replaced'])} -> {_a['node']}.",
                          flush=True)
                if _applied:
                    _stages.update_record(workspace_dir, instruction_id, follows=_applied)
                return _r2
            except Exception as _fe:
                print(f"  [Stages] follow skipped: {type(_fe).__name__}: {_fe}", flush=True)
                return _r

        # Check sandbox health instead of full execute to avoid heavy state introspection hangs
        try:
            await asyncio.wait_for(executor.sandbox.health(), timeout=5.0)
            print(f"  [Workflow] Sandbox is healthy. Proceeding.", flush=True)
        except Exception as e:
            print(f"  [Workflow] Grounding health check failed: {e}. Proceeding anyway.", flush=True)

        # Mark init task completed after health check (schema probe gets its own task below)
        with Session(engine) as session:
            itask = session.get(Task, init_task_id)
            if itask:
                itask.status = "completed"
                session.add(itask)
                session.commit()

        if await is_cancelled(): return

        # 0.5. DATA ANALYZER — rich schema + distribution profiling (runs once, outside retry loop)
        print(f"  [Workflow] DataAnalyzer: profiling dataset schemas and distributions...", flush=True)
        from gads.agents.planner import FileMetadata as FM
        with Session(engine) as session:
            analyzer_task = Task(
                project_id=project_id,
                instruction_id=instruction_id,
                description="DataAnalyzer is profiling dataset schemas, value distributions, and cardinality...",
                assigned_to="DataAnalyzer",
                status="running",
                heartbeat=datetime.now()
            )
            session.add(analyzer_task)
            session.commit()
            session.refresh(analyzer_task)
            analyzer_task_id = analyzer_task.id
        da_span = trace.span("DataAnalyzer", metadata={"task_id": str(analyzer_task_id),
                                                       "deterministic": True})

        planner_files = []
        detected_schemas = {}
        PROFILABLE_EXTS = (".csv", ".parquet", ".xlsx", ".xls", ".json", ".txt", ".md", ".log")
        for f in data_files_meta:
            columns_dtypes = None
            if any(f["name"].endswith(ext) for ext in PROFILABLE_EXTS):
                columns_dtypes = await _probe_file_schema(executor, project_id, f["name"])
                if columns_dtypes and "error" not in columns_dtypes:
                    detected_schemas[f["name"]] = columns_dtypes
            planner_files.append(FM(name=f["name"], size_mb=f["size_mb"], columns_and_dtypes=columns_dtypes))

        if detected_schemas:
            executor.file_schemas = detected_schemas
            with Session(engine) as session:
                project = session.get(Project, project_id)
                if project:
                    # Copies: a JSON column mutated in place and assigned back is not
                    # seen as changed, so the profile was never saved.
                    state = dict(project.last_state_json or {})
                    schemas = dict(state.get("__schemas__") or {})
                    schemas.update(detected_schemas)
                    state["__schemas__"] = schemas
                    project.last_state_json = state
                    session.add(project)
                    session.commit()

        profile_lines = []
        for fname, profile in detected_schemas.items():
            if "schema" in profile:
                ncols = len(profile["schema"])
                nrows = profile.get("row_count", "?")
                nrows_str = f"{nrows:,}" if isinstance(nrows, int) else str(nrows)
                profile_lines.append(f"**{fname}**: {ncols} columns, {nrows_str} rows")
            else:
                profile_lines.append(f"**{fname}**: profiled ({profile.get('type', 'file')})")

        with Session(engine) as session:
            at = session.get(Task, analyzer_task_id)
            if at:
                at.status = "completed"
                at.result_json = {
                    "stdout": (
                        "**Data Profiles Generated:**\n" +
                        "\n".join(f"- {s}" for s in profile_lines)
                        if profile_lines else "No profilable files found in workspace."
                    )
                }
                session.add(at)
                session.commit()
        da_span.end(output={f: {"rows": p.get("row_count"), "columns": len(p.get("schema") or {})}
                            for f, p in detected_schemas.items()})

        if await is_cancelled(): return

        # 0.6. SPEC DRAFTING — generate or load structured workflow spec
        # Build files_with_schemas string for SpecDrafter
        files_schema_lines = []
        for f in planner_files:
            if f.columns_and_dtypes and f.columns_and_dtypes.get("schema"):
                cols = list(f.columns_and_dtypes["schema"].keys())
                files_schema_lines.append(f"'{f.name}' ({f.size_mb:.2f} MB) — columns: {cols}")
            else:
                files_schema_lines.append(f"'{f.name}' ({f.size_mb:.2f} MB)")
        files_schema_str = "\n".join(files_schema_lines) if files_schema_lines else "None"
        if earlier_stages_ctx:
            files_schema_str += "\n\n" + earlier_stages_ctx

        workflow_spec_path = Path(workspace_dir) / "workflow_spec.md"
        spec_hints: Dict[str, Any] = {}
        formalized_objective = objective  # default: use raw objective
        # A recipe_id read from workflow_spec.md is an explicit, launch-validated pin
        # and must override the Router's LLM match. A SpecDrafter-guessed recipe_id
        # (populated into spec_hints below) stays a soft fallback only.
        spec_pinned_recipe: Optional[str] = None

        if workflow_spec_path.exists():
            # Re-use existing spec (from-spec path or prior run)
            print(f"  [SpecDrafter] Found existing workflow_spec.md — loading.", flush=True)
            try:
                spec_content = workflow_spec_path.read_text(encoding="utf-8")
                yaml_data = {}
                if spec_content.startswith("---"):
                    parts = spec_content.split("---", 2)
                    if len(parts) >= 3:
                        yaml_data = yaml.safe_load(parts[1]) or {}
                        fo = spec_content.split("---", 2)[2].strip()
                        if fo:
                            formalized_objective = fo
                # Pull hints from YAML frontmatter
                for key in ("target_column", "feature_columns", "filters", "domain", "recipe_id", "save_model", "sample_rows", "taxonomy",
                            "target_classes"):
                    if key in yaml_data:
                        spec_hints[key] = yaml_data[key]
                spec_pinned_recipe = spec_hints.get("recipe_id")
            except Exception as e:
                print(f"  [SpecDrafter] Failed to parse workflow_spec.md: {e}. Using raw objective.", flush=True)
        else:
            # Run SpecDrafter to generate the spec
            spec_model_fallback = ["local_model"] if get_local_only() else ["claude-haiku-5.5"]
            spec_model = resolve_stage_model("SpecDrafter", hierarchy.get("T3", {}).get("models", spec_model_fallback)[0])
            available_recipe_ids = [r["id"] for r in registry.get_recipes_summary() if "id" in r]

            with Session(engine) as session:
                spec_task = Task(
                    project_id=project_id,
                    instruction_id=instruction_id,
                    description=f"SpecDrafter ({spec_model}) is formalizing the project specification...",
                    assigned_to="SpecDrafter",
                    status="running",
                    heartbeat=datetime.now()
                )
                session.add(spec_task)
                session.commit()
                session.refresh(spec_task)
                spec_task_id = spec_task.id

            spec_draft = None
            try:
                spec_span = trace.span(name="Spec Drafting", metadata={"task_id": str(spec_task_id)})
                trace_context.get().update({
                    "agent_name": "SpecDrafter",
                    "task_id": str(spec_task_id),
                    "parent_span_id": spec_span.id,
                    "stage": "Spec Drafting",
                    "attempt": None,
                    "escalation_count": None
                })

                spec_agent = SpecDrafterAgent(model=spec_model)
                spec_res = await asyncio.wait_for(
                    spec_agent.run(SpecDraftInput(
                        objective=objective,
                        files_with_schemas=files_schema_str,
                        available_recipe_ids=available_recipe_ids
                    )),
                    timeout=_fail_open_stage_timeout(spec_model)
                )
                spec_draft = spec_res.content
                spec_span.end(output=spec_draft.model_dump())

                formalized_objective = spec_draft.formalized_objective
                for key in ("target_column", "feature_columns", "filters", "domain", "recipe_id"):
                    val = getattr(spec_draft, key, None)
                    if val:
                        spec_hints[key] = val

                # Check if fast_mode is enabled for the project
                fast_mode = False
                with Session(engine) as session:
                    proj = session.get(Project, project_id)
                    if proj and proj.last_state_json:
                        fast_mode = proj.last_state_json.get("fast_mode", False)

                # Write workflow_spec.md to workspace
                frontmatter: Dict[str, Any] = {"name": spec_draft.name, "datasets": spec_draft.datasets}
                if fast_mode:
                    frontmatter["sample_rows"] = 50000
                    spec_hints["sample_rows"] = 50000
                if spec_draft.recipe_id:
                    frontmatter["recipe_id"] = spec_draft.recipe_id
                if spec_draft.target_column:
                    frontmatter["target_column"] = spec_draft.target_column
                if spec_draft.feature_columns:
                    frontmatter["feature_columns"] = spec_draft.feature_columns
                if spec_draft.filters:
                    frontmatter["filters"] = spec_draft.filters
                if spec_draft.domain:
                    frontmatter["domain"] = spec_draft.domain
                spec_md = f"---\n{yaml.dump(frontmatter, default_flow_style=False).strip()}\n---\n\n{formalized_objective}\n"
                workflow_spec_path.write_text(spec_md, encoding="utf-8")
                print(f"  [SpecDrafter] Wrote workflow_spec.md to workspace.", flush=True)

                with Session(engine) as session:
                    st = session.get(Task, spec_task_id)
                    if st:
                        st.status = "completed"
                        st.result_json = {
                            "stdout": f"**Formalized Objective:**\n{formalized_objective}\n\n**Hints:**\n{json.dumps(spec_hints, indent=2)}",
                            "model_used": spec_model,
                            "usage": usage_snapshot(spec_task.id),
                        }
                        session.add(st)
                        session.commit()

            except Exception as e:
                print(f"  [SpecDrafter] Failed: {e}. Writing minimal spec and continuing.", flush=True)
                # Fallback: write minimal spec so workflow_spec.md always exists
                minimal_spec = f"---\nname: \"{objective[:60]}\"\ndatasets: {json.dumps([f['name'] for f in data_files_meta])}\n---\n\n{objective}\n"
                try:
                    workflow_spec_path.write_text(minimal_spec, encoding="utf-8")
                except Exception:
                    pass
                with Session(engine) as session:
                    st = session.get(Task, spec_task_id)
                    if st:
                        st.status = "failed"
                        st.error = str(e)
                        session.add(st)
                        session.commit()

        print(f"  [SpecDrafter] Formalized objective: {formalized_objective[:80]}...", flush=True)

        # The user's decisions (approach_docs/045 §8) win over whatever the spec says, and are
        # written into this stage's spec so the record shows what the run was told.
        with Session(engine) as session:
            _p_dec = session.get(Project, project_id)
            _decisions = dict(((_p_dec.last_state_json or {}).get("decisions") or {}) if _p_dec else {})
        _decisions = {k: v for k, v in _decisions.items() if k in infeasibility.DECISION_KEYS}
        if _decisions:
            spec_hints.update(_decisions)
            try:
                _txt = workflow_spec_path.read_text(encoding="utf-8") if workflow_spec_path.exists() else ""
                _fm, _body = {}, _txt
                if _txt.startswith("---"):
                    _parts = _txt.split("---", 2)
                    if len(_parts) >= 3:
                        _fm, _body = (yaml.safe_load(_parts[1]) or {}), _parts[2]
                _fm.update(_decisions)
                workflow_spec_path.write_text(
                    "---\n" + yaml.safe_dump(_fm, sort_keys=False, allow_unicode=True) + "---\n"
                    + _body.lstrip("\n"), encoding="utf-8")
            except Exception as _de:
                print(f"  [SpecDrafter] could not record decisions in the spec: {_de}", flush=True)
            print(f"  [SpecDrafter] User decisions applied: {_decisions}", flush=True)

        # Get disable_recipes from project state
        disable_recipes = False
        with Session(engine) as session:
            p_state = session.get(Project, project_id)
            if p_state and p_state.last_state_json:
                disable_recipes = p_state.last_state_json.get("disable_recipes", False)

        # A pin is only honoured for data it was written for: if the spec's own taxonomy
        # declares a modality the pinned recipe does not cover, the pin is dropped and
        # the Router decides (as for an unpinned spec). Run d9cc90c3: a single-table
        # recipe pinned on `relational` data analysed one merged table and scored PASS.
        if spec_pinned_recipe and not disable_recipes:
            _pinned_chk = registry.get_recipe(spec_pinned_recipe)
            _spec_tax = spec_hints.get("taxonomy") if isinstance(spec_hints.get("taxonomy"), dict) else {}
            _conf = (registry.label_conflicts(_pinned_chk, data_modality=_spec_tax.get("modality"))
                     if _pinned_chk else [])
            if _conf:
                print(f"  [Router] Ignoring spec pin '{spec_pinned_recipe}': {'; '.join(_conf)}. "
                      f"Routing normally.", flush=True)
                spec_pinned_recipe = None
                spec_hints.pop("recipe_id", None)

        # 1. ROUTING (Resilient & Resourced)
        router_fallback =["local_model"] if get_local_only() else ["gemini-3.5-flash-lite"]
        router_model = resolve_stage_model("Router", hierarchy.get("T3", {}).get("models", router_fallback)[0])

        intent = None
        knowledge_report = None
        # True when `intent` was built from a spec pin: its task_type is then only the pinned
        # recipe's FIRST label, not a judgment about this data (_run_task_type).
        _intent_from_pin = False
        # recipe_tier: "deterministic" (compile the DAG, Planner LLM skipped) |
        # "advisory" (recipe matched but below confidence threshold — Planner LLM runs,
        # sees the recipe as reference context) | "none" (no recipe at all).
        recipe_id = None
        recipe = None
        recipe_tier = "none"
        # Why this recipe, for the reader (dashboard, report, stage record, Run Trace).
        recipe_choice: Dict[str, Any] = {}

        # DETERMINISTIC ROUTING: when the spec pins a valid recipe, the Router LLM
        # call is redundant — the pin overrides its match anyway (see the HARD PIN
        # block below). On local models that call is also the workflow's most
        # fragile stage: unbounded `reasoning` rambling hits max_tokens, the JSON
        # never closes, and with no T4 escalation target the whole run halts.
        # Derive the intent from the recipe's own routing metadata instead.
        if not disable_recipes and spec_pinned_recipe:
            pinned = registry.get_recipe(spec_pinned_recipe)
            if pinned:
                def _first(v: Any, default: str) -> str:
                    if isinstance(v, list):
                        return str(v[0]) if v else default
                    return str(v) if v else default
                aw = pinned.applies_when or {}
                # Canonicalize so a pinned run carries the same controlled-vocabulary
                # labels a routed one would: recipes declare aliases ("cox_regression"),
                # and everything downstream — taxonomy tagging, the SampleBudget
                # threshold, the dial ledger — reads these labels.
                from gads.core import taxonomy as _tx_pin
                _pin_task = _first(aw.get("task_type"), "unknown")
                _pin_mod = _first(aw.get("data_modality"), "tabular")
                _intent_from_pin = len(aw.get("task_type") or []) > 1 if isinstance(
                    aw.get("task_type"), list) else False
                intent = RouterOutput(
                    task_type=_tx_pin.canonical_task(_pin_task) or "unknown",
                    data_modality=_tx_pin.canonical_modality(_pin_mod) or "tabular",
                    matched_recipe_id=pinned.id,
                    confidence=1.0,
                    reasoning=f"Deterministic route: spec pins recipe '{pinned.id}'. Router LLM call skipped."
                )
                recipe_choice = {"recipe_id": pinned.id, "rule": "named by the project's spec (pin)",
                                 "reasoning": "The spec names this recipe, so it was used without a Router call.",
                                 "candidates": [{"id": pinned.id, "complexity": pinned.complexity}]}
                pinned = _follow_earlier_stages(pinned)
                knowledge_report = ReconciliationReport(
                    recipe_id=pinned.id,
                    rationale=pinned.rationale,
                    recommended_dag_nodes=[node.dict() for node in pinned.dag],
                    invariants=pinned.invariants,
                    skippable_nodes=[],
                    schema_warnings=[]
                )
                recipe = pinned
                recipe_id = pinned.id
                recipe_tier = "deterministic"
                trace_context.get().update({"recipe_id": pinned.id})
                print(f"  [Router] Spec pins recipe '{pinned.id}' — deterministic route, LLM call skipped.", flush=True)
                with Session(engine) as session:
                    route_task = Task(
                        project_id=project_id,
                        instruction_id=instruction_id,
                        description="Architect (deterministic) routed via spec-pinned recipe — no LLM call needed.",
                        assigned_to="Router",
                        status="completed",
                        heartbeat=datetime.now(),
                        result_json={
                            "stdout": (
                                f"**Deterministic Routing (spec pin):**\n"
                                f"- Task Type: `{intent.task_type}`\n- Modality: `{intent.data_modality}`\n"
                                f"- Recipe: `{pinned.id}`\n\n--- KNOWLEDGE BASE ---\n"
                                f"Applied SOP: {pinned.id}\nRationale: {pinned.rationale}"
                            ),
                            "model_used": "none (deterministic)"
                        }
                    )
                    session.add(route_task)
                    session.commit()
                    trace.span("Architect Routing (deterministic: spec pin)",
                               metadata={"task_id": str(route_task.id), "deterministic": True,
                                         "recipe_id": pinned.id}).end(
                        output={"task_type": intent.task_type, "data_modality": intent.data_modality,
                                "recipe_id": pinned.id})

        _tried_router_model: set = set()  # models that already failed here (no ping-pong)
        while intent is None:
            with Session(engine) as session:
                route_task = Task(
                    project_id=project_id,
                    instruction_id=instruction_id,
                    description=f"Architect ({router_model}) is classifying intent and consulting knowledge base...",
                    assigned_to="Router",
                    status="running",
                    heartbeat=datetime.now()
                )
                session.add(route_task)
                session.commit()
                session.refresh(route_task)

                # Create a Span for the Architect
                span = trace.span(name="Architect Routing", metadata={"task_id": str(route_task.id)})
                trace_context.get().update({
                    "agent_name": "Router",
                    "task_id": str(route_task.id),
                    "parent_span_id": span.id,
                    "stage": "Architect Routing",
                    "attempt": None,
                    "escalation_count": None
                })

                rid_str = str(route_task.id)
                LIVE_STREAMS[rid_str] = {"reasoning": "", "stdout": ""}
                async def stream_router_callback(token: str):
                    LIVE_STREAMS[rid_str]["reasoning"] += token

                try:
                    router = DataScienceRouter(model=router_model)
                    router_res = await router.run(RouterInput(
                        objective=formalized_objective,
                        instruction=objective,
                        available_recipes=registry.get_recipes_summary()
                    ), stream_callback=stream_router_callback)
                    intent = router_res.content
                    span.end(output=intent.model_dump())

                    # Structural evidence beats the model's modality label: files that
                    # share a key but otherwise differ are related tables (run 6ed4f55a:
                    # a local Router called users/events/subscriptions `tabular`).
                    try:
                        _colsets = {f.name: list((f.columns_and_dtypes or {}).get("schema", {}).keys())
                                    for f in planner_files}
                        if (intent and str(intent.data_modality or "").lower() != "relational"
                                and registry.data_looks_relational(_colsets)):
                            print(f"  [Router] Data files share keys but differ in columns — "
                                  f"modality '{intent.data_modality}' -> 'relational'.", flush=True)
                            intent.data_modality = "relational"
                    except Exception as _e_rel:
                        print(f"  [Router] Structural modality check skipped: {_e_rel}", flush=True)

                    # Inline Knowledge Retrieval — prefer Router match, fall back to SpecDrafter hint
                    if disable_recipes:
                        recipe_id = None
                        recipe = None
                        if intent:
                            intent.matched_recipe_id = None
                    else:
                        recipe_id = intent.matched_recipe_id
                        recipe = registry.get_recipe(recipe_id) if recipe_id else None
                        # The Router's own match must cover its (possibly corrected) labels.
                        _router_match_dropped = False
                        _rm_conf = registry.label_conflicts(recipe, intent.task_type,
                                                            intent.data_modality) if recipe else []
                        if _rm_conf:
                            print(f"  [Router] Dropping Router match '{recipe_id}': "
                                  f"{'; '.join(_rm_conf)}.", flush=True)
                            recipe, recipe_id = None, None
                            intent.matched_recipe_id = None
                            _router_match_dropped = True
                        # An explicit override (spec pin, or the SpecDrafter's hint when the
                        # Router found nothing) always compiles deterministically regardless
                        # of the Router's own confidence — it wasn't the Router's choice to
                        # begin with, so its confidence score doesn't describe this recipe.
                        pin_forced = False
                        # HARD PIN: a recipe declared in the spec file wins over the
                        # Router's LLM classification. Without this, a Router mismatch
                        # is fatal — the deterministic compiler replaces the Planner's tasks
                        # with the wrong recipe's DAG on every replan attempt, so
                        # PlanCritique rejects identically until the workflow halts.
                        if spec_pinned_recipe:
                            pinned = registry.get_recipe(spec_pinned_recipe)
                            if pinned and pinned.id != recipe_id:
                                print(
                                    f"  [Router] Spec pins recipe '{pinned.id}' — overriding "
                                    f"Router match '{recipe_id or 'None'}'.",
                                    flush=True
                                )
                                recipe_id = pinned.id
                                recipe = pinned
                                intent.matched_recipe_id = pinned.id
                                pin_forced = True
                        if not recipe and spec_hints.get("recipe_id"):
                            recipe_id = spec_hints.get("recipe_id")
                            recipe = registry.get_recipe(recipe_id) if recipe_id else None
                            # The SpecDrafter picked this id from a bare list, without the
                            # recipes' routing metadata. Compile it only if it covers what
                            # the Router classified; otherwise take the coverage oracle's
                            # head (if any) instead of a recipe built for other data.
                            _hint_conf = (registry.label_conflicts(recipe, intent.task_type,
                                                                   intent.data_modality)
                                          if recipe and intent else [])
                            if _hint_conf:
                                _alt = registry.find_matches(
                                    {"task_type": intent.task_type,
                                     "data_modality": intent.data_modality},
                                    formalized_objective)
                                print(f"  [Router] Ignoring SpecDrafter hint '{recipe_id}': "
                                      f"{'; '.join(_hint_conf)}. Oracle match: "
                                      f"{_alt[0].id if _alt else 'none'}.", flush=True)
                                recipe = _alt[0] if _alt else None
                                recipe_id = recipe.id if recipe else None
                            pin_forced = recipe is not None
                        if not recipe and _router_match_dropped:
                            _alt = registry.find_matches(
                                {"task_type": intent.task_type, "data_modality": intent.data_modality},
                                formalized_objective)
                            if _alt:
                                recipe, recipe_id = _alt[0], _alt[0].id
                                pin_forced = True
                                print(f"  [Router] Oracle match for the corrected labels: {recipe_id}.",
                                      flush=True)

                        # MOST BASIC FIRST (approach_docs/042): among the recipes the Router
                        # says satisfy the objective, a later stage prefers one that follows an
                        # earlier stage's output, then the most basic. The model judges what
                        # satisfies the objective; this rule picks among those.
                        if recipe is not None and not pin_forced:
                            try:
                                from gads.core.knowledge import choose_recipe
                                _cands = [recipe] + [registry.get_recipe(i) for i in
                                                     (intent.satisfying_recipe_ids or [])]
                                _cands = [c for c in _cands if c is not None
                                          and not registry.is_pin_only(c.applies_when)
                                          and not registry.label_conflicts(c, intent.task_type,
                                                                           intent.data_modality)]
                                _avail = (_stages.available_kinds(workspace_dir, stage_no)
                                          if stage_no > 1 else {})
                                _pick = choose_recipe(_cands, recipe.id, _avail)
                                if _pick["chosen"] is not None and _pick["chosen"].id != recipe.id:
                                    print(f"  [Router] Choosing '{_pick['chosen'].id}' over the Router's "
                                          f"'{recipe.id}': {_pick['rule']}.", flush=True)
                                    recipe, recipe_id = _pick["chosen"], _pick["chosen"].id
                                    intent.matched_recipe_id = recipe_id
                                recipe_choice = {"recipe_id": recipe_id, "rule": _pick["rule"],
                                                 "router_choice": _pick["candidates"][0]["id"] if _pick["candidates"] else None,
                                                 "reasoning": intent.reasoning,
                                                 "candidates": _pick["candidates"]}
                            except Exception as _ce:
                                print(f"  [Router] recipe choice rule skipped: {_ce}", flush=True)
                        if recipe is not None and not recipe_choice:
                            recipe_choice = {"recipe_id": recipe.id,
                                             "rule": ("named by the project's spec (pin)" if spec_pinned_recipe
                                                      else "fallback after the Router's match did not fit"),
                                             "reasoning": intent.reasoning,
                                             "candidates": [{"id": recipe.id, "complexity": recipe.complexity}]}

                        if recipe is None:
                            recipe_tier = "none"
                        elif pin_forced:
                            recipe_tier = "deterministic"
                        else:
                            recipe_tier = (
                                "deterministic"
                                if intent.confidence >= get_recipe_confidence_threshold()
                                else "advisory"
                            )

                    recipe_info = "No specific recipe found. Proceeding with general data science reasoning."
                    if disable_recipes:
                        recipe_info = "Recipe search disabled by user configuration. Proceeding with general data science reasoning."

                    if recipe:
                        recipe = _follow_earlier_stages(recipe)
                        knowledge_report = ReconciliationReport(
                            recipe_id=recipe.id,
                            rationale=recipe.rationale,
                            recommended_dag_nodes=[node.dict() for node in recipe.dag],
                            invariants=recipe.invariants,
                            skippable_nodes=[],
                            schema_warnings=[],
                            advisory=(recipe_tier == "advisory"),
                        )
                        if recipe_tier == "advisory":
                            recipe_info = (
                                f"Advisory SOP (weak match, confidence {intent.confidence:.2f} < "
                                f"{get_recipe_confidence_threshold():.2f}): {recipe.id}\n"
                                f"Rationale: {recipe.rationale}\n"
                                f"Passed to the Planner as reference context, not a required DAG."
                            )
                        else:
                            recipe_info = f"Applied SOP: {recipe.id}\nRationale: {recipe.rationale}"
                        trace_context.get().update({"recipe_id": recipe.id})

                    route_task.status = "completed"
                    _choice_md = ""
                    if recipe_choice:
                        _others = [c["id"] for c in recipe_choice.get("candidates", []) if c["id"] != recipe_choice.get("recipe_id")]
                        _choice_md = (f"**Recipe choice:** `{recipe_choice.get('recipe_id')}` ({recipe_choice.get('rule')})"
                                      + (f"; also satisfying: {', '.join(f'`{o}`' for o in _others)}" if _others else "")
                                      + "\n\n")
                    route_task.result_json = {
                        "recipe_choice": recipe_choice or None,
                        "stdout": f"{_choice_md}**Decision Reasoning:**\n{intent.reasoning}\n\n**Intent Classification:**\n- Task Type: `{intent.task_type}`\n- Modality: `{intent.data_modality}`\n- Confidence: `{intent.confidence}`\n- Matched Recipe: `{intent.matched_recipe_id or 'None'}`\n\n--- KNOWLEDGE BASE ---\n{recipe_info}",
                        "model_used": router_model,
                        "usage": usage_snapshot(route_task.id),
                    }
                    session.add(route_task)
                    session.commit()
                    if rid_str in LIVE_STREAMS: del LIVE_STREAMS[rid_str]
                    break # Success
                except Exception as e:
                    print(f"  [Router] Call failed: {e}. Attempting escalation...", flush=True)
                    span.end(output={"error": str(e)})
                    if rid_str in LIVE_STREAMS: del LIVE_STREAMS[rid_str]
                    
                    _tried_router_model.add(router_model)
                    next_model = get_next_model_dynamic(router_model, hierarchy, exclude=_tried_router_model)

                    if next_model and next_model != router_model:
                        route_task.status = "failed"
                        route_task.error = f"Service unavailable, retrying with {next_model}: {str(e)}"
                        session.add(route_task)
                        session.commit()
                        router_model = next_model
                        continue
                    else:
                        raise e

        # ——— ROUTING DECISION RECORD (approach_docs/024) ———————————————————————————
        # The deterministic oracle answers what the LLM's choice cannot: given these labels,
        # did a covering recipe EXIST? That is what separates a genuine coverage gap from a
        # selection error, and it costs no LLM call.
        try:
            with Session(engine) as _rsession:
                _rproj = _rsession.get(Project, project_id)
                _routing_spec_name = ((_rproj.last_state_json or {}).get("spec_filename")
                                      if _rproj else None)
            _oracle = registry.find_matches(
                {"task_type": getattr(intent, "task_type", None),
                 "data_modality": getattr(intent, "data_modality", None)},
                objective=(formalized_objective or objective or ""),
            ) if intent else []
            _verdict = registry.classify_routing(recipe_id, _oracle)
            append_routing_ledger({
                "project_id": str(project_id),
                "spec": _routing_spec_name,
                "objective": (formalized_objective or objective or "")[:400],
                "task_type": getattr(intent, "task_type", None),
                "data_modality": getattr(intent, "data_modality", None),
                "confidence": getattr(intent, "confidence", None),
                "reasoning": (getattr(intent, "reasoning", None) or "")[:400],
                "chosen_recipe": recipe_id,
                "router_satisfying": list(getattr(intent, "satisfying_recipe_ids", None) or []),
                "choice_rule": (recipe_choice or {}).get("rule"),
                "oracle_candidates": [r.id for r in _oracle],
                "verdict": _verdict,
                # A spec pin overrides the Router, so the verdict describes the PIN, not the
                # Router's own judgement — recorded so eval can exclude these.
                "spec_pinned": bool(spec_pinned_recipe),
                "disable_recipes": bool(disable_recipes),
                "router_model": router_model,
            })
        except Exception as _re:
            print(f"  [Routing] Warning: decision record failed: {_re}", flush=True)

        print(f"  [Router] Intent: {intent.task_type} (Recipe: {intent.matched_recipe_id})", flush=True)
        if recipe_choice:
            try:
                with Session(engine) as session:
                    _p = session.get(Project, project_id)
                    if _p is not None:
                        _st = dict(_p.last_state_json or {})
                        _st["recipe_choice"] = recipe_choice
                        _p.last_state_json = _st
                        session.add(_p)
                        session.commit()
                if instruction_id:
                    _stages.update_record(workspace_dir, instruction_id, recipe_choice=recipe_choice)
            except Exception as _pe:
                print(f"  [Router] could not record the recipe choice: {_pe}", flush=True)

        if await is_cancelled(): return

        # --- RUN TAXONOMY (approach_docs/018) — classify EVERY run, ad-hoc included ---
        # Spec-launched runs carry a `taxonomy:` block; ad-hoc runs are classified
        # deterministically from the Router's task_type/data_modality + domain hint.
        # Persisted on the project so any run has a viewable classification.
        try:
            from gads.core import taxonomy as _tx
            _existing = spec_hints.get("taxonomy")
            run_tax = _tx.derive_run_taxonomy(
                existing=_existing if isinstance(_existing, dict) else None,
                task_type=intent.task_type,
                data_modality=intent.data_modality,
                domain_text=spec_hints.get("domain"),
            )
            with Session(engine) as session:
                proj = session.get(Project, project_id)
                if proj:
                    st = dict(proj.last_state_json or {})
                    st["taxonomy"] = run_tax["taxonomy"]
                    st["taxonomy_source"] = run_tax["source"]
                    proj.last_state_json = st
                    session.add(proj)
                    session.commit()
            # Tag the generated spec file too, so the ad-hoc spec is itself classified.
            try:
                if workflow_spec_path.exists():
                    _txt = workflow_spec_path.read_text(encoding="utf-8")
                    _new = _tx.inject_into_frontmatter(_txt, run_tax["taxonomy"])
                    if _new != _txt:
                        workflow_spec_path.write_text(_new, encoding="utf-8")
            except Exception as _e:
                print(f"  [taxonomy] could not tag workflow_spec.md: {_e}", flush=True)
            _t = run_tax["taxonomy"]
            print(f"  [taxonomy] run classified: {_t.get('intent')} / {_t.get('task')} / "
                  f"{_t.get('domain')} (source={run_tax['source']})", flush=True)
            for _w in run_tax["warnings"]:
                print(f"  [taxonomy] warning: {_w}", flush=True)
        except Exception as _e:
            print(f"  [taxonomy] run classification skipped: {_e}", flush=True)

        # --- SAMPLE BUDGET ADVISOR (deterministic, no LLM) ---
        # Checks dataset row count against task type and injects a sampling hint into
        # spec_hints so the Planner includes subsampling in its first task description.
        # Threshold: 50K rows for ML training recipes; 200K for lighter analysis.
        # Override: spec frontmatter `sample_rows: N` always takes precedence.
        # Which tasks count as "training" is declared in taxonomy.yaml
        # (`training_task_families`) and resolved canonically, so a label the old
        # hardcoded set never listed — survival, ranking, recommendation — no longer
        # falls through to the looser analysis budget.
        _SAMPLE_THRESHOLD_TRAINING = 50_000
        _SAMPLE_THRESHOLD_ANALYSIS = 200_000

        if "sample_rows" not in spec_hints:
            max_rows = 0
            for f in planner_files:
                rc = (f.columns_and_dtypes or {}).get("row_count", 0) or 0
                max_rows = max(max_rows, rc)

            if max_rows > 0:
                from gads.core import taxonomy as _tx_budget
                is_training = _tx_budget.is_training_task(intent.task_type)
                threshold = _SAMPLE_THRESHOLD_TRAINING if is_training else _SAMPLE_THRESHOLD_ANALYSIS
                if max_rows > threshold:
                    spec_hints["sample_rows"] = threshold
                    print(
                        f"  [SampleBudget] Dataset has {max_rows:,} rows "
                        f"(task_type={intent.task_type}, threshold={threshold:,}). "
                        f"Injecting sample_rows={threshold} hint for Planner.",
                        flush=True
                    )
                    
                    # Create DataSampler task in DB
                    with Session(engine) as session:
                        sampler_task = Task(
                            project_id=project_id,
                            instruction_id=instruction_id,
                            description=f"DataSampler: Auto-sampling large dataset to prevent timeout ({threshold:,} rows cap)",
                            assigned_to="DataSampler",
                            status="completed",
                            result_json={
                                "stdout": f"[SampleBudget] Dataset has {max_rows:,} rows, exceeding the threshold of {threshold:,} rows for {intent.task_type}.\nAuto-injected sample_rows={threshold} constraint to prevent sandbox timeouts."
                            },
                            heartbeat=datetime.now()
                        )
                        session.add(sampler_task)
                        session.commit()
                        trace.span("DataSampler", metadata={"task_id": str(sampler_task.id), "deterministic": True,
                                                            "sample_rows": threshold, "source": "auto"}).end()
        else:
            # sample_rows is already present (e.g. set via fast_mode or explicitly in spec)
            with Session(engine) as session:
                existing_sampler = session.exec(select(Task).where(Task.project_id == project_id, _wf_scope, Task.assigned_to == "DataSampler")).first()
                if not existing_sampler:
                    val = spec_hints["sample_rows"]
                    sampler_task = Task(
                        project_id=project_id,
                        instruction_id=instruction_id,
                        description=f"DataSampler: Applying row limit ({val:,} rows cap)",
                        assigned_to="DataSampler",
                        status="completed",
                        result_json={
                            "stdout": f"[SampleBudget] Applying sample_rows={val} constraint from spec frontmatter / Fast Mode."
                        },
                        heartbeat=datetime.now()
                    )
                    session.add(sampler_task)
                    session.commit()
                    trace.span("DataSampler", metadata={"task_id": str(sampler_task.id), "deterministic": True,
                                                        "sample_rows": val, "source": "spec"}).end()

        # --- MAIN WORKFLOW LOOP (Planning -> Execution -> Synthesis -> Critique) ---
        MAX_WORKFLOW_ATTEMPTS = 3
        workflow_attempt = 0
        critique_feedback = None
        # Targeted rerun (core/targeted_rerun.py): set by a completeness gap on a recipe plan,
        # read by the resume path of the attempt it names.
        rerun_plan: Dict[str, Any] = {}
        compiled_dag: Dict[str, Dict[str, Any]] = {}
        final_synth = None
        synthesis_failed = None   # set when no model could write the narrative
        redundant_plots = []
        task_ids = []
        workflow_succeeded = False
        # The attempt that reached synthesis still had failed/never-run tasks (only possible on
        # the last attempt). Keys the pending cleanup, now that an honest report on a failed run
        # can be approved (approach_docs/040).
        final_exec_failed = False
        critique = None  # final Critique verdict; None if the run never reached it
        dial_info = None  # delegation-dial rung info (approach_docs/013), set per plan
        # Set when a step found the request infeasible on this data (approach_docs/045): the
        # run stops without a replan and the report states why (core/infeasibility.py).
        run_infeasible = None

        while workflow_attempt < MAX_WORKFLOW_ATTEMPTS:
            workflow_attempt += 1
            print(f"\n  [Workflow] Starting attempt {workflow_attempt}/{MAX_WORKFLOW_ATTEMPTS}...", flush=True)
            
            if await is_cancelled(): return

            # 3. PLANNING (Resilient Decomposition)
            planner_fallback = ["local_model"] if get_local_only() else ["gemini-4-hydrogen"]
            planner_model = resolve_stage_model("Planner", hierarchy.get("T2", {}).get("models", planner_fallback)[0])
            # planner_files and spec_hints are pre-computed above (outside this retry loop)

            planner_res = None
            plan_is_deterministic = False

            # --- RECIPE PLAN COMPILER (deterministic, no LLM) ---
            # When a recipe is matched, the plan IS the recipe DAG: the Recipe
            # Enforcer used to discard the Planner's LLM output and rebuild it
            # from the recipe anyway. On local models that LLM call is worse
            # than wasted — the model transcribes the recipe intents until it
            # hits max_tokens and the truncated JSON halts the workflow.
            # Compile the plan directly from the DAG nodes instead, and skip
            # PlanCritique below (auditing a deterministic plan can only reject
            # into a replan that recompiles the identical plan).
            if recipe_tier == "deterministic" and knowledge_report and knowledge_report.recommended_dag_nodes:
                enforced_steps = []
                # Dashboard skeleton: the recipe DAG *is* the report structure (one section
                # per node, in order). Captured here, at compile time, and persisted on the
                # Planner task so a later rebuild reproduces the sections of the run as it
                # was compiled rather than of the recipe as it stands today.
                recipe_sections = []
                # Recipe invariants are global failure-mode guardrails; append a
                # compact block to every task so each Coder call carries them.
                invariants_block = ""
                if knowledge_report.invariants:
                    inv_lines = "\n".join(f"- {inv}" for inv in knowledge_report.invariants)
                    invariants_block = (
                        "\n\n[RECIPE INVARIANTS — these rules are MANDATORY for every step:\n"
                        + inv_lines + "\n]"
                    )
                compiled_dag = {}
                for idx, node in enumerate(knowledge_report.recommended_dag_nodes):
                    tier = node.get("worker_tier", "T2")
                    model_id = resolve_stage_model("Coder", (
                        hierarchy.get(tier, hierarchy.get("T2", {}))
                        .get("models", ["local_model"])[0]
                    ))
                    # Simplified chart mode (approach_docs/046): a step that declares the
                    # chart it draws binds the chart's data instead, when the model that
                    # runs it gets simplified charts (auto: local_model).
                    if node.get("figure") and resolve_chart_mode(model_id) == "simplified":
                        try:
                            node = simplified_figure_node(node)
                            print(f"  [RecipeCompiler] '{node.get('id')}': simplified chart "
                                  f"({node['figure']['kind']} -> `{node['figure']['data']}`).", flush=True)
                        except ValueError as _fe:
                            print(f"  [RecipeCompiler] '{node.get('id')}': {_fe}; drawing as usual.", flush=True)

                    compiled_dag.update(_targeted_rerun.dag_view([node]))
                    postcondition: Dict[str, Any] = {"output_type": "value"}
                    if node.get("required_metrics"):
                        postcondition["required_metrics"] = node["required_metrics"]
                    if node.get("produces"):
                        postcondition["required_variables"] = node["produces"]
                    # Native safety net for the local retry-exhaustion fallback (approach_docs/019).
                    if node.get("fallback_native"):
                        postcondition["fallback_native"] = node["fallback_native"]
                    if node.get("fallback_call"):
                        postcondition["fallback_call"] = node["fallback_call"]
                    # Links the Task row back to its recipe node so the dashboard can be
                    # composed from the DAG. Deliberately a bare id: the contract is
                    # JSON-dumped into the Coder prompt, so anything longer would be
                    # context spent to say what the description already says.
                    postcondition["recipe_node_id"] = node.get("id")
                    if node.get("model_required"):
                        postcondition["model_required"] = True
                    if node.get("chart_mode") == "simplified":
                        postcondition["figure"] = {k: node["figure"][k] for k in ("kind", "data", "covers")
                                                   if node["figure"].get(k)}

                    recipe_sections.append({
                        "id": node.get("id"),
                        "title": (node.get("report") or {}).get("title"),
                        "intent": (node.get("intent") or "").strip(),
                        "produces": node.get("produces") or [],
                        "report": node.get("report") or {},
                        **({"chart_mode": "simplified", "figure_kind": node["figure"]["kind"]}
                           if node.get("chart_mode") == "simplified" else {}),
                    })

                    description = node.get("intent", node.get("id", "")).strip()
                    if idx == 0:
                        hint_lines = []
                        # Recipe intents routinely reference "the objective" (e.g. the causal
                        # recipe derives treatment/outcome from it), but the Coder only ever
                        # sees the task description — so the objective must ride along here.
                        if formalized_objective:
                            hint_lines.append(f"OBJECTIVE: {formalized_objective[:600]}")
                        if spec_hints.get("target_column"):
                            hint_lines.append(f"Target column: `{spec_hints['target_column']}`.")
                        if spec_hints.get("sample_rows"):
                            n = spec_hints["sample_rows"]
                            # Collaborative filtering must NOT be randomly row-capped: an
                            # interaction log is long-tailed, so a random subset shares almost
                            # no users/items and the k-core filter downstream collapses the
                            # matrix (see #22). Express the same budget as dense-core sampling.
                            _dag_text = " ".join(
                                str(x.get("intent", "")) for x in
                                (knowledge_report.recommended_dag_nodes or [])
                            )
                            _is_cf = ("gads_build_interaction_matrix" in _dag_text
                                      or "recommendation" in str(knowledge_report.recipe_id or "")
                                      or "collaborative" in str(knowledge_report.recipe_id or ""))
                            if _is_cf:
                                hint_lines.append(
                                    f"SAMPLING CONSTRAINT: cap the data at {n:,} interactions by "
                                    f"passing `max_rows={n}` to gads_build_interaction_matrix "
                                    f"(dense-core sampling). Do NOT call `df.sample(...)` — "
                                    f"randomly subsetting an interaction log destroys the "
                                    f"co-occurrence structure and collapses the matrix."
                                )
                            else:
                                hint_lines.append(
                                    f"SAMPLING CONSTRAINT: immediately after loading, apply "
                                    f"`df = df.sample({n}, random_state=42).reset_index(drop=True)` "
                                    f"to cap the dataset at {n:,} rows."
                                )
                        if hint_lines:
                            description += "\n\n[SPEC HINTS: " + " ".join(hint_lines) + "]"

                    if invariants_block:
                        description += invariants_block

                    # Prefer skills the recipe node explicitly declares; only fall back
                    # to discovery (keyword + semantic) when the node names none, so
                    # curated recipes keep byte-stable prompts.
                    #
                    # An explicitly EMPTY list means "no curated skill" and suppresses
                    # discovery — distinct from the key being absent. Discovery cannot
                    # tell which library a node is meant to use (it matches on the task
                    # description, which is library-agnostic), so on a node pinned to a
                    # specific API it injects whatever is semantically nearest: the
                    # statsmodels/sklearn causal recipes were both handed the DoWhy and
                    # EconML skills, contradicting their own intent. It also silently
                    # lifts a D3 node's effective rung, since D3 is defined as
                    # "no curated skill" (approach_docs/014).
                    declared = node.get("attached_skills")
                    node_skills = [s for s in (declared or []) if s in registry.skills]
                    if node_skills:
                        attached = list(node_skills)
                    elif isinstance(declared, list) and not declared:
                        attached = []
                    else:
                        matches = registry.find_skills_combined(description)
                        attached = [s.id for s, _src, _score in matches]
                        if matches:
                            print(
                                "  [RecipeCompiler] discovered skills for "
                                f"'{node.get('id')}': "
                                + ", ".join(f"{s.id}({src}:{score:.2f})" for s, src, score in matches),
                                flush=True
                            )
                    # sandbox_environment is force-loaded at the executor.

                    enforced_steps.append(PlannerTask(
                        description=description,
                        assigned_to=model_id,
                        postcondition=postcondition,
                        attached_skills=attached
                    ))

                planner_res = AgentResponse(
                    content=PlannerOutput(steps=enforced_steps),
                    model_used="none (deterministic)"
                )
                plan_is_deterministic = True
                print(
                    f"  [RecipeCompiler] Compiled {len(enforced_steps)} tasks directly from "
                    f"recipe DAG '{knowledge_report.recipe_id}' — Planner LLM call skipped.",
                    flush=True
                )
                with Session(engine) as session:
                    plan_task = Task(
                        project_id=project_id,
                        instruction_id=instruction_id,
                        description=f"Planner (deterministic): plan compiled from recipe '{knowledge_report.recipe_id}' (Attempt {workflow_attempt}).",
                        assigned_to="Planner",
                        status="completed",
                        heartbeat=datetime.now(),
                        result_json={
                            "stdout": f"Compiled {len(enforced_steps)} tasks from recipe DAG `{knowledge_report.recipe_id}` — no LLM call needed.",
                            "model_used": "none (deterministic)",
                            "recipe_id": knowledge_report.recipe_id,
                            "recipe_sections": recipe_sections,
                        }
                    )
                    session.add(plan_task)
                    session.commit()
                    trace.span(f"Project Planning (deterministic: recipe compile, Attempt {workflow_attempt})",
                               metadata={"task_id": str(plan_task.id), "deterministic": True,
                                         "recipe_id": knowledge_report.recipe_id}).end(
                        output={"nodes": [st.description[:80] for st in enforced_steps]})
            elif recipe_tier == "advisory" and knowledge_report:
                print(
                    f"  [Router] Recipe '{knowledge_report.recipe_id}' matched at confidence "
                    f"{intent.confidence:.2f} (< threshold {get_recipe_confidence_threshold():.2f}) "
                    f"— passing as advisory context, Planner drafts freely.",
                    flush=True
                )

            _tried_planner_model: set = set()  # models that already failed here (no ping-pong)
            while planner_res is None:
                # Create a Task for the Planner to show in the UI
                with Session(engine) as session:
                    plan_task = Task(
                        project_id=project_id,
                        instruction_id=instruction_id,
                        description=f"Planner ({planner_model}) is decomposing objective into discrete tasks (Attempt {workflow_attempt})...",
                        assigned_to="Planner",
                        status="running",
                        heartbeat=datetime.now()
                    )
                    session.add(plan_task)
                    session.commit()
                    session.refresh(plan_task)

                    pid_str = str(plan_task.id)
                    LIVE_STREAMS[pid_str] = {"reasoning": "", "stdout": ""}
                    async def stream_planner_callback(token: str):
                        LIVE_STREAMS[pid_str]["reasoning"] += token

                    span = trace.span(name=f"Project Planning (Attempt {workflow_attempt})", metadata={"task_id": pid_str})
                    trace_context.get().update({
                        "agent_name": "Planner",
                        "task_id": pid_str,
                        "parent_span_id": span.id,
                        "stage": "Project Planning",
                        "attempt": workflow_attempt,
                        "escalation_count": None
                    })

                    try:
                        planner = DataSciencePlanner(model=planner_model)
                        planner_res = await planner.run(PlannerInput(
                            objective=(formalized_objective + ("\n\n" + earlier_stages_ctx
                                                               if earlier_stages_ctx else "")),
                            available_models_hierarchy=hierarchy,
                            available_files=planner_files,
                            knowledge_report=knowledge_report,
                            available_skills=registry.get_skills_summary(),
                            critique_feedback=critique_feedback,
                            # `taxonomy` is classification METADATA (routing eval, coverage,
                            # dataset splits), not a hint. Passing it leaked the method family
                            # into D0 specs that exist to withhold methodology, e.g.
                            # `task: causal.iv_panel` names the design to use.
                            user_hints={k: v for k, v in spec_hints.items()
                                        if k not in ("save_model", "taxonomy")} or None
                        ), stream_callback=stream_planner_callback)
                        span.end(output=planner_res.content.model_dump())
                        # NOTE: a HIGH-confidence recipe match never reaches this LLM path —
                        # it is compiled deterministically above (RECIPE PLAN COMPILER). A
                        # LOW-confidence match (recipe_tier == "advisory") does reach here,
                        # with `knowledge_report` passed as reference context the Planner
                        # may adapt or diverge from rather than a DAG to compile verbatim.

                        plan_task.status = "completed"
                        plan_task.result_json = {
                            "stdout": f"Successfully decomposed objective into {len(planner_res.content.steps)} discrete tasks.",
                            "model_used": planner_model,
                            "usage": usage_snapshot(plan_task.id),
                        }
                        session.add(plan_task)
                        session.commit()
                        if pid_str in LIVE_STREAMS: del LIVE_STREAMS[pid_str]
                        break # Success
                    except Exception as e:
                        print(f"  [Planner] Call failed: {e}. Attempting escalation...", flush=True)
                        span.end(output={"error": str(e)})
                        if pid_str in LIVE_STREAMS: del LIVE_STREAMS[pid_str]

                        _tried_planner_model.add(planner_model)
                        next_model = get_next_model_dynamic(planner_model, hierarchy, exclude=_tried_planner_model)

                        if next_model and next_model != planner_model:
                            plan_task.status = "failed"
                            plan_task.error = f"Service unavailable, retrying with {next_model}: {str(e)}"
                            session.add(plan_task)
                            session.commit()
                            planner_model = next_model
                            continue
                        else:
                            raise e

            
            # 3.1 PLAN CRITIQUE (skipped for deterministic recipe plans: an LLM
            # audit of a compiled plan can only reject into a replan that
            # recompiles the identical plan, or halt a user-pinned recipe — and
            # on local models the audit call itself is a fatal-failure risk)
            plan_critique = None
            if plan_is_deterministic:
                plan_critique = PlanCritiqueOutput(
                    is_approved=True,
                    feedback=f"Plan compiled deterministically from recipe '{knowledge_report.recipe_id}' — audit skipped."
                )
                print(f"  [PlanCritique] Skipped — plan is deterministic from recipe DAG.", flush=True)
                with Session(engine) as session:
                    pc_task = Task(
                        project_id=project_id,
                        instruction_id=instruction_id,
                        description=f"Auditor skipped: plan compiled deterministically from recipe (Attempt {workflow_attempt}).",
                        assigned_to="PlanCritique",
                        status="completed",
                        heartbeat=datetime.now(),
                        result_json={"stdout": plan_critique.feedback, "model_used": "none (deterministic)"}
                    )
                    session.add(pc_task)
                    session.commit()
                    trace.span(f"Plan Critique (skipped: deterministic plan, Attempt {workflow_attempt})",
                               metadata={"task_id": str(pc_task.id), "deterministic": True}).end()

            plan_critique_fallback = ["local_model"] if get_local_only() else ["gemini-4-hydrogen"]
            plan_critique_model = resolve_stage_model("PlanCritique", hierarchy.get("T2", {}).get("models", plan_critique_fallback)[0])

            _tried_plan_critique_model: set = set()  # models that already failed here (no ping-pong)
            while plan_critique is None:
                with Session(engine) as session:
                    pc_task = Task(
                        project_id=project_id,
                        instruction_id=instruction_id,
                        description=f"Auditor ({plan_critique_model}) is evaluating the proposed plan (Attempt {workflow_attempt})...",
                        assigned_to="PlanCritique",
                        status="running",
                        heartbeat=datetime.now()
                    )
                    session.add(pc_task)
                    session.commit()
                    session.refresh(pc_task)

                    span = trace.span(name=f"Plan Critique (Attempt {workflow_attempt})", metadata={"task_id": str(pc_task.id)})
                    trace_context.get().update({
                        "agent_name": "PlanCritique",
                        "task_id": str(pc_task.id),
                        "parent_span_id": span.id,
                        "stage": "Plan Critique",
                        "attempt": workflow_attempt,
                        "escalation_count": None
                    })

                    try:
                        pc_agent = PlanCritiqueAgent(model=plan_critique_model)
                        pc_res = await pc_agent.run(PlanCritiqueInput(
                            objective=objective,
                            proposed_steps=planner_res.content.steps,
                            knowledge_report=knowledge_report,
                            available_files=[f["name"] for f in current_files_meta
                                             if not f["name"].startswith(_stages.STAGES_DIR + "/")]
                        ))
                        plan_critique = pc_res.content
                        span.end(output=plan_critique.model_dump())

                        pc_task.status = "completed"
                        pc_task.result_json = {
                            "stdout": f"**Plan Evaluation:**\n- Approved: `{plan_critique.is_approved}`\n- Terminal Failure: `{plan_critique.is_terminal_failure}`\n- Missing: `{', '.join(plan_critique.missing_requirements) if plan_critique.missing_requirements else 'None'}`\n\n**Feedback:**\n{plan_critique.feedback}",
                            "model_used": plan_critique_model,
                            "usage": usage_snapshot(pc_task.id),
                        }
                        session.add(pc_task)
                        session.commit()
                        break # Successfully audited
                    except Exception as e:
                        print(f"  [PlanCritique] Call failed: {e}. Attempting escalation...", flush=True)
                        span.end(output={"error": str(e)})
                        
                        _tried_plan_critique_model.add(plan_critique_model)
                        next_model = get_next_model_dynamic(plan_critique_model, hierarchy, exclude=_tried_plan_critique_model)

                        if next_model and next_model != plan_critique_model:
                            pc_task.status = "failed"
                            pc_task.error = f"Service unavailable, retrying with {next_model}: {str(e)}"
                            session.add(pc_task)
                            session.commit()
                            plan_critique_model = next_model
                            continue
                        else:
                            raise e

            if not plan_critique.is_approved:
                print(f"  [Workflow] ❌ Plan attempt {workflow_attempt} rejected by Auditor. Feedback: {plan_critique.feedback[:100]}...", flush=True)
                
                if plan_critique.is_terminal_failure:
                    print(f"  [Workflow] 🛑 TERMINAL FAILURE detected by Auditor. Halting.", flush=True)
                    with Session(engine) as session:
                        proj = session.get(Project, project_id)
                        if proj:
                            proj.narrative = f"[HALTED] {plan_critique.feedback}"
                            session.add(proj)
                            
                        # Also mark all current workflow attempts as failed to clear the UI
                        statement = select(Task).where(Task.project_id == project_id, _wf_scope, Task.status == "running")
                        running_tasks = session.exec(statement).all()
                        for rt in running_tasks:
                            rt.status = "failed"
                            rt.error = "Workflow halted due to terminal environmental issue."
                            session.add(rt)
                        session.commit()
                    return # Exit the workflow entirely

                critique_feedback = plan_critique.feedback
                continue # Back to Planning


            tasks_to_run = []
            with Session(engine) as session:
                hub = ExecutionHub(session)
                
                # Flatten hierarchy to get valid models
                valid_models = []
                for tier_data in hierarchy.values():
                    valid_models.extend(tier_data.get("models", []))
                fallback_model = hierarchy.get("T3", {}).get("models", ["local_model"])[0]

                for step in planner_res.content.steps:
                    # Sanitize assigned_to to prevent hallucinations from causing un-routable tasks
                    assigned_model = step.assigned_to
                    if assigned_model not in valid_models:
                        print(f"  [Workflow] Warning: Planner hallucinated model '{assigned_model}'. Falling back to '{fallback_model}'.", flush=True)
                        assigned_model = fallback_model
                    # Routing-mode override AFTER hallucination sanitization: hybrid
                    # sends all execution tasks to local_model (not in the cloud
                    # hierarchy, so it must be applied here, not via valid_models);
                    # cloud_pinned forces the pinned model.
                    assigned_model = resolve_stage_model("Coder", assigned_model)

                    new_task = Task(
                        project_id=project_id,
                        instruction_id=instruction_id,
                        description=step.description,
                        assigned_to=assigned_model,
                        postcondition_json=step.postcondition,
                        attached_skills=step.attached_skills,
                        status="pending"
                    )
                    session.add(new_task)
                    tasks_to_run.append(new_task)

                # POSTCONDITION SANITIZER (runs before commit so changes persist atomically)
                # Strip required_columns entries that cannot belong to this task:
                # any column that isn't in any known file schema AND isn't in any prior
                # task's declared outputs AND isn't mentioned in this task's description.
                # This prevents the local_model from assigning downstream-derived target
                # columns (e.g. 'winner') to upstream merge tasks that never create them.
                _pc_known: set = set()
                for _schema in detected_schemas.values():
                    _pc_known.update(_schema.keys())
                for _t in tasks_to_run:
                    _contract = _t.postcondition_json
                    if _contract and _contract.get("output_type") == "dataframe":
                        _required = _contract.get("required_columns", [])
                        _desc_lower = _t.description.lower()
                        _stripped, _kept = [], []
                        for _col in _required:
                            if _col in _pc_known or _col.lower() in _desc_lower:
                                _kept.append(_col)
                            else:
                                _stripped.append(_col)
                        if _stripped:
                            print(f"  [PlanSanitizer] '{_t.description[:60]}': stripped downstream columns {_stripped}", flush=True)
                            _t.postcondition_json = {**_contract, "required_columns": _kept}
                    _pc_known.update((_t.postcondition_json or {}).get("required_columns", []))

                session.commit()

                for t in tasks_to_run:
                    session.refresh(t)
                    hub.create_outbox_event("TASK_CREATED", {"task_id": str(t.id), "description": t.description})
                session.commit()
                task_ids = [t.id for t in tasks_to_run]

            # DIAL RUNG (approach_docs/013): place this run on the delegation ladder
            # from the same inputs the plan was built from, and persist it on the
            # project so it is inspectable while the run is live.
            if recipe_tier == "deterministic" and knowledge_report and knowledge_report.recommended_dag_nodes:
                # Pinned only when the recipe came from a spec file the run was given; the
                # SpecDrafter's own recipe_id is a hint the Router may follow, not a pin
                # (it made routed runs read "compiled from the recipe named by the spec").
                _selection = ("pinned" if spec_pinned_recipe and spec_pinned_recipe == knowledge_report.recipe_id
                              else "routed")
                dial_info = compiled_plan_dial(knowledge_report.recommended_dag_nodes, _selection)
                dial_info["recipe_id"] = knowledge_report.recipe_id
            elif recipe_tier == "advisory" and knowledge_report:
                dial_info = advisory_plan_dial(knowledge_report.recipe_id, intent.confidence)
            else:
                dial_info = drafted_plan_dial(spec_hints)
            print(
                f"  [Dial] Project rung: {dial_info['rung']} "
                f"(selection={dial_info['selection']}, tasks={dial_info['task_rungs'] or 'drafted'})",
                flush=True
            )
            with Session(engine) as session:
                proj = session.get(Project, project_id)
                if proj:
                    _state = dict(proj.last_state_json or {})
                    _state["dial"] = dial_info
                    proj.last_state_json = _state
                    session.add(proj)
                    session.commit()

            # 4. EXECUTION
            # Preserve the kernel across replans of a deterministic recipe plan so the
            # resume-from-failed-node path can skip already-completed upstream nodes.
            # Attempt 1 always starts clean; drafted (non-deterministic) plans always
            # reset (their descriptions vary run-to-run, so nothing is safely resumable).
            _reset_kernel = (workflow_attempt == 1) or (not plan_is_deterministic)
            await _cleanup_stale_sessions(executor.sandbox, project_id, reset_current=_reset_kernel)
            # After the reset, so the bindings survive a replan that wiped the kernel.
            await _bind_spec_hints_in_kernel(executor, project_id, spec_hints,
                                             _run_task_type(spec_hints, intent, _intent_from_pin))
            if stage_no > 1 and workflow_attempt == 1:
                await _drop_stale_run_files(executor, project_id, workspace_dir)
            for task_id in task_ids:
                if await is_cancelled(): return

                # Create a Span for this specific worker task
                task_span = trace.span(name="Task Execution", metadata={"task_id": str(task_id)})

                while True:
                    desc, assigned_to = "", ""
                    with Session(engine) as session:
                        hub = ExecutionHub(session)
                        task_obj = session.get(Task, task_id)
                        if not task_obj: break
                        if hub.claim_task(task_id):
                            executor.coder.model = task_obj.assigned_to
                            executor.coder.model_str = task_obj.assigned_to
                            desc = task_obj.description
                        else: break 

                    # Lazy two-tier skill loading (index always; full body only when needed)
                    # Planner-attached skills always get full body (curated, intentional).
                    # Keyword-matched skills need >=2 trigger hits to load full body (avoids weak-match bloat).
                    KEYWORD_HIT_THRESHOLD = 2
                    # Three-state, matching RecipeTask.attached_skills: None = nobody
                    # curated this task (discover freely); [] = declared skill-free, which
                    # must suppress BOTH matchers — a node pinned to a specific library
                    # gets actively wrong guidance from matchers that only see the
                    # library-agnostic description (approach_docs/014); non-empty = curated.
                    # Gated on plan_is_deterministic: only a RECIPE can declare a node
                    # skill-free. `PlannerTask.attached_skills` defaults to [], so a
                    # drafted-lane task the Planner left blank is indistinguishable from
                    # a deliberate empty declaration — and that is exactly where the
                    # discovery safety net matters most (weak model, no curation).
                    curated = task_obj.attached_skills
                    declared_skill_free = (
                        plan_is_deterministic and isinstance(curated, list) and not curated
                    )
                    assigned_ids = set(curated or [])

                    full_body_ids = set(assigned_ids)
                    if not declared_skill_free:
                        for skill, hits in registry.find_skills_scored(desc):
                            if skill.id not in full_body_ids and hits >= KEYWORD_HIT_THRESHOLD:
                                full_body_ids.add(skill.id)

                        # Semantic discovery — only for uncurated tasks. Tasks with
                        # recipe/Planner-attached skills keep byte-stable prompts (the
                        # frozen benchmarks depend on that); tasks nobody curated get the
                        # embedding matcher as a safety net beyond keyword triggers.
                        if not assigned_ids:
                            sem_matches = registry.find_skills_semantic(desc)
                            for skill, score in sem_matches:
                                if skill.id not in full_body_ids:
                                    full_body_ids.add(skill.id)
                                    print(f"    [SkillSemantics] attached '{skill.id}' (cos={score:.2f})", flush=True)
                    else:
                        print("    [Workflow] Node declared skill-free — discovery suppressed.", flush=True)

                    # The sandbox core constraints are mandatory for every Coder call.
                    # (The Coder is single-shot — it cannot request skills, so no index
                    # of unloaded skills is included; only full bodies are useful to it.)
                    full_body_ids.add("sandbox_environment")
                    loaded_skills = [registry.skills[sid] for sid in full_body_ids if sid in registry.skills]

                    skills_ctx = None
                    if loaded_skills:
                        bodies = "\n\n".join(f"#### {s.id}\n{s.content}" for s in loaded_skills)
                        skills_ctx = f"### LOADED SKILL GUIDANCE\n{bodies}"
                        print(f"    [Workflow] Applied skills: {[s.id for s in loaded_skills]}", flush=True)
                    if earlier_stages_ctx:
                        skills_ctx = (earlier_stages_ctx + "\n\n" + skills_ctx) if skills_ctx else earlier_stages_ctx

                    # 4.1 CONTEXT HARDENING: SLIDING WINDOW & INTROSPECTION
                    all_tasks = session.exec(select(Task).where(Task.project_id == project_id, _wf_scope).order_by(Task.created_at.asc())).all()
                    current_task_idx = next((idx for idx, t in enumerate(all_tasks) if t.id == task_id), -1)
                    context = HistoryRenderer.build_coder_context(all_tasks, current_task_idx)

                    # 4.2 KERNEL NAMESPACE SNAPSHOT (Preventing Amnesia)
                    # Before each task, we probe the kernel for live variables and dtypes
                    snapshot_code = """
import json
import pandas as pd
import numpy as np
_vars = dir()
_summary = {}
for _v in _vars:
    if _v.startswith('_'): continue
    try:
        _obj = globals()[_v]
        if isinstance(_obj, pd.DataFrame):
            _summary[_v] = f"DataFrame ({_obj.shape[0]}x{_obj.shape[1]}) - Columns: {list(_obj.columns)}"
        elif isinstance(_obj, (list, dict, np.ndarray)):
            _summary[_v] = f"{type(_obj).__name__} (len: {len(_obj)})"
        elif isinstance(_obj, (str, int, float, bool)):
            _summary[_v] = _obj
        elif hasattr(_obj, 'predict') and hasattr(_obj, 'fit'):
            _summary[_v] = f"Model ({type(_obj).__name__})"
        else:
            _summary[_v] = f"{type(_obj).__module__}.{type(_obj).__name__}"
    except: pass
print("GADS_STATE_SNAPSHOT:" + json.dumps(_summary))
"""
                    namespace_summary = "No live variables detected."
                    try:
                        # The sandbox bounds it (20 s); never abandon it client-side
                        # sooner, which is what hung run 9a12daa2's kernel (5 s before).
                        snap_res = await asyncio.wait_for(executor.sandbox.execute(
                            snapshot_code, project_id=project_id, session_id=str(project_id),
                            timeout=20.0), timeout=client_wait(20.0))
                        if "GADS_STATE_SNAPSHOT:" in snap_res.stdout:
                            raw_snap = snap_res.stdout.split("GADS_STATE_SNAPSHOT:")[1].strip().split("\n")[0]
                            namespace_summary = json.loads(raw_snap)
                    except Exception as e:
                        print(f"    [Workflow] Warning: Namespace snapshot failed: {e}")

                    state_summary_str = json.dumps(namespace_summary, indent=2)

                    # RESUME-FROM-FAILED-NODE: on a replan of a deterministic recipe plan
                    # the kernel is preserved (see _reset_kernel above), so a node that
                    # already completed in a PRIOR attempt — with its declared output
                    # variables still live in the kernel — need not run again. Skip it and
                    # reuse the prior result. This turns a single failed step from a full
                    # upstream-DAG re-run into a re-run of just the failed node + downstream.
                    # Conservative: only skips when the outputs are VERIFIABLY present.
                    _rerun_feedback = None
                    if rerun_plan.get("attempt") == workflow_attempt:
                        with Session(engine) as _rs:
                            _cur = _rs.get(Task, task_id)
                            _nid = ((_cur.postcondition_json or {}).get("recipe_node_id") if _cur else None)
                        if _nid in rerun_plan["nodes"]:
                            _rerun_feedback = rerun_plan["feedback"].get(_nid)
                            print(f"  [Resume] ↻ Rerunning '{_nid}' (targeted rerun after a completeness gap).", flush=True)
                    if (plan_is_deterministic and workflow_attempt > 1 and isinstance(namespace_summary, dict)
                            and _rerun_feedback is None):
                        with Session(engine) as _rs:
                            _cur = _rs.get(Task, task_id)
                            _req_vars = (_cur.postcondition_json or {}).get("required_variables", []) if _cur else []
                            _prior = _rs.exec(
                                select(Task).where(
                                    Task.project_id == project_id, _wf_scope,
                                    Task.description == desc,
                                    Task.status == "completed",
                                    Task.id != task_id,
                                ).order_by(Task.created_at.desc())
                            ).first()
                            if _prior is not None and _req_vars and all(v in namespace_summary for v in _req_vars):
                                hub = ExecutionHub(_rs)
                                _cur.status = "completed"
                                _cur.heartbeat = datetime.now()
                                _cur.result_json = {**(_prior.result_json or {}), "resumed_from_prior_attempt": True}
                                _rs.add(_cur)
                                _rs.commit()
                                hub.create_outbox_event("TASK_COMPLETED", {"task_id": str(task_id), "description": desc})
                                print(f"  [Resume] ✓ Skipping '{desc[:60]}' — completed in a prior "
                                      f"attempt; outputs {_req_vars} live in kernel.", flush=True)
                                task_span.end(output={"resumed": True})
                                break  # task satisfied without re-execution; on to the next node

                    tid_str = str(task_id)
                    LIVE_STREAMS[tid_str] = {"reasoning": "", "stdout": ""}

                    async def stream_reasoning_callback(token: str):
                        LIVE_STREAMS[tid_str]["reasoning"] += token

                    async def stream_stdout_callback(text: str):
                        LIVE_STREAMS[tid_str]["stdout"] = text

                    trace_context.get().update({
                        "agent_name": "CodeGenerator",
                        "task_id": tid_str,
                        "parent_span_id": task_span.id,
                        "stage": "Task Execution",
                        "attempt": None,  # set per coder attempt by the executor retry loop
                        "escalation_count": None
                    })

                    # Keepalive: local-model LLM + execution can exceed the 5-min watchdog window.
                    # Refresh the heartbeat every 60s while run_task is awaited.
                    async def _heartbeat_loop(tid: uuid.UUID):
                        while True:
                            await asyncio.sleep(60)
                            try:
                                with Session(engine) as _s:
                                    ExecutionHub(_s).heartbeat(tid)
                            except Exception:
                                pass

                    # Local retry-exhaustion fallback (approach_docs/019): if enabled and this
                    # node declares a native safety net, pass it so the executor can invoke it
                    # deterministically after the model exhausts its retries.
                    _fb_mode = get_local_fallback()
                    _fb_native = _fb_call = None
                    _model_required = False
                    if _fb_mode != "none":
                        with Session(engine) as _fbs:
                            _fbt = _fbs.get(Task, task_id)
                            _pc = (_fbt.postcondition_json or {}) if _fbt else {}
                        _fb_native = _pc.get("fallback_native")
                        _fb_call = _pc.get("fallback_call")
                        _model_required = bool(_pc.get("model_required"))

                    # Scope gate input (deterministic recipe plans only, where `produces` is
                    # curated): every variable a LATER node of this plan produces, mapped to
                    # that node. A drafted plan's required_variables are looser (shared names
                    # like `df`), so the gate stays off there until measured.
                    _scope_forbidden = None
                    if plan_is_deterministic:
                        with Session(engine) as _ss:
                            _later = task_ids[task_ids.index(task_id) + 1:] if task_id in task_ids else []
                            _own_t = _ss.get(Task, task_id)
                            _own = set(((_own_t.postcondition_json or {}).get("required_variables") or [])
                                       if _own_t else [])
                            _scope_forbidden = {}
                            for _lid in _later:
                                _lt = _ss.get(Task, _lid)
                                if not _lt:
                                    continue
                                _pcj = _lt.postcondition_json or {}
                                _owner = _pcj.get("recipe_node_id") or (_lt.description or "")[:60]
                                for _v in _pcj.get("required_variables") or []:
                                    if _v not in _own:
                                        _scope_forbidden.setdefault(_v, _owner)

                    _hb_task = asyncio.create_task(_heartbeat_loop(task_id))
                    try:
                        res, model_used = await executor.run_task(
                            desc,
                            project_id=project_id,
                            session_id=str(project_id),
                            skills_context=skills_ctx,
                            task_id=task_id,
                            stdout_callback=stream_stdout_callback,
                            stream_callback=stream_reasoning_callback,
                            cancel_check=is_cancelled,
                            state_summary=state_summary_str,
                            recipe_id=(knowledge_report.recipe_id if knowledge_report else None),
                            fallback_native=_fb_native,
                            fallback_call=_fb_call,
                            fallback_mode=_fb_mode,
                            prior_feedback=_rerun_feedback,
                            run_mode=get_run_mode(),
                            model_required=_model_required,
                            scope_forbidden=_scope_forbidden,
                        )
                    finally:
                        _hb_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await _hb_task

                    # CLOUD FALLBACK (opt-in, post-exhaustion): the local model exhausted its
                    # retries and any native fallback did not satisfy the node. Escalate this
                    # ONE task to a cloud model for a SINGLE attempt (max_attempts=1) — a
                    # deliberate, gated exception to the "local never escalates" mandate,
                    # reached only after the local model provably could not do it. See
                    # approach_docs/019.
                    if (res.error and _fb_mode in ("cloud", "native_then_cloud")
                            and not res.infeasible  # the data, not the model: a cloud model meets the same wall
                            and not str(model_used).startswith("native_fallback")
                            and get_local_only()):
                        try:
                            _cloud_hier = await get_model_hierarchy(force_cloud=True)
                        except Exception as _che:
                            _cloud_hier = {}
                            print(f"  [Workflow] ⚠ Cloud fallback: could not fetch cloud hierarchy: {_che}", flush=True)
                        _cloud_model = _resolve_cloud_fallback_model(_cloud_hier)
                        if _cloud_model:
                            print(f"  [Workflow] ☁ Cloud fallback: local exhausted — one attempt "
                                  f"on '{_cloud_model}'.", flush=True)
                            _prev_model, _prev_str = executor.coder.model, executor.coder.model_str
                            executor.coder.model = _cloud_model
                            executor.coder.model_str = _cloud_model
                            _hb2 = asyncio.create_task(_heartbeat_loop(task_id))
                            try:
                                res2, model_used2 = await executor.run_task(
                                    desc,
                                    project_id=project_id,
                                    session_id=str(project_id),
                                    skills_context=skills_ctx,
                                    task_id=task_id,
                                    stdout_callback=stream_stdout_callback,
                                    stream_callback=stream_reasoning_callback,
                                    cancel_check=is_cancelled,
                                    state_summary=state_summary_str,
                                    recipe_id=(knowledge_report.recipe_id if knowledge_report else None),
                                    fallback_mode="none",
                                    max_attempts=1,
                                    scope_forbidden=_scope_forbidden,
                                )
                                if res2.error is None:
                                    res, model_used = res2, f"cloud_fallback:{model_used2}"
                                    print(f"  [Workflow] ✅ Cloud fallback succeeded on '{model_used2}'.", flush=True)
                                elif res2.infeasible:
                                    # The cloud attempt reached the check the local one never
                                    # did: the step is infeasible, not failed (045).
                                    res, model_used = res2, model_used2
                                else:
                                    print(f"  [Workflow] ⚠ Cloud fallback also failed: "
                                          f"{res2.error.get('evalue', '')[:120]}", flush=True)
                            finally:
                                _hb2.cancel()
                                with contextlib.suppress(asyncio.CancelledError):
                                    await _hb2
                                executor.coder.model, executor.coder.model_str = _prev_model, _prev_str

                    # Update task span with result details
                    task_span.update(output={"model": model_used, "code_len": len(res.code) if res.code else 0})

                    with Session(engine) as session:
                        hub = ExecutionHub(session)
                        task_obj = session.get(Task, task_id)
                        
                        # Handle Bypassed (Handover)
                        if res.result and res.result.startswith("HANDOVER_BUNDLE:"):
                            bundle_file = res.result.split(":")[1]
                            hub.bypass_task(task_id, {"stdout": res.stdout, "bundle_file": bundle_file, "model_used": model_used})
                            
                            art = Artifact(
                                project_id=project_id, 
                                type="handover_bundle", 
                                description=f"Reproducible Project Bundle", 
                                content_json={"filename": bundle_file, **_artifact_origin(task_obj)},
                                agent_id="CodeGenerator"
                            )
                            session.add(art)
                            session.commit()
                            hub.create_outbox_event("ARTIFACT_CREATED", {"type": "handover_bundle", "description": art.description, "content_json": art.content_json})
                            break 

                        # 1b. Infeasible (approach_docs/045): the data cannot satisfy the
                        # request. Not escalated, not retried, and the run stops after this
                        # step; the statement is the task's error and the report's banner.
                        if res.error and res.infeasible:
                            run_infeasible = res.infeasible
                            _inf_msg = infeasibility.format_statement(res.infeasible, markdown=False)
                            hub.fail_task(task_id, _inf_msg, result={
                                "stdout": res.stdout, "stderr": res.stderr, "code": res.code,
                                "model_used": model_used, "infeasible": res.infeasible})
                            hub.create_outbox_event("TASK_INFEASIBLE", {
                                "task_id": str(task_id), "description": desc[:120],
                                "code": res.infeasible.get("code"),
                                "headline": infeasibility.headline(res.infeasible)})
                            task_span.end(output={"infeasible": res.infeasible})
                            session.commit()
                            print(f"  [Workflow] ⛔ Infeasible: {infeasibility.headline(res.infeasible)}. "
                                  f"Stopping the run after this step (no replan).", flush=True)
                            break

                        # 2. Handle Errors & Contract Violations
                        if res.error:
                            error_msg = res.error.get("evalue", "Unknown error")
                        else:
                            error_msg = await hub.validate_contract(
                                task_obj, res.stdout, executor.authoritative_state,
                                semantic_insights=res.semantic_insights,
                                validation_model=task_obj.assigned_to,
                            )

                        # --- HALLUCINATION GUARD ---
                        if not error_msg and any(token in res.stdout.lower() for token in HALLUCINATION_TOKENS):
                            error_msg = "Task Failed: Agent detected missing environment files and attempted to simulate/skip instead of erroring."

                        if error_msg:
                            if hub.escalate_task(task_id, error_msg, hierarchy):
                                session.commit()
                                continue 
                            else:
                                hub.fail_task(task_id, error_msg, result={"stdout": res.stdout, "stderr": res.stderr, "code": res.code})
                                task_span.end(output={"error": error_msg})
                                session.commit()
                                break
                        else:
                            # 3. Handle Success
                            # ORCHESTRATOR-SIDE INTROSPECTION (No Hallucinations)
                            new_files_after = _get_recursive_files(workspace_dir)
                            new_names = set([f["name"] for f in new_files_after]) - set([f["name"] for f in current_files_meta]) - {_n for _n in (f["name"] for f in new_files_after) if _n.startswith("stages/")}

                            artifact_summaries = []
                            for nf in new_names:
                                fpath = os.path.join(workspace_dir, nf)
                                if os.path.exists(fpath):
                                    artifact_summaries.append(summarize_artifact(fpath))

                            orchestrator_summary = "; ".join(artifact_summaries) if artifact_summaries else "Task completed successfully with no new files."

                            # --- METRICS GUARANTEE ---
                            found_metrics: Dict[str, Any] = {}
                            required_metrics = (task_obj.postcondition_json or {}).get("required_metrics", [])
                            if required_metrics:
                                found_metrics = await _probe_kernel_for_metrics(
                                    executor.sandbox, project_id, str(project_id), required_metrics
                                )
                                missing = [m for m in required_metrics if m not in found_metrics]

                                if found_metrics:
                                    _merge_metrics_json(workspace_dir, found_metrics)
                                    metric_strs = ", ".join(
                                        f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                        for k, v in found_metrics.items()
                                    )
                                    orchestrator_summary += f" | Metrics captured: {metric_strs}"
                                    print(f"  [Metrics] Captured: {metric_strs}", flush=True)

                                if missing:
                                    missing_str = ", ".join(missing)
                                    # Try escalation first (only on first attempt)
                                    if task_obj.escalation_count == 0 and hub.escalate_task(task_id, f"Required metrics not found in kernel: {missing_str}", hierarchy):
                                        print(f"  [Metrics] Escalating task — missing: {missing_str}", flush=True)
                                        session.commit()
                                        continue
                                    # Can't escalate — fail the task so execution feedback triggers a replan.
                                    # A silent warning here would let a task with no actual output pass as success.
                                    error_msg = f"Required metrics not produced: {missing_str}. Code must bind these as top-level scalar variables."
                                    print(f"  [Metrics] ❌ Failing task — metrics not produced: {missing_str}", flush=True)
                                    hub.fail_task(task_id, error_msg, result={"stdout": res.stdout, "code": res.code, "orchestrator_summary": orchestrator_summary})
                                    task_span.end(output={"error": error_msg})
                                    session.commit()
                                    break

                            # Freeze this node's declared outputs: from here on, a later node
                            # that rebinds them without declaring them is a contract violation
                            # (executor.check_state_drift). This is what stops a failed attempt
                            # from silently swapping the test split out from under a downstream
                            # node or a native fallback.
                            executor.record_produced_state(
                                (task_obj.postcondition_json or {}).get("required_variables") or [])

                            hub.complete_task(task_id, {
                                "stdout": res.stdout,
                                "model_used": model_used,
                                "code": res.code,
                                "orchestrator_summary": orchestrator_summary, # Persist ground truth
                                # Per-node evidence for the recipe-driven dashboard sections
                                # (core/report_sections.py). Insights and captured metrics were
                                # previously consumed for contract validation and discarded, so
                                # a node that reasoned but drew nothing left no trace in the
                                # report at all.
                                "metrics_captured": found_metrics,
                                # Simplified chart mode: the validated data object, rendered
                                # by the report (approach_docs/046).
                                **({"figure": res.figure} if getattr(res, "figure", None) else {}),
                                "semantic_insights": res.semantic_insights or [],
                                "artifact_files": sorted(new_names),
                            })

                            # Fallback observability: when a node completed via a fallback
                            # (not the assigned model), emit a distinct event so the UI can
                            # surface it and pass@model reporting can count it.
                            if str(model_used).startswith(("native_fallback:", "cloud_fallback:",
                                                           "native_primary:")):
                                _fb_kind, _, _fb_model = str(model_used).partition(":")
                                hub.create_outbox_event("TASK_FALLBACK", {
                                    "task_id": str(task_id), "description": desc[:120],
                                    "fallback_kind": _fb_kind, "model": _fb_model,
                                })
                                print(f"  [Workflow] 📎 Fallback recorded: {_fb_kind} via "
                                      f"'{_fb_model}' for '{desc[:50]}'", flush=True)
                            files_after = new_files_after

                            project = session.get(Project, project_id)
                            if project:
                                # Kernel snapshots share the JSON column with project
                                # metadata (spec_filename/fast_mode/dial). Full
                                # replacement erased those keys on the first completed
                                # task — the retroactive spec_filename matching in
                                # list_projects exists because of exactly this. Merge:
                                # snapshot wins on kernel keys, every non-kernel entry
                                # is preserved. A kernel entry is a dict with "type";
                                # an allow-list of metadata keys silently dropped the
                                # ones it forgot (__schemas__, taxonomy, finished_at),
                                # and without __schemas__ a stage re-run copied no data.
                                _prev = project.last_state_json or {}
                                _merged = dict(executor.authoritative_state or {})
                                for _k, _v in _prev.items():
                                    if _k not in _merged and not (isinstance(_v, dict) and "type" in _v):
                                        _merged[_k] = _v
                                project.last_state_json = _merged
                                session.add(project)
                                session.commit()

                            new_files_names = set([f["name"] for f in files_after]) - set([f["name"] for f in current_files_meta]) - {_n for _n in (f["name"] for f in files_after) if _n.startswith("stages/")}
                            
                            has_explicit_plots = any(
                                (nf.lower().endswith(".html") and nf != "final_dashboard.html")
                                or (nf.lower().endswith(".json") and not nf.endswith(".meta.json")
                                    and looks_like_plotly_figure(os.path.join(workspace_dir, nf)))
                                for nf in new_files_names)

                            if not has_explicit_plots:
                                for i, plot_b64 in enumerate(res.plots):
                                    art = Artifact(project_id=project_id, type="plot", description=f"In-memory plot {i+1}", content_json={"image_base64": plot_b64, **_artifact_origin(task_obj)}, agent_id="CodeGenerator")
                                    session.add(art)
                                    session.commit()
                                    hub.create_outbox_event("ARTIFACT_CREATED", {"type": "plot", "description": art.description, "content_json": art.content_json})

                            for nf in new_files_names:
                                if nf == "final_dashboard.html": continue 
                                full_path = os.path.join(workspace_dir, nf)
                                if nf.lower().endswith(".png"):
                                    try:
                                        with open(full_path, "rb") as img_file:
                                            img_b64 = base64.b64encode(img_file.read()).decode("utf-8")
                                        art = Artifact(project_id=project_id, type="plot", description=f"Workspace artifact: {nf}", content_json={"image_base64": img_b64, "filename": nf, **_artifact_origin(task_obj)}, agent_id="CodeGenerator")
                                        session.add(art)
                                        session.commit()
                                        hub.create_outbox_event("ARTIFACT_CREATED", {"type": "plot", "description": art.description, "content_json": art.content_json})
                                    except Exception: pass
                                elif (nf.lower().endswith(".json") and not nf.endswith(".meta.json")
                                      and looks_like_plotly_figure(full_path)):
                                    try:
                                        # Deterministic Server-Side Hardening (Purge Binary Data)
                                        from gads.core.introspection import harden_json_artifact
                                        harden_json_artifact(full_path)
                                        
                                        art = Artifact(project_id=project_id, type="json_plot", description=f"Interactive: {nf}", content_json={"filename": nf, **_artifact_origin(task_obj)}, agent_id="CodeGenerator")
                                        session.add(art)
                                        session.commit()
                                        hub.create_outbox_event("ARTIFACT_CREATED", {"type": "json_plot", "description": art.description, "content_json": art.content_json, "project_id": str(project_id)})
                                    except Exception: pass

                            current_files_meta = files_after
                            task_span.end(output={"stdout": res.stdout, "model_used": model_used, "code": res.code})
                            session.commit()
                            break

                # HARD ABORT MECHANISM (Per Task)
                with Session(engine) as session:
                    task_obj = session.get(Task, task_id)
                    if task_obj and task_obj.status == "failed":
                        print(f"    [Workflow] 🛑 ABORT ATTEMPT: Task failed.", flush=True)
                        break 

            # Collect execution failures to feed back into the next replan attempt
            with Session(engine) as session:
                current_attempt_tasks = session.exec(
                    select(Task).where(Task.id.in_(task_ids))
                ).all()
                failed_tasks = [t for t in current_attempt_tasks if t.status == "failed"]
                pending_tasks = [t for t in current_attempt_tasks if t.status == "pending"]

                if failed_tasks or pending_tasks:
                    lines = []
                    for t in failed_tasks:
                        err = (t.error or "Unknown error")[:200]
                        lines.append(f"- FAILED: '{t.description[:80]}' → {err}")
                    for t in pending_tasks:
                        lines.append(f"- SKIPPED (never ran due to prior failure): '{t.description[:80]}'")

                    execution_feedback = (
                        f"EXECUTION FAILURES FROM ATTEMPT {workflow_attempt}:\n" +
                        "\n".join(lines) + "\n\n"
                        "CRITICAL: Revise your plan to address these failures. "
                        "Ensure each task's postcondition only requires columns that task's own code explicitly produces. "
                        "Do NOT add a column to a task's postcondition if that column is built by a later task."
                    )
                    critique_feedback = execution_feedback + ("\n\n" + critique_feedback if critique_feedback else "")

            # A recipe-structural execution failure warrants a fresh planning attempt,
            # steered by the execution_feedback assembled above. Without this the failure
            # falls straight through to synthesis and only replans if the synthesis critique
            # happens to reject — so the resume-from-failed-node path was unreachable in its
            # own target scenario. For a deterministic recipe plan the kernel is preserved
            # across the replan (see _reset_kernel), so resume skips the already-completed
            # upstream nodes on the next attempt instead of re-running the whole DAG; only the
            # failed node + its downstream re-run. Falls through to synthesis (report what we
            # have) once attempts are exhausted.
            # An infeasible request is not replanned: no plan changes the data (045).
            if run_infeasible is None and (failed_tasks or pending_tasks) and workflow_attempt < MAX_WORKFLOW_ATTEMPTS:
                print(f"  [Workflow] ↻ Replanning after execution failure "
                      f"(attempt {workflow_attempt}/{MAX_WORKFLOW_ATTEMPTS}).", flush=True)
                continue

            # 4b. DETERMINISTIC MODEL SAVE (if spec requested it)
            if spec_hints.get("save_model") and not failed_tasks and not pending_tasks:
                print(f"  [Workflow] save_model=true — persisting model binary to model.joblib", flush=True)
                _save_code = textwrap.dedent("""
                    import joblib as _jl, os as _os
                    _fitted = {k: v for k, v in globals().items()
                               if not k.startswith('_')
                               and hasattr(v, 'fit') and hasattr(v, 'predict')
                               and hasattr(v, 'classes_')}
                    if not _fitted:
                        raise RuntimeError("save_model: no fitted classifier found in kernel namespace")
                    _mname = sorted(_fitted.keys())[0]
                    _jl.dump(_fitted[_mname], 'model.joblib')
                    print(f"Saved model '{_mname}' → model.joblib ({_os.path.getsize('model.joblib')} bytes)")
                """).strip()
                try:
                    _save_res = await asyncio.wait_for(
                        executor.sandbox.execute(_save_code, project_id=project_id, session_id=str(project_id),
                                                 timeout=30.0),
                        timeout=client_wait(30.0)
                    )
                    if _save_res.error:
                        print(f"  [Workflow] ⚠️  Model save failed: {_save_res.error}", flush=True)
                    else:
                        print(f"  [Workflow] ✅ Model saved: {_save_res.stdout.strip()}", flush=True)
                except Exception as _save_exc:
                    print(f"  [Workflow] ⚠️  Model save exception: {_save_exc}", flush=True)

            # 4c. SEMANTIC COMPLETENESS VERIFIER
            # Catches two gaps PlanCritique structurally cannot:
            # (1) required_insights is a soft-fail — tasks complete without emitting interpretive work
            # (2) bypassed/handover tasks never executed but don't fail the workflow
            # Only fires when execution succeeded and a replan is still possible.
            if not (failed_tasks or pending_tasks) and workflow_attempt < MAX_WORKFLOW_ATTEMPTS:
                cv_model_fallback = ["local_model"] if get_local_only() else ["gemini-4-hydrogen"]
                cv_model = resolve_stage_model("CompletenessVerifier", hierarchy.get("T2", {}).get("models", cv_model_fallback)[0])

                with Session(engine) as session:
                    cv_task = Task(
                        project_id=project_id,
                        instruction_id=instruction_id,
                        description=f"Completeness Auditor ({cv_model}) is verifying analytical coverage...",
                        assigned_to="CompletenessVerifier",
                        status="running",
                        heartbeat=datetime.now()
                    )
                    session.add(cv_task)
                    session.commit()
                    session.refresh(cv_task)
                    cv_task_id = cv_task.id

                    exec_tasks = session.exec(select(Task).where(Task.id.in_(task_ids))).all()
                    completed_summaries = [
                        f"[{t.description}]: "
                        f"{(t.result_json or {}).get('orchestrator_summary', 'completed')}"
                        for t in exec_tasks if t.status == "completed"
                    ]

                # Load metrics.json — gives the verifier ground-truth scalar evidence
                metrics_data = None
                metrics_path = os.path.join(workspace_dir, "metrics.json")
                if os.path.exists(metrics_path):
                    try:
                        with open(metrics_path) as mf:
                            metrics_data = json.load(mf)
                    except Exception:
                        pass

                cv_span = trace.span(
                    name=f"Completeness Verification (Attempt {workflow_attempt})",
                    metadata={"task_id": str(cv_task_id)}
                )
                trace_context.get().update({
                    "agent_name": "CompletenessVerifier",
                    "task_id": str(cv_task_id),
                    "parent_span_id": cv_span.id,
                    "stage": "Completeness Verification",
                    "attempt": workflow_attempt,
                    "escalation_count": None
                })

                try:
                    cv_agent = CompletenessVerifierAgent(model=cv_model)
                    cv_res = await asyncio.wait_for(
                        cv_agent.run(CompletenessVerifierInput(
                            objective=formalized_objective,  # matches what was planned against
                            completed_task_summaries=completed_summaries,
                            produced_artifact_names=[f["name"] for f in current_files_meta],
                            metrics_json=metrics_data
                        )),
                        timeout=_fail_open_stage_timeout(cv_model)
                    )
                    cv_out = cv_res.content
                    cv_span.end(output=cv_out.model_dump())

                    with Session(engine) as session:
                        ct = session.get(Task, cv_task_id)
                        if ct:
                            ct.status = "completed"
                            ct.result_json = {
                                "stdout": (
                                    f"**Completeness: {'✅ Complete' if cv_out.is_complete else '❌ Gaps Found'}**\n"
                                    f"Verdict: {cv_out.verdict}"
                                    + (
                                        "\n\n**Missing analyses:**\n" +
                                        "\n".join(f"- {m}" for m in cv_out.missing_analyses)
                                        if cv_out.missing_analyses else ""
                                    )
                                ),
                                "model_used": cv_model,
                                "usage": usage_snapshot(cv_task_id),
                            }
                            session.add(ct)
                            session.commit()

                    # Materially-complete guard: if the recipe declared required_metrics
                    # and metrics.json contains them ALL, the quantitative objective is
                    # demonstrably met. Do NOT let a local verifier's soft "missing_analyses"
                    # discard a complete run and gamble on a replan — an over-eager gap on
                    # gemma-4-12b threw away a successful attempt and the replan regressed
                    # into buggy code. Hard metric evidence outranks a fuzzy interpretive gap.
                    required_metrics: set = set()
                    if knowledge_report is not None:
                        for _n in (getattr(knowledge_report, "recommended_dag_nodes", None) or []):
                            _rm = _n.get("required_metrics") if isinstance(_n, dict) else getattr(_n, "required_metrics", None)
                            if _rm:
                                required_metrics.update(_rm)
                    metrics_satisfied = (
                        bool(required_metrics)
                        and isinstance(metrics_data, dict)
                        and required_metrics.issubset(set(metrics_data.keys()))
                    )

                    # Guard: only replan if there are concrete named gaps AND the run's
                    # required metrics are not already all present.
                    _rerun_ok = True
                    if (not cv_out.is_complete and cv_out.missing_analyses and not metrics_satisfied
                            and plan_is_deterministic and compiled_dag):
                        # Resume would skip every node again (outputs live in the kernel), so
                        # name the deficient ones; none identified -> no replan (no-op).
                        _failed_pc: Dict[str, List[str]] = {}
                        try:
                            _pc = await asyncio.wait_for(executor.sandbox.execute(
                                _targeted_rerun.postcondition_probe_code(compiled_dag),
                                project_id=project_id, session_id=str(project_id), timeout=30.0),
                                timeout=client_wait(30.0))
                            _failed_pc = _targeted_rerun.parse_postcondition_probe(_pc.stdout)
                        except Exception as _pce:  # noqa: BLE001 - gap text still counts
                            print(f"  [CompletenessVerifier] postcondition probe failed: {_pce}", flush=True)
                        _nodes, _fb = _targeted_rerun.select_rerun_nodes(
                            compiled_dag, _failed_pc,
                            "; ".join(cv_out.missing_analyses) + "\n" + (cv_out.verdict or ""))
                        if _nodes:
                            rerun_plan = {"attempt": workflow_attempt + 1, "nodes": _nodes, "feedback": _fb}
                            print(f"  [CompletenessVerifier] Targeted rerun next attempt: "
                                  f"{sorted(_nodes)} (failed postconditions: {_failed_pc or 'none'})", flush=True)
                        else:
                            _rerun_ok = False
                            print("  [CompletenessVerifier] Gaps flagged, but no recipe step can be tied "
                                  "to them; a replan would rerun nothing. Proceeding to synthesis.", flush=True)
                    if (not cv_out.is_complete and cv_out.missing_analyses and not metrics_satisfied
                            and _rerun_ok):
                        missing_str = "; ".join(cv_out.missing_analyses)
                        critique_feedback = (
                            f"COMPLETENESS GAPS (attempt {workflow_attempt}):\n{missing_str}\n\n"
                            f"Verifier verdict: {cv_out.verdict}\n\n"
                            "Revise the plan to include ALL missing analyses listed above."
                            + (f"\n\n{critique_feedback}" if critique_feedback else "")
                        )
                        print(
                            f"  [CompletenessVerifier] ❌ Gaps — triggering replan: {missing_str[:100]}",
                            flush=True
                        )
                        continue  # → back to Planning with enriched critique_feedback
                    elif metrics_satisfied and not cv_out.is_complete:
                        print(
                            f"  [CompletenessVerifier] Soft gaps flagged but all required metrics "
                            f"{sorted(required_metrics)} are present — accepting the run, skipping replan.",
                            flush=True
                        )
                    elif _rerun_ok:
                        print(f"  [CompletenessVerifier] ✅ Execution is analytically complete.", flush=True)

                except Exception as cv_exc:
                    # Fail-open: verifier failure must never block the workflow
                    print(
                        f"  [CompletenessVerifier] ⚠️ Failed ({cv_exc}). Proceeding to synthesis.",
                        flush=True
                    )
                    cv_span.end(output={"error": str(cv_exc)})
                    with Session(engine) as session:
                        ct = session.get(Task, cv_task_id)
                        if ct:
                            ct.status = "failed"
                            ct.error = str(cv_exc)
                            session.add(ct)
                            session.commit()
                    # Fail-open: fall through to synthesis

            # 4d. FINAL ARTIFACT HARDENING PASS
            # Re-harden all JSON files in the workspace. A task can overwrite a previously
            # hardened file (e.g. task 2 re-saves rating_distribution_chart.json), which
            # re-introduces bdata encoding. This pass runs once per attempt before synthesis.
            for _jf in _get_recursive_files(workspace_dir):
                if (_jf["name"].endswith(".json") and not _jf["name"].endswith(".meta.json")
                        and looks_like_plotly_figure(os.path.join(workspace_dir, _jf["name"]))):
                    try:
                        harden_json_artifact(os.path.join(workspace_dir, _jf["name"]))
                    except Exception:
                        pass

            # 5. SYNTHESIS & CRITIQUE LOOP
            synthesizer_fallback = ["local_model"] if get_local_only() else ["gemini-4-hydrogen"]
            synthesizer_model = resolve_stage_model("Synthesizer", hierarchy.get("T2", {}).get("models", synthesizer_fallback)[0])

            critique_fallback = ["local_model"] if get_local_only() else ["gemini-4-hydrogen"]
            critique_model = resolve_stage_model("Critique", hierarchy.get("T2", {}).get("models", hierarchy.get("T3", {}).get("models", critique_fallback))[0])

            _tried_synthesizer_model: set = set()  # models that already failed here (no ping-pong)
            while True:
                with Session(engine) as session:
                    synth_task = Task(
                        project_id=project_id, 
                        instruction_id=instruction_id,
                        description=f"Lead Data Scientist ({synthesizer_model}) is synthesizing results (Attempt {workflow_attempt})...", 
                        assigned_to="Synthesizer", 
                        status="running",
                        heartbeat=datetime.now()
                    )
                    session.add(synth_task)
                    session.commit()
                    session.refresh(synth_task)

                    span = trace.span(name=f"Synthesis Attempt {workflow_attempt}")
                    trace_context.get().update({"agent_name": "Synthesizer", "task_id": str(synth_task.id), "parent_span_id": span.id, "stage": "Synthesis", "attempt": workflow_attempt, "escalation_count": None})

                    all_tasks = session.exec(select(Task).where(Task.project_id == project_id, _wf_scope)).all()
                    # Current attempt only, with short step labels: the full log (every task of
                    # every attempt, each with its whole recipe intent) grew with every replan and
                    # overflowed a 55k local context (run 9d4a82be). Per-step evidence reaches the
                    # Synthesizer through the pipeline sections below.
                    _synth_log = critique_ledger.scoped_task_log(
                        all_tasks, task_ids, instruction_id, description_cap=SYNTH_TASK_LABEL_CHARS)

                    artifacts = session.exec(select(Artifact).where(Artifact.project_id == project_id)).all()
                    artifact_evidence = []
                    for a in artifacts:
                        fname = a.content_json.get("filename")
                        fpath = os.path.join(workspace_dir, fname) if fname else None
                        # Use the actual summarized truth from the file
                        summary = summarize_artifact(fpath) if fpath else f"Artifact: {a.description}"
                        artifact_evidence.append(f"### ARTIFACT: {a.description}\nSource: {fname or 'In-Memory'}\nContent Summary: {summary}")
                    
                    context = _synth_log + \
                              "\n\n### GENERATED ARTIFACTS (THE BLACKBOARD)\n" + \
                              ( "\n\n".join(artifact_evidence) if artifact_evidence else "NO ARTIFACTS GENERATED.")

                    # The recipe DAG is the dashboard's structure (core/report_sections.py).
                    # The Synthesizer is shown that structure and its per-step evidence so it
                    # writes commentary *into* the sections rather than a free-form story the
                    # report then has to be reverse-engineered from.
                    _sections_brief = format_sections_for_prompt(build_report_sections(list(all_tasks)))
                    if _sections_brief:
                        context += "\n\n" + _sections_brief
                    if run_infeasible:
                        context += (
                            "\n\n### THE RUN STOPPED: THE REQUEST IS INFEASIBLE ON THIS DATA\n"
                            + infeasibility.format_statement(run_infeasible, markdown=False)
                            + "\nLead the narrative with this, in plain words: what was asked, "
                              "what the data shows, and the ways forward. Do not present the "
                              "unfinished steps as results or as a model failure.")

                    try:
                        synthesizer = SynthesizerAgent(model=synthesizer_model)
                        # Analyst notes (user_notes.txt) are the human's own context for this
                        # project — domain caveats, what they actually care about. Appended to
                        # the artifact context rather than added as a prompt placeholder, so
                        # no factory-default/format() coupling is introduced.
                        _notes = _read_project_notes(workspace_dir)
                        _synth_context = context
                        if _notes:
                            _synth_context += (
                                "\n\n### ANALYST NOTES (written by the user for this project)\n"
                                f"{_notes[:4000]}\n"
                                "Treat these as context and priorities from the analyst; "
                                "reflect them in the narrative where they are relevant."
                            )
                            print(f"  [Synthesis] Including {len(_notes)} chars of analyst notes.", flush=True)

                        synth_res = await synthesizer.run(SynthesizerInput(
                            objective=objective,
                            context_artifacts=_synth_context,
                            existing_narrative=None,
                            existing_takeaways=None
                        ), local_timeout=SYNTH_LOCAL_TIMEOUT_S)
                        final_synth = synth_res.content
                        span.end(output=final_synth.model_dump())

                        synth_task.status = "completed"
                        synth_task.result_json = {
                            "stdout": "Draft generated.", 
                            "narrative": final_synth.narrative, 
                            "takeaways": final_synth.key_takeaways,
                            "artifact_insights": [ins.dict() for ins in final_synth.artifact_insights],
                            # Persisted so rebuild_dashboard reproduces the same sections
                            # (a rebuild has no access to the synthesis call).
                            "section_notes": [n.dict() for n in final_synth.section_notes],
                            "model_used": synthesizer_model,
                            "usage": usage_snapshot(synth_task.id),
                        }
                        session.add(synth_task)
                        session.commit()
                        break 
                    except Exception as e:
                        _tried_synthesizer_model.add(synthesizer_model)
                        next_model = get_next_model_dynamic(synthesizer_model, hierarchy, exclude=_tried_synthesizer_model)

                        if next_model:
                            synth_task.status = "failed"
                            session.add(synth_task)
                            session.commit()
                            synthesizer_model = next_model
                            continue
                        # Every model failed. The analysis is done and the report's structure
                        # does not depend on the Synthesizer (sections come from the recipe
                        # DAG), so write the report without its prose and say so, rather
                        # than halting a finished run (9e8a4c89: all 6 steps done, no report).
                        _why = f"{type(e).__name__}: {str(e)[:300]}"
                        print(f"  [Synthesis] ⚠ No model could write the narrative ({_why}); "
                              f"reporting without it.", flush=True)
                        span.end(output={"error": _why})
                        final_synth = SynthesizerOutput(
                            narrative=(SYNTHESIS_UNAVAILABLE_PREFIX + " the model that writes the "
                                       "narrative failed (" + _why[:200] + "). The step-by-step "
                                       "results below come from the run itself and are complete."),
                            key_takeaways=["No narrative: see the step-by-step results."],
                        )
                        synthesis_failed = _why
                        synth_task.status = "failed"
                        synth_task.error = _why
                        synth_task.result_json = {
                            "stdout": "Narrative unavailable.", "synthesis_unavailable": True,
                            "narrative": final_synth.narrative, "takeaways": final_synth.key_takeaways,
                            "artifact_insights": [], "section_notes": [],
                            "model_used": synthesizer_model, "usage": usage_snapshot(synth_task.id),
                        }
                        session.add(synth_task)
                        session.commit()
                        break

            # Generate distilled markdown preview for Critique
            with Session(engine) as session:
                artifacts = session.exec(select(Artifact).where(Artifact.project_id == project_id)).all()
                distiller_cards = []
                for a in artifacts:
                    fname = a.content_json.get("filename")
                    fpath = os.path.join(workspace_dir, fname) if fname else None
                    distiller_cards.append({
                        "description": a.description,
                        "type": a.type,
                        "caption": "Artifact preview.",
                        "metadata_summary": summarize_artifact(fpath) if fpath else ""
                    })

                # Preview the dashboard as it will actually be composed: recipe sections
                # with the Synthesizer's notes merged in, so the Critique can catch a step
                # that was left without a write-up.
                _preview_sections = build_report_sections(
                    list(session.exec(select(Task).where(Task.project_id == project_id, _wf_scope)).all()))
                apply_report_section_notes(_preview_sections, final_synth.section_notes)

                dashboard_md = distill_dashboard_to_markdown(
                    narrative=final_synth.narrative,
                    takeaways=final_synth.key_takeaways,
                    cards=distiller_cards,
                    sections=_preview_sections,
                )

            # 6. CRITIQUE (approach_docs/040): judges the REPORT. Execution outcomes reach it as
            # deterministic RUN FACTS of this attempt; its task log is scoped to this attempt
            # (superseded attempts and the follow-up lane would contradict the facts).
            final_exec_failed = bool(failed_tasks or pending_tasks)
            with Session(engine) as session:
                _crit_all = session.exec(select(Task).where(Task.project_id == project_id, _wf_scope)).all()
                _order = {str(i): n for n, i in enumerate(task_ids)}
                _crit_attempt = sorted((t for t in _crit_all if str(t.id) in _order),
                                       key=lambda t: _order[str(t.id)])
                run_facts = critique_ledger.build_run_facts(_crit_attempt)
                _marker = "\n\n### GENERATED ARTIFACTS (THE BLACKBOARD)\n"
                _crit_context = (critique_ledger.scoped_task_log(_crit_all, task_ids, instruction_id)
                                 + (context[context.index(_marker):] if _marker in context else ""))
            critique = None
            print(f"  [Workflow] Quality Assurance Critique (Attempt {workflow_attempt})...", flush=True)
            _tried_critique_model: set = set()  # models that already failed here (no ping-pong)
            while True:
                with Session(engine) as session:
                    critique_task = Task(
                        project_id=project_id,
                        instruction_id=instruction_id,
                        description=f"QA Specialist ({critique_model}) is evaluating synthesis quality (Attempt {workflow_attempt})...",
                        assigned_to="Critique",
                        status="running",
                        heartbeat=datetime.now()
                    )
                    session.add(critique_task)
                    session.commit()
                    session.refresh(critique_task)

                    _critique_task_id = str(critique_task.id)  # the row expires after commit
                    span = trace.span(name=f"Critique Attempt {workflow_attempt}")
                    trace_context.get().update({"agent_name": "Critique", "task_id": str(critique_task.id), "parent_span_id": span.id, "stage": "Critique", "attempt": workflow_attempt, "escalation_count": None})

                    try:
                        critique_agent = CritiqueAgent(model=critique_model) 
                        critique_res = await critique_agent.run(CritiqueInput(
                            objective=objective,
                            context_artifacts=_crit_context,
                            synthesis_narrative=final_synth.narrative,
                            synthesis_takeaways=final_synth.key_takeaways,
                            dashboard_html=dashboard_md,  # distilled Markdown preview
                            run_facts=run_facts,
                        ))
                        critique = critique_res.content
                        span.end(output=critique.model_dump())

                        _verdict = critique_ledger.verdict_record(critique)
                        critique_task.status = "completed"
                        critique_task.result_json = {
                            "stdout": critique.critique_feedback, "model_used": critique_model,
                            "usage": usage_snapshot(critique_task.id), **_verdict}
                        session.add(critique_task)
                        session.commit()
                        break
                    except Exception as e:
                        _tried_critique_model.add(critique_model)
                        next_model = get_next_model_dynamic(critique_model, hierarchy, exclude=_tried_critique_model)
                        critique_task.status = "failed"
                        critique_task.error = f"{type(e).__name__}: {e}"[:2000]
                        session.add(critique_task)
                        session.commit()
                        if next_model:
                            critique_model = next_model
                            continue
                        # Every model raised: report anyway with no verdict instead of aborting
                        # the run before its dashboard is written.
                        span.end(output={"error": str(e)})
                        print(f"  [Critique] ⚠️ No verdict ({e}). Reporting without approval.", flush=True)
                        break

            # A Critique verdict is final for this run: no replan (approach_docs/040). Findings
            # go to the critique ledger for cross-run aggregation, not back into the pipeline.
            workflow_succeeded = bool(critique and critique.is_approved)
            redundant_plots = critique.redundant_artifacts if critique else []
            try:
                _proj = None
                with Session(engine) as session:
                    _proj = session.get(Project, project_id)
                _rid = (knowledge_report.recipe_id if knowledge_report else None) or spec_hints.get("recipe_id")
                _rec = registry.get_recipe(_rid) if _rid else None
                critique_ledger.append({
                    "project_id": str(project_id),
                    "task_id": _critique_task_id,
                    "spec": ((_proj.last_state_json or {}).get("spec_filename") if _proj else None),
                    "recipe_id": _rid,
                    "recipe_version": getattr(_rec, "version", None),
                    "plan": "recipe_compiled" if plan_is_deterministic else "planner_drafted",
                    "workflow_attempt": workflow_attempt,
                    "routing_mode": get_routing_mode(),
                    "engine_id": engine_id,
                    "exec_models": sorted({m for m in (critique_ledger.model_used(t) for t in _crit_attempt) if m}),
                    "critique_model": critique_model,
                    # The model that wrote the prose being judged: for report findings, the
                    # one being measured.
                    "synthesizer_model": synthesizer_model,
                    "prompt_version": prompt_version,
                    "run_failed": final_exec_failed,
                    **(critique_ledger.verdict_record(critique) if critique
                       else {"critique_policy": critique_ledger.CRITIQUE_POLICY, "approved": None,
                             "findings": [], "redundant_artifacts": [], "error": "no verdict"}),
                })
            except Exception as _cl_exc:
                print(f"  [Critique] ledger write skipped: {_cl_exc}", flush=True)
            break

        # Close out tasks that are still pending once the attempt loop is over: nothing will
        # ever run them. Without this they stay "pending" forever, block monitoring loops and,
        # worse, the launch route's duplicate guard, which then silently refuses the next
        # stage (project 72414bc8: a replan that SUCCEEDED left attempts 1-2's downstream
        # tasks pending, and "Add stage" returned 200 without starting anything). So this runs
        # on success too, not only when MAX_WORKFLOW_ATTEMPTS is exhausted.
        # Scoped to the PROJECT, not this attempt's task_ids: every replan leaves its own
        # never-run downstream tasks pending, and filtering on the last attempt's ids missed
        # attempts 1..N-1 (runs 4653ffae/50bd2bf3/22b8557a all kept 2-attempt-old pendings).
        _exhausted = not workflow_succeeded or final_exec_failed
        with Session(engine) as session:
            leftover = session.exec(
                select(Task).where(Task.project_id == project_id, _wf_scope, Task.status == "pending")
            ).all()
            for _t in leftover:
                _t.status = "failed"
                _t.error = (f"Blocked: an earlier step found the request infeasible "
                            f"({infeasibility.headline(run_infeasible)}); task never ran."
                            if run_infeasible else
                            "Workflow exhausted max planning attempts; task never ran." if _exhausted
                            else "Superseded by a later planning attempt; task never ran.")
                session.add(_t)
            if leftover:
                print(f"  [Workflow] Closed {len(leftover)} never-run pending task(s) "
                      f"({'blocked by an infeasible step' if run_infeasible else 'max attempts exhausted' if _exhausted else 'superseded by a replan'}).", flush=True)
            session.commit()

        # 7. FINAL REPORTING
        with Session(engine) as session:
            reporting_task = Task(
                project_id=project_id, instruction_id=instruction_id,
                description="Publishing final dashboard and research reports...",
                assigned_to="System", status="running", heartbeat=datetime.now()
            )
            session.add(reporting_task)
            session.commit()

            # This stage's artifacts only (approach_docs/042).
            from gads.core.stages import stage_tasks as _stage_tasks, stage_artifacts as _stage_artifacts
            artifacts = _stage_artifacts(session, project_id,
                                         _stage_tasks(session, project_id, instruction_id), instruction_id)
            filtered_artifacts = [a for a in artifacts if not any(r.lower() in a.description.lower() for r in (redundant_plots or []))]

            create_master_reports(
                project_id=project_id, workspace_dir=workspace_dir,
                narrative=final_synth.narrative if final_synth else "Workflow halted.",
                takeaways=final_synth.key_takeaways if final_synth else ["No takeaways."],
                artifacts=filtered_artifacts,
                artifact_insights=final_synth.artifact_insights if final_synth else [],
                section_notes=final_synth.section_notes if final_synth else [],
                instruction_id=instruction_id,
            )

            # Export code bundle: .py script and .ipynb notebook
            try:
                py_path = export_python_script(project_id, workspace_dir, instruction_id)
                nb_path = export_notebook(project_id, workspace_dir, instruction_id)
                print(f"  [Reporting] Exported code bundle: {os.path.basename(py_path)}, {os.path.basename(nb_path)}", flush=True)
            except Exception as e:
                print(f"  [Reporting] Warning: Code bundle export failed: {e}", flush=True)

            # Copy applied recipe into workspace for reproducibility
            try:
                applied_recipe_id = (knowledge_report.recipe_id if knowledge_report else None) or spec_hints.get("recipe_id")
                if applied_recipe_id:
                    recipe_src = registry.get_recipe_filepath(applied_recipe_id)
                    dest = copy_applied_recipe(recipe_src, workspace_dir)
                    if dest:
                        print(f"  [Reporting] Copied applied recipe: {os.path.basename(dest)}", flush=True)
            except Exception as e:
                print(f"  [Reporting] Warning: Recipe copy failed: {e}", flush=True)

            proj = session.get(Project, project_id)
            if proj:
                proj.narrative = final_synth.narrative if final_synth else "Workflow halted."
                if run_infeasible:
                    proj.narrative = infeasibility.narrative(
                        run_infeasible, final_synth.narrative if final_synth else None)
                proj.takeaways = final_synth.key_takeaways if final_synth else ["No takeaways."]
            
            rtask = session.get(Task, reporting_task.id)
            if rtask: rtask.status = "completed"
            session.add(proj)
            session.commit()
            hub = ExecutionHub(session)
            hub.create_outbox_event("WORKFLOW_FINAL_RESULT", {"project_id": str(project_id)})
            session.commit()

            # DIAL LEDGER (approach_docs/013): one record per completed run — the
            # accumulating evidence for the rung × engine pass/fail grid. "pass"
            # requires an approved synthesis AND zero failed tasks (a run can produce
            # a dashboard while an execution task failed, e.g. 835cf36c). Fail-open
            # ADVISORY agents are excluded: the CompletenessVerifier is designed so
            # its own crash never affects the workflow, so its failure is harness
            # noise, not a failure of the delegated work (first hit: run 7d07a611).
            # Judgment/prose stages, not execution: their failure is not an execution failure
            # (critique_policy 2). A failed Synthesizer is recorded as synthesis_failed below.
            _advisory_agents = ("CompletenessVerifier", "Synthesizer")
            failed_count = len([
                t for t in session.exec(
                    select(Task).where(Task.project_id == project_id, _wf_scope, Task.status == "failed")
                ).all()
                if t.assigned_to not in _advisory_agents
            ])
            # pass@model vs pass@model+fallback (approach_docs/019): one implementation,
            # shared with the run scorecard (gads.eval). See dial.node_attribution.
            _attr = node_attribution(session.exec(
                select(Task).where(Task.project_id == project_id, _wf_scope,
                                   Task.status.in_(["completed", "failed"]))
                .order_by(Task.created_at)
            ).all())
            _n_failed = _attr["failed_nodes"]
            _n_exec = _attr["exec_nodes"]
            _n_native_fb = _attr["native_fallback"]
            _n_cloud_fb = _attr["cloud_fallback"]
            _n_native_primary = _attr["native_primary"]
            _n_fb = _attr["fallback_pass"]
            _n_attempted = _attr["attempted_nodes"]
            _n_model = _attr["model_pass"]
            _pass_at_model = _attr["pass_at_model"]
            if _n_attempted or _n_exec:
                print(f"  [Dial] run_mode={get_run_mode()} | pass@model="
                      f"{_n_model}/{_n_attempted} ({_pass_at_model}) | fallback-assisted: "
                      f"{_n_fb} ({_n_native_fb} native, {_n_cloud_fb} cloud) | "
                      f"native-by-policy: {_n_native_primary} | failed: {_n_failed}", flush=True)

            append_ledger({
                "project_id": str(project_id),
                # Project stages (approach_docs/042): one row per stage, never per project.
                **({"stage_no": stage_no, "instruction_id": str(instruction_id)}
                   if stage_no > 1 or stage_info.get("earlier") else {}),
                "spec": ((proj.last_state_json or {}).get("spec_filename")
                         if proj and stage_no <= 1 else None),
                "recipe_id": (dial_info or {}).get("recipe_id"),
                "rung": (dial_info or {}).get("rung"),
                "task_rungs": (dial_info or {}).get("task_rungs"),
                "selection": (dial_info or {}).get("selection"),
                "routing_mode": get_routing_mode(),
                "pinned_model": get_pinned_model(),
                "run_mode": get_run_mode(),
                # Where task code ran (023: the ledger must tell local and remote runs apart).
                "sandbox_backend": project_backend(str(project_id)),
                # A fine-tuned checkpoint is a DISTINCT engine, never a
                # continuation of the baseline (approach_docs/031 §5).
                "engine_id": engine_id,
                # Policy 2 (approach_docs/040): outcome is execution only; the Critique's
                # verdict, an LLM judgment, is its own field. Policy-1 rows (no
                # critique_policy) required approval for both outcome and workflow_succeeded.
                "outcome": ("infeasible" if run_infeasible else
                            "pass" if failed_count == 0 else "fail"),
                "workflow_succeeded": failed_count == 0 and not run_infeasible,
                # approach_docs/045: present on every row from policy 1 on, so a row without
                # it predates the escape hatch (such runs read as plain failures).
                "infeasibility_policy": 1,
                **({"synthesis_failed": synthesis_failed} if synthesis_failed else {}),
                **({"infeasible": {k: run_infeasible.get(k) for k in ("code", "kind", "source")}}
                   if run_infeasible else {}),
                "critique_approved": (critique.is_approved if critique is not None else None),
                "critique_policy": critique_ledger.CRITIQUE_POLICY,
                "failed_tasks": failed_count,
                "workflow_attempts": workflow_attempt,
                # pass@model reporting — model-only vs fallback-assisted (never collapsed).
                "exec_nodes": _n_exec,
                # Nodes the model was actually asked to do — the honest pass@model base.
                # Includes failed_nodes (exhausted, never completed) since 2026-09-15;
                # records without "failed_nodes" used a completed-only base and read high.
                "attempted_nodes": _n_attempted,
                "failed_nodes": _n_failed,
                "native_primary": _n_native_primary,
                "infeasible_nodes": _attr.get("infeasible_nodes", 0),
                # approach_docs/046: a simplified step is a different task than drawing the
                # chart; compare pass@model within one chart mode.
                "chart_mode": get_chart_mode(),
                "nodes_simplified": sorted({
                    (t.postcondition_json or {}).get("recipe_node_id")
                    for t in session.exec(select(Task).where(
                        Task.project_id == project_id, _wf_scope)).all()
                    if (t.postcondition_json or {}).get("figure")} - {None}),
                "model_pass": _n_model,
                "fallback_pass": _n_fb,
                "native_fallback": _n_native_fb,
                "cloud_fallback": _n_cloud_fb,
                "pass_at_model": _pass_at_model,
            })

    except Exception as e:
        print(f"❌ FATAL ERROR: {traceback.format_exc()}")
        from gads.core.llm import LocalModelUnavailable
        from gads.core.infra_signals import LOCAL_MODEL_HALT
        # LM Studio ejected local_model and it did not come back (or other weights did):
        # an infrastructure halt, which the scorecard marks void rather than a model failure.
        _reason = (f"{LOCAL_MODEL_HALT}: {e}" if isinstance(e, LocalModelUnavailable)
                   else f"Fatal system error: {str(e)}")
        with Session(engine) as session:
            _mark_workflow_failed(session, project_id, _reason)
    finally:
        from gads.core.llm import trace_context
        _ctx = {}
        try:
            _ctx = trace_context.get() or {}
            _finalize_workflow_trace(trace, project_id, prompt_version, recipe_id=_ctx.get("recipe_id"),
                                     instruction_id=instruction_id)
        except Exception as label_exc:
            print(f"  [Telemetry] Failed to label trace outcome: {label_exc}", flush=True)
        trace_context.reset(ctx_token)
        trace.end()
        tracing.flush()
        tracing.forget_export(int(trace.trace_id, 16))
        # STAGE RECORD (approach_docs/042): outputs, outcome, metrics; copies this stage's
        # run-level files into stages/<NN>_<slug>/. Before the scorecard, which reads it.
        if stage_info:
            try:
                with Session(engine) as _ss:
                    _p = _ss.get(Project, project_id)
                    _narr = (_p.narrative or "") if _p else ""
                    # The FINAL attempt decides, as in the scorecard: a step that failed in
                    # an attempt a replan then recovered is history. Counting every attempt
                    # recorded a recovered stage as "failed", and available_kinds then hid
                    # its outputs (the EDA manifest) from every later stage (72414bc8).
                    _last_plan = _ss.exec(select(func.max(Task.created_at)).where(
                        Task.project_id == project_id, _wf_scope,
                        Task.assigned_to == "Planner")).one()
                    _fq = select(Task).where(
                        Task.project_id == project_id, _wf_scope, Task.status == "failed",
                        Task.assigned_to.notin_(("CompletenessVerifier", "Synthesizer")))
                    if _last_plan is not None:
                        _fq = _fq.where(Task.created_at >= _last_plan)
                    _nfail = len(_ss.exec(_fq).all())
                _status = ("cancelled" if "[CANCELLED]" in _narr else
                           "halted" if "[HALTED]" in _narr else
                           "infeasible" if _narr.startswith(infeasibility.NARRATIVE_PREFIX) else
                           "failed" if _nfail else "completed")
                _rid = (_ctx.get("recipe_id") if isinstance(_ctx, dict) else None)
                _rec = registry.get_recipe(_rid) if _rid else None
                await asyncio.to_thread(_stages.end_stage, project_id, instruction_id, _status,
                                        _rid, [p.model_dump() for p in (getattr(_rec, "provides", None) or [])])
            except Exception as _st_exc:
                print(f"  [Stages] stage record skipped: {type(_st_exc).__name__}: {_st_exc}", flush=True)
        # RUN SCORECARD (gads.eval): one code-only eval object per execution, written to
        # research/evals/<project_id>.json on EVERY exit path (completed, halted, cancelled,
        # fatal error), since the failed runs are the ones a scorecard matters most for.
        # Off-thread (DB reads, file reads, a git call) and fail-open: score_and_write never
        # raises, and a scoring problem must not surface as a workflow error.
        try:
            from gads.eval.scorecard import score_and_write
            await asyncio.to_thread(score_and_write, project_id,
                                    stage_no if stage_info else None)
        except Exception as _eval_exc:
            # CancelledError (a BaseException) propagates: swallowing it here would turn a
            # task cancellation into a normal return. The CLI backfill covers that run.
            print(f"  [Eval] scorecard skipped: {type(_eval_exc).__name__}", flush=True)

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket, last_seq: int = 0):
    # The route policy resolved the caller; bus delivers (broadcast AND replay) only the
    # events of projects this caller owns (all of them for the admin).
    caller = current_user(websocket)
    await bus.connect(websocket, caller)
    if last_seq > 0: await bus.replay_events(websocket, last_seq)
    try:
        while True: await websocket.receive_text()
    except WebSocketDisconnect: bus.disconnect(websocket)

@app.get("/specs")
def list_specs():
    specs_dir = Path("specs").resolve()
    if not specs_dir.exists():
        return []
    files = sorted([f for f in specs_dir.iterdir() if f.is_file() and f.suffix == ".md"], key=lambda f: f.name)

    # Read spec contents once for retroactive matching
    spec_contents: Dict[str, str] = {}
    for f in files:
        try:
            spec_contents[f.name] = f.read_text(encoding="utf-8")
        except Exception:
            pass

    def _strip_injected(content: str) -> str:
        """Strip lines injected by fast_mode (sample_rows) for content comparison."""
        return re.sub(r"sample_rows:\s*\d+\n?", "", content)

    # Build last_used_at map from DB: max project.created_at per spec_filename.
    # Also retroactively tag old projects that predate spec_filename tracking by
    # matching their workspace workflow_spec.md content against known spec files.
    last_used_map: Dict[str, str] = {}
    with Session(engine) as session:
        projects = session.exec(select(Project)).all()
        needs_flush = False
        for p in projects:
            state = dict(p.last_state_json or {})   # copy: in-place is not saved
            fname = state.get("spec_filename")

            # Retroactive match for projects missing spec_filename
            if not fname:
                ws_spec = Path(f"{WORKSPACE_ROOT}/{p.id}/workflow_spec.md")
                if ws_spec.exists():
                    try:
                        ws_content = _strip_injected(ws_spec.read_text(encoding="utf-8"))
                        for candidate, raw in spec_contents.items():
                            if ws_content == _strip_injected(raw):
                                fname = candidate
                                state["spec_filename"] = fname
                                p.last_state_json = state
                                session.add(p)
                                needs_flush = True
                                break
                    except Exception:
                        pass

            if fname:
                ts = p.created_at.isoformat()
                if fname not in last_used_map or ts > last_used_map[fname]:
                    last_used_map[fname] = ts

        if needs_flush:
            session.commit()

    # Sort: most recently used first, then by created_at desc for unused
    def _sort_key(f):
        used = last_used_map.get(f.name)
        return (0 if used else 1, used or "", -f.stat().st_mtime)

    files = sorted(files, key=_sort_key)

    result = []
    for f in files:
        stat = f.stat()
        result.append({
            "filename": f.name,
            "created_at": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            "last_used_at": last_used_map.get(f.name),
        })
    return result

@app.get("/specs/{filename}")
def get_spec_content(filename: str):
    specs_dir = Path("specs").resolve()
    target = (specs_dir / filename).resolve()
    if not target.is_relative_to(specs_dir) or target.suffix != ".md":
        raise HTTPException(status_code=400, detail="Invalid path")
    if not target.exists():
        raise HTTPException(status_code=404, detail="Spec file not found")
    try:
        return {"content": target.read_text(encoding='utf-8')}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read spec: {e}")

class SpecContent(BaseModel):
    content: str

@app.post("/specs/{filename}")
def save_spec_content(filename: str, req: SpecContent):
    specs_dir = Path("specs").resolve()
    target = (specs_dir / filename).resolve()
    if not target.is_relative_to(specs_dir) or target.suffix != ".md":
        raise HTTPException(status_code=400, detail="Invalid path")
    try:
        target.write_text(req.content, encoding='utf-8')
        return {"status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save spec: {e}")

class SpecLaunchRequest(BaseModel):
    filename: str
    launch_workflow: bool = True
    fast_mode: bool = False
    disable_recipes: bool = False

@app.post("/projects/from-spec", response_model=ProjectResponse)
async def launch_from_spec(req: SpecLaunchRequest, background_tasks: BackgroundTasks,
                           caller: Caller = Depends(current_user)):
    await require_home_model(caller)  # from-spec is admin-only: the caller owns the new project
    specs_dir = Path("specs").resolve()
    target = (specs_dir / req.filename).resolve()
    if not target.is_relative_to(specs_dir) or target.suffix != ".md":
        raise HTTPException(status_code=400, detail="Invalid path")
    if not target.exists():
        raise HTTPException(status_code=404, detail="Spec file not found")
    
    datasets_root = Path(config.datasets_root()).resolve()

    try:
        content = target.read_text(encoding='utf-8')
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read spec: {e}")

    # Parse YAML frontmatter
    yaml_data = {}
    objective = content
    if content.startswith("---"):
        parts = content.split("---", 2)
        if len(parts) >= 3:
            try:
                yaml_data = yaml.safe_load(parts[1]) or {}
                objective = parts[2].strip()
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Invalid YAML frontmatter: {e}")

    try:
        meta = ProjectSpecMetadata(**yaml_data)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Schema validation failed: {e}")

    # Taxonomy tags (018) — fail-soft: log problems, don't block the launch.
    if isinstance(yaml_data.get("taxonomy"), dict):
        try:
            from gads.core import taxonomy as tx
            tax_result = tx.validate_tags(yaml_data["taxonomy"])
            for msg in tax_result["errors"]:
                print(f"[taxonomy] spec '{req.filename}': ERROR {msg}")
            for msg in tax_result["warnings"]:
                print(f"[taxonomy] spec '{req.filename}': warning {msg}")
        except Exception as e:
            print(f"[taxonomy] validation skipped for '{req.filename}': {e}")

    # Pre-flight validation
    # 1. Datasets
    for ds in meta.datasets:
        ds_path = (datasets_root / ds).resolve()
        if not ds_path.is_relative_to(datasets_root) or not ds_path.exists():
            raise HTTPException(status_code=400, detail=f"Dataset not found or invalid: {ds}")
            
    # 2. Recipes
    for recipe in meta.recipes:
        try:
            registry.get_raw_recipe(recipe)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Recipe not found: {recipe}")

    # 3. Upstream project (artifacts_from). Validated BEFORE the workspace is created so a
    # bad reference fails the launch cleanly rather than mid-transaction.
    upstream_id: Optional[uuid.UUID] = None
    if meta.artifacts_from:
        try:
            upstream_id = uuid.UUID(str(meta.artifacts_from))
        except ValueError:
            raise HTTPException(status_code=400,
                                detail=f"artifacts_from is not a UUID: {meta.artifacts_from}")
        with Session(engine) as _s:
            _up = _s.get(Project, upstream_id)
            # Another user's project reads as "not found" (no existence leak). from-spec is
            # admin-only today; this keeps artifacts_from safe if a tester route ever reaches it.
            if _up is not None and not tenancy.owns_project(caller, upstream_id, session=_s):
                _up = None
            if not _up:
                raise HTTPException(status_code=400,
                                    detail=f"artifacts_from project not found: {upstream_id}")
            # Require it to have produced something. A run still in flight would be linked
            # mid-write, and its manifest may not exist yet.
            _running = _s.exec(select(Task).where(Task.project_id == upstream_id,
                                                  Task.status.in_(["pending", "running"]))).first()
            if _running:
                raise HTTPException(
                    status_code=409,
                    detail=f"artifacts_from project {upstream_id} still has work in flight; "
                           "wait for it to finish.")
        if not os.path.isdir(f"{WORKSPACE_ROOT}/{upstream_id}"):
            raise HTTPException(status_code=400,
                                detail=f"artifacts_from workspace missing on disk: {upstream_id}")

    # Transactional Execution
    with Session(engine) as session:
        project_name = meta.name or f"Project {datetime.now().strftime('%m-%d %H:%M')} (from spec)"
        project = Project(name=project_name, objective=objective, owner_id=caller.id, last_state_json={"fast_mode": req.fast_mode, "disable_recipes": meta.disable_recipes or req.disable_recipes, "spec_filename": req.filename})
        session.add(project)
        session.flush() # Get ID without fully committing yet
        
        instruction_content = objective
        if meta.recipes:
            instruction_content += f"\\n\\n--- PREFERRED RECIPES ---\\nPlease prioritize the following recipes for this objective: {', '.join(meta.recipes)}"
            
        instruction = Instruction(project_id=project.id, content=instruction_content, kind="stage")
        session.add(instruction)
        
        workspace_dir = f"{WORKSPACE_ROOT}/{project.id}"
        
        try:
            os.makedirs(workspace_dir, exist_ok=True)
            for ds in meta.datasets:
                ds_path = (datasets_root / ds).resolve()
                _mount_external_dataset(workspace_dir, str(ds_path))

            # Upstream artifacts land in `upstream/`, after the datasets so a name clash
            # cannot overwrite one of them (they are in different directories anyway).
            if upstream_id is not None:
                _mount_upstream_artifacts(workspace_dir, upstream_id)
            
            # If fast_mode is enabled, inject sample_rows: 50000 into frontmatter
            spec_content_to_write = content
            if req.fast_mode:
                if content.startswith("---"):
                    parts = content.split("---", 2)
                    if len(parts) >= 3:
                        try:
                            frontmatter_data = yaml.safe_load(parts[1]) or {}
                            frontmatter_data["sample_rows"] = 50000
                            new_yaml_str = yaml.dump(frontmatter_data, default_flow_style=False).strip()
                            spec_content_to_write = f"---\n{new_yaml_str}\n---\n{parts[2]}"
                        except Exception as e:
                            print(f"Error updating frontmatter for fast_mode: {e}")
                else:
                    spec_content_to_write = f"---\nsample_rows: 50000\n---\n{content}"

            # Write spec to workspace so the workflow's SpecDrafter stage can skip drafting
            spec_dest = Path(workspace_dir) / "workflow_spec.md"
            spec_dest.write_text(spec_content_to_write, encoding="utf-8")
        except Exception as e:
            # Rollback DB and filesystem
            session.rollback()
            if os.path.exists(workspace_dir):
                import shutil
                shutil.rmtree(workspace_dir)
            raise HTTPException(status_code=500, detail=f"Failed to setup workspace: {e}")

        session.commit()
        session.refresh(project)
        
        if req.launch_workflow:
            if project.id in ACTIVE_WORKFLOWS: raise HTTPException(status_code=400, detail="Workflow already in progress")
            ACTIVE_WORKFLOWS.add(project.id)
            background_tasks.add_task(run_agent_workflow_wrapper, project.id, objective, instruction.id)
        
        current_files = _get_recursive_files(workspace_dir)
        instructions = session.exec(select(Instruction).where(Instruction.project_id == project.id).order_by(Instruction.created_at.asc())).all()
        
        return ProjectResponse(
            project=ProjectRead.from_orm(project), 
            files=[f["name"] for f in current_files],
            instructions=[InstructionRead.from_orm(i) for i in instructions]
        )


@app.get("/projects/{project_id}", response_model=Dict[str, Any])
async def get_project_details(project_id: uuid.UUID):
    with Session(engine) as session:
        project = session.get(Project, project_id)
        if not project: raise HTTPException(status_code=404, detail="Project not found")
        tasks = session.exec(select(Task).where(Task.project_id == project_id)).all()
        artifacts = session.exec(select(Artifact).where(Artifact.project_id == project_id)).all()
        instructions = session.exec(select(Instruction).where(Instruction.project_id == project_id).order_by(Instruction.created_at.asc())).all()

        p_data = ProjectRead.from_orm(project)
        if instructions:
            p_data.first_instruction = instructions[0].content
        
        # Check if running
        threshold = datetime.now() - timedelta(minutes=2)
        running_tasks = [t for t in tasks if t.status == "running" and t.heartbeat and t.heartbeat > threshold]
        p_data.is_running = len(running_tasks) > 0
        p_data.has_dashboard = os.path.exists(f"{WORKSPACE_ROOT}/{project_id}/final_dashboard.html")
        p_data.has_report = os.path.exists(f"{WORKSPACE_ROOT}/{project_id}/research_report.md")

        return {
            "project": p_data,
            "tasks": tasks,
            "artifacts": artifacts,
            "instructions": instructions,
            "taxonomy": (project.last_state_json or {}).get("taxonomy"),
            "taxonomy_source": (project.last_state_json or {}).get("taxonomy_source"),
        }

@app.get("/projects", response_model=List[ProjectRead])
async def list_projects(caller: Caller = Depends(current_user)):
    with Session(engine) as session:
        q = select(Project).order_by(Project.created_at.desc())
        if not caller.is_admin:
            q = q.where(Project.owner_id == caller.id)
        projects = session.exec(q).all()
        results = []
        for p in projects:
            p_data = ProjectRead.from_orm(p)
            p_data.has_dashboard = os.path.exists(f"{WORKSPACE_ROOT}/{p.id}/final_dashboard.html")
            p_data.has_report = os.path.exists(f"{WORKSPACE_ROOT}/{p.id}/research_report.md")

            # Fetch first instruction
            first_instr = session.exec(select(Instruction).where(Instruction.project_id == p.id).order_by(Instruction.created_at.asc())).first()
            if first_instr:
                p_data.first_instruction = first_instr.content

            # Check for failed tasks
            failed_tasks = session.exec(select(Task).where(Task.project_id == p.id, Task.status == "failed")).all()
            p_data.has_failed_tasks = len(failed_tasks) > 0

            # Check if running
            threshold = datetime.now() - timedelta(minutes=2)
            active_running = session.exec(select(Task).where(
                Task.project_id == p.id, 
                Task.status == "running", 
                Task.heartbeat > threshold
            )).all()
            p_data.is_running = len(active_running) > 0

            results.append(p_data)
        return results
@app.post("/projects", response_model=ProjectResponse)
async def create_project(req: ProjectCreateRequest, background_tasks: BackgroundTasks,
                         caller: Caller = Depends(current_user)):
    if req.objective.strip():  # before anything is created
        _owner = caller
        if req.existing_project_id:
            try:
                _eid = uuid.UUID(req.existing_project_id)
                if tenancy.owns_project(caller, _eid):
                    _owner = tenancy.owner_of_project(_eid)
            except ValueError:
                pass
        require_model_keys(_owner)
        await require_home_model(_owner)
    with Session(engine) as session:
        if req.existing_project_id:
            try:
                existing_id = uuid.UUID(req.existing_project_id)
            except ValueError:
                raise HTTPException(status_code=404, detail="Project not found")
            project = session.get(Project, existing_id)
            if not project or not tenancy.owns_project(caller, existing_id, session):
                raise HTTPException(status_code=404, detail="Project not found")

            # Reset cancelled status if resuming
            if project.narrative and "[CANCELLED]" in project.narrative:
                project.narrative = None
            
            # Save fast_mode state
            state = dict(project.last_state_json or {})   # copy: in-place is not saved
            state["fast_mode"] = req.fast_mode
            state["disable_recipes"] = req.disable_recipes
            project.last_state_json = state
            
            # Update objective if provided (for shell projects)
            if req.objective:
                project.objective = req.objective
            session.add(project)
            session.commit()
            session.refresh(project)
        else:
            project = Project(name=req.name, objective=req.objective, owner_id=caller.id, last_state_json={"fast_mode": req.fast_mode, "disable_recipes": req.disable_recipes})
            session.add(project)
            session.commit()
            session.refresh(project)

        # 0. Duplicate Prevention
        # Check if there are already active tasks for this project
        active_tasks = session.exec(select(Task).where(Task.project_id == project.id, Task.status.in_(["pending", "running"]))).all()
        if active_tasks:
            print(f"    [Workflow] Duplicate thread blocked for project {project.id} (found {len(active_tasks)} active tasks).")
            # Return current state without spawning a new background task
            current_files = _get_recursive_files(f"{WORKSPACE_ROOT}/{project.id}")
            instructions = session.exec(select(Instruction).where(Instruction.project_id == project.id).order_by(Instruction.created_at.asc())).all()
            return ProjectResponse(
                project=ProjectRead.from_orm(project), 
                files=[f["name"] for f in current_files],
                instructions=[InstructionRead.from_orm(i) for i in instructions]
            )

        # Create Instruction record
        instr_id = None
        if req.objective.strip():
            instruction = Instruction(project_id=project.id, content=req.objective, kind="stage")
            session.add(instruction)
            session.commit()
            session.refresh(instruction)
            instr_id = instruction.id

        workspace_dir = f"{WORKSPACE_ROOT}/{project.id}"
        os.makedirs(workspace_dir, exist_ok=True)
        current_files = _get_recursive_files(workspace_dir)

        if req.objective.strip():
            ACTIVE_WORKFLOWS.add(project.id)
            background_tasks.add_task(run_agent_workflow_wrapper, project.id, req.objective, instr_id)

        # Fetch instructions to return
        instructions = session.exec(select(Instruction).where(Instruction.project_id == project.id).order_by(Instruction.created_at.asc())).all()

        return ProjectResponse(
            project=ProjectRead.from_orm(project), 
            files=[f["name"] for f in current_files],
            instructions=[InstructionRead.from_orm(i) for i in instructions]
        )
def _mount_external_dataset(workspace_dir: str, host_path: str):
    """Make an external dataset available in a project workspace.

    Datasets under `GADS_DATASETS_ROOT` are **symlinked**, not copied. That root is bind
    mounted into the sandbox READ-ONLY at the identical path, so the link resolves on both
    host and container while task code physically cannot write through it. This is what
    makes the link safe: the 2026-05 incident (generated code overwrote an original Kaggle
    train.csv) happened because the mount was writable, and copying was the workaround —
    at the cost of ~17GB of duplicated datasets across workspaces (one 144MB file had 89
    copies). The read-only mount removes the hazard without the duplication.

    Anything outside that root is still **copied**: an arbitrary host path is not mounted
    into the sandbox, so a symlink to it would dangle inside the container.
    """
    import shutil
    if not os.path.lexists(host_path):
        raise FileNotFoundError(f"Path not found: {host_path}")

    os.makedirs(workspace_dir, exist_ok=True)
    filename = os.path.basename(host_path)
    target_path = os.path.join(workspace_dir, filename)

    if os.path.lexists(target_path):
        if os.path.islink(target_path) or os.path.isfile(target_path):
            os.unlink(target_path) if os.path.islink(target_path) else os.remove(target_path)

    src = os.path.realpath(host_path)
    root = os.path.realpath(DATASETS_ROOT)
    inside_mounted_root = os.path.commonpath([src, root]) == root if os.path.isdir(root) else False

    if inside_mounted_root:
        try:
            os.symlink(src, target_path)
            print(f"  [Dataset] Linked '{filename}' (read-only source, no copy)", flush=True)
            return
        except Exception as e:
            print(f"  [Dataset] Symlink failed ({e}); falling back to copy.", flush=True)

    try:
        shutil.copy2(host_path, target_path)
        print(f"  [Dataset] Copied '{filename}' (outside the read-only datasets root)", flush=True)
    except Exception as e:
        raise Exception(f"Failed to copy dataset: {e}")

#

# Noise from the upstream run that a downstream task never needs: the rendered report,
# the replay notebook/script, and the spec/recipe copies. Data and manifests are what
# make a run reusable.
_UPSTREAM_SKIP = ("final_dashboard.html", "workflow_execution.ipynb",
                  "workflow_execution.py", "workflow_spec.md")


def _mount_upstream_artifacts(workspace_dir: str, upstream_id: uuid.UUID) -> List[str]:
    """Expose a finished project's artifacts inside `<workspace>/upstream/`.

    Linked with RELATIVE symlinks (`../../<upstream_id>/<file>`), which is what makes this
    work at all: the sandbox bind-mounts the whole workspaces root, but at a DIFFERENT path
    inside the container (`/app/workspaces`) than on the host. An absolute host symlink
    would therefore dangle in the sandbox — only the relative form resolves identically in
    both. (Datasets can use absolute links because that root is mounted at the same path;
    workspaces cannot.) Verified in-container before this was built.

    Mounted under `upstream/` rather than the workspace root so an upstream file can never
    shadow the downstream spec's own `datasets:` entry — an EDA workspace still contains the
    source CSV it profiled, so a flat mount would collide by construction.

    Read-only by convention, not by permission: these are symlinks into a live workspace, so
    downstream code MUST NOT write through them. The transform recipe writes its outputs to
    the downstream workspace root.
    """
    src_dir = f"{WORKSPACE_ROOT}/{upstream_id}"
    if not os.path.isdir(src_dir):
        raise FileNotFoundError(f"Upstream workspace not found: {upstream_id}")

    dest_dir = os.path.join(workspace_dir, "upstream")
    os.makedirs(dest_dir, exist_ok=True)

    linked: List[str] = []
    for name in sorted(os.listdir(src_dir)):
        if name in _UPSTREAM_SKIP or name.startswith("."):
            continue
        if not os.path.isfile(os.path.join(src_dir, name)):
            continue
        target = os.path.join(dest_dir, name)
        if os.path.lexists(target):
            os.unlink(target)
        os.symlink(os.path.join("..", "..", str(upstream_id), name), target)
        linked.append(name)

    print(f"  [Upstream] Linked {len(linked)} artifact(s) from {upstream_id} "
          f"into upstream/ ({', '.join(linked[:6])}{'…' if len(linked) > 6 else ''})",
          flush=True)
    return linked


async def _probe_file_schema(executor: ExecutionManager, project_id: uuid.UUID, filename: str) -> Optional[Dict[str, Any]]:
    """Rich, time-capped schema + distribution profiling for CSV, Parquet, and text files."""
    print(f"    [DataAnalyzer] Profiling {filename}...", flush=True)

    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if ext in ("csv", "parquet"):
        code = f"""
import pandas as pd, numpy as np, json
try:
    if "{filename}".endswith(".csv"):
        df = pd.read_csv("{filename}", nrows=5000)
    else:
        import pyarrow.parquet as pq
        df = pq.read_table("{filename}").to_pandas().head(5000)

    schema = {{str(k): str(v) for k, v in df.dtypes.items()}}
    row_count = len(df)

    null_rates = {{k: round(float(v), 4)
                   for k, v in df.isnull().mean().items() if v > 0}}

    cardinality = {{}}
    imbalance_stats = {{}}
    for col in df.columns:
        n_uniq = df[col].nunique()
        if n_uniq <= 20 or (row_count > 0 and n_uniq / row_count < 0.005):
            vc = df[col].value_counts(normalize=True).head(8)
            cardinality[col] = {{str(k): round(float(v), 4) for k, v in vc.items()}}
            
            vc_counts = df[col].value_counts()
            if len(vc_counts) >= 2:
                min_count = float(vc_counts.min())
                max_count = float(vc_counts.max())
                ratio = round(max_count / min_count, 4) if min_count > 0 else 1.0
                minority_frac = round(min_count / max(row_count, 1), 4)
                imbalance_stats[col] = {{
                    "imbalance_ratio": ratio,
                    "minority_class_frac": minority_frac
                }}

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_stats = {{}}
    for col in numeric_cols[:8]:
        s = df[col].dropna()
        if len(s):
            numeric_stats[col] = {{
                "min": float(s.min()), "max": float(s.max()),
                "mean": round(float(s.mean()), 4), "std": round(float(s.std()), 4)
            }}

    def _ser(v):
        if isinstance(v, float) and v != v: return None
        if hasattr(v, "item"): return v.item()
        return v if isinstance(v, (str, int, float, bool, type(None))) else str(v)

    sample = [{{k: _ser(row[k]) for k in row}} for row in df.head(3).to_dict(orient="records")]

    print("PROFILE_JSON:" + json.dumps({{
        "schema": schema, "row_count": row_count,
        "null_rates": null_rates, "cardinality": cardinality,
        "imbalance_stats": imbalance_stats,
        "numeric_stats": numeric_stats, "sample": sample
    }}))
except Exception as e:
    print("PROFILE_JSON:" + json.dumps({{"error": str(e)}}))
""".strip()

    elif ext in ("xlsx", "xls"):
        code = f"""
import pandas as pd, json
try:
    xl = pd.ExcelFile("{filename}")
    sheets = xl.sheet_names
    profiles = {{}}
    for sheet in sheets[:3]:
        df = xl.parse(sheet, nrows=1000)
        profiles[sheet] = {{
            "schema": {{str(k): str(v) for k, v in df.dtypes.items()}},
            "rows_sampled": len(df),
            "sample": df.head(3).fillna("").to_dict(orient="records")
        }}
    print("PROFILE_JSON:" + json.dumps({{"type": "excel", "excel_sheets": sheets, "profiles": profiles}}))
except Exception as e:
    print("PROFILE_JSON:" + json.dumps({{"error": str(e)}}))
""".strip()

    elif ext == "json":
        code = f"""
import json, pandas as pd
try:
    with open("{filename}") as f:
        data = json.load(f)
    if isinstance(data, list) and data and isinstance(data[0], dict):
        df = pd.DataFrame(data[:1000])
        schema = {{str(k): str(v) for k, v in df.dtypes.items()}}
        result = {{"type": "records", "schema": schema, "row_count": len(data), "sample": data[:3]}}
    elif isinstance(data, dict):
        result = {{"type": "object", "top_level_keys": list(data.keys())[:20],
                   "sample": {{k: str(v)[:100] for k, v in list(data.items())[:5]}}}}
    else:
        result = {{"type": "array", "length": len(data)}}
    print("PROFILE_JSON:" + json.dumps(result))
except Exception as e:
    print("PROFILE_JSON:" + json.dumps({{"error": str(e)}}))
""".strip()

    elif ext in ("txt", "md", "log"):
        code = f"""
import json
try:
    with open("{filename}", encoding="utf-8", errors="replace") as f:
        content = f.read(10000)
    result = {{"type": "text", "chars": len(content),
               "words": len(content.split()), "lines": content.count("\\n") + 1,
               "preview": content[:400]}}
    print("PROFILE_JSON:" + json.dumps(result))
except Exception as e:
    print("PROFILE_JSON:" + json.dumps({{"error": str(e)}}))
""".strip()

    else:
        return None

    try:
        res = await asyncio.wait_for(
            executor.sandbox.execute(
                code, project_id=project_id,
                session_id=f"probe_{project_id}",
                workspace_id=str(project_id),
                timeout=30.0,
            ),
            timeout=client_wait(30.0)
        )
        for line in reversed(res.stdout.strip().split("\n")):
            if line.startswith("PROFILE_JSON:"):
                data = json.loads(line[len("PROFILE_JSON:"):])
                if "error" not in data:
                    print(f"    [DataAnalyzer] Profiled {filename}", flush=True)
                    return data
                print(f"    [DataAnalyzer] Profile error for {filename}: {data['error']}", flush=True)
    except Exception as e:
        print(f"    [DataAnalyzer] Probe failed for {filename}: {e}", flush=True)
    return None

async def _background_probe_and_update(project_id: uuid.UUID, filename: str):
    """Background worker to probe schema and update project state."""
    executor = ExecutionManager()
    schema = await _probe_file_schema(executor, project_id, filename)
    if schema:
        with Session(engine) as session:
            project = session.get(Project, project_id)
            if project:
                state = dict(project.last_state_json or {})   # copy: in-place is not saved
                schemas = dict(state.get("__schemas__") or {})
                schemas[filename] = schema
                state["__schemas__"] = schemas
                project.last_state_json = state
                session.add(project)
                
                # Update UI via outbox
                workspace_dir = f"{WORKSPACE_ROOT}/{project_id}"
                current_files = _get_recursive_files(workspace_dir)
                hub = ExecutionHub(session)
                hub.create_outbox_event("STATE_UPDATED", {
                    "files": current_files, 
                    "state": state
                })
                session.commit()
                print(f"    [Introspection] Persisted schema for {filename} to project state.", flush=True)

@app.post("/projects/{project_id}/register-external", response_model=ProjectResponse)
async def register_external_file(project_id: uuid.UUID, req: ExternalPathRequest, background_tasks: BackgroundTasks):
    # Admin-only route (tenancy.ROUTE_POLICY), and even then only datasets under
    # GADS_DATASETS_ROOT: it used to link ANY host path (e.g. .env, another workspace) into a
    # workspace (032 §4). The Streamlit MOUNT picker only ever offers files from that root.
    if not _inside(Path(req.path), [Path(DATASETS_ROOT)]):
        raise HTTPException(status_code=403, detail="Only files under GADS_DATASETS_ROOT can be registered")
    with Session(engine) as session:
        project = session.get(Project, project_id)
        if not project: raise HTTPException(status_code=404, detail="Project not found")
        
        workspace_dir = f"{WORKSPACE_ROOT}/{project_id}"
        try:
            _mount_external_dataset(workspace_dir, req.path)
        except FileNotFoundError:
            raise HTTPException(status_code=400, detail="Path not found")
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
        
        filename = os.path.basename(req.path)
        if filename.endswith(".csv") or filename.endswith(".parquet"):
            background_tasks.add_task(_background_probe_and_update, project_id, filename)

        current_files = _get_recursive_files(workspace_dir)
        hub = ExecutionHub(session)
        hub.create_outbox_event("STATE_UPDATED", {"files": current_files, "state": project.last_state_json or {}})
        session.commit()
        return ProjectResponse(project=ProjectRead.from_orm(project), files=[f["name"] for f in current_files])

# ——— Dataset upload + workspace listing (HOSTED-2b, approach_docs/032 §5) ———————————————
from gads.core.stages import DATA_EXTENSIONS as UPLOAD_EXTENSIONS
# Files GADS itself writes into or reads from a workspace: an upload must not shadow them.
RESERVED_WORKSPACE_NAMES = frozenset({
    "metrics.json", "user_notes.txt", "workflow_spec.md", "final_dashboard.html",
    "research_report.md", "manifest.json",
})
_UPLOAD_NAME = re.compile(r"^[\w .()\-]+$")
_UPLOAD_CHUNK = 1024 * 1024


def _upload_max_bytes() -> int:
    try:
        mb = float(os.getenv("GADS_UPLOAD_MAX_MB") or 100)
    except ValueError:
        mb = 100.0
    return int(mb * 1024 * 1024)


def _safe_upload_name(raw: Optional[str]) -> str:
    """Basename only, conservative charset, allow-listed extension, not a GADS file. Raises 400."""
    name = os.path.basename((raw or "").replace("\\", "/")).strip()
    if not name or name.startswith(".") or not _UPLOAD_NAME.match(name):
        raise HTTPException(status_code=400, detail="Invalid file name")
    if not name.lower().endswith(UPLOAD_EXTENSIONS):
        raise HTTPException(status_code=400, detail=f"File type not allowed; allowed: {', '.join(UPLOAD_EXTENSIONS)}")
    if name.lower() in RESERVED_WORKSPACE_NAMES or name.lower().startswith("gads_"):
        raise HTTPException(status_code=400, detail=f"'{name}' is reserved by GADS")
    return name


@app.post("/projects/{project_id}/datasets")
async def upload_dataset(project_id: uuid.UUID, background_tasks: BackgroundTasks,
                         file: UploadFile = File(...)):
    """Upload one dataset into the project workspace, then profile it (DataAnalyzer).

    Owner route. Streams to a temp file in the workspace and enforces the size cap while
    reading (GADS_UPLOAD_MAX_MB, default 100 = Cloudflare's free-plan body limit), then renames
    into place. Never writes through a symlink: an existing link of that name is refused (it is
    usually a mounted, read-only dataset).
    """
    name = _safe_upload_name(file.filename)
    workspace_dir = f"{WORKSPACE_ROOT}/{project_id}"
    with Session(engine) as session:
        project = session.get(Project, project_id)
        if not project:
            raise HTTPException(status_code=404, detail="Project not found")
    os.makedirs(workspace_dir, exist_ok=True)
    if os.path.islink(workspace_dir):
        raise HTTPException(status_code=403, detail="Denied")
    target = os.path.join(workspace_dir, name)
    if os.path.islink(target) or os.path.isdir(target):
        raise HTTPException(status_code=409, detail=f"'{name}' exists as a link or directory; not overwriting")

    import tempfile
    limit, total = _upload_max_bytes(), 0
    fd, tmp = tempfile.mkstemp(prefix=".upload_", dir=workspace_dir)
    try:
        with os.fdopen(fd, "wb") as out:
            while True:
                chunk = await file.read(_UPLOAD_CHUNK)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    raise HTTPException(status_code=413, detail=f"File exceeds {limit // (1024 * 1024)} MB")
                out.write(chunk)
        if os.path.islink(target):  # re-check right before the rename
            raise HTTPException(status_code=409, detail=f"'{name}' exists as a link; not overwriting")
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)

    if name.lower().endswith((".csv", ".parquet")):
        background_tasks.add_task(_background_probe_and_update, project_id, name)
    with Session(engine) as session:
        project = session.get(Project, project_id)
        hub = ExecutionHub(session)
        hub.create_outbox_event("STATE_UPDATED", {"project_id": str(project_id),
                                                  "files": _get_recursive_files(workspace_dir),
                                                  "state": project.last_state_json or {}})
        session.commit()
    return {"project_id": str(project_id), "filename": name, "size_bytes": total}


@app.get("/projects/{project_id}/files")
async def list_workspace_files(project_id: uuid.UUID):
    """Top-level workspace entries (what the UI lists; same as listing the directory)."""
    workspace_dir = f"{WORKSPACE_ROOT}/{project_id}"
    if not os.path.isdir(workspace_dir):
        return {"files": []}
    out = []
    for name in sorted(os.listdir(workspace_dir)):
        if name.startswith(".upload_"):
            continue
        full = os.path.join(workspace_dir, name)
        is_dir = os.path.isdir(full)
        try:
            size_mb = 0.0 if is_dir else os.path.getsize(full) / (1024 * 1024)
        except OSError:
            size_mb = 0.0
        out.append({"name": name, "is_dir": is_dir, "size_mb": size_mb})
    return {"files": out}


@app.get("/projects/{project_id}/files/{file_path:path}")
async def download_file(project_id: uuid.UUID, file_path: str, download: bool = False,
                        caller: Caller = Depends(current_user)):
    workspace_dir = f"{WORKSPACE_ROOT}/{project_id}"
    full_path = os.path.join(workspace_dir, file_path)
    # Two checks (032 §4). The old string-prefix test neither resolved symlinks (task code can
    # create them) nor respected path boundaries (<pid>-evil/ passed it).
    #  1. The requested path, normalized but NOT resolved, stays inside the workspace.
    #  2. What it actually points at is inside an allowed root: this workspace, the read-only
    #     datasets root (datasets are symlinked in), or another workspace the caller owns
    #     (artifacts_from mounts an upstream run by relative symlink).
    if not _inside(Path(os.path.normpath(full_path)), [Path(workspace_dir)], resolve=False):
        raise HTTPException(status_code=403, detail="Denied")
    if not os.path.exists(full_path): raise HTTPException(status_code=404, detail="Not found")
    if not _download_target_allowed(caller, Path(full_path), Path(workspace_dir)):
        raise HTTPException(status_code=403, detail="Denied")
    return FileResponse(full_path, filename=os.path.basename(full_path)) if download else FileResponse(full_path)

def _inside(path: Path, roots: List[Path], resolve: bool = True) -> bool:
    """Path-boundary containment (not string prefix). `resolve` follows symlinks first."""
    try:
        p = path.resolve() if resolve else Path(os.path.abspath(path))
    except (OSError, RuntimeError):
        return False
    for root in roots:
        try:
            r = root.resolve() if resolve else Path(os.path.abspath(root))
        except (OSError, RuntimeError):
            continue
        if p == r or p.is_relative_to(r):
            return True
    return False


def _download_target_allowed(caller: Caller, path: Path, workspace_dir: Path) -> bool:
    if _inside(path, [workspace_dir, Path(DATASETS_ROOT)]):
        return True
    # An upstream run's workspace, mounted by relative symlink: allowed if the caller owns it.
    try:
        rel = path.resolve().relative_to(Path(WORKSPACE_ROOT).resolve())
    except (ValueError, OSError):
        return False
    return bool(rel.parts) and tenancy.owns_project(caller, rel.parts[0])


def _mark_workflow_failed(session: Session, project_id: uuid.UUID, reason: str):
    """Idempotently halts a workflow and cancels all pending tasks."""
    project = session.get(Project, project_id)
    if project:
        project.narrative = f"[HALTED] {reason}"
        session.add(project)
    
    # Mark all pending/running tasks as failed
    tasks = session.exec(select(Task).where(Task.project_id == project_id, Task.status.in_(["pending", "running"]))).all()
    for t in tasks:
        t.status = "failed"
        t.error = reason
        session.add(t)
    
    session.commit()
    hub = ExecutionHub(session)
    hub.create_outbox_event("WORKFLOW_CANCELLED", {"project_id": str(project_id), "reason": reason})
    session.commit()

@app.get("/health")
def health(): return {"status": "ok"}


class SettingsUpdate(BaseModel):
    """Partial run-settings overrides (registry.RUN_SETTING_KEYS). A key set to null is cleared."""
    chart_mode: Optional[str] = None
    routing_mode: Optional[str] = None
    pinned_model: Optional[str] = None
    random_routing: Optional[bool] = None
    run_mode: Optional[str] = None
    local_fallback: Optional[str] = None
    recipe_confidence_threshold: Optional[float] = None
    trace_export: Optional[bool] = None


@app.get("/me")
def get_me(caller: Caller = Depends(current_user)):
    return {"id": str(caller.id), "email": caller.email, "role": caller.role}


class ProviderKeyBody(BaseModel):
    api_key: str


@app.get("/me/keys")
def get_my_keys(caller: Caller = Depends(current_user)):
    """Your stored provider keys: provider + last 4 characters only (write-only API)."""
    from gads.core import credentials
    return {"keys": credentials.list_keys(caller.id), "providers": list(credentials.BYOK_PROVIDERS)}


@app.put("/me/keys/{provider}")
async def put_my_key(provider: str, body: ProviderKeyBody, caller: Caller = Depends(current_user)):
    """Validate a provider key with one tiny call, then store it encrypted. Never echoed back."""
    from gads.core import credentials
    provider = provider.strip().lower()
    if provider not in credentials.BYOK_PROVIDERS:
        raise HTTPException(status_code=400, detail=f"provider must be one of {credentials.BYOK_PROVIDERS}")
    if not config.secret_key():
        raise HTTPException(status_code=503, detail="Key storage is disabled (GADS_SECRET_KEY unset)")
    try:
        await credentials.validate_key(provider, body.api_key)
        return credentials.store_key(caller.id, provider, body.api_key)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/me/keys/{provider}")
def delete_my_key(provider: str, caller: Caller = Depends(current_user)):
    from gads.core import credentials
    if not credentials.delete_key(caller.id, provider.strip().lower()):
        raise HTTPException(status_code=404, detail="No key stored for that provider")
    return {"deleted": provider}


@app.get("/me/settings")
def get_my_settings(caller: Caller = Depends(current_user)):
    """The caller's overrides and what a run launched now would use (overrides over /config)."""
    return {"overrides": caller.settings,
            "effective": effective_settings(caller.settings, role=caller.role)}


@app.put("/me/settings")
def put_my_settings(req: SettingsUpdate, caller: Caller = Depends(current_user)):
    """Replace-per-key: fields present in the body are set (null clears that override)."""
    sent = req.model_dump(exclude_unset=True)
    merged = {**caller.settings, **sent}
    merged = {k: v for k, v in merged.items() if v is not None}
    try:
        clean = validate_settings(merged, role=caller.role)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    from gads.core.models import User
    with Session(engine) as session:
        u = session.get(User, caller.id)
        u.settings_json = clean
        session.add(u)
        session.commit()
    tenancy._ADMIN_CACHE.clear()
    return {"overrides": clean, "effective": effective_settings(clean, role=caller.role)}
