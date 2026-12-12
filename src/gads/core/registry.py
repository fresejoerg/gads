import httpx
import os
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Dict, List, Any, Optional
from dotenv import load_dotenv

from gads.core import config

load_dotenv()

LITELLM_URL = os.getenv("LITELLM_BASE_URL", "http://localhost:4000/v1")
LITELLM_KEY = os.getenv("LITELLM_MASTER_KEY", "sk-1234")

# ---------------------------------------------------------------------------
# ROUTING MODES — how workflow stages map to models.
#
#   cloud        — tiered cloud hierarchy (T3→T2→T1) with the escalation ladder.
#   local        — every stage on local_model. No escalation (T4 isolation).
#   hybrid       — plan construction (SpecDrafter/Router/Planner/PlanCritique)
#                  and report writing (Synthesizer/Critique) on cloud tiers;
#                  everything else (execution tasks, CompletenessVerifier) on
#                  local_model. Cloud stages keep the ladder; local tasks never
#                  escalate to cloud (isolation mandate unchanged).
#   cloud_pinned — one operator-chosen cloud model for EVERY stage. No
#                  escalation ladder by design: a failure retries on the same
#                  model (inner Coder retries) or fails.
#
# `local_only` is kept as a legacy alias: true ≡ mode "local", false ≡ "cloud".
# ---------------------------------------------------------------------------
VALID_ROUTING_MODES = ("cloud", "local", "hybrid", "cloud_pinned")

def _initial_mode() -> str:
    mode = os.getenv("GADS_ROUTING_MODE", "").strip().lower()
    if mode in VALID_ROUTING_MODES:
        return mode
    return "local" if os.getenv("GADS_LOCAL_ONLY", "false").lower() == "true" else "cloud"

_ROUTING_MODE = _initial_mode()
_PINNED_MODEL: Optional[str] = os.getenv("GADS_PINNED_MODEL", "").strip() or None
_RANDOM_ROUTING = False

# Local-execution retry-exhaustion fallback (approach_docs/019). When a task exhausts all
# retries, optionally rescue the node instead of failing → replanning:
#   none              — fail the task (default; the boundary stays visible)
#   native            — invoke the node's fallback_native deterministically (no replan)
#   cloud             — escalate the one task to a cloud model once (gated exception to
#                       "local never escalates" — post-exhaustion, opt-in only)
#   native_then_cloud — native if the node has one, else cloud
VALID_LOCAL_FALLBACKS = ("none", "native", "cloud", "native_then_cloud")

def _initial_fallback() -> str:
    fb = os.getenv("GADS_LOCAL_FALLBACK", "").strip().lower()
    return fb if fb in VALID_LOCAL_FALLBACKS else "none"

_LOCAL_FALLBACK = _initial_fallback()

def set_local_fallback(mode: str):
    global _LOCAL_FALLBACK
    mode = (mode or "").strip().lower()
    if mode not in VALID_LOCAL_FALLBACKS:
        raise ValueError(f"Unknown local_fallback '{mode}'. Valid: {VALID_LOCAL_FALLBACKS}")
    _LOCAL_FALLBACK = mode
    print(f"  [Registry] Local fallback set to '{_LOCAL_FALLBACK}'", flush=True)

def get_local_fallback() -> str:
    return _setting("local_fallback")


# ——— RUN MODE: what a run is FOR ———————————————————————————————————————————————
# "research"   — model-first. Every node with a native still gets attempted by the model,
#                and the native is only a post-exhaustion safety net. This is what makes
#                pass@model meaningful: if the native ran first there would be nothing to
#                measure. Costs tokens and carries the failed-attempt risks (state drift,
#                kernel poisoning) on nodes whose answer is invariant anyway.
# "production" — native-first. A node that declares a native uses it directly and the model
#                is never asked. Deterministic, reproducible and cheaper on exactly the nodes
#                where a model adds nothing (one defensible answer), while judgment nodes
#                that declare no native are still model-generated.
#
# The distinction is deliberate: the same node can be worth measuring in a benchmark and
# worth short-circuiting in a real analysis. See approach_docs/019.
VALID_RUN_MODES = ("research", "production")


def _initial_run_mode() -> str:
    rm = os.getenv("GADS_RUN_MODE", "").strip().lower()
    return rm if rm in VALID_RUN_MODES else "research"


_RUN_MODE = _initial_run_mode()


def set_run_mode(mode: str):
    global _RUN_MODE
    mode = (mode or "").strip().lower()
    if mode not in VALID_RUN_MODES:
        raise ValueError(f"Unknown run_mode '{mode}'. Valid: {VALID_RUN_MODES}")
    _RUN_MODE = mode
    print(f"  [Registry] Run mode set to '{_RUN_MODE}'", flush=True)


def get_run_mode() -> str:
    return _setting("run_mode")


# ——— CHART MODE (approach_docs/046): who draws a recipe step's chart ————————————————————
# full: the model writes the plotting code (as always). simplified: the model binds the
# chart's data object (knowledge/figures.py) and GADS renders it. auto: per step, from the
# model that executes it: local_model -> simplified, cloud -> full. Only recipe nodes that
# declare `figure` are affected.
VALID_CHART_MODES = ("auto", "full", "simplified")


def _initial_chart_mode() -> str:
    cm = os.getenv("GADS_CHART_MODE", "").strip().lower()
    return cm if cm in VALID_CHART_MODES else "auto"


_CHART_MODE = _initial_chart_mode()


def set_chart_mode(mode: str):
    global _CHART_MODE
    mode = (mode or "").strip().lower()
    if mode not in VALID_CHART_MODES:
        raise ValueError(f"Unknown chart_mode '{mode}'. Valid: {VALID_CHART_MODES}")
    _CHART_MODE = mode
    print(f"  [Registry] Chart mode set to '{_CHART_MODE}'", flush=True)


def get_chart_mode() -> str:
    return _setting("chart_mode")


def resolve_chart_mode(model_id: Optional[str]) -> str:
    """full | simplified for a step executed by `model_id`."""
    mode = get_chart_mode()
    if mode != "auto":
        return mode
    return "simplified" if "local_model" in str(model_id or "") else "full"

# ——— RECIPE CONFIDENCE THRESHOLD: deterministic-compile vs advisory-context gate ————————
# The Router always emits a `confidence` score (0.0-1.0) alongside any matched recipe.
# At or above this threshold the plan is compiled mechanically from the recipe's DAG
# (Planner LLM skipped). Below it, the recipe is still surfaced to the Planner as advisory
# JSON context — a knowledge base to draw on, not a script to follow — and the Planner
# drafts its own plan (D2 "advised" on the delegation dial, see core/dial.py).
def _initial_recipe_confidence_threshold() -> float:
    raw = os.getenv("GADS_RECIPE_CONFIDENCE_THRESHOLD", "").strip()
    try:
        return float(raw) if raw else 0.7
    except ValueError:
        return 0.7


_RECIPE_CONFIDENCE_THRESHOLD = _initial_recipe_confidence_threshold()


def set_recipe_confidence_threshold(value: float):
    global _RECIPE_CONFIDENCE_THRESHOLD
    value = float(value)
    if not (0.0 <= value <= 1.0):
        raise ValueError(f"recipe_confidence_threshold must be in [0.0, 1.0], got {value}")
    _RECIPE_CONFIDENCE_THRESHOLD = value
    print(f"  [Registry] Recipe confidence threshold set to {_RECIPE_CONFIDENCE_THRESHOLD}", flush=True)


def get_recipe_confidence_threshold() -> float:
    return _setting("recipe_confidence_threshold")

# ——— SANDBOX BACKEND: where a new run's task code executes (UI toggle) ———————————————————
# Only the choice for NEW launches: a workflow binds its project to the snapshot's value
# (tools/sandbox.bind_project) and every later call for that project follows the binding.
# Admin-only (a tester's project runs where the admin's deployment puts it).
VALID_SANDBOX_BACKENDS = ("local_docker", "modal")
_SANDBOX_BACKEND = config.sandbox_backend()


def set_sandbox_backend(name: str):
    global _SANDBOX_BACKEND
    name = str(name).strip().lower()
    if name not in VALID_SANDBOX_BACKENDS and name != config.sandbox_backend():
        raise ValueError(f"Unknown sandbox backend '{name}'. Valid: {VALID_SANDBOX_BACKENDS}")
    _SANDBOX_BACKEND = name
    print(f"  [Registry] Sandbox backend for new runs set to '{_SANDBOX_BACKEND}'", flush=True)


def get_sandbox_backend() -> str:
    return _setting("sandbox_backend")


# Stages that stay on cloud tiers in hybrid mode. Everything not listed here
# (Coder execution tasks, CompletenessVerifier, any future stage) goes local.
HYBRID_CLOUD_STAGES = {"SpecDrafter", "Router", "Planner", "PlanCritique", "Synthesizer", "Critique"}

def set_routing_mode(mode: str, pinned_model: Optional[str] = None):
    global _ROUTING_MODE, _PINNED_MODEL
    mode = (mode or "").strip().lower()
    if mode not in VALID_ROUTING_MODES:
        raise ValueError(f"Unknown routing mode '{mode}'. Valid: {VALID_ROUTING_MODES}")
    if mode == "cloud_pinned":
        if not pinned_model or pinned_model == "local_model":
            raise ValueError("cloud_pinned mode requires a cloud pinned_model (use mode 'local' for local_model).")
        _PINNED_MODEL = pinned_model
    elif pinned_model:
        _PINNED_MODEL = pinned_model
    _ROUTING_MODE = mode
    print(f"  [Registry] Routing mode set to '{_ROUTING_MODE}'"
          + (f" (pinned: {_PINNED_MODEL})" if _ROUTING_MODE == "cloud_pinned" else ""), flush=True)

def get_routing_mode() -> str:
    return _setting("routing_mode")

def get_pinned_model() -> Optional[str]:
    return _setting("pinned_model")

def set_local_only(enabled: bool):
    """Legacy alias for old clients/UI: maps onto routing modes."""
    set_routing_mode("local" if enabled else "cloud")

def get_local_only() -> bool:
    """Legacy alias: true only in fully-local mode."""
    return get_routing_mode() == "local"

def set_random_routing(enabled: bool):
    global _RANDOM_ROUTING
    _RANDOM_ROUTING = enabled

def get_random_routing() -> bool:
    return _setting("random_routing")


# ——— PER-RUN SETTINGS (approach_docs/032 §4, HOSTED-1) ——————————————————————————————
# The module globals above are the GLOBAL layer (admin `POST /config`, .env). A workflow runs
# with a frozen snapshot: the owner's settings over the global layer, resolved once at launch
# and carried in this ContextVar (asyncio tasks and to_thread copy it). Every getter reads the
# snapshot first, so two users' concurrent runs cannot change each other's routing, and a
# `POST /config` no longer reaches a run that is already going.
RUN_SETTING_KEYS = ("routing_mode", "pinned_model", "random_routing", "run_mode",
                    "local_fallback", "recipe_confidence_threshold", "sandbox_backend",
                    "trace_export", "chart_mode")
# Routing modes a non-admin may choose: local_model is the admin's GPU (032 §8).
TESTER_ROUTING_MODES = ("cloud", "cloud_pinned")

_run_settings: ContextVar[Optional[Dict[str, Any]]] = ContextVar("gads_run_settings", default=None)


def global_settings() -> Dict[str, Any]:
    """The global layer as a dict (what a run with no user overrides gets)."""
    return {"routing_mode": _ROUTING_MODE, "pinned_model": _PINNED_MODEL,
            "random_routing": _RANDOM_ROUTING, "run_mode": _RUN_MODE,
            "chart_mode": _CHART_MODE,
            "local_fallback": _LOCAL_FALLBACK,
            "recipe_confidence_threshold": _RECIPE_CONFIDENCE_THRESHOLD,
            "sandbox_backend": _SANDBOX_BACKEND,
            # Hosted: a tester's opt-in to having their runs traced (prompts carry data
            # profiles; approach_docs/044). Off unless the user turns it on; the admin's runs
            # are traced regardless (tracing.run_exports).
            "trace_export": False}


def _setting(key: str):
    snap = _run_settings.get()
    if snap is not None and key in snap:
        return snap[key]
    return global_settings()[key]


def validate_settings(values: Dict[str, Any], role: str = "admin", require_pin: bool = True) -> Dict[str, Any]:
    """Normalize + validate a partial settings dict (same rules as the setters). Raises ValueError.

    Unknown keys and None values are dropped. A tester may not choose local routing or a
    cloud local_fallback (both need local_model).
    """
    out: Dict[str, Any] = {}
    for key, val in (values or {}).items():
        if key not in RUN_SETTING_KEYS or val is None:
            continue
        if key == "routing_mode":
            val = str(val).strip().lower()
            if val not in VALID_ROUTING_MODES:
                raise ValueError(f"Unknown routing mode '{val}'. Valid: {VALID_ROUTING_MODES}")
            if role != "admin" and val not in TESTER_ROUTING_MODES:
                raise ValueError(f"routing_mode '{val}' needs local_model, which is admin-only. "
                                 f"Valid: {TESTER_ROUTING_MODES}")
        elif key == "pinned_model":
            val = str(val).strip() or None
            if val == "local_model" and role != "admin":
                raise ValueError("pinned_model 'local_model' is admin-only")
        elif key == "random_routing":
            val = bool(val)
        elif key == "run_mode":
            val = str(val).strip().lower()
            if val not in VALID_RUN_MODES:
                raise ValueError(f"Unknown run_mode '{val}'. Valid: {VALID_RUN_MODES}")
        elif key == "chart_mode":
            val = str(val).strip().lower()
            if val not in VALID_CHART_MODES:
                raise ValueError(f"Unknown chart_mode '{val}'. Valid: {VALID_CHART_MODES}")
        elif key == "local_fallback":
            val = str(val).strip().lower()
            if val not in VALID_LOCAL_FALLBACKS:
                raise ValueError(f"Unknown local_fallback '{val}'. Valid: {VALID_LOCAL_FALLBACKS}")
        elif key == "sandbox_backend":
            val = str(val).strip().lower()
            if role != "admin":
                raise ValueError("sandbox_backend is admin-only")
            if val not in VALID_SANDBOX_BACKENDS and val != config.sandbox_backend():
                raise ValueError(f"Unknown sandbox backend '{val}'. Valid: {VALID_SANDBOX_BACKENDS}")
        elif key == "trace_export":
            val = bool(val)
        elif key == "recipe_confidence_threshold":
            val = float(val)
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"recipe_confidence_threshold must be in [0.0, 1.0], got {val}")
        out[key] = val
    if require_pin and out.get("routing_mode") == "cloud_pinned":
        pm = out.get("pinned_model")
        if not pm or pm == "local_model":
            raise ValueError("cloud_pinned mode requires a cloud pinned_model")
    return out


def effective_settings(user_settings: Optional[Dict[str, Any]] = None, role: str = "admin") -> Dict[str, Any]:
    """Global layer with the user's (validated) overrides on top: a run's frozen snapshot.

    Stored settings that no longer validate (e.g. a role change) are ignored, not fatal: the
    run falls back to the global value for that key and says so.
    """
    snap = global_settings()
    try:
        snap.update(validate_settings(user_settings or {}, role=role))
    except ValueError:
        # Keep every key that is valid on its own; the pairing (cloud_pinned needs a pin) is
        # re-checked on the merged snapshot below.
        for key, val in (user_settings or {}).items():
            try:
                snap.update(validate_settings({key: val}, role=role, require_pin=False))
            except ValueError as e:
                print(f"  [Registry] Ignoring stored user setting {key}={val!r}: {e}", flush=True)
    if role != "admin" and snap["routing_mode"] not in TESTER_ROUTING_MODES:
        # The global default may be local (the admin's machine); a tester never inherits it.
        snap["routing_mode"] = "cloud"
    if snap["routing_mode"] == "cloud_pinned" and not snap.get("pinned_model"):
        snap["routing_mode"] = "cloud"
    return snap


@contextmanager
def run_settings_scope(settings: Dict[str, Any], owner_id: Optional[str] = None):
    """Run the enclosed code (and every task/thread it spawns) with this settings snapshot.
    `owner_id` is the project owner's user id: per-user state (the hosted error ledger)
    is scoped by it. None = unknown (scratch sessions, scripts)."""
    token = _run_settings.set(dict(settings))
    otoken = _run_owner.set(str(owner_id) if owner_id else None)
    try:
        yield
    finally:
        _run_owner.reset(otoken)
        _run_settings.reset(token)


_run_owner: ContextVar[Optional[str]] = ContextVar("gads_run_owner", default=None)


def current_run_owner() -> Optional[str]:
    """The user id that owns the running project, or None outside an owned run."""
    return _run_owner.get()


def home_model_online(timeout: float = 2.0) -> bool:
    """LM Studio at home serves exactly one chat model (the target of local_model). Hosted,
    it is reached over Tailscale and is off whenever the admin's machine is; a launch that
    needs it is refused instead of waiting out a dead host (032 §8)."""
    loaded = loaded_local_models(timeout=timeout)
    return bool(loaded) and len(loaded) == 1


def current_run_settings() -> Optional[Dict[str, Any]]:
    snap = _run_settings.get()
    return dict(snap) if snap is not None else None

def resolve_stage_model(stage: str, tier_default: str) -> str:
    """Central mode-aware model choice for a workflow stage.

    `tier_default` is what the tier/hierarchy logic picked; this applies the
    routing-mode override on top. Every stage and every execution-task
    assignment must route through here so a mode change covers the whole
    pipeline.
    """
    mode = get_routing_mode()
    if mode == "local":
        return "local_model"
    pinned = get_pinned_model()
    if mode == "cloud_pinned" and pinned:
        return pinned
    if mode == "hybrid" and stage not in HYBRID_CLOUD_STAGES:
        return "local_model"
    return tier_default

# DECOMMISSIONED 2026-11-10 (removed from this ladder only; the gateway still serves them for its
# other clients, and they remain selectable in cloud_pinned mode): a model is dropped once a newer
# model of the same line is on the ladder. Removed: claude-opus-4.8 (-> opus-5.5), claude-fable-5 and
# 5.1 (-> fable-5.2), claude-sonnet-5 (-> sonnet-5.5), claude-haiku-4.5 (-> haiku-5.5),
# gemini-3.1-pro-preview (-> gemini-4-argon), gemini-3.7-flash (-> 3.8-flash), gpt-5.6-sol and
# gpt-5.6-luna (-> the gpt-6 family), kimi-k3 (-> k3.1-pro); 2026-11-11: gpt-5.6-terra (->
# gpt-6.1-terra); 2026-11-13: gemini-3.8-flash (-> gemini-4-hydrogen, Google's current Flash-class
# model; 3.8-flash stays the gateway's and the ladder's history). Kept: kimi-k2.7-code (+ highspeed),
# a code-specialised line distinct from k3.x.
# Historical runs and benchmark records name the removed models; that is the record, not a bug.
# Hardcoded rules for mapping model names to Tiers. Latest generation per provider,
# placed by capability; Gemini/Local are kept at index 0 so they are the primary
# (cheapest-first) choice. Currency per provider (2026-07-22; OpenAI 2026-09-29):
#   OpenAI    — (2026-11-11) GPT-6 generation (astra T1 / 6.1-sol T2 / luna + 6.1-terra T3).
#               terra sits at T3, not T2: OpenAI positions it for "visual reasoning, precise
#               computer use, and clear, natural writing" (not coding, which is T2's Coder work)
#               and prices it at $1/$5 per 1M, the Haiku class; sol is $2/$10, luna $0.10/$0.50.
#               no GPT-5.6 model remains on the ladder (see DECOMMISSIONED above); 5.4/5.5
#               retired. gpt-6-sol is on the key but omitted — superseded by gpt-6.1-sol.
#   Anthropic — (2026-11-10) Opus 5.5 + Fable 5.2 (T1), Sonnet 5.5 (T2), Haiku 5.5 (T3).
#               Fable 5.2 (released 2026-11-09) and Haiku 5.5 (2026-10-07) were added 2026-11-10;
#               Their predecessors (Opus 4.8, Fable 5 / 5.1, Sonnet 5, Haiku 4.5) are still served by
#               the gateway with no shutdown date but were taken off the ladder (see below). The 5.5 / 5.1 models
#               reject forced tool_choice, so they need LiteLLM >=1.105 on the proxy (native
#               output_format for response_format); on older proxies every structured call
#               400s and lands on llm.py's manual_fallback.
#   Gemini    — (2026-11-10) Gemini 4 Argon (GA 2026-10-13, 1M in / 32,768 out) heads T1 ahead of
#               the 3.1-pro-preview it replaces; 3.8-flash (T2), 3.5-flash-lite (T3). (2026-11-11)
#               Gemini 4 Carbon added to T1 behind Argon: Stable since 2026-11-10, paid tier only
#               (the earlier "restricted tier" note was wrong). Same per-token price as Argon
#               ($2/$10 per 1M, $4/$20 from 2026-12-01) but "strongest reasoning" with more tokens
#               per turn, so Argon stays at index 0. (2026-11-13) Gemini 4 Hydrogen replaces
#               3.8-flash at the head of T2 (see the note above TIER_MAPPING).
#   Kimi      — (2026-11-10) k3.1-pro (API 2026-10-23) replaces k3 at T1; its -highspeed variant is the
#               same model at a higher price and is not served. k2.7-code / k2.7-code-highspeed
#               stay at T2/T3 (k2.x/2.6 sunset). Placement of the new models is reasoned, not
#               measured, like the rest of this table.
#               RETIRING: Kimi lists k2.7-code and k2.7-code-highspeed as Deprecated, closed to
#               accounts registered after 2026-11-01 (ours predates it), "deprecation expected
#               in late December 2026", with NO code-model successor. Remove both from this
#               table and the MyLocalStack gateway when Moonshot shuts them off; Kimi is then T1
#               only. (A dead entry still lists as served, because the gateway's list is static, so
#               each T2/T3 call landing on it would 404 and fall back.) kimi-k3.1-pro is pinned to
#               reasoning_effort=high at the gateway (Moonshot's default is max, always-on).
#   OpenAI    — refreshed 2026-11-11 after the gateway key was replaced (it was 401ing):
#               gpt-6.1-terra (GA 2026-10-26, on the key's /v1/models, verified live through the
#               proxy incl. max_tokens translation + JSON mode) replaces gpt-5.6-terra (T2 -> T3).
# The live hierarchy intersects this with LiteLLM's served models, so any newer ID
# must also be added to the MyLocalStack gateway to become reachable; until then
# intra-tier fallback covers interim 404s and the mapping self-heals.
# The gpt-6 family (astra 2026-09-04; 6.1-sol, luna 2026-09-29) is placed on OpenAI's own
# ordering of it: astra "our most capable model" -> T1, 6.1-sol "near-Astra performance for
# complex work at a lower cost" -> T2, luna "our most efficient model for focused,
# high-volume tasks" -> T3 — one gpt-6 model per escalation rung. Placement is by role in the
# CURRENT lineup, not by name lineage (gpt-5.6-sol sat at T1 when sol topped the lineup).
# astra's original T1 rationale (the only gpt-6 on the key; rejects `max_tokens`) no longer
# holds: every gpt-6 model, luna included, rejects `max_tokens` and `temperature != 1`, so
# that is a generation-wide API convention, not a capability signal. The MyLocalStack proxy
# pins `max_completion_tokens` + drops `max_tokens` for each; GADS sends no temperature to
# cloud models. No capability benchmark has been run on any of them — reasoned, not measured.
#
# gemini-4-hydrogen (added 2026-11-13) heads T2 and REPLACES gemini-3.8-flash there: Google's models
# page positions it for "speed and efficiency for everyday coding and agentic workflows" and now
# calls 3.8 Flash its "previous-generation Flash model", so Hydrogen is the current Flash-class
# model (Stable; $1.50/$7.50 per 1M, the same as 3.8 Flash's post-2027 price and well below Argon /
# Carbon's $4/$20 from 2026-12-01). Structured outputs + thinking supported; thinking counts
# against max_tokens (a 200-token cap was used up by reasoning in the gateway check, so very
# small caps return no content; GADS sends 8192). Placement reasoned, not measured.
# gemini-3.8-flash (added 2026-09-04) took T2 alongside the 3.7-flash it succeeded: Google's
# model endpoint reports identical limits for both (1,048,576 in / 65,536 out).
TIER_MAPPING = {
    "T1": ["gemini-4-argon", "gemini-4-carbon", "gpt-6-astra", "claude-opus-5.5", "claude-fable-5.2", "kimi-k3.1-pro"],
    "T2": ["gemini-4-hydrogen", "claude-sonnet-5.5", "kimi-k2.7-code", "gpt-6.1-sol"],
    "T3": ["gemini-3.5-flash-lite", "claude-haiku-5.5", "kimi-k2.7-code-highspeed", "gpt-6-luna",
           "gpt-6.1-terra"],
    "T4": ["local_model"]
}

# Escalation path: only includes cloud tiers. 
# local_model (T4) is isolated and never escalates to cloud tiers.
TIER_ORDER = ["T3", "T2", "T1"]

TIER_DESCRIPTIONS = {
    "T1": "Architect tier. Use for complex reasoning, multi-step planning, and novel problem solving.",
    "T2": "Coder tier. Use for complex Python logic, data visualization, and statistical modeling.",
    "T3": "Worker tier. Use for rapid text processing, summarization, and formatting.",
    "T4": "Local tier. Use for simple, mechanical tasks. NEVER escalates to cloud tiers."
}

async def get_available_models() -> List[str]:
    """Raw model list from LiteLLM (for the UI's pinned-model picker etc.)."""
    async with httpx.AsyncClient() as client:
        resp = await client.get(
            f"{LITELLM_URL}/models",
            headers={"Authorization": f"Bearer {LITELLM_KEY}"}
        )
        resp.raise_for_status()
        return [m["id"] for m in resp.json()["data"]]

async def get_model_hierarchy(force_cloud: bool = False) -> Dict[str, Any]:
    """Fetches models from LiteLLM and organizes them into capability tiers.

    `force_cloud=True` builds the real cloud tiers even in local mode — used ONLY by the
    opt-in local retry-exhaustion cloud fallback (approach_docs/019), which needs a cloud
    model to escalate to after the local model has exhausted its retries.
    """
    if get_routing_mode() == "local" and not force_cloud:
        print("  [Registry] 🏠 LOCAL ONLY MODE ENABLED. Overriding all tiers to 'local_model'.")
        # In local mode, everything is pinned to the local model.
        # No escalation path exists because all tiers lead to the same model.
        return {
            tier: {
                "description": TIER_DESCRIPTIONS.get(tier, "Local execution only."),
                "models": ["local_model"]
            } for tier in ["T4", "T3", "T2", "T1"]
        }

    print(f"  [Registry] Fetching models from: {LITELLM_URL}", flush=True)
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(
                f"{LITELLM_URL}/models",
                headers={"Authorization": f"Bearer {LITELLM_KEY}"}
            )
            resp.raise_for_status()
            available_models = [m["id"] for m in resp.json()["data"]]
            # BYOK run (HOSTED-2a): only models this run holds a provider key for. Outside
            # such a run (the admin) the list is unchanged.
            from gads.core import credentials
            available_models = credentials.filter_models(available_models)

            if get_routing_mode() == "cloud_pinned":
                pinned = get_pinned_model()
                if pinned not in available_models:
                    raise RuntimeError(
                        f"cloud_pinned mode: pinned model '{pinned}' is not served by "
                        f"LiteLLM (available: {available_models}). Refusing to start."
                    )
                print(f"  [Registry] 📌 CLOUD PINNED MODE. All tiers → '{pinned}'. No escalation ladder.", flush=True)
                return {
                    tier: {
                        "description": TIER_DESCRIPTIONS.get(tier, ""),
                        "models": [pinned]
                    } for tier in ["T3", "T2", "T1"]
                }

            hierarchy = {}
            for tier, keywords in TIER_MAPPING.items():
                # HARD MANDATE: local_model (T4) is reachable ONLY in local_only mode.
                # Cloud runs must never plan onto or fall back to the local model, so
                # T4 is excluded from the hierarchy the Planner/sanitizer/enforcer see.
                if tier == "T4":
                    continue
                # Preservation of order: if gemini is in TIER_MAPPING, it will be first in matching_models
                matching_models = [m for m in keywords if m in available_models]
                if matching_models:
                    if get_random_routing():
                        import random
                        random.shuffle(matching_models)

                    hierarchy[tier] = {
                        "description": TIER_DESCRIPTIONS.get(tier, ""),
                        "models": matching_models
                    }

            if not hierarchy:
                raise RuntimeError(
                    "No cloud models available from LiteLLM. Refusing to fall back to "
                    "local_model in cloud mode — enable local_only to run locally."
                )
            return hierarchy
    except Exception as e:
        # Fail loudly: silently degrading a cloud run onto local_model violates the
        # local-isolation mandate. The workflow marks itself failed (trace labeled
        # outcome:failed) instead of quietly running on the local model.
        print(f"Registry Error: {e}")
        raise

def get_next_model_dynamic(current_model: str, hierarchy: Dict[str, Any], aggressive: bool = False,
                           exclude: Optional[set] = None) -> Optional[str]:
    """
    Escalation Logic:
    1. If LOCAL ONLY MODE is active: No escalation is permitted.
    2. If current model is 'local_model': No escalation to cloud models is permitted.
       (This also covers hybrid mode's local execution tasks.)
    3. If CLOUD PINNED mode: No escalation ladder by design — retry-or-fail on the pinned model.
    4. If cloud/hybrid-cloud: Try other models in same tier, then move to better tiers (T3 -> T2 -> T1).

    `exclude`: models already tried by this caller. They are never returned, so a stage that
    keeps failing ends after each model was tried once (None when nothing untried is left).
    Without it, two models in one tier bounced between each other forever on a persistent
    error (seen 2026-11-13: an invalid BYOK key, 111 Router calls between gemini-4-argon and
    gemini-4-carbon). Callers in a retry loop must pass their tried set.
    """
    exclude = set(exclude or ()) | {current_model}
    # HARD MANDATE: No escalation in local mode, FROM local model, or in pinned mode
    if get_local_only() or current_model == "local_model" or get_routing_mode() == "cloud_pinned":
        return None

    import random
    
    current_tier = None
    current_tier_models = []
    
    for tier, data in hierarchy.items():
        if current_model in data["models"]:
            current_tier = tier
            current_tier_models = data["models"]
            break
            
    if not current_tier:
        # Fallback to the first untried T3 model if current model is unknown
        return next((m for m in hierarchy.get("T3", {}).get("models", []) if m not in exclude), None)

    # 1. Non-aggressive: Try to find a fallback model in the SAME tier
    if not aggressive:
        other_models_in_tier = [m for m in current_tier_models if m not in exclude]
        if other_models_in_tier:
            return random.choice(other_models_in_tier)

    # 2. Aggressive OR no more in current tier? Move to first model of NEXT tier
    try:
        # TIER_ORDER is ["T3", "T2", "T1"]
        if current_tier in TIER_ORDER:
            tier_idx = TIER_ORDER.index(current_tier)
            if tier_idx + 1 < len(TIER_ORDER):
                # First untried model of the next tier up; skip tiers that are missing or
                # fully tried.
                for next_tier in TIER_ORDER[tier_idx + 1:]:
                    for m in hierarchy.get(next_tier, {}).get("models", []):
                        if m not in exclude:
                            return m
    except (ValueError, IndexError):
        pass
        
    return None


# ——— ENGINE IDENTITY: which weights actually served this run ——————————————————————
# `local_model` is a LiteLLM *alias*. Every local generation in Langfuse is logged under
# that alias with one opaque model_info hash, so which weights produced a trace was
# unrecoverable from the data — measured 2026-09-03: all 2,850 local Coder generations,
# spanning 2026-05-04 → 2026-08-25, are indistinguishable, even though the served model
# demonstrably changed inside that window. That silently breaks two things: the dial
# ledger's "local" rows are not comparable across time, and a fine-tuning corpus cannot
# be filtered to the policy it will actually train (approach_docs/031 §5).
#
# The probe: LM Studio reports its loaded model in the completion response's `model`
# field, and LiteLLM passes it through unchanged. A 1-token completion is therefore
# enough, needs no new network path, and works from wherever GADS already reaches the
# proxy (LM Studio's own port is not reachable from WSL).
#
# Fail-soft by construction: this is telemetry. An unreachable proxy, a cold model or a
# slow load must never delay or fail a workflow — the engine is then "unknown", which is
# honest, rather than an exception.
_SERVED_MODEL: Optional[str] = None
_SERVED_MODEL_PROBED = False


def loaded_local_models(timeout: float = 10.0, raise_errors: bool = False) -> Optional[List[str]]:
    """Chat models LM Studio currently holds loaded, via the proxy's key-authenticated
    pass-through (MyLocalStack litellm_config.yaml, /lmstudio/api/v0/models; the backend in
    WSL cannot reach LM Studio directly). [] = LM Studio answered and holds none (ejected);
    None = could not ask (proxy or LM Studio down), unless `raise_errors`."""
    try:
        base = LITELLM_URL.rstrip("/").removesuffix("/v1")
        r = httpx.get(f"{base}/lmstudio/api/v0/models",
                      headers={"Authorization": f"Bearer {LITELLM_KEY}"}, timeout=timeout)
        r.raise_for_status()
        return [m.get("id") for m in (r.json() or {}).get("data", [])
                if m.get("state") == "loaded" and m.get("type") in ("llm", "vlm") and m.get("id")]
    except Exception:
        if raise_errors:
            raise
        return None


def resolve_served_model(timeout: float = 20.0, force: bool = False) -> Optional[str]:
    """The model LM Studio currently serves behind the `local_model` alias, or None.

    Cached for the process: the served model only changes when the operator loads a
    different one in LM Studio, which also means a backend restart is the honest place to
    re-detect it. Pass force=True to re-probe.
    """
    global _SERVED_MODEL, _SERVED_MODEL_PROBED
    # Only a SUCCESSFUL resolution is cached. A failure is usually transient — most often
    # "no model loaded in LM Studio" while the operator is swapping one — and caching that
    # would stamp every run of the backend session `unknown` long after a model came back.
    if _SERVED_MODEL_PROBED and _SERVED_MODEL and not force:
        return _SERVED_MODEL
    # Primary: ask LM Studio which model is loaded, via the proxy's key-authenticated
    # pass-through (MyLocalStack litellm_config.yaml, /lmstudio/api/v0/models). Since LiteLLM
    # 1.105 the completion probe below gets the alias echoed back in response.model, so it
    # can no longer identify the weights; all 8 local runs of 2026-10-02 were stamped
    # `unknown` that way. Exactly one loaded chat model is required. With several, the
    # alias's target is ambiguous and we fall through rather than guess.
    try:
        loaded = loaded_local_models(timeout=timeout, raise_errors=True)
        if len(loaded) == 1:
            _SERVED_MODEL, _SERVED_MODEL_PROBED = loaded[0], True
            print(f"  [Registry] Served local engine: {_SERVED_MODEL} (LM Studio loaded model)", flush=True)
            return _SERVED_MODEL
        if len(loaded) > 1:
            print(f"  [Registry] {len(loaded)} chat models loaded in LM Studio {loaded}: "
                  "local_model target is ambiguous; trying the completion probe.", flush=True)
    except Exception as e:
        print(f"  [Registry] LM Studio model list unavailable ({type(e).__name__}); "
              "trying the completion probe.", flush=True)
    try:
        r = httpx.post(
            f"{LITELLM_URL.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {LITELLM_KEY}"},
            json={"model": "local_model", "max_tokens": 1, "no-log": True,
                  "messages": [{"role": "user", "content": "hi"}]},
            timeout=timeout,
        )
        r.raise_for_status()
        served = (r.json() or {}).get("model") or None
        # Guard against the alias echoing back: that identifies nothing.
        if served and served.strip().lower() in ("local_model", "local-model"):
            served = None
        _SERVED_MODEL = served
        _SERVED_MODEL_PROBED = True
        print(f"  [Registry] Served local engine: {_SERVED_MODEL or 'unknown'}", flush=True)
    except Exception as e:
        _SERVED_MODEL = None
        print(f"  [Registry] Served-engine probe failed ({type(e).__name__}); "
              f"engine recorded as unknown.", flush=True)
    return _SERVED_MODEL


def get_engine_tag() -> str:
    """Adapter/checkpoint tag for the served weights. 'base' = no adapter merged.

    Set GADS_ENGINE_TAG when serving a fine-tuned checkpoint, so ledger rows produced by
    a tuned engine can never be read as baseline evidence.
    """
    return os.getenv("GADS_ENGINE_TAG", "base").strip() or "base"


def get_engine_id(force_probe: bool = False) -> Optional[str]:
    """Stable identity of the local engine under test, e.g. 'qwen3.8-27b@base'.

    `force_probe` re-detects instead of trusting the process cache. The workflow entry
    point passes it, because the operator swapping models in LM Studio between runs is
    NORMAL — it needs no restart, leaves no signal, and a stale cache would then stamp the
    run with the previous engine. A mislabelled ledger row is worse than no label: it is
    the exact failure this field exists to prevent, and it was observed live on
    2026-09-04 when the served model changed from gemma-4-12b to bonsai-27b mid-session.
    The cost is one 1-token completion per workflow.

    A fine-tuned checkpoint is a DISTINCT engine in the rung × engine grid, never a
    continuation of the baseline — that is the whole point of stamping it.

    None in the cloud-only routing modes: no local engine is exercised, so there is
    nothing to identify, and probing would just charge every cloud run for a completion
    against an LM Studio that may hold no model at all. `routing_mode`/`pinned_model` are
    already on the ledger row, so a null here reads correctly rather than ambiguously.
    """
    if get_routing_mode() in ("cloud", "cloud_pinned"):
        return None
    return f"{resolve_served_model(force=force_probe) or 'unknown'}@{get_engine_tag()}"
