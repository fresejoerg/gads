"""Deployment configuration: every machine-specific path and URL, in one place (032 phase 0).

The defaults are the local research stack's values, so a machine without these variables set
behaves exactly as before. A hosted deployment overrides them from its environment.

Stdlib + dotenv only, and no import of gads.core.database: the Streamlit UI and the offline
evaluators (gads.eval) import this module and must not need GADS_DATABASE_URL.

Values are read at import time, like the module constants they replace. Code that must honour
an override set after import (tests) calls the functions, which re-read the environment.
"""
import os
import uuid
from typing import Union

from dotenv import load_dotenv

# Imported by modules that load before server.py's own load_dotenv() runs.
load_dotenv()

DEPLOYMENTS = ("local", "hosted")

# Local research-stack defaults. The only place /home/joergf may appear in src/.
_LOCAL_WORKSPACE_ROOT = "/home/joergf/projects/MyLocalStack/data/workspaces"
_LOCAL_DATASETS_ROOT = "/home/joergf/datasets"
_LOCAL_HEADER_IMAGE = "/home/joergf/Generated Image May 05, 2026 - 10_53PM.png"
_LOCAL_SANDBOX_URL = "http://localhost:8000"


def deployment() -> str:
    value = (os.getenv("GADS_DEPLOYMENT") or "local").strip().lower()
    if value not in DEPLOYMENTS:
        raise ValueError(f"GADS_DEPLOYMENT must be one of {DEPLOYMENTS}, got {value!r}")
    return value


def workspace_root() -> str:
    """Directory holding one workspace per project (shared with the sandbox container)."""
    return os.getenv("GADS_WORKSPACE_ROOT") or _LOCAL_WORKSPACE_ROOT


def workspace_dir(project_id: Union[uuid.UUID, str]) -> str:
    return f"{workspace_root()}/{project_id}"


def datasets_root() -> str:
    """Source-dataset root, bind-mounted read-only into the sandbox (see server._mount_external_dataset)."""
    return os.getenv("GADS_DATASETS_ROOT") or _LOCAL_DATASETS_ROOT


def sandbox_url() -> str:
    return (os.getenv("GADS_SANDBOX_URL") or _LOCAL_SANDBOX_URL).rstrip("/")


def sandbox_token() -> str:
    """Bearer token for the sandbox service (empty = the local stack's unauthenticated sandbox)."""
    return (os.getenv("GADS_SANDBOX_TOKEN") or "").strip()


def sandbox_backend() -> str:
    return (os.getenv("GADS_SANDBOX_BACKEND") or "local_docker").strip().lower()


def _num(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip()
    return float(raw) if raw else default


def modal_image_id() -> str:
    """Modal image id of the sandbox image (printed by scripts/modal_sandbox_image.py). Required
    for GADS_SANDBOX_BACKEND=modal: the backend never builds images itself."""
    return (os.getenv("GADS_MODAL_IMAGE_ID") or "").strip()


def modal_app() -> str:
    return (os.getenv("GADS_MODAL_APP") or "gads-sandbox").strip()


def modal_cpu() -> float:
    return _num("GADS_MODAL_CPU", 2.0)


def modal_memory_mb() -> int:
    """Hard memory limit per sandbox. 3072 = the local container's cap (parity)."""
    return int(_num("GADS_MODAL_MEMORY_MB", 3072))


def modal_idle_s() -> int:
    """Modal stops a sandbox after this long with no request in flight (its kernel state is lost)."""
    return int(_num("GADS_MODAL_IDLE_S", 1800))


def modal_max_lifetime_s() -> int:
    """Hard cap on one sandbox's life: the bound on what an orphan can cost."""
    return int(_num("GADS_MODAL_MAX_LIFETIME_S", 6 * 3600))


def header_image() -> str:
    return os.getenv("GADS_HEADER_IMAGE") or _LOCAL_HEADER_IMAGE


def otel_endpoint() -> str:
    """OTLP traces endpoint. Empty means tracing is off (spans are created but not exported).
    Hosted: off unless GADS_HOSTED_TRACING=true as well. Traces carry prompts, and prompts
    carry data profiles, so a .env copied from the local stack must not start exporting
    testers' prompts (032 §2: hosted v1 runs without tracing)."""
    ep = (os.getenv("GADS_OTEL_ENDPOINT") or "").strip()
    if ep and deployment() == "hosted" and (os.getenv("GADS_HOSTED_TRACING") or "").strip().lower() != "true":
        return ""
    return ep


def home_url() -> str:
    """The operator's homepage (`GADS_HOME_URL`, e.g. https://frese.ai), linked from the UI's
    top bar. Empty (the default, and locally) = no link."""
    return (os.getenv("GADS_HOME_URL") or "").strip()


def tester_tracing_enabled() -> bool:
    """Hosted: whether a tester's `trace_export` opt-in is honoured at all
    (GADS_TRACE_TESTERS=true). Off until the BYOK-key check has passed on the deployment
    (approach_docs/044 §5); the admin's runs do not depend on it."""
    return (os.getenv("GADS_TRACE_TESTERS") or "").strip().lower() == "true"


def mlflow_public_url() -> str:
    """MLflow base URL for links the ADMIN's browser opens (the "open in MLflow" link).
    `GADS_MLFLOW_PUBLIC_URL`; locally it falls back to mlflow_url() (localhost works in the
    browser). Hosted without it: no link (the internal http://mlflow:5000 would be broken)."""
    explicit = (os.getenv("GADS_MLFLOW_PUBLIC_URL") or "").strip()
    if explicit:
        return explicit.rstrip("/")
    return "" if deployment() == "hosted" else mlflow_url()


def mlflow_url() -> str:
    """MLflow server base URL, for READING traces back (the run-trace view). `GADS_MLFLOW_URL`
    wins; otherwise derived from the OTLP endpoint (`http://host:5000/v1/traces` ->
    `http://host:5000`). Empty = no MLflow configured, which the trace view reports as such."""
    explicit = (os.getenv("GADS_MLFLOW_URL") or "").strip()
    if explicit:
        return explicit.rstrip("/")
    ep = otel_endpoint()
    if not ep:
        return ""
    for suffix in ("/v1/traces", "/v1"):
        if ep.endswith(suffix):
            return ep[: -len(suffix)].rstrip("/")
    return ep.rstrip("/")


AUTH_MODES = ("single_user", "dev_header", "cf_access")
# Modes that do NOT verify who is calling. Never acceptable on a hosted deployment.
_UNVERIFIED_AUTH_MODES = ("single_user", "dev_header")


def auth_mode() -> str:
    """How the backend learns who is calling (core/tenancy.py).

    single_user — every request is the admin (the local research setup; nothing changes).
    dev_header  — trusts an `X-GADS-User: <email>` header. For local multi-user tests only.
    cf_access   — verifies the Cloudflare Access JWT in `Cf-Access-Jwt-Assertion` (032 §3).
                  Needs GADS_CF_ACCESS_TEAM_DOMAIN and GADS_CF_ACCESS_AUD.
    """
    value = (os.getenv("GADS_AUTH") or "single_user").strip().lower()
    if value not in AUTH_MODES:
        raise ValueError(f"GADS_AUTH must be one of {AUTH_MODES}, got {value!r}")
    if deployment() == "hosted" and value in _UNVERIFIED_AUTH_MODES:
        raise ValueError(f"GADS_AUTH={value!r} does not verify identity and is refused when "
                         "GADS_DEPLOYMENT=hosted")
    if value == "cf_access" and not (cf_access_team_domain() and cf_access_audiences()):
        raise ValueError("GADS_AUTH=cf_access needs GADS_CF_ACCESS_TEAM_DOMAIN "
                         "(e.g. frese.cloudflareaccess.com) and GADS_CF_ACCESS_AUD (the Access "
                         "application's AUD tag; comma-separated for several)")
    return value


def cf_access_team_domain() -> str:
    """Cloudflare Zero Trust team domain, e.g. `frese.cloudflareaccess.com` (scheme optional).
    It is the JWT issuer and serves the signing keys at /cdn-cgi/access/certs."""
    v = (os.getenv("GADS_CF_ACCESS_TEAM_DOMAIN") or "").strip().rstrip("/")
    return v.removeprefix("https://").removeprefix("http://")


def cf_access_certs_url() -> str:
    """Where the Access signing keys are fetched. Always the team domain in production;
    GADS_CF_ACCESS_CERTS_URL exists only for the local test harness (deploy/hosted/
    local_test.py), which signs tokens with its own key. Issuer and audience checks are
    unchanged by it."""
    return ((os.getenv("GADS_CF_ACCESS_CERTS_URL") or "").strip()
            or f"https://{cf_access_team_domain()}/cdn-cgi/access/certs")


def cf_access_audiences() -> list:
    """AUD tag(s) of the Access application(s) in front of GADS. A token for any other
    application on the same team is refused."""
    return [a.strip() for a in (os.getenv("GADS_CF_ACCESS_AUD") or "").split(",") if a.strip()]


def api_docs_enabled() -> bool:
    """FastAPI's /docs, /redoc and /openapi.json bypass the route policy (they are FastAPI's
    own routes), so they exist only on a local deployment."""
    return deployment() != "hosted"


def admin_email() -> str:
    """The admin's login. A generic placeholder by default: the local single user."""
    return (os.getenv("GADS_ADMIN_EMAIL") or "admin@localhost").strip().lower()


def secret_key() -> str:
    """Fernet key that encrypts stored provider keys (core/credentials.py). Empty = storing refused."""
    return (os.getenv("GADS_SECRET_KEY") or "").strip()


# Import-time snapshots, for the modules that used constants.
DEPLOYMENT = deployment()
WORKSPACE_ROOT = workspace_root()
DATASETS_ROOT = datasets_root()
SANDBOX_URL = sandbox_url()
