"""Backend HTTP helpers for the Streamlit UI (the UI never reads the workspace directly).

Identity (GADS_AUTH=cf_access, 032 §3): Cloudflare Access puts the user's signed JWT in
`Cf-Access-Jwt-Assertion` on every request that reaches Streamlit. Every backend call
forwards it, and the backend verifies it (core/tenancy.py); the UI never decides who
someone is. Locally there is no such header and nothing is sent.

Caches: st.cache_data is shared by every session of the process, so a cached backend
response must be keyed by the caller (`caller_key()`), or one user is served another's.
"""
import hashlib
import os

import httpx

# Server-side calls (this process → backend): inside the hosted compose network.
BACKEND_URL = os.getenv("GADS_BACKEND_URL", "http://127.0.0.1:8001")
# Links the BROWSER opens (dashboard iframe, downloads): the public API hostname when hosted
# (https://gads-api.frese.ai, behind the same Access application). Locally the same URL.
PUBLIC_BACKEND_URL = os.getenv("GADS_BACKEND_PUBLIC_URL", BACKEND_URL)
CF_ACCESS_HEADER = "Cf-Access-Jwt-Assertion"


def forwarded_auth(headers) -> dict:
    """The identity header to forward, from the incoming request's headers (any mapping)."""
    want = CF_ACCESS_HEADER.lower()
    for k, v in (dict(headers or {})).items():
        if str(k).lower() == want and v:
            return {CF_ACCESS_HEADER: v}
    return {}


def _request_headers():
    try:
        import streamlit as st
        return st.context.headers
    except Exception:  # outside a Streamlit session (tests, scripts)
        return {}


def auth_headers() -> dict:
    return forwarded_auth(_request_headers())


def caller_key(headers=None) -> str:
    """A cache-key component per caller: a hash of the forwarded token (never the token
    itself, never a claim read without verification). 'local' when there is none."""
    tok = forwarded_auth(_request_headers() if headers is None else headers).get(CF_ACCESS_HEADER)
    return hashlib.sha256(tok.encode()).hexdigest()[:16] if tok else "local"


def client(timeout: float) -> httpx.Client:
    """An httpx client that carries the caller's identity to the backend."""
    return httpx.Client(timeout=timeout, headers=auth_headers())


def api_get(path):
    try:
        with client(10.0) as c:
            resp = c.get(f"{BACKEND_URL}{path}")
            return resp.json()
    except Exception as e:
        print(f"  [API] GET {path} failed: {e}")
        return None

def api_post(path, json_data=None):
    try:
        with client(10.0) as c:
            resp = c.post(f"{BACKEND_URL}{path}", json=json_data)
            resp.raise_for_status()
            return resp.json()
    except Exception as e:
        print(f"  [API] POST {path} failed: {e}")
        return None

def api_post_detail(path, json_data=None, timeout=10.0):
    """POST that keeps the backend's reason: returns (json, None) or (None, error detail).
    api_post returns None on any error, so a 503 "Home model offline" read as "backend error"."""
    try:
        with client(timeout) as c:
            resp = c.post(f"{BACKEND_URL}{path}", json=json_data)
            if resp.status_code >= 400:
                try:
                    return None, resp.json().get("detail", resp.text)
                except Exception:
                    return None, resp.text or f"HTTP {resp.status_code}"
            return resp.json(), None
    except Exception as e:
        print(f"  [API] POST {path} failed: {e}")
        return None, f"backend unreachable ({type(e).__name__})"

def api_put(path, json_data=None, timeout=10.0):
    """PUT; returns (json, None) or (None, error detail)."""
    try:
        with client(timeout) as c:
            resp = c.put(f"{BACKEND_URL}{path}", json=json_data)
            if resp.status_code >= 400:
                try:
                    return None, resp.json().get("detail", resp.text)
                except Exception:
                    return None, resp.text or f"HTTP {resp.status_code}"
            return resp.json(), None
    except Exception as e:
        return None, f"backend unreachable ({type(e).__name__})"

def api_get_long(path, timeout=60.0):
    """GET for endpoints that run sandbox code (kernel probes) — the 10s default is too tight."""
    try:
        with client(timeout) as c:
            return c.get(f"{BACKEND_URL}{path}").json()
    except Exception as e:
        print(f"  [API] GET(long) {path} failed: {e}")
        return None

def api_post_long(path, json_data=None, timeout=900.0):
    """POST for long operations — rehydration replays a run's code and can take minutes."""
    try:
        with client(timeout) as c:
            resp = c.post(f"{BACKEND_URL}{path}", json=json_data)
            resp.raise_for_status()
            return resp.json()
    except Exception as e:
        print(f"  [API] POST(long) {path} failed: {e}")
        return None

def api_upload(path, filename, data: bytes, timeout=300.0):
    """Multipart upload (POST /projects/{id}/datasets). Returns (json, error_detail)."""
    try:
        with client(timeout) as c:
            resp = c.post(f"{BACKEND_URL}{path}", files={"file": (filename, data)})
            if resp.status_code >= 400:
                try:
                    return None, resp.json().get("detail", resp.text)
                except Exception:
                    return None, resp.text
            return resp.json(), None
    except Exception as e:
        return None, str(e)

def workspace_files(project_id):
    """Top-level workspace entries via the API (the UI never reads the workspace directly)."""
    res = api_get(f"/projects/{project_id}/files") if project_id else None
    return [f["name"] for f in (res or {}).get("files", [])]

def api_delete(path):
    try:
        with client(10.0) as c:
            resp = c.delete(f"{BACKEND_URL}{path}")
            return resp.json()
    except Exception:
        return None


def workspace_entries(project_id):
    """Top-level workspace entries with size ({name, is_dir, size_mb})."""
    res = api_get(f"/projects/{project_id}/files") if project_id else None
    return (res or {}).get("files", [])


def project_details(project_id):
    """GET /projects/{id}, shared by the polling fragments (one fetch per ~1.5 s, not one each)."""
    return _project_details_cached(str(project_id), caller_key())


def _cached(fn):
    import streamlit as st
    return st.cache_data(ttl=1.5, show_spinner=False)(fn)


@_cached
def _project_details_cached(project_id, who):
    """`who` (caller_key) keys the shared cache per user; the request itself carries the token."""
    return api_get(f"/projects/{project_id}")


def project_stages(project_id):
    """GET /projects/{id}/stages (approach_docs/042): [] for none or on error."""
    if not project_id:
        return []
    res = _project_stages_cached(str(project_id), caller_key())
    return (res or {}).get("stages") or [] if isinstance(res, dict) else []


@_cached
def _project_stages_cached(project_id, who):
    return api_get(f"/projects/{project_id}/stages")
